// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use clap::{ArgMatches, FromArgMatches};
use dynamo_backend_common::{CommonArgs, ModelInput, Worker, WorkerConfig};
use dynamo_sidecar_common::SidecarStartupError;
use dynamo_vllm::{AsrEngine, AsrOptions, HttpEndpoint};

pub(crate) fn configuration(
    matches: &mut ArgMatches,
) -> Result<(AsrOptions, WorkerConfig), SidecarStartupError> {
    let common = CommonArgs::from_arg_matches_mut(matches)?;
    let mut config = common.worker_config();
    config.model_input = ModelInput::Text;
    config.enable_local_indexer = false;
    config.enable_kv_routing = false;
    config.validate_realtime()?;
    let missing = |flag: &str| {
        clap::Error::raw(
            clap::error::ErrorKind::MissingRequiredArgument,
            format!("--endpoint-types realtime requires {flag}"),
        )
    };
    let options = AsrOptions {
        http_endpoint: matches
            .remove_one::<HttpEndpoint>("vllm_http_endpoint")
            .ok_or_else(|| missing("--vllm-http-endpoint"))?,
        model: matches
            .remove_one::<String>("model")
            .ok_or_else(|| missing("--model"))?,
    };
    options.validate()?;
    Ok((options, config))
}

pub(crate) fn run(options: AsrOptions, config: WorkerConfig) -> anyhow::Result<()> {
    dynamo_sidecar_common::run_with_drt(
        config.runtime.clone(),
        async move {
            let engine = AsrEngine::connect(options)
                .await
                .map_err(SidecarStartupError::from)?;
            Ok((engine, config))
        },
        |drt, (engine, config), shutdown| async move {
            Worker::new_bidirectional(Arc::new(engine), config)
                .run_with_drt(drt, shutdown)
                .await
                .map_err(Into::into)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(
        endpoint_types: &str,
        extra: &[&str],
    ) -> Result<(AsrOptions, WorkerConfig), SidecarStartupError> {
        let mut argv = vec![
            "dynamo-vllm-sidecar",
            "--endpoint-types",
            endpoint_types,
            "--vllm-http-endpoint",
            "http://127.0.0.1:8000",
            "--model",
            "asr-model",
        ];
        argv.extend_from_slice(extra);
        configuration(&mut crate::command().try_get_matches_from(argv)?)
    }

    #[test]
    fn asr_registers_realtime_without_grpc_or_tokenization() {
        let (options, config) = parse(
            "realtime",
            &["--namespace", "audio", "--discovery-backend", "file"],
        )
        .unwrap();
        assert_eq!(options.model, "asr-model");
        assert_eq!(config.namespace, "audio");
        assert_eq!(config.runtime.discovery_backend.as_deref(), Some("file"));
        assert_eq!(config.endpoint_types, "realtime");
        assert_eq!(config.model_input, ModelInput::Text);
        assert!(!config.enable_local_indexer);
        assert!(!config.enable_kv_routing);
        assert!(config.model_name.is_empty());
    }

    #[test]
    fn asr_rejects_non_realtime_worker_configuration_before_connecting() {
        for (types, extra) in [
            ("chat,realtime", &[][..]),
            ("realtime", &["--disaggregation-mode", "prefill"]),
            ("realtime", &["--route-to-encoder"]),
            ("realtime", &["--enable-rl"]),
        ] {
            assert!(parse(types, extra).is_err());
        }
    }
}

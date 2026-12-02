// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo sidecar for vLLM native gRPC and realtime ASR APIs.
//!
//! Hosts [`dynamo_vllm::VllmEngine`] in a Dynamo worker beside an
//! out-of-process vLLM engine: it parses the sidecar's command line into
//! [`dynamo_vllm::VllmEngineOptions`] and connects the engine once the shared
//! sidecar runner has started probes and connected the runtime.

use std::future::Future;

mod asr;

use dynamo_backend_common::{DynamoError, RuntimeConfig};
use dynamo_sidecar_common::{EngineBootstrapResult, SidecarStartupError};
use dynamo_vllm::VllmEngine;

use args::Args;

pub mod args;

/// Parse the process's command line without connecting; discovery runs after
/// probe startup.
pub fn from_cli() -> Result<
    (
        RuntimeConfig,
        impl Future<Output = EngineBootstrapResult<VllmEngine>>,
    ),
    DynamoError,
> {
    bootstrap(<Args as clap::Parser>::parse())
}

/// Parse embedded launcher arguments now, then discover metadata after the
/// shared sidecar runner has started probes and connected the runtime.
///
/// Retains Clap's structured exit error so embedded callers can distinguish
/// help and version output from Dynamo startup failures.
pub fn try_from_args_async(
    argv: Vec<String>,
) -> Result<
    (
        RuntimeConfig,
        impl Future<Output = EngineBootstrapResult<VllmEngine>>,
    ),
    SidecarStartupError,
> {
    let args = <Args as clap::Parser>::try_parse_from(argv)?;
    Ok(bootstrap(args)?)
}

fn bootstrap(
    args: Args,
) -> Result<
    (
        RuntimeConfig,
        impl Future<Output = EngineBootstrapResult<VllmEngine>>,
    ),
    DynamoError,
> {
    let options = args.engine_options();
    options.validate()?;
    Ok((options.worker.runtime.clone(), VllmEngine::connect(options)))
}

/// Shared mode dispatch for the executable and embedded Python launcher.
pub fn run(
    argv: impl IntoIterator<Item = impl Into<std::ffi::OsString> + Clone>,
) -> anyhow::Result<()> {
    use clap::FromArgMatches;

    let mut command = command();
    let mut matches = command
        .try_get_matches_from_mut(argv)
        .map_err(SidecarStartupError::from)?;
    let endpoint_types = matches
        .get_one::<String>("endpoint_types")
        .expect("default endpoint types");
    if endpoint_types
        .split(',')
        .any(|kind| kind.trim().eq_ignore_ascii_case("realtime"))
    {
        let (options, config) = asr::configuration(&mut matches)?;
        asr::run(options, config)
    } else {
        if matches.contains_id("model") {
            return Err(SidecarStartupError::from(command.error(
                clap::error::ErrorKind::ArgumentConflict,
                "--model is only supported with --endpoint-types realtime",
            ))
            .into());
        }
        if !matches.contains_id("grpc_endpoint") {
            return Err(SidecarStartupError::from(command.error(
                clap::error::ErrorKind::MissingRequiredArgument,
                "--grpc-endpoint is required for native vLLM endpoints",
            ))
            .into());
        }
        let args = Args::from_arg_matches_mut(&mut matches).map_err(SidecarStartupError::from)?;
        dynamo_sidecar_common::run(bootstrap(args).map_err(SidecarStartupError::from)?)
    }
}

fn command() -> clap::Command {
    use clap::{Arg, CommandFactory};
    Args::command()
        .about("Serve native vLLM endpoints over --grpc-endpoint, or use --endpoint-types realtime for streaming transcription")
        .mut_arg("grpc_endpoint", |arg| arg.required(false))
        .arg(
            Arg::new("model")
                .long("model")
                .value_name("MODEL")
                .help("Served model ID for --endpoint-types realtime"),
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_rl_world_size_is_rejected() {
        let error = <Args as clap::Parser>::try_parse_from([
            "dynamo-vllm-sidecar",
            "--grpc-endpoint",
            "http://127.0.0.1:1",
            "--vllm-http-endpoint",
            "http://worker:8120",
            "--enable-rl",
            "--vllm-rl-world-size",
            "0",
        ])
        .expect_err("configured world size must be positive");
        assert!(error.to_string().contains("--vllm-rl-world-size"));
    }
}

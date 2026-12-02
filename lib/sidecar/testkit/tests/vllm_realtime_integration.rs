// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exercise the sidecar executable through discovery and the bidirectional
//! request plane. The upstream is a deterministic vLLM transcription service.

#[path = "support/realtime.rs"]
mod common;
#[allow(dead_code)]
mod support;

use std::{process::Command, time::Duration};

use base64::{Engine, prelude::BASE64_STANDARD};
use dynamo_frontend_protocols::types::generic::realtime::RealtimeServerEvent;
use dynamo_runtime::{
    engine::AsyncEngine,
    pipeline::{RequestStream, context::Context},
};
use futures::StreamExt;
use serde_json::json;
use tokio_stream::wrappers::ReceiverStream;

use common::{DEADLINE, MODEL};

struct Sidecar(std::process::Child);

impl Drop for Sidecar {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[tokio::test]
async fn asr_executable_streams_through_discovery_and_tcp_before_commit() {
    let upstream = common::start_upstream().await;
    let discovery = tempfile::tempdir().unwrap();
    let logs = tempfile::NamedTempFile::new().unwrap();
    let mut command = support::sidecar_command("dynamo-vllm-sidecar", "DYNAMO_VLLM_SIDECAR_BIN");
    for (key, _) in std::env::vars_os() {
        if ["DYN_", "ETCD_", "NATS_"]
            .iter()
            .any(|prefix| key.to_string_lossy().starts_with(prefix))
        {
            command.env_remove(key);
        }
    }
    let mut child = Sidecar(
        command
            .args([
                "--endpoint-types",
                "realtime",
                "--vllm-http-endpoint",
                &upstream.url,
                "--model",
                MODEL,
                "--namespace",
                "media-test",
                "--component",
                "asr",
                "--discovery-backend",
                "file",
                "--request-plane",
                "tcp",
                "--response-plane",
                "tcp",
                "--event-plane",
                "zmq",
            ])
            .env("DYN_FILE_KV", discovery.path())
            .env("DYN_SYSTEM_HOST", "127.0.0.1")
            .env("DYN_SYSTEM_PORT", "0")
            .env("DYN_ENABLE_OTEL", "false")
            .env("DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS", "0")
            .stderr(logs.as_file().try_clone().unwrap())
            .spawn()
            .unwrap(),
    );
    let (runtime, drt) = common::runtime(discovery.path()).await;
    let endpoint = common::endpoint(&drt);
    let router = common::router(&endpoint).await;
    let (input, receiver) = tokio::sync::mpsc::channel(4);
    input.send(common::session_update()).await.unwrap();
    let mut output = tokio::time::timeout(
        DEADLINE,
        router.generate(Context::new(RequestStream::new(
            ReceiverStream::new(receiver).boxed(),
        ))),
    )
    .await
    .unwrap()
    .unwrap();
    let updated = tokio::time::timeout(DEADLINE, output.next())
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(
        updated.data.unwrap(),
        RealtimeServerEvent::SessionUpdated(_)
    ));
    input
        .send(json!({"type": "input_audio_buffer.append",
            "audio": BASE64_STANDARD.encode(vec![0u8; 9600])}))
        .await
        .unwrap();
    let delta = tokio::time::timeout(DEADLINE, output.next())
        .await
        .unwrap()
        .unwrap();
    assert!(
        matches!(delta.data.unwrap(), RealtimeServerEvent::ConversationItemInputAudioTranscriptionDelta(event) if event.delta == "hello")
    );
    input
        .send(json!({"type": "input_audio_buffer.commit"}))
        .await
        .unwrap();
    tokio::time::timeout(DEADLINE, async {
        let mut committed = false;
        loop {
            let event = output.next().await.unwrap().data.unwrap();
            match event {
                RealtimeServerEvent::InputAudioBufferCommitted(_) => committed = true,
                RealtimeServerEvent::ConversationItemInputAudioTranscriptionDelta(_) => {}
                RealtimeServerEvent::ConversationItemInputAudioTranscriptionCompleted(event) => {
                    assert!(committed, "commit acknowledgement must precede completion");
                    assert_eq!(event.transcript, "hello");
                    break;
                }
                other => panic!("unexpected ASR event {other:?}"),
            }
        }
    })
    .await
    .unwrap();
    // A completed session stays attached to this worker until the client
    // closes. A second utterance receives a protocol error on the same stream.
    input
        .send(json!({"type": "input_audio_buffer.commit"}))
        .await
        .unwrap();
    let response = tokio::time::timeout(DEADLINE, output.next())
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(response.data, Some(RealtimeServerEvent::Error(_))));
    drop(input);
    drop(output);

    assert!(
        Command::new("kill")
            .args(["-TERM", &child.0.id().to_string()])
            .status()
            .unwrap()
            .success()
    );
    let status = tokio::time::timeout(DEADLINE, async {
        loop {
            if let Some(status) = child.0.try_wait().unwrap() {
                break status;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("sidecar shuts down after SIGTERM");
    assert!(status.success());
    runtime.shutdown();
}

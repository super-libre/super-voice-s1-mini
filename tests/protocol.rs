// SPDX-License-Identifier: GPL-3.0-only
//! Mock-daemon protocol test against the real binary with NO model provisioned.
//! Verifies the `/v1` HTTP surface, the pre-load `starting` state, the role
//! refusals, a graceful load-error path, the prepare, and a clean stop on
//! SIGTERM. Needs no GPU, since nothing here reaches the device — runs in CI.

mod common;
use common::{Backend, Daemon, MODEL};
use std::time::Duration;

#[tokio::test]
async fn ping_and_starting_state() {
    let dir = tempfile::tempdir().unwrap();
    let backend = Backend::spawn(dir.path()).await;

    let (code, body) = backend
        .request("GET", "/v1/ping", &[], Vec::new())
        .await
        .unwrap();
    assert_eq!(code, 200);
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["message"], "pong");

    let s = backend.status().await;
    assert_eq!(s["state"], "starting", "no load yet → starting");
}

/// Super STT releases are still installed, and their daemon spells the
/// variables `SUPER_STT_BACKEND_*`: the backend starts under those names, and
/// keeps its kernels in the cache directory they grant.
#[tokio::test]
async fn starts_under_the_super_stt_names() {
    let dir = tempfile::tempdir().unwrap();
    let backend_dir = dir.path().join("backend");
    let cache = dir.path().join("cache");
    std::fs::create_dir(&backend_dir).unwrap();
    let backend = Backend::spawn_by(Daemon::SuperStt, &backend_dir, Some(&cache)).await;

    let s = backend.status().await;
    assert_eq!(s["state"], "starting", "{s}");
    assert!(cache.is_dir(), "{} was not created", cache.display());
}

#[tokio::test]
async fn process_before_load_is_not_ready() {
    let dir = tempfile::tempdir().unwrap();
    let backend = Backend::spawn(dir.path()).await;

    let (code, body) = backend.process("so um hello there", &[]).await;
    assert_eq!(code, 409, "{body}");
    assert_eq!(body["message"], "not_ready");
}

#[tokio::test]
async fn transcribe_is_the_wrong_role() {
    let dir = tempfile::tempdir().unwrap();
    let backend = Backend::spawn(dir.path()).await;

    let body = serde_json::to_vec(&serde_json::json!({ "audio_data": [0.0f32] })).unwrap();
    let (code, body) = backend
        .request("POST", "/v1/transcribe", &[], body)
        .await
        .unwrap();
    assert_eq!(code, 400);
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["message"], "unsupported_role");
}

#[tokio::test]
async fn cancel_with_nothing_in_flight_conflicts() {
    let dir = tempfile::tempdir().unwrap();
    let backend = Backend::spawn(dir.path()).await;

    let (code, body) = backend
        .request("POST", "/v1/cancel", &[], Vec::new())
        .await
        .unwrap();
    assert_eq!(code, 409);
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["message"], "nothing_in_progress");
}

#[tokio::test]
async fn load_without_weights_reports_error() {
    let dir = tempfile::tempdir().unwrap(); // no models/ subdir
    let backend = Backend::spawn(dir.path()).await;

    assert_eq!(backend.load(MODEL, "cpu").await, 202);

    // Weights dir is missing → the engine load fails → state becomes `error`.
    let s = backend
        .wait_for_state(&["error"], Duration::from_secs(30))
        .await;
    assert_eq!(s["state"], "error");
    assert_eq!(s["model"]["name"], MODEL);
    assert!(
        s.get("reason").and_then(|r| r.as_str()).is_some(),
        "error state must carry a reason: {s}"
    );
}

#[tokio::test]
async fn prepare_refuses_an_undeclared_model() {
    let dir = tempfile::tempdir().unwrap();
    let backend = Backend::spawn(dir.path()).await;

    let (code, body) = backend.prepare("whisper-tiny").await;
    assert_eq!(code, 400, "{body}");
    assert_eq!(body["message"], "invalid_model");
    assert_eq!(backend.status().await["state"], "starting");
}

/// Without its files a GPU build's prepare fails and goes back to `starting`;
/// a CPU build has no kernels to build and is `prepared` at once. Either way
/// it settles, and the model it names is reported.
#[tokio::test]
async fn a_prepare_settles() {
    let dir = tempfile::tempdir().unwrap();
    let backend = Backend::spawn(dir.path()).await;

    let (code, body) = backend.prepare(MODEL).await;
    assert_eq!(code, 202, "{body}");
    assert_eq!(body["message"], "Preparing started");
    let s = backend
        .wait_for_state(&["prepared", "starting"], Duration::from_secs(30))
        .await;
    assert_eq!(s["model"]["name"], MODEL);
    assert!(
        s.get("reason").is_none(),
        "a failed prepare carries no reason: {s}"
    );
}

/// The daemon stops a backend with SIGTERM: it exits cleanly and takes its
/// socket with it.
#[cfg(unix)]
#[tokio::test]
async fn sigterm_stops_the_backend_and_removes_its_socket() {
    let dir = tempfile::tempdir().unwrap();
    let mut backend = Backend::spawn(dir.path()).await;

    let sent = std::process::Command::new("kill")
        .args(["-TERM", &backend.pid().to_string()])
        .status()
        .unwrap();
    assert!(sent.success());
    let status = backend.exited(Duration::from_secs(10)).await;
    assert!(status.is_some_and(|s| s.success()), "{status:?}");
    assert!(!backend.socket().exists());
}

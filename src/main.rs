// SPDX-License-Identifier: GPL-3.0-only
//! Qwen text-to-speech backend for Super Voice.
//!
//! Named for the family rather than a generation: the manifest declares which
//! checkpoints it serves, and today those are Qwen3-TTS. [`model`] documents
//! what a later generation would have to agree with to be served here too.
//!
//! A subprocess backend: the daemon spawns this binary inside a hardened
//! `systemd-run --user` transient unit and drives the `/v1` contract over a
//! Unix socket, or on Windows a named pipe whose first instance it hands down
//! (see `transport`). Three environment variables are the whole interface —
//! `SUPER_VOICE_BACKEND_SOCKET` names the socket to bind, `SUPER_VOICE_BACKEND_DIR`
//! the directory holding `backend.toml` and the downloaded weights, and
//! `SUPER_VOICE_BACKEND_CACHE_DIR` the one writable place anything may be kept
//! between runs.
//!
//! The sandbox shapes the design more than anything else: there is no network
//! (`PrivateNetwork=yes`) and the backend directory is mounted read-only, so
//! this process never downloads or writes a model file. The daemon fetches
//! everything named in `[[models.files]]` before the first `POST /v1/load`.

mod frames;
mod lang;
#[cfg(test)]
mod manifest_probe;
mod model;
mod model_thread;
mod progress;
mod prompt;
mod qwen3;
mod server;
mod transport;
mod voice_cache;
mod voices;
mod vram;

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use hyper_util::rt::TokioIo;
use hyper_util::service::TowerToHyperService;

/// Names the Unix socket to bind, or on Windows the pipe to serve.
const ENV_SOCKET: &str = "SUPER_VOICE_BACKEND_SOCKET";
/// Names the backend's own directory.
const ENV_DIR: &str = "SUPER_VOICE_BACKEND_DIR";
/// Names the one writable directory the sandbox grants, where the kernel cache
/// goes. Absent when an older daemon spawned this backend.
const ENV_CACHE_DIR: &str = "SUPER_VOICE_BACKEND_CACHE_DIR";

fn main() -> Result<()> {
    // CUDA's NVRTC compiles little more than one kernel at a time per process,
    // so on Linux a first load's kernels compile in worker processes: this same
    // executable, started again. In a worker this call serves and never
    // returns, so it comes before anything else runs, writes or spawns. In
    // builds for other accelerators it does nothing.
    cubecl::init_compiler_workers();

    // CubeCL keeps the machine code of every kernel in its own cache, so the
    // NVIDIA driver's copy is never read back (`docs/cuda-driver-cache.md`).
    // A value the environment already sets wins.
    if cfg!(feature = "cuda") && std::env::var_os("CUDA_CACHE_DISABLE").is_none() {
        // Safety: no other thread exists yet; the runtime starts in `run`.
        unsafe { std::env::set_var("CUDA_CACHE_DISABLE", "1") };
    }
    run()
}

/// The backend itself, on Tokio's runtime.
#[tokio::main]
async fn run() -> Result<()> {
    // Asked by `just stage`, for the `build.json` it writes beside the binary.
    // The manifest has no `wgpu`: it runs on Vulkan on Linux and on Metal on
    // macOS, and elsewhere on an API this build cannot name.
    if std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == "--built-for")
    {
        let accel = match model::BUILT_FOR {
            "wgpu" if cfg!(target_os = "linux") => "vulkan",
            "wgpu" if cfg!(target_os = "macos") => "metal",
            "wgpu" => anyhow::bail!("this `wgpu` build runs on no accelerator the manifest names"),
            accel => accel,
        };
        println!("{accel}");
        return Ok(());
    }

    // CubeCL's ROCm compiler, pliron, logs its whole IR after every pass at
    // `info`, which is the level the daemon runs backends at, so a cold load on
    // an AMD card would flood the log. `RUST_LOG` still turns it back on, as
    // `pliron=info`.
    env_logger::Builder::new()
        .filter_module("pliron", log::LevelFilter::Warn)
        .parse_env(env_logger::Env::default().default_filter_or("info"))
        .init();

    // Before anything else touches a device: the GPU kernels are compiled at
    // runtime and the configuration that says where to keep them is frozen the
    // first time it is read.
    let cache_dir = std::env::var_os(ENV_CACHE_DIR).map(PathBuf::from);
    match &cache_dir {
        Some(dir) => log::info!("keeping compiled kernels in {}", dir.display()),
        None => log::warn!(
            "{ENV_CACHE_DIR} is not set, so the GPU kernels have nowhere to be kept and are              recompiled on every load; a daemon new enough to grant a cache directory fixes it"
        ),
    }
    model::configure_kernel_cache(cache_dir.as_deref());

    let backend_dir =
        PathBuf::from(std::env::var(ENV_DIR).with_context(|| format!("{ENV_DIR} is not set"))?);

    let socket_path = PathBuf::from(
        std::env::var(ENV_SOCKET).with_context(|| format!("{ENV_SOCKET} is not set"))?,
    );

    let mut listener = transport::Listener::bind(&socket_path)?;
    log::info!(
        "qwen backend listening on {} (dir {})",
        listener.path().display(),
        backend_dir.display()
    );

    let state = Arc::new(server::AppState::new(backend_dir));
    let app = server::router(state);

    loop {
        let stream = match listener.accept().await {
            Ok(stream) => stream,
            Err(e) => {
                log::error!("accept failed: {e}");
                continue;
            }
        };
        let service = TowerToHyperService::new(app.clone());
        tokio::spawn(async move {
            let io = TokioIo::new(stream);
            if let Err(e) = hyper::server::conn::http1::Builder::new()
                .serve_connection(io, service)
                .await
            {
                log::debug!("connection ended: {e}");
            }
        });
    }
}

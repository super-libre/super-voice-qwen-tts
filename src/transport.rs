// SPDX-License-Identifier: GPL-3.0-only
//! Where the daemon's requests come in.
//!
//! On Unix the backend binds the pathname socket `SUPER_VOICE_BACKEND_SOCKET`
//! names. On Windows it serves the named pipe that variable names, whose
//! first instance the daemon creates and hands down.

#[cfg(windows)]
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use anyhow::Context as _;

/// One accepted connection.
#[cfg(unix)]
pub type Stream = tokio::net::UnixStream;
/// One accepted connection.
#[cfg(windows)]
pub type Stream = tokio::net::windows::named_pipe::NamedPipeServer;

/// The socket, or on Windows the pipe, the backend serves.
pub struct Listener {
    path: PathBuf,
    #[cfg(unix)]
    inner: tokio::net::UnixListener,
    /// The instance waiting for the next client.
    #[cfg(windows)]
    next: Stream,
}

impl Listener {
    /// Bind the Unix socket `path`, replacing a stale one a killed backend
    /// left behind, which would make `bind` fail with `EADDRINUSE`.
    #[cfg(unix)]
    pub fn bind(path: &Path) -> anyhow::Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let _ = std::fs::remove_file(path);
        let inner = tokio::net::UnixListener::bind(path)
            .with_context(|| format!("binding {}", path.display()))?;
        Ok(Self {
            path: path.to_owned(),
            inner,
        })
    }

    /// Serve the named pipe `path`.
    ///
    /// The backend runs in an `AppContainer`, where it can make no pipe of its
    /// own. The daemon creates the pipe, with an ACL for the user, `SYSTEM`
    /// and the container, and hands its first instance down: the instance's
    /// handle is in `SUPER_VOICE_BACKEND_PIPE_HANDLE`. The next instances
    /// join the daemon's pipe and keep its ACL. A backend that asked to be
    /// the first instance would be refused.
    #[cfg(windows)]
    pub fn bind(path: &Path) -> anyhow::Result<Self> {
        use std::os::windows::io::RawHandle;

        let handle = pipe_handle().context(
            "SUPER_VOICE_BACKEND_PIPE_HANDLE must be set: on Windows the daemon creates the \
             backend's pipe and hands it down",
        )?;
        let handle: usize = handle
            .to_str()
            .and_then(|h| h.parse().ok())
            .with_context(|| {
                format!(
                    "SUPER_VOICE_BACKEND_PIPE_HANDLE is not a handle: {}",
                    handle.to_string_lossy()
                )
            })?;
        // SAFETY: the daemon handed this handle down for this process to
        // serve, and nothing else here owns it.
        let next = unsafe { Stream::from_raw_handle(handle as RawHandle) }.with_context(|| {
            format!("serving the pipe {} the daemon handed down", path.display())
        })?;
        Ok(Self {
            path: path.to_owned(),
            next,
        })
    }

    /// The socket or pipe, for the log.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The next client's connection.
    #[cfg(unix)]
    pub async fn accept(&mut self) -> std::io::Result<Stream> {
        self.inner.accept().await.map(|(stream, _)| stream)
    }

    /// The next client's connection. The next instance is made before this
    /// one is handed out, so one instance always waits for a client, as a
    /// listener's backlog would.
    #[cfg(windows)]
    pub async fn accept(&mut self) -> std::io::Result<Stream> {
        loop {
            if let Err(e) = self.next.connect().await {
                // A client that left before it was let in leaves the instance
                // unusable. The next one is made before this one closes, so
                // the pipe is never without one.
                log::warn!("a client could not connect to {}: {e}", self.path.display());
                self.next = self.next_instance()?;
                continue;
            }
            let next = self.next_instance()?;
            return Ok(std::mem::replace(&mut self.next, next));
        }
    }

    /// Another instance of the daemon's pipe, for the next client. Only this
    /// machine's clients may connect.
    #[cfg(windows)]
    fn next_instance(&self) -> std::io::Result<Stream> {
        tokio::net::windows::named_pipe::ServerOptions::new()
            .reject_remote_clients(true)
            .create(&self.path)
    }
}

/// The pipe instance's handle, or its Super STT spelling when it is not set.
#[cfg(windows)]
fn pipe_handle() -> Option<OsString> {
    std::env::var_os("SUPER_VOICE_BACKEND_PIPE_HANDLE")
        .or_else(|| std::env::var_os("SUPER_STT_BACKEND_PIPE_HANDLE"))
}

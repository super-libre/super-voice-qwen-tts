// SPDX-License-Identifier: GPL-3.0-only
//! What the device's memory pools hold, logged at a few points of a load and
//! after each request when `QWEN_TTS_MEMORY_REPORT` is set: where the memory goes.
//!
//! Only sizes are logged, never text.

use std::sync::atomic::{AtomicU64, Ordering};

use burn::prelude::Device;

/// Whether `QWEN_TTS_MEMORY_REPORT` asks for the reports.
pub fn enabled() -> bool {
    std::env::var_os("QWEN_TTS_MEMORY_REPORT").is_some()
}

/// The most bytes the pools reserved at any report so far.
static MAX_RESERVED: AtomicU64 = AtomicU64::new(0);

const MIB: f64 = 1_048_576.0;

/// Logs what the pools of `device` hold under `label`, pool by pool, when
/// [`enabled`]. With `only_growth`, only when they reserve more than at any
/// report before.
#[allow(clippy::cast_precision_loss)]
pub fn report(device: &Device, label: &str, only_growth: bool) {
    if !enabled() {
        return;
    }
    let Some((lines, reserved)) = pools(device) else {
        return;
    };
    let before = MAX_RESERVED.fetch_max(reserved, Ordering::Relaxed);
    if only_growth && reserved <= before {
        return;
    }
    let at_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_millis());
    log::info!(
        "memory [{label}] at {at_ms} ms: {:.1} MiB reserved{}\n{lines}",
        reserved as f64 / MIB,
        available(device).map_or_else(String::new, |free| format!(
            ", {:.1} MiB free on the device",
            free as f64 / MIB
        )),
    );
}

#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal"
))]
// Builds with more than one dispatch backend have more variants than the one
// a GPU build matches.
#[allow(clippy::match_wildcard_for_single_variants)]
fn client(device: &Device) -> Option<cubecl::client::Client> {
    match device.as_dispatch() {
        burn::backend::DispatchDevice::Cube(cube) => Some(cube.client()),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal"
))]
fn available(device: &Device) -> Option<u64> {
    client(device)?.memory_available()
}

#[cfg(not(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal"
)))]
fn available(_: &Device) -> Option<u64> {
    None
}

#[cfg(not(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal"
)))]
fn pools(_: &Device) -> Option<(String, u64)> {
    None
}

/// One line per pool that holds anything, and the bytes they reserve together.
#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal"
))]
#[allow(clippy::cast_precision_loss)]
fn pools(device: &Device) -> Option<(String, u64)> {
    use std::fmt::Write as _;

    use cubecl::{MemoryPoolKind, MemoryPoolReport, MemoryScope};

    let report = client(device)?.memory_report(MemoryScope::Device);
    let mut lines = String::new();
    let mut line = |stream: u64, name: &str, pool: &MemoryPoolReport| {
        if pool.usage.reserved_bytes == 0 && pool.peak_page_count == 0 {
            return;
        }
        let kind = match pool.kind {
            MemoryPoolKind::Sliced { page_size, .. } => {
                format!("sliced page {:.1}", page_size as f64 / MIB)
            }
            MemoryPoolKind::Adaptive {
                page_size,
                outdated_pages,
            } => format!(
                "adaptive page {:.1} outdated {outdated_pages}",
                page_size as f64 / MIB
            ),
            MemoryPoolKind::Exclusive { .. } => "exclusive".into(),
            MemoryPoolKind::Direct => "direct".into(),
            MemoryPoolKind::Persistent => "persistent".into(),
        };
        let _ = writeln!(
            lines,
            "  s{stream} {name:<10} {kind:<32} pages {:>4} (peak {:>4}) reserved {:>8.1} in use {:>8.1} allocs {:>6} largest {:>7.1}",
            pool.page_count,
            pool.peak_page_count,
            pool.usage.reserved_bytes as f64 / MIB,
            pool.usage.in_use_bytes as f64 / MIB,
            pool.usage.allocation_count,
            pool.largest_alloc_bytes as f64 / MIB,
        );
    };
    for stream in &report.streams {
        let id = stream.stream.value;
        for pool in &stream.pools.dynamic {
            line(id, "dynamic", pool);
        }
        line(id, "persistent", &stream.pools.persistent);
        line(id, "dedicated", &stream.pools.dedicated);
        for aux in &stream.auxiliary {
            for pool in &aux.pools.dynamic {
                line(id, &aux.name, pool);
            }
        }
    }
    Some((lines, report.usage().reserved_bytes))
}

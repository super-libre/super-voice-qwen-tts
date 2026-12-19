// SPDX-License-Identifier: GPL-3.0-only
//! The manifest against what the binary says it was built for.

use std::process::Command;

/// `--built-for` prints the accelerator this binary carries, spelled as the
/// manifest spells it, and exits. `just stage` writes it into the `build.json`
/// beside the binary, as that file's `accel`. A `wgpu` build names what it runs
/// on, Vulkan on Linux and Metal on macOS, and elsewhere fails rather than
/// print a name the manifest does not know.
/// The variables a daemon sets are absent, as they are under `just stage`.
#[test]
fn the_binary_names_the_accelerator_it_was_built_for() {
    let expected = if cfg!(feature = "cuda") {
        Some("cuda")
    } else if cfg!(feature = "rocm") {
        Some("rocm")
    } else if cfg!(feature = "vulkan") {
        Some("vulkan")
    } else if cfg!(feature = "metal") {
        Some("metal")
    } else if cfg!(feature = "wgpu") {
        if cfg!(target_os = "linux") {
            Some("vulkan")
        } else if cfg!(target_os = "macos") {
            Some("metal")
        } else {
            None
        }
    } else {
        Some("cpu")
    };
    let output = Command::new(env!("CARGO_BIN_EXE_super-voice-backend-qwen-tts"))
        .arg("--built-for")
        .env_remove("SUPER_VOICE_BACKEND_SOCKET")
        .output()
        .expect("run the backend");
    let Some(expected) = expected else {
        assert!(!output.status.success(), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        return;
    };
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        String::from_utf8(output.stdout).expect("UTF-8"),
        format!("{expected}\n")
    );
    // `flex`, the CPU backend the tests run on, is in no release.
    if expected != "cpu" {
        let accel = format!("\"{expected}\"");
        assert!(
            include_str!("../backend.toml").lines().any(|line| line
                .split_once('=')
                .is_some_and(|(key, value)| key.trim() == "accel" && value.trim() == accel)),
            "no asset in backend.toml has accel = {accel}"
        );
    }
}

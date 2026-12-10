//! Relaunch state hand-off path (`$XDG_RUNTIME_DIR/ouro/<app>.handoff`) and stale-generation
//! cleanup (`CORE-002` §1, §5).
//!
//! `ouro-ui` owns the hand-off file content format; `ouro-gpu` owns the path convention and
//! stale-generation cleanup.

use crate::error::GpuError;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

const MAX_HANDOFF_HEADER_BYTES: usize = 4096;

/// Compute the state hand-off file path `<runtime_dir>/ouro/<app>.handoff` (`CORE-002` §1).
///
/// Rejects relative `runtime_dir` paths and invalid application names (empty, path separators,
/// or non-ASCII-alphanumeric/`-`/`_` characters).
///
/// ```
/// use ouro_gpu::handoff_path;
/// use std::path::Path;
///
/// let p = handoff_path(Path::new("/run/user/1000"), "ouro-control-center")?;
/// assert_eq!(p, Path::new("/run/user/1000/ouro/ouro-control-center.handoff"));
/// # Ok::<(), ouro_gpu::GpuError>(())
/// ```
pub fn handoff_path(runtime_dir: &Path, app: &str) -> Result<PathBuf, GpuError> {
    if !runtime_dir.is_absolute() {
        return Err(GpuError::invalid_argument(
            "runtime_dir for hand-off file must be an absolute path",
        ));
    }
    if app.is_empty()
        || app.len() > 64
        || !app
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(GpuError::invalid_argument(format!(
            "invalid app name for hand-off file: {app:?}"
        )));
    }
    Ok(runtime_dir.join("ouro").join(format!("{app}.handoff")))
}

/// Compute the default hand-off file path using `$XDG_RUNTIME_DIR`.
pub fn default_handoff_path(app: &str) -> Result<PathBuf, GpuError> {
    let runtime_dir = std::env::var_os("XDG_RUNTIME_DIR").ok_or_else(|| {
        GpuError::invalid_argument("XDG_RUNTIME_DIR is unset; cannot build hand-off path")
    })?;
    handoff_path(Path::new(&runtime_dir), app)
}

/// Inspect a hand-off file and delete it if its recorded `generation=<N>` is older than
/// `current_generation` (or malformed) (`CORE-002` §5).
///
/// Returns `Ok(true)` if a stale file was deleted, `Ok(false)` if the file does not exist or
/// belongs to `current_generation` (or newer).
pub fn cleanup_stale_handoff(path: &Path, current_generation: u64) -> Result<bool, GpuError> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(GpuError::decision_io(err)),
    };

    let prefix_len = bytes.len().min(MAX_HANDOFF_HEADER_BYTES);
    let prefix = bytes.get(..prefix_len).unwrap_or(&[]);
    let parsed_gen = std::str::from_utf8(prefix).ok().and_then(|text| {
        text.lines().find_map(|line| {
            let trimmed = line.trim();
            trimmed
                .strip_prefix("generation=")
                .and_then(|v| v.trim().parse::<u64>().ok())
        })
    });

    let is_stale = match parsed_gen {
        Some(gen_val) => gen_val < current_generation,
        None => true,
    };

    if !is_stale {
        return Ok(false);
    }

    match std::fs::remove_file(path) {
        Ok(()) => {
            tracing::debug!(
                path = %path.display(),
                file_generation = ?parsed_gen,
                current_generation,
                "deleted stale hand-off file"
            );
            Ok(true)
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) => Err(GpuError::decision_io(err)),
    }
}

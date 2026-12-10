//! Relaunch state hand-off path (`$XDG_RUNTIME_DIR/ouro/<app>.handoff`) and stale-generation
//! cleanup (`CORE-002` §1, §5).
//!
//! `ouro-ui` owns the hand-off file content format; `ouro-gpu` owns the path convention and
//! stale-generation cleanup.

use crate::error::GpuError;
use ouro_config::fs::{Dir, FsError, FsOps, Mode, OFlags, RealFs, ResolveFlags};
use std::ffi::CString;
use std::io::ErrorKind;
use std::os::fd::AsFd;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

const MAX_HANDOFF_HEADER_BYTES: u64 = 4096;
const S_IFMT: u32 = 0o170_000;
const S_IFREG: u32 = 0o100_000;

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
/// Opens parent and leaf via `ouro_config::fs` (`O_NOFOLLOW | O_NONBLOCK | O_NOCTTY`,
/// `RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS`), verifies the leaf is a
/// regular file owned by `geteuid()`, bounds reads to 4096 bytes, and unlinks via `unlinkat`.
///
/// Returns `Ok(true)` if a stale file was deleted, `Ok(false)` if the file does not exist or
/// belongs to `current_generation` (or newer).
pub fn cleanup_stale_handoff(path: &Path, current_generation: u64) -> Result<bool, GpuError> {
    let parent = path
        .parent()
        .ok_or_else(|| GpuError::decision_format("hand-off file path has no parent directory"))?;
    let name_os = path
        .file_name()
        .ok_or_else(|| GpuError::decision_format("hand-off file path has no file name"))?;
    let name = CString::new(name_os.as_bytes()).map_err(|err| {
        GpuError::decision_format(format!("hand-off file name contains NUL byte: {err}"))
    })?;

    let dir = match Dir::open_user(&RealFs, parent) {
        Ok(dir) => dir,
        Err(FsError::NotFound { .. }) => return Ok(false),
        Err(err) => return Err(GpuError::decision_fs(err)),
    };

    let euid = RealFs.geteuid();
    let parent_stat = RealFs.fstat(dir.as_fd()).map_err(GpuError::decision_io)?;
    if parent_stat.st_uid != euid || (parent_stat.st_mode & 0o022) != 0 {
        return Err(GpuError::decision_format(format!(
            "untrusted hand-off parent directory (uid={}, mode={:o})",
            parent_stat.st_uid,
            parent_stat.st_mode & 0o7777
        )));
    }

    let flags =
        OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::NOCTTY;
    let resolve = ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS | ResolveFlags::NO_MAGICLINKS;
    let fd = match RealFs.openat2(dir.as_fd(), &name, flags, Mode::empty(), resolve) {
        Ok(fd) => fd,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(GpuError::decision_io(err)),
    };

    let leaf_stat = RealFs.fstat(fd.as_fd()).map_err(GpuError::decision_io)?;
    if (leaf_stat.st_mode & S_IFMT) != S_IFREG {
        return Err(GpuError::decision_format(
            "hand-off file is not a regular file",
        ));
    }
    if leaf_stat.st_uid != euid {
        return Err(GpuError::decision_format(format!(
            "hand-off file owner uid {} does not match euid {euid}",
            leaf_stat.st_uid
        )));
    }

    let mut bytes = Vec::new();
    RealFs
        .read_to_end(fd.as_fd(), &mut bytes, MAX_HANDOFF_HEADER_BYTES)
        .map_err(GpuError::decision_io)?;

    let parsed_gen = std::str::from_utf8(&bytes).ok().and_then(|text| {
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

    match RealFs.unlinkat(dir.as_fd(), &name) {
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

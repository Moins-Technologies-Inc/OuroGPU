//! Atomic mode-0600 `$XDG_RUNTIME_DIR/ouro/gpu-decision` reader and writer (`CORE-002`, R2, R77-2).

use crate::error::GpuError;
use crate::types::{DecisionReason, GpuChoice, parse_power_plan, power_plan_as_str};
use ouro_config::fs::{
    Dir, Durability, Expect, FsError, FsOps, Mode, ModeSpec, OFlags, OwnerSpec, RealFs,
    ResolveFlags, WriteOpts, atomic_replace,
};
use ouro_system::power::PowerPlan;
use std::collections::BTreeSet;
use std::ffi::{CString, OsStr};
use std::io::ErrorKind;
use std::os::fd::AsFd;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

const FORMAT_VERSION: u32 = 1;
const DECISION_FILE_NAME: &str = "gpu-decision";
const MAX_DECISION_FILE_BYTES: u64 = 4096;
const S_IFMT: u32 = 0o170_000;
const S_IFREG: u32 = 0o100_000;

/// Persisted snapshot written to `$XDG_RUNTIME_DIR/ouro/gpu-decision` (mode `0600`).
///
/// Mirrors `Decision`, `Generation`, `Reason`, `Unusable`, `Plan`, and `PlanRaw` so a
/// newly started process can read the decision without threads and a new bus owner can
/// adopt `Unusable` while the plan reading is unchanged (`R77-2`).
///
/// ```
/// use ouro_gpu::{DecisionFile, DecisionReason, GpuChoice};
/// use ouro_system::power::PowerPlan;
/// use std::collections::BTreeSet;
///
/// let file = DecisionFile {
///     decision: GpuChoice::Integrated,
///     generation: 1,
///     reason: DecisionReason::Plan,
///     plan: Some(PowerPlan::PowerSaver),
///     plan_raw: "low-power".to_owned(),
///     unusable: BTreeSet::new(),
/// };
/// assert!(file.adopt_unusable_for_plan(Some(PowerPlan::PowerSaver), "low-power").is_empty());
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecisionFile {
    /// Active GPU decision (`discrete` | `integrated`).
    pub decision: GpuChoice,
    /// Monotonically increasing decision generation.
    pub generation: u64,
    /// Reason the decision was selected.
    pub reason: DecisionReason,
    /// Normalised power plan under which `unusable` was computed (`None` for no plan).
    pub plan: Option<PowerPlan>,
    /// Raw power plan value under which `unusable` was computed.
    pub plan_raw: String,
    /// GPUs marked unusable under `(plan, plan_raw)` (`R77-2`).
    pub unusable: BTreeSet<GpuChoice>,
}

impl DecisionFile {
    /// Return the mirrored `unusable` set when the active plan reading still corresponds to
    /// this file (`R77-2`):
    /// - When `self.plan` is `Some(_)`, keep `unusable` if `plan == self.plan` (including raw
    ///   synonyms) or `plan.is_none()` (transient unknown/custom plan).
    /// - When `self.plan` is `None`, keep `unusable` only if `plan.is_none()` and
    ///   `plan_raw == self.plan_raw`.
    ///
    /// Otherwise return an empty set.
    #[must_use]
    pub fn adopt_unusable_for_plan(
        &self,
        plan: Option<PowerPlan>,
        plan_raw: &str,
    ) -> BTreeSet<GpuChoice> {
        let keep = if self.plan.is_some() {
            plan == self.plan || plan.is_none()
        } else {
            plan.is_none() && plan_raw == self.plan_raw
        };
        if keep {
            self.unusable.clone()
        } else {
            BTreeSet::new()
        }
    }

    fn encode(&self) -> String {
        let plan_str = self.plan.map(power_plan_as_str).unwrap_or("");
        let clean_raw: String = self
            .plan_raw
            .chars()
            .filter(|&c| c != '\n' && c != '\r')
            .take(64)
            .collect();
        let unusable_str = self
            .unusable
            .iter()
            .map(|g| g.as_str())
            .collect::<Vec<_>>()
            .join(",");

        format!(
            "version={FORMAT_VERSION}\ndecision={}\ngeneration={}\nreason={}\nplan={plan_str}\nplan_raw={clean_raw}\nunusable={unusable_str}\n",
            self.decision.as_str(),
            self.generation,
            self.reason.as_str(),
        )
    }

    fn decode(text: &str) -> Result<Self, GpuError> {
        let mut version: Option<u32> = None;
        let mut decision: Option<GpuChoice> = None;
        let mut generation: Option<u64> = None;
        let mut reason: Option<DecisionReason> = None;
        let mut plan: Option<Option<PowerPlan>> = None;
        let mut plan_raw: Option<String> = None;
        let mut unusable: Option<BTreeSet<GpuChoice>> = None;

        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some((key, val)) = trimmed.split_once('=') else {
                return Err(GpuError::decision_format("line missing '=' separator"));
            };
            match key {
                "version" => {
                    let v = val.parse::<u32>().map_err(|err| {
                        GpuError::decision_format(format!("invalid version integer: {err}"))
                    })?;
                    version = Some(v);
                }
                "decision" => {
                    decision = Some(val.parse::<GpuChoice>().map_err(|err| {
                        GpuError::decision_format(format!("invalid decision value: {err}"))
                    })?);
                }
                "generation" => {
                    let g = val.parse::<u64>().map_err(|err| {
                        GpuError::decision_format(format!("invalid generation integer: {err}"))
                    })?;
                    generation = Some(g);
                }
                "reason" => {
                    reason = Some(val.parse::<DecisionReason>().map_err(|err| {
                        GpuError::decision_format(format!("invalid reason value: {err}"))
                    })?);
                }
                "plan" => {
                    plan = Some(parse_power_plan(val)?);
                }
                "plan_raw" => {
                    plan_raw = Some(val.to_owned());
                }
                "unusable" => {
                    let mut set = BTreeSet::new();
                    if !val.is_empty() {
                        for part in val.split(',') {
                            let gpu = part.parse::<GpuChoice>().map_err(|err| {
                                GpuError::decision_format(format!("invalid unusable entry: {err}"))
                            })?;
                            set.insert(gpu);
                        }
                    }
                    unusable = Some(set);
                }
                _ => {
                    return Err(GpuError::decision_format(format!("unknown key {key:?}")));
                }
            }
        }

        if version != Some(FORMAT_VERSION) {
            return Err(GpuError::decision_format("missing or unsupported version"));
        }

        Ok(Self {
            decision: decision.ok_or_else(|| GpuError::decision_format("missing decision"))?,
            generation: generation
                .ok_or_else(|| GpuError::decision_format("missing generation"))?,
            reason: reason.ok_or_else(|| GpuError::decision_format("missing reason"))?,
            plan: plan.ok_or_else(|| GpuError::decision_format("missing plan"))?,
            plan_raw: plan_raw.ok_or_else(|| GpuError::decision_format("missing plan_raw"))?,
            unusable: unusable.ok_or_else(|| GpuError::decision_format("missing unusable"))?,
        })
    }
}

pub(crate) fn decision_file_path_from_runtime_dir(runtime_dir: Option<&OsStr>) -> Option<PathBuf> {
    let base = runtime_dir.filter(|v| !v.is_empty())?;
    let base_path = Path::new(base);
    if !base_path.is_absolute() {
        return None;
    }
    Some(base_path.join("ouro").join(DECISION_FILE_NAME))
}

/// Default runtime decision file path (`$XDG_RUNTIME_DIR/ouro/gpu-decision`).
///
/// Returns `None` when `XDG_RUNTIME_DIR` is unset, empty, or not an absolute path.
#[must_use]
pub fn decision_file_path() -> Option<PathBuf> {
    let val = std::env::var_os("XDG_RUNTIME_DIR");
    decision_file_path_from_runtime_dir(val.as_deref())
}

/// Atomically write [`DecisionFile`] with mode `0600` using `ouro_config::fs` (`R2`).
pub fn write_decision_file(path: &Path, file: &DecisionFile) -> Result<(), GpuError> {
    if ouro_runtime::on_async_worker() {
        return Err(GpuError::decision_format(
            "write_decision_file must not run on an ouro-async worker (R21)",
        ));
    }
    let parent = path
        .parent()
        .ok_or_else(|| GpuError::invalid_argument("decision file path has no parent directory"))?;
    let name_os = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| GpuError::invalid_argument("decision file name must be valid UTF-8"))?;
    let name = CString::new(name_os).map_err(|err| {
        GpuError::invalid_argument(format!("decision file name contains NUL byte: {err}"))
    })?;

    let dir =
        Dir::create_user(&RealFs, parent, ModeSpec::Exact(0o700)).map_err(GpuError::decision_fs)?;

    let bytes = file.encode();
    let opts = WriteOpts {
        mode: ModeSpec::Exact(0o600),
        owner: OwnerSpec::Preserve,
        durability: Durability::FileAndDir,
        read_back: true,
    };

    atomic_replace(&RealFs, &dir, &name, bytes.as_bytes(), &opts, &Expect::Any)
        .map_err(GpuError::decision_fs)?;

    Ok(())
}

/// Read and parse a [`DecisionFile`] without threads or D-Bus.
///
/// Opens parent and leaf via `ouro_config::fs` (`O_NOFOLLOW | O_NONBLOCK | O_NOCTTY`,
/// `RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS`), verifies parent
/// ownership/permissions (`st_uid == geteuid()`, `(st_mode & 0o022) == 0`), verifies the leaf
/// is a regular file owned by `geteuid()` with exact mode `0600`, and caps reads at 4096 bytes.
///
/// Returns `Ok(None)` when the file or its parent directory does not exist; returns
/// `Err(GpuError::Decision { .. })` on trust/mode/type/size/format failures so callers fall back
/// to recomputing locally.
pub fn read_decision_file(path: &Path) -> Result<Option<DecisionFile>, GpuError> {
    if ouro_runtime::on_async_worker() {
        return Err(GpuError::decision_format(
            "read_decision_file must not run on an ouro-async worker (R21)",
        ));
    }
    let parent = path
        .parent()
        .ok_or_else(|| GpuError::decision_format("decision file path has no parent directory"))?;
    let name_os = path
        .file_name()
        .ok_or_else(|| GpuError::decision_format("decision file path has no file name"))?;
    let name = CString::new(name_os.as_bytes()).map_err(|err| {
        GpuError::decision_format(format!("decision file name contains NUL byte: {err}"))
    })?;

    let dir = match Dir::open_user(&RealFs, parent) {
        Ok(dir) => dir,
        Err(FsError::NotFound { .. }) => return Ok(None),
        Err(err) => return Err(GpuError::decision_fs(err)),
    };

    let euid = RealFs.geteuid();
    let parent_stat = RealFs.fstat(dir.as_fd()).map_err(GpuError::decision_io)?;
    if parent_stat.st_uid != euid || (parent_stat.st_mode & 0o022) != 0 {
        return Err(GpuError::decision_format(format!(
            "untrusted decision file parent directory (uid={}, mode={:o})",
            parent_stat.st_uid,
            parent_stat.st_mode & 0o7777
        )));
    }

    let flags =
        OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::NOCTTY;
    let resolve = ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS | ResolveFlags::NO_MAGICLINKS;
    let fd = match RealFs.openat2(dir.as_fd(), &name, flags, Mode::empty(), resolve) {
        Ok(fd) => fd,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(GpuError::decision_io(err)),
    };

    let leaf_stat = RealFs.fstat(fd.as_fd()).map_err(GpuError::decision_io)?;
    if (leaf_stat.st_mode & S_IFMT) != S_IFREG {
        return Err(GpuError::decision_format(
            "decision file is not a regular file",
        ));
    }
    if leaf_stat.st_uid != euid {
        return Err(GpuError::decision_format(format!(
            "decision file owner uid {} does not match euid {euid}",
            leaf_stat.st_uid
        )));
    }
    if (leaf_stat.st_mode & 0o7777) != 0o600 {
        return Err(GpuError::decision_format(format!(
            "decision file mode {:o} is not 0600",
            leaf_stat.st_mode & 0o7777
        )));
    }

    let mut buf = Vec::new();
    RealFs
        .read_to_end(fd.as_fd(), &mut buf, MAX_DECISION_FILE_BYTES)
        .map_err(GpuError::decision_io)?;
    let text = String::from_utf8(buf).map_err(|err| {
        GpuError::decision_format(format!("decision file is not valid UTF-8: {err}"))
    })?;

    DecisionFile::decode(&text).map(Some)
}

//! `tech.moins.Ouro.Gpu1.Report` argument validation, per-caller rate limiter, and `Processes`
//! table (`CORE-002` acceptance 2, R3-5, R75-4, R77-2).

use crate::types::{GpuChoice, ProcessState};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

/// Maximum UTF-8 byte length permitted for `Report(..., detail)` (`CORE-002` §1).
pub const REPORT_MAX_DETAIL_BYTES: usize = 256;

/// Maximum `Report` calls accepted per unique bus name per rolling 1-second window (`CORE-002` §1).
pub const REPORT_MAX_CALLS_PER_SEC: usize = 4;

const RATE_WINDOW: Duration = Duration::from_secs(1);

/// Single row of `tech.moins.Ouro.Gpu1.Processes` (`(pid, app, gpu, state)`, R3-5).
///
/// ```
/// use ouro_gpu::{GpuChoice, ProcessRecord, ProcessState};
///
/// let rec = ProcessRecord {
///     pid: 42,
///     app: "ouro-control-center".to_owned(),
///     gpu: GpuChoice::Integrated,
///     state: ProcessState::Ready,
/// };
/// assert_eq!(rec.pid, 42);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcessRecord {
    /// Process ID reported by `GetConnectionCredentials` (or local `std::process::id()`).
    pub pid: u32,
    /// Application name (read from `/proc/<pid>/comm`, or owner's configured app name).
    pub app: String,
    /// GPU currently used or attempted by this process.
    pub gpu: GpuChoice,
    /// Current process lifecycle state (`Ready`, `Pinned`, `Failed`, `Deferred`).
    pub state: ProcessState,
}

/// Validated `tech.moins.Ouro.Gpu1.Report` arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ValidatedReport {
    pub(crate) gpu: GpuChoice,
    pub(crate) state: ProcessState,
    pub(crate) detail: String,
}

/// Validate `Report(gpu, state, detail)` argument bounds and enum values (`CORE-002` §1).
pub(crate) fn validate_report_args(
    gpu: &str,
    state: &str,
    detail: &str,
) -> Result<ValidatedReport, String> {
    if detail.len() > REPORT_MAX_DETAIL_BYTES {
        return Err(format!(
            "report detail exceeds {REPORT_MAX_DETAIL_BYTES} bytes"
        ));
    }
    let parsed_gpu = gpu
        .parse::<GpuChoice>()
        .map_err(|err| format!("invalid gpu value {gpu:?}: {err}"))?;
    let parsed_state = state
        .parse::<ProcessState>()
        .map_err(|err| format!("invalid state value {state:?}: {err}"))?;
    Ok(ValidatedReport {
        gpu: parsed_gpu,
        state: parsed_state,
        detail: detail.to_owned(),
    })
}

/// Per-unique-name sliding-window rate limiter (4 calls/s) with warn-once tracking (`CORE-002` §5).
#[derive(Debug, Default)]
pub(crate) struct ReportRateLimiter {
    windows: HashMap<String, VecDeque<Instant>>,
    warned_abusers: HashSet<String>,
}

impl ReportRateLimiter {
    /// Record a call at `now`; returns `false` if the caller exceeded 4 calls in the last second.
    pub(crate) fn check_and_record(&mut self, unique_name: &str, now: Instant) -> bool {
        let entry = self.windows.entry(unique_name.to_owned()).or_default();
        while let Some(&oldest) = entry.front() {
            if now.saturating_duration_since(oldest) >= RATE_WINDOW {
                entry.pop_front();
            } else {
                break;
            }
        }
        if entry.len() >= REPORT_MAX_CALLS_PER_SEC {
            return false;
        }
        entry.push_back(now);
        true
    }

    /// Returns `true` the first time `unique_name` triggers an abuse warning (warn once per name).
    pub(crate) fn mark_abuse_warned(&mut self, unique_name: &str) -> bool {
        self.warned_abusers.insert(unique_name.to_owned())
    }

    /// Prune state for a disconnected bus peer.
    pub(crate) fn remove(&mut self, unique_name: &str) {
        self.windows.remove(unique_name);
        self.warned_abusers.remove(unique_name);
    }
}

/// Active process table backing `tech.moins.Ouro.Gpu1.Processes` (`a(usss)`).
#[derive(Debug, Default)]
pub(crate) struct ProcessTable {
    entries: BTreeMap<String, ProcessRecord>,
    failed_counted: HashSet<(String, u64)>,
}

impl ProcessTable {
    /// Insert or update a process entry.
    ///
    /// Returns `true` if `state == ProcessState::Failed` and this `(unique_name, generation)`
    /// pair has not yet been counted as a failure (`CORE-002` §1).
    pub(crate) fn upsert(
        &mut self,
        unique_name: String,
        record: ProcessRecord,
        generation: u64,
    ) -> bool {
        let is_failed = record.state == ProcessState::Failed;
        self.entries.insert(unique_name.clone(), record);
        if is_failed {
            self.failed_counted.insert((unique_name, generation))
        } else {
            false
        }
    }

    /// Insert or update a process entry without marking `Failed` as counted yet (used while
    /// queued before ownership activation so handover-window `Report(Failed)` calls are replayed).
    pub(crate) fn upsert_without_counting(&mut self, unique_name: String, record: ProcessRecord) {
        self.entries.insert(unique_name, record);
    }

    /// Mark `(unique_name, generation)` as having its `Failed` report counted.
    ///
    /// Returns `true` if it had not been counted yet for `generation`.
    pub(crate) fn mark_failure_counted(&mut self, unique_name: &str, generation: u64) -> bool {
        self.failed_counted
            .insert((unique_name.to_owned(), generation))
    }

    /// Return all tracked `(unique_name, gpu)` entries currently in [`ProcessState::Failed`].
    pub(crate) fn failed_entries(&self) -> Vec<(String, GpuChoice)> {
        self.entries
            .iter()
            .filter(|(_, rec)| rec.state == ProcessState::Failed)
            .map(|(name, rec)| (name.clone(), rec.gpu))
            .collect()
    }

    /// Prune a disconnected bus peer (`NameOwnerChanged` with empty `new_owner`).
    pub(crate) fn remove(&mut self, unique_name: &str) -> bool {
        self.failed_counted.retain(|(name, _)| name != unique_name);
        self.entries.remove(unique_name).is_some()
    }

    /// Clear all entries (used when ownership is lost).
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.failed_counted.clear();
    }

    /// Return all tracked processes in deterministic order.
    pub(crate) fn records(&self) -> Vec<ProcessRecord> {
        self.entries.values().cloned().collect()
    }

    /// Encode entries for D-Bus `a(usss)` (`(pid, app, gpu, state)`).
    pub(crate) fn as_dbus_rows(&self) -> Vec<(u32, String, String, String)> {
        self.entries
            .values()
            .map(|r| {
                (
                    r.pid,
                    r.app.clone(),
                    r.gpu.as_str().to_owned(),
                    r.state.as_str().to_owned(),
                )
            })
            .collect()
    }
}

/// Best-effort process name lookup from `/proc/<pid>/comm` (fallback: `fallback`).
pub(crate) fn read_proc_comm(pid: u32, fallback: &str) -> String {
    if pid == 0 {
        return fallback.to_owned();
    }
    let path = format!("/proc/{pid}/comm");
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| fallback.to_owned())
}

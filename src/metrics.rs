//! Performance counters for `CORE-002` §7 (`gpu.switches`, `gpu.deferred`, `gpu.pinned`,
//! `gpu.report_rejected`, `power.plan_spurious`).

use std::sync::atomic::{AtomicU64, Ordering};

/// Snapshot of `CORE-002` §7 runtime counters.
///
/// ```
/// use ouro_gpu::GpuMetricsSnapshot;
///
/// let snap = GpuMetricsSnapshot::default();
/// assert_eq!(snap.switches, 0);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuMetricsSnapshot {
    /// Total GPU decision switches published (`gpu.switches`).
    pub switches: u64,
    /// Total times a process deferred a switch while visible (`gpu.deferred`).
    pub deferred: u64,
    /// Total pinned process observations (`gpu.pinned`).
    pub pinned: u64,
    /// Total `tech.moins.Ouro.Gpu1.Report` calls rejected (`gpu.report_rejected`).
    pub report_rejected: u64,
    /// Total spurious `POLLPRI` wakes observed (`power.plan_spurious`).
    pub plan_spurious: u64,
}

/// Lock-free atomic counters backing [`GpuMetricsSnapshot`].
#[derive(Debug, Default)]
pub(crate) struct GpuCounters {
    switches: AtomicU64,
    deferred: AtomicU64,
    pinned: AtomicU64,
    report_rejected: AtomicU64,
    plan_spurious: AtomicU64,
}

impl GpuCounters {
    pub(crate) fn inc_switches(&self) {
        self.switches.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn inc_deferred(&self) {
        self.deferred.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn inc_pinned(&self) {
        self.pinned.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn inc_report_rejected(&self) {
        self.report_rejected.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(&self) -> GpuMetricsSnapshot {
        GpuMetricsSnapshot {
            switches: self.switches.load(Ordering::Relaxed),
            deferred: self.deferred.load(Ordering::Relaxed),
            pinned: self.pinned.load(Ordering::Relaxed),
            report_rejected: self.report_rejected.load(Ordering::Relaxed),
            plan_spurious: self.plan_spurious.load(Ordering::Relaxed),
        }
    }
}

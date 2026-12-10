//! Core domain types for GPU selection policy and reporting (`CORE-002`).

use crate::error::GpuError;
use core::fmt;
use ouro_render::config::{PlanAdapter, PowerPreference};
use ouro_system::power::{PlanSourceKind, PowerPlan};
use std::collections::BTreeSet;
use std::str::FromStr;

/// Target GPU selected by the `CORE-002` policy (`discrete` or `integrated`).
///
/// ```
/// use ouro_gpu::GpuChoice;
///
/// assert_eq!(GpuChoice::Discrete.as_str(), "discrete");
/// assert_eq!(GpuChoice::Discrete.other(), GpuChoice::Integrated);
/// assert_eq!("integrated".parse::<GpuChoice>().ok(), Some(GpuChoice::Integrated));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GpuChoice {
    /// NVIDIA discrete GPU (first-class, `HighPerformance`).
    Discrete,
    /// Intel or AMD integrated GPU (`LowPower`).
    Integrated,
}

impl GpuChoice {
    /// Stable lowercase wire/file representation (`discrete` | `integrated`).
    ///
    /// ```
    /// use ouro_gpu::GpuChoice;
    ///
    /// assert_eq!(GpuChoice::Integrated.as_str(), "integrated");
    /// ```
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Discrete => "discrete",
            Self::Integrated => "integrated",
        }
    }

    /// Return the opposite GPU choice for unusable fallback.
    ///
    /// ```
    /// use ouro_gpu::GpuChoice;
    ///
    /// assert_eq!(GpuChoice::Integrated.other(), GpuChoice::Discrete);
    /// ```
    #[must_use]
    pub const fn other(self) -> Self {
        match self {
            Self::Discrete => Self::Integrated,
            Self::Integrated => Self::Discrete,
        }
    }

    /// Map this GPU choice to the data-only [`PowerPreference`] for `ouro-render`.
    ///
    /// ```
    /// use ouro_gpu::GpuChoice;
    /// use ouro_render::config::PowerPreference;
    ///
    /// assert_eq!(GpuChoice::Discrete.to_power_preference(), PowerPreference::HighPerformance);
    /// assert_eq!(GpuChoice::Integrated.to_power_preference(), PowerPreference::LowPower);
    /// ```
    #[must_use]
    pub const fn to_power_preference(self) -> PowerPreference {
        match self {
            Self::Discrete => PowerPreference::HighPerformance,
            Self::Integrated => PowerPreference::LowPower,
        }
    }
}

impl From<PlanAdapter> for GpuChoice {
    fn from(adapter: PlanAdapter) -> Self {
        match adapter {
            PlanAdapter::Discrete => Self::Discrete,
            PlanAdapter::Integrated => Self::Integrated,
        }
    }
}

impl fmt::Display for GpuChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for GpuChoice {
    type Err = GpuError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "discrete" => Ok(Self::Discrete),
            "integrated" => Ok(Self::Integrated),
            other => Err(GpuError::invalid_argument(format!(
                "unknown GPU choice: {other:?}"
            ))),
        }
    }
}

/// Reason why the current [`Decision`] was selected (`tech.moins.Ouro.Gpu1.Reason`).
///
/// ```
/// use ouro_gpu::DecisionReason;
///
/// assert_eq!(DecisionReason::Plan.as_str(), "plan");
/// assert_eq!("unusable".parse::<DecisionReason>().ok(), Some(DecisionReason::Unusable));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DecisionReason {
    /// Selected by `render.adapter_by_plan.*` for the active power plan.
    Plan,
    /// Forced to discrete because the host is on AC and `render.auto_switch_on_ac` is `false`.
    Ac,
    /// Fixed by `render.adapter` because `render.auto_switch` is off or the host is not switchable.
    Config,
    /// Fallback when no power plan source is available.
    Fallback,
    /// Preferred GPU was marked unusable by `Report(Failed)` until the next plan change.
    Unusable,
}

impl DecisionReason {
    /// Stable lowercase wire/file representation.
    ///
    /// ```
    /// use ouro_gpu::DecisionReason;
    ///
    /// assert_eq!(DecisionReason::Ac.as_str(), "ac");
    /// ```
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Plan => "plan",
            Self::Ac => "ac",
            Self::Config => "config",
            Self::Fallback => "fallback",
            Self::Unusable => "unusable",
        }
    }
}

impl fmt::Display for DecisionReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DecisionReason {
    type Err = GpuError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "plan" => Ok(Self::Plan),
            "ac" => Ok(Self::Ac),
            "config" => Ok(Self::Config),
            "fallback" => Ok(Self::Fallback),
            "unusable" => Ok(Self::Unusable),
            other => Err(GpuError::invalid_argument(format!(
                "unknown decision reason: {other:?}"
            ))),
        }
    }
}

/// Lifecycle state reported by an Ouro GUI process to `tech.moins.Ouro.Gpu1.Report`.
///
/// ```
/// use ouro_gpu::ProcessState;
///
/// assert_eq!(ProcessState::Pinned.as_str(), "Pinned");
/// assert_eq!("Deferred".parse::<ProcessState>().ok(), Some(ProcessState::Deferred));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProcessState {
    /// Process is rendering on the reported GPU.
    Ready,
    /// Process is pinned by a user-supplied environment override and will not relaunch.
    Pinned,
    /// Process failed to create an adapter or relaunch on the reported GPU.
    Failed,
    /// Process has a visible surface and deferred switching until idle or next start.
    Deferred,
}

impl ProcessState {
    /// Canonical wire string for `tech.moins.Ouro.Gpu1.Report` and `Processes`.
    ///
    /// ```
    /// use ouro_gpu::ProcessState;
    ///
    /// assert_eq!(ProcessState::Ready.as_str(), "Ready");
    /// ```
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "Ready",
            Self::Pinned => "Pinned",
            Self::Failed => "Failed",
            Self::Deferred => "Deferred",
        }
    }
}

impl fmt::Display for ProcessState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ProcessState {
    type Err = GpuError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "Ready" => Ok(Self::Ready),
            "Pinned" => Ok(Self::Pinned),
            "Failed" => Ok(Self::Failed),
            "Deferred" => Ok(Self::Deferred),
            other => Err(GpuError::invalid_argument(format!(
                "unknown process state: {other:?}"
            ))),
        }
    }
}

/// Vendor of the detected integrated GPU (`boot_vga = 1`).
///
/// ```
/// use ouro_gpu::IntegratedVendor;
///
/// assert_eq!(IntegratedVendor::Intel.default_icd_glob(), "intel_icd*");
/// assert_eq!(IntegratedVendor::Amd.default_icd_glob(), "radeon_icd*");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntegratedVendor {
    /// Intel integrated graphics (PCI vendor `0x8086`).
    Intel,
    /// AMD integrated graphics (PCI vendor `0x1002`).
    Amd,
}

impl IntegratedVendor {
    /// PCI vendor ID associated with this integrated GPU vendor.
    #[must_use]
    pub const fn pci_vendor_id(self) -> u16 {
        match self {
            Self::Intel => 0x8086,
            Self::Amd => 0x1002,
        }
    }

    /// Default Vulkan loader `VK_LOADER_DRIVERS_SELECT` glob when
    /// `render.gpu.icd_select.integrated = "auto"`.
    ///
    /// ```
    /// use ouro_gpu::IntegratedVendor;
    ///
    /// assert_eq!(IntegratedVendor::Intel.default_icd_glob(), "intel_icd*");
    /// ```
    #[must_use]
    pub const fn default_icd_glob(self) -> &'static str {
        match self {
            Self::Intel => "intel_icd*",
            Self::Amd => "radeon_icd*",
        }
    }
}

/// Complete snapshot of the active GPU selection decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decision {
    /// Active target GPU.
    pub gpu: GpuChoice,
    /// Monotonically increasing decision generation.
    pub generation: u64,
    /// Reason this GPU was chosen.
    pub reason: DecisionReason,
    /// Normalised power plan reading, or `None` when unknown/`custom`/absent.
    pub plan: Option<PowerPlan>,
    /// Raw power plan value reported by the active source.
    pub plan_raw: String,
    /// Source that supplied the active plan reading, if any.
    pub source: Option<PlanSourceKind>,
    /// Whether `render.auto_switch` is currently effective on this host.
    pub auto_switch: bool,
    /// GPUs currently marked unusable until the next plan change (R77-2).
    pub unusable: BTreeSet<GpuChoice>,
}

/// Stable lowercase string for a [`PowerPlan`] used in the decision file and status output.
#[must_use]
pub(crate) const fn power_plan_as_str(plan: PowerPlan) -> &'static str {
    match plan {
        PowerPlan::Performance => "performance",
        PowerPlan::Balanced => "balanced",
        PowerPlan::PowerSaver => "power_saver",
    }
}

/// Parse a [`PowerPlan`] from the decision file representation.
pub(crate) fn parse_power_plan(s: &str) -> Result<Option<PowerPlan>, GpuError> {
    match s {
        "" => Ok(None),
        "performance" => Ok(Some(PowerPlan::Performance)),
        "balanced" => Ok(Some(PowerPlan::Balanced)),
        "power_saver" | "power-saver" => Ok(Some(PowerPlan::PowerSaver)),
        other => Err(GpuError::decision_format(format!(
            "unknown power plan: {other:?}"
        ))),
    }
}

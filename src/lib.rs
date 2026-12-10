//! Automatic GPU selection by power plan on switchable laptops (`CORE-002`).
//!
//! `ouro-gpu` is iced- and wgpu-free, Linux-only (`x86_64`), and `#![forbid(unsafe_code)]` (E14).
//! It provides:
//!
//! - Switchable-host detection via PCI sysfs, system battery, and NVIDIA RTD3 with zero Vulkan
//!   enumeration ([`detect_host`], [`detect_host_sysfs_only`]).
//! - Pure synchronous GPU selection [`Policy`] state machine with debounce, `plan: None`
//!   retention (R18), AC override, and `Unusable` persistence across handovers (R77-2).
//! - Atomic mode-0600 `$XDG_RUNTIME_DIR/ouro/gpu-decision` reader/writer ([`DecisionFile`],
//!   [`write_decision_file`], [`read_decision_file`]).
//! - [`apply_launch_env`] pre-thread hook for `ouro_runtime::main_init!` (E14).
//! - Session-bus queued owner [`GpuService`] serving `tech.moins.Ouro.Gpu1` at
//!   `/tech/moins/Ouro/Gpu` on `ouro_runtime::Exec` (`NameMode::Queued`, R14, R75-4, R77-2).
//! - [`GpuClient`] with `pending_relaunch()`, `$XDG_RUNTIME_DIR/ouro/<app>.handoff` helpers,
//!   and `ouro_runtime::relaunch` glue.
#![forbid(unsafe_code)]
#![doc(test(attr(forbid(unsafe_code))))]

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("ouro-gpu supports Linux x86_64 only (owner rule Q6)");

mod client;
mod dbus_iface;
mod decision_file;
mod detect;
mod error;
mod handoff;
mod launch_env;
mod metrics;
mod policy;
mod report;
mod service;
mod types;

pub use client::{GpuClient, GpuClientConfig, RelaunchRequest};
pub use dbus_iface::{GPU_BUS_NAME, GPU1_IFACE, GPU1_PATH, GPU1_VERSION, Gpu1Snapshot};
pub use decision_file::{
    DecisionFile, decision_file_path, read_decision_file, write_decision_file,
};
pub use detect::{
    HostDetection, HostProbePaths, PciGpu, RTD3_DISABLED_MESSAGE, Rtd3State, detect_host,
    detect_host_sysfs_only, has_system_battery_sysfs, is_on_ac_sysfs, read_platform_profile_sysfs,
};
pub use error::{
    ConfigCause, DecisionError, GpuError, IpcCause, RelaunchCause, SysfsError, SystemCause,
};
pub use handoff::{cleanup_stale_handoff, default_handoff_path, handoff_path};
pub use launch_env::{
    LaunchMarker, OVERRIDE_ENV_VARS, apply_launch_env, apply_launch_env_with, build_launch_env,
    detect_foreign_overrides, icd_select_glob,
};
pub use metrics::GpuMetricsSnapshot;
pub use policy::{Policy, PolicyOutput, compute_target};
pub use report::{ProcessRecord, REPORT_MAX_CALLS_PER_SEC, REPORT_MAX_DETAIL_BYTES};
pub use service::{GpuService, GpuServiceConfig};
pub use types::{Decision, DecisionReason, GpuChoice, IntegratedVendor, ProcessState};

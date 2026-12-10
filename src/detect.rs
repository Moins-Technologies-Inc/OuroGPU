//! Switchable-host detection via PCI sysfs, system battery, and NVIDIA RTD3 (`CORE-002` acceptance 1).
//!
//! Performs **zero Vulkan enumeration** so detection never loads the NVIDIA ICD or wakes a
//! suspended discrete GPU (B7).

use crate::error::GpuError;
use crate::types::IntegratedVendor;
use ouro_system::power::{PlanReading, PlanSource, PlanSourceKind, PowerPlan};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

/// PCI vendor ID for Intel integrated graphics.
const VENDOR_INTEL: u16 = 0x8086;
/// PCI vendor ID for AMD integrated graphics.
const VENDOR_AMD: u16 = 0x1002;
/// PCI vendor ID for NVIDIA discrete graphics.
const VENDOR_NVIDIA: u16 = 0x10de;
/// PCI base class mask and display controller base class (`0x03xxxx`).
const PCI_CLASS_BASE_MASK: u32 = 0x00ff_0000;
const PCI_CLASS_DISPLAY: u32 = 0x0003_0000;

/// Sysfs and procfs root paths inspected during host detection.
///
/// Defaults to the real Linux `/sys` and `/proc` locations; tests override these paths to run
/// hermetically against synthetic fixtures.
///
/// ```
/// use ouro_gpu::HostProbePaths;
///
/// let paths = HostProbePaths::system();
/// assert!(paths.pci_devices_dir.ends_with("devices"));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostProbePaths {
    /// PCI devices directory (`/sys/bus/pci/devices`).
    pub pci_devices_dir: PathBuf,
    /// Power supply sysfs directory (`/sys/class/power_supply`).
    pub power_supply_dir: PathBuf,
    /// NVIDIA driver procfs GPU directory (`/proc/driver/nvidia/gpus`).
    pub nvidia_proc_gpus_dir: PathBuf,
    /// ACPI platform profile sysfs file (`/sys/firmware/acpi/platform_profile`).
    pub platform_profile_path: PathBuf,
}

impl HostProbePaths {
    /// Standard Linux sysfs and procfs paths.
    #[must_use]
    pub fn system() -> Self {
        Self {
            pci_devices_dir: PathBuf::from("/sys/bus/pci/devices"),
            power_supply_dir: PathBuf::from("/sys/class/power_supply"),
            nvidia_proc_gpus_dir: PathBuf::from("/proc/driver/nvidia/gpus"),
            platform_profile_path: PathBuf::from("/sys/firmware/acpi/platform_profile"),
        }
    }
}

impl Default for HostProbePaths {
    fn default() -> Self {
        Self::system()
    }
}

/// Display-class PCI device discovered under `/sys/bus/pci/devices`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PciGpu {
    /// PCI bus:device.function identifier (for example `0000:01:00.0`).
    pub bdf: String,
    /// 16-bit PCI vendor ID.
    pub vendor: u16,
    /// 16-bit PCI device ID.
    pub device: u16,
    /// 24-bit PCI class code (`0x03xxxx` for display controllers).
    pub class: u32,
    /// Whether sysfs `boot_vga` equals `1`.
    pub boot_vga: bool,
}

/// NVIDIA PCI-Express Runtime D3 (RTD3) power management status.
///
/// ```
/// use ouro_gpu::Rtd3State;
///
/// assert!(Rtd3State::Enabled.is_enabled());
/// assert!(!Rtd3State::NotApplicable.is_enabled());
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Rtd3State {
    /// `power/control == auto` and `/proc/driver/nvidia/gpus/<bdf>/power` reports `Enabled`.
    Enabled,
    /// NVIDIA dGPU present, but RTD3 is not fully enabled.
    Disabled {
        /// Value read from `power/control`, if readable.
        power_control: Option<String>,
        /// Value extracted from `Runtime D3 status:` in procfs, if readable.
        driver_status: Option<String>,
    },
    /// No discrete NVIDIA GPU detected.
    NotApplicable,
}

impl Rtd3State {
    /// Whether RTD3 runtime power management is confirmed enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// Message shown by status surfaces when RTD3 is required but disabled (`CORE-002` §1).
pub const RTD3_DISABLED_MESSAGE: &str =
    "dGPU runtime power management disabled: switching would not save power";

/// Result of switchable-host detection (`CORE-002` acceptance 1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostDetection {
    /// Integrated display-class GPU with `boot_vga = 1` (Intel or AMD), if found.
    pub integrated: Option<PciGpu>,
    /// Vendor of the integrated GPU, if found.
    pub integrated_vendor: Option<IntegratedVendor>,
    /// Discrete NVIDIA display-class GPU without `boot_vga = 1`, if found.
    pub discrete_nvidia: Option<PciGpu>,
    /// Whether the host has at least one system battery (never peripheral mouse/keyboard).
    pub has_system_battery: bool,
    /// NVIDIA RTD3 runtime power management state.
    pub rtd3: Rtd3State,
}

impl HostDetection {
    /// Whether both an integrated GPU (`boot_vga = 1`) and a discrete NVIDIA GPU were detected.
    #[must_use]
    pub const fn is_dual_gpu(&self) -> bool {
        self.integrated.is_some() && self.discrete_nvidia.is_some()
    }

    /// Whether the hardware is a switchable dual-GPU laptop (ignoring RTD3 gate).
    #[must_use]
    pub const fn is_switchable_hardware(&self) -> bool {
        self.is_dual_gpu() && self.has_system_battery
    }

    /// Whether automatic GPU switching is effective on this host under `require_rtd3`.
    #[must_use]
    pub const fn is_switchable(&self, require_rtd3: bool) -> bool {
        self.is_switchable_hardware() && (!require_rtd3 || self.rtd3.is_enabled())
    }

    /// Human-readable reason when auto-switching is inactive due to disabled RTD3.
    #[must_use]
    pub const fn inactive_reason(&self, require_rtd3: bool) -> Option<&'static str> {
        if self.is_switchable_hardware() && require_rtd3 && !self.rtd3.is_enabled() {
            Some(RTD3_DISABLED_MESSAGE)
        } else {
            None
        }
    }
}

/// Detect whether this host is a switchable dual-GPU laptop using PCI sysfs, optional
/// `CORE-012e` [`PlanSource::has_system_battery`] (falling back to sysfs when `None`), and
/// NVIDIA RTD3 state.
///
/// Performs zero Vulkan enumeration.
pub fn detect_host(
    paths: &HostProbePaths,
    plan_source: Option<&dyn PlanSource>,
) -> Result<HostDetection, GpuError> {
    let scanned = scan_pci_gpus(&paths.pci_devices_dir)?;

    let has_system_battery = match plan_source {
        Some(source) => source.has_system_battery()?,
        None => has_system_battery_sysfs(&paths.power_supply_dir)?,
    };

    let rtd3 = match &scanned.discrete_nvidia {
        Some(dgpu) => probe_nvidia_rtd3(paths, &dgpu.bdf),
        None => Rtd3State::NotApplicable,
    };

    let detection = HostDetection {
        integrated: scanned.integrated,
        integrated_vendor: scanned.integrated_vendor,
        discrete_nvidia: scanned.discrete_nvidia,
        has_system_battery,
        rtd3,
    };

    tracing::debug!(
        dual_gpu = detection.is_dual_gpu(),
        system_battery = detection.has_system_battery,
        rtd3_enabled = detection.rtd3.is_enabled(),
        "host GPU detection complete"
    );

    Ok(detection)
}

/// Detect switchable-host capability using sysfs and procfs only (**zero D-Bus connections**).
///
/// Used by [`crate::apply_launch_env`] before any thread or runtime exists.
pub fn detect_host_sysfs_only(paths: &HostProbePaths) -> Result<HostDetection, GpuError> {
    detect_host(paths, None)
}

struct PciScanResult {
    integrated: Option<PciGpu>,
    integrated_vendor: Option<IntegratedVendor>,
    discrete_nvidia: Option<PciGpu>,
}

fn scan_pci_gpus(pci_devices_dir: &Path) -> Result<PciScanResult, GpuError> {
    let entries = match fs::read_dir(pci_devices_dir) {
        Ok(rd) => rd,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            return Ok(PciScanResult {
                integrated: None,
                integrated_vendor: None,
                discrete_nvidia: None,
            });
        }
        Err(err) => return Err(GpuError::sysfs(pci_devices_dir, err)),
    };

    let mut device_paths: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => continue,
        };
        let bdf = entry.file_name().to_string_lossy().into_owned();
        device_paths.push((bdf, entry.path()));
    }
    device_paths.sort_by(|a, b| a.0.cmp(&b.0));

    let mut integrated: Option<PciGpu> = None;
    let mut integrated_vendor: Option<IntegratedVendor> = None;
    let mut discrete_nvidia: Option<PciGpu> = None;

    for (bdf, dev_dir) in device_paths {
        let Some(class) = read_hex_u32(&dev_dir.join("class")) else {
            continue;
        };
        if (class & PCI_CLASS_BASE_MASK) != PCI_CLASS_DISPLAY {
            continue;
        }
        let Some(vendor) = read_hex_u16(&dev_dir.join("vendor")) else {
            continue;
        };
        let device = read_hex_u16(&dev_dir.join("device")).unwrap_or(0);
        let boot_vga = read_trimmed_optional(&dev_dir.join("boot_vga")).is_some_and(|v| v == "1");

        let gpu = PciGpu {
            bdf,
            vendor,
            device,
            class,
            boot_vga,
        };

        if boot_vga && integrated.is_none() {
            match vendor {
                VENDOR_INTEL => {
                    integrated_vendor = Some(IntegratedVendor::Intel);
                    integrated = Some(gpu);
                }
                VENDOR_AMD => {
                    integrated_vendor = Some(IntegratedVendor::Amd);
                    integrated = Some(gpu);
                }
                _ => {}
            }
        } else if !boot_vga && vendor == VENDOR_NVIDIA && discrete_nvidia.is_none() {
            discrete_nvidia = Some(gpu);
        }
    }

    Ok(PciScanResult {
        integrated,
        integrated_vendor,
        discrete_nvidia,
    })
}

fn probe_nvidia_rtd3(paths: &HostProbePaths, bdf: &str) -> Rtd3State {
    let power_control =
        read_trimmed_optional(&paths.pci_devices_dir.join(bdf).join("power/control"));
    let proc_power = read_trimmed_optional(&paths.nvidia_proc_gpus_dir.join(bdf).join("power"));
    let driver_status = proc_power.as_deref().and_then(parse_nvidia_rtd3_status);

    let control_auto = power_control.as_deref() == Some("auto");
    let driver_enabled = driver_status
        .as_deref()
        .is_some_and(|s| s.starts_with("Enabled"));

    if control_auto && driver_enabled {
        Rtd3State::Enabled
    } else {
        Rtd3State::Disabled {
            power_control,
            driver_status,
        }
    }
}

fn parse_nvidia_rtd3_status(content: &str) -> Option<String> {
    for line in content.lines() {
        if let Some((key, val)) = line.split_once(':')
            && key.trim().eq_ignore_ascii_case("Runtime D3 status")
        {
            return Some(val.trim().to_owned());
        }
    }
    None
}

/// Check `/sys/class/power_supply` for at least one system battery (`type == Battery && scope != Device`).
///
/// Peripheral batteries such as wireless mice (`hidpp_battery_0`, `scope = Device`) are ignored.
pub fn has_system_battery_sysfs(power_supply_dir: &Path) -> Result<bool, GpuError> {
    let entries = match fs::read_dir(power_supply_dir) {
        Ok(rd) => rd,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(GpuError::sysfs(power_supply_dir, err)),
    };

    for entry in entries {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => continue,
        };
        let dev_dir = entry.path();
        let Some(kind) = read_trimmed_optional(&dev_dir.join("type")) else {
            continue;
        };
        if kind != "Battery" {
            continue;
        }
        if let Some(scope) = read_trimmed_optional(&dev_dir.join("scope"))
            && scope == "Device"
        {
            continue;
        }
        return Ok(true);
    }

    Ok(false)
}

/// Read AC mains online status from `/sys/class/power_supply` without D-Bus.
///
/// Returns `Ok(Some(true))` if any `Mains` supply reports `online == 1`, `Ok(Some(false))` if
/// `Mains` supplies exist and none are online, or `Ok(None)` if no `Mains` supply exists.
pub fn is_on_ac_sysfs(power_supply_dir: &Path) -> Result<Option<bool>, GpuError> {
    let entries = match fs::read_dir(power_supply_dir) {
        Ok(rd) => rd,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(GpuError::sysfs(power_supply_dir, err)),
    };

    let mut saw_mains = false;
    for entry in entries {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => continue,
        };
        let dev_dir = entry.path();
        let Some(kind) = read_trimmed_optional(&dev_dir.join("type")) else {
            continue;
        };
        if kind != "Mains" {
            continue;
        }
        saw_mains = true;
        if read_trimmed_optional(&dev_dir.join("online")).as_deref() == Some("1") {
            return Ok(Some(true));
        }
    }

    Ok(saw_mains.then_some(false))
}

/// Read and normalise ACPI `platform_profile` from sysfs without D-Bus.
///
/// Returns `Ok(None)` when the attribute does not exist (`ENOENT`/`ENODEV`).
pub fn read_platform_profile_sysfs(path: &Path) -> Result<Option<PlanReading>, GpuError> {
    let raw = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == ErrorKind::NotFound || err.raw_os_error() == Some(19) => {
            return Ok(None);
        }
        Err(err) => return Err(GpuError::sysfs(path, err)),
    };

    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let bounded: String = trimmed.chars().take(32).collect();
    let plan = match bounded.as_str() {
        "performance" | "max-power" | "balanced-performance" => Some(PowerPlan::Performance),
        "balanced" => Some(PowerPlan::Balanced),
        "low-power" | "power-saver" | "quiet" | "cool" => Some(PowerPlan::PowerSaver),
        _ => None,
    };

    Ok(Some(PlanReading {
        plan,
        raw: bounded.into_boxed_str(),
        source: PlanSourceKind::PlatformProfile,
    }))
}

fn read_trimmed_optional(path: &Path) -> Option<String> {
    fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn read_hex_u32(path: &Path) -> Option<u32> {
    let raw = read_trimmed_optional(path)?;
    let hex = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X"))?;
    u32::from_str_radix(hex, 16).ok()
}

fn read_hex_u16(path: &Path) -> Option<u16> {
    let raw = read_trimmed_optional(path)?;
    let hex = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X"))?;
    u16::from_str_radix(hex, 16).ok()
}

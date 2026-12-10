//! Host detection fixture tests (`CORE-002` acceptance 1).
//!
//! Verifies PCI sysfs + system battery + NVIDIA RTD3 detection with zero Vulkan enumeration.

use ouro_gpu::{HostProbePaths, IntegratedVendor, Rtd3State, detect_host, detect_host_sysfs_only};
use ouro_system::SystemError;
use ouro_system::power::{PlanReading, PlanSource, PlanSourceKind, PowerPlan};
use std::fs;
use std::path::Path;
use tempfile::TempDir;

struct FakePlanSource {
    has_battery: bool,
}

impl PlanSource for FakePlanSource {
    fn current(&self) -> Result<PlanReading, SystemError> {
        Ok(PlanReading {
            plan: Some(PowerPlan::Balanced),
            raw: "balanced".into(),
            source: PlanSourceKind::PlatformProfile,
        })
    }

    fn active_source(&self) -> Option<PlanSourceKind> {
        Some(PlanSourceKind::PlatformProfile)
    }

    fn has_system_battery(&self) -> Result<bool, SystemError> {
        Ok(self.has_battery)
    }
}

fn write_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, content).unwrap();
}

fn add_pci_gpu(
    pci_dir: &Path,
    bdf: &str,
    vendor: &str,
    device: &str,
    class: &str,
    boot_vga: &str,
    power_control: Option<&str>,
) {
    let dev = pci_dir.join(bdf);
    write_file(&dev.join("vendor"), &format!("{vendor}\n"));
    write_file(&dev.join("device"), &format!("{device}\n"));
    write_file(&dev.join("class"), &format!("{class}\n"));
    write_file(&dev.join("boot_vga"), &format!("{boot_vga}\n"));
    if let Some(ctrl) = power_control {
        write_file(&dev.join("power/control"), &format!("{ctrl}\n"));
    }
}

fn add_power_supply(
    ps_dir: &Path,
    name: &str,
    kind: &str,
    scope: Option<&str>,
    online: Option<&str>,
) {
    let entry = ps_dir.join(name);
    write_file(&entry.join("type"), &format!("{kind}\n"));
    if let Some(s) = scope {
        write_file(&entry.join("scope"), &format!("{s}\n"));
    }
    if let Some(o) = online {
        write_file(&entry.join("online"), &format!("{o}\n"));
    }
}

fn probe_paths(tmp: &TempDir) -> HostProbePaths {
    let root = tmp.path();
    let pci = root.join("sys/bus/pci/devices");
    let ps = root.join("sys/class/power_supply");
    let nv = root.join("proc/driver/nvidia/gpus");
    let prof = root.join("sys/firmware/acpi/platform_profile");
    fs::create_dir_all(&pci).unwrap();
    fs::create_dir_all(&ps).unwrap();
    fs::create_dir_all(&nv).unwrap();
    HostProbePaths {
        pci_devices_dir: pci,
        power_supply_dir: ps,
        nvidia_proc_gpus_dir: nv,
        platform_profile_path: prof,
    }
}

#[test]
fn laptop_iris_xe_t600_with_mouse_battery_is_switchable() {
    let tmp = TempDir::new().unwrap();
    let paths = probe_paths(&tmp);

    // Iris Xe integrated (boot_vga=1) + T600 NVIDIA discrete (boot_vga=0, RTD3 enabled)
    add_pci_gpu(
        &paths.pci_devices_dir,
        "0000:00:02.0",
        "0x8086",
        "0x46a6",
        "0x030000",
        "1",
        None,
    );
    add_pci_gpu(
        &paths.pci_devices_dir,
        "0000:01:00.0",
        "0x10de",
        "0x1fb6",
        "0x030200",
        "0",
        Some("auto"),
    );
    write_file(
        &paths.nvidia_proc_gpus_dir.join("0000:01:00.0/power"),
        "Runtime D3 status:          Enabled (fine-grained)\nVideo Memory:               Active\n",
    );

    // System battery + wireless mouse peripheral battery
    add_power_supply(
        &paths.power_supply_dir,
        "BAT0",
        "Battery",
        Some("System"),
        None,
    );
    add_power_supply(
        &paths.power_supply_dir,
        "hidpp_battery_0",
        "Battery",
        Some("Device"),
        None,
    );
    add_power_supply(&paths.power_supply_dir, "AC", "Mains", None, Some("0"));

    let host = detect_host_sysfs_only(&paths).unwrap();
    assert!(host.is_dual_gpu());
    assert!(host.has_system_battery);
    assert_eq!(host.integrated_vendor, Some(IntegratedVendor::Intel));
    assert_eq!(host.rtd3, Rtd3State::Enabled);
    assert!(host.is_switchable(true));
    assert!(host.is_switchable(false));
    assert_eq!(host.inactive_reason(true), None);
}

#[test]
fn laptop_with_rtd3_disabled_is_inactive_when_required() {
    let tmp = TempDir::new().unwrap();
    let paths = probe_paths(&tmp);

    add_pci_gpu(
        &paths.pci_devices_dir,
        "0000:00:02.0",
        "0x8086",
        "0x46a6",
        "0x030000",
        "1",
        None,
    );
    add_pci_gpu(
        &paths.pci_devices_dir,
        "0000:01:00.0",
        "0x10de",
        "0x1fb6",
        "0x030200",
        "0",
        Some("on"),
    );
    write_file(
        &paths.nvidia_proc_gpus_dir.join("0000:01:00.0/power"),
        "Runtime D3 status:          Disabled by default\n",
    );
    add_power_supply(
        &paths.power_supply_dir,
        "BAT0",
        "Battery",
        Some("System"),
        None,
    );

    let host = detect_host_sysfs_only(&paths).unwrap();
    assert!(host.is_dual_gpu());
    assert!(host.has_system_battery);
    assert!(!host.is_switchable(true));
    assert!(host.is_switchable(false));
    assert_eq!(
        host.inactive_reason(true),
        Some("dGPU runtime power management disabled: switching would not save power")
    );
}

#[test]
fn desktop_igpu_dgpu_and_wireless_mouse_is_not_switchable() {
    let tmp = TempDir::new().unwrap();
    let paths = probe_paths(&tmp);

    add_pci_gpu(
        &paths.pci_devices_dir,
        "0000:00:02.0",
        "0x8086",
        "0x4680",
        "0x030000",
        "1",
        None,
    );
    add_pci_gpu(
        &paths.pci_devices_dir,
        "0000:01:00.0",
        "0x10de",
        "0x2204",
        "0x030000",
        "0",
        Some("auto"),
    );
    write_file(
        &paths.nvidia_proc_gpus_dir.join("0000:01:00.0/power"),
        "Runtime D3 status:          Enabled\n",
    );
    // Only a peripheral wireless mouse battery (scope=Device) — never counts as a laptop!
    add_power_supply(
        &paths.power_supply_dir,
        "hidpp_battery_0",
        "Battery",
        Some("Device"),
        None,
    );

    let host = detect_host_sysfs_only(&paths).unwrap();
    assert!(host.is_dual_gpu());
    assert!(!host.has_system_battery);
    assert!(!host.is_switchable(true));
    assert!(!host.is_switchable(false));
}

#[test]
fn single_gpu_workstation_is_not_switchable() {
    let tmp = TempDir::new().unwrap();
    let paths = probe_paths(&tmp);

    add_pci_gpu(
        &paths.pci_devices_dir,
        "0000:01:00.0",
        "0x10de",
        "0x2204",
        "0x030000",
        "1",
        None,
    );

    let host = detect_host_sysfs_only(&paths).unwrap();
    assert!(!host.is_dual_gpu());
    assert!(!host.has_system_battery);
    assert!(!host.is_switchable(false));
    assert!(!host.is_switchable(true));
}

#[test]
fn amd_igpu_plus_nvidia_dgpu_laptop_resolves_amd_vendor() {
    let tmp = TempDir::new().unwrap();
    let paths = probe_paths(&tmp);

    add_pci_gpu(
        &paths.pci_devices_dir,
        "0000:05:00.0",
        "0x1002",
        "0x1681",
        "0x030000",
        "1",
        None,
    );
    add_pci_gpu(
        &paths.pci_devices_dir,
        "0000:01:00.0",
        "0x10de",
        "0x25a0",
        "0x030200",
        "0",
        Some("auto"),
    );
    write_file(
        &paths.nvidia_proc_gpus_dir.join("0000:01:00.0/power"),
        "Runtime D3 status:          Enabled\n",
    );
    add_power_supply(&paths.power_supply_dir, "BAT1", "Battery", None, None);

    let host = detect_host_sysfs_only(&paths).unwrap();
    assert_eq!(host.integrated_vendor, Some(IntegratedVendor::Amd));
    assert_eq!(IntegratedVendor::Amd.default_icd_glob(), "radeon_icd*");
    assert_eq!(IntegratedVendor::Intel.default_icd_glob(), "intel_icd*");
    assert!(host.is_switchable(true));
}

#[test]
fn detect_host_uses_plan_source_has_system_battery() {
    let tmp = TempDir::new().unwrap();
    let paths = probe_paths(&tmp);

    add_pci_gpu(
        &paths.pci_devices_dir,
        "0000:00:02.0",
        "0x8086",
        "0x46a6",
        "0x030000",
        "1",
        None,
    );
    add_pci_gpu(
        &paths.pci_devices_dir,
        "0000:01:00.0",
        "0x10de",
        "0x1fb6",
        "0x030200",
        "0",
        Some("auto"),
    );
    write_file(
        &paths.nvidia_proc_gpus_dir.join("0000:01:00.0/power"),
        "Runtime D3 status:          Enabled\n",
    );

    let source_true = FakePlanSource { has_battery: true };
    let host_yes = detect_host(&paths, Some(&source_true)).unwrap();
    assert!(host_yes.has_system_battery);
    assert!(host_yes.is_switchable(true));

    let source_false = FakePlanSource { has_battery: false };
    let host_no = detect_host(&paths, Some(&source_false)).unwrap();
    assert!(!host_no.has_system_battery);
    assert!(!host_no.is_switchable(true));
}

#[test]
fn detect_host_sysfs_only_emits_no_vulkan_loader_output_under_vk_loader_debug() {
    if std::env::var_os("OURO_GPU_VK_PROBE_CHILD").is_some() {
        let tmp = TempDir::new().unwrap();
        let paths = probe_paths(&tmp);
        add_pci_gpu(
            &paths.pci_devices_dir,
            "0000:00:02.0",
            "0x8086",
            "0x46a6",
            "0x030000",
            "1",
            None,
        );
        add_pci_gpu(
            &paths.pci_devices_dir,
            "0000:01:00.0",
            "0x10de",
            "0x1fb6",
            "0x030200",
            "0",
            Some("auto"),
        );
        write_file(
            &paths.nvidia_proc_gpus_dir.join("0000:01:00.0/power"),
            "Runtime D3 status:          Enabled\n",
        );
        add_power_supply(
            &paths.power_supply_dir,
            "BAT0",
            "Battery",
            Some("System"),
            None,
        );
        let host = detect_host_sysfs_only(&paths).unwrap();
        assert!(host.is_switchable(true));
        return;
    }

    let exe = std::env::current_exe().unwrap();
    let output = std::process::Command::new(exe)
        .args([
            "--exact",
            "detect_host_sysfs_only_emits_no_vulkan_loader_output_under_vk_loader_debug",
            "--nocapture",
        ])
        .env("OURO_GPU_VK_PROBE_CHILD", "1")
        .env("VK_LOADER_DEBUG", "all")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "child process failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.trim().is_empty(),
        "detect_host_sysfs_only must not trigger Vulkan loader output under VK_LOADER_DEBUG=all, got stderr: {stderr}"
    );
}

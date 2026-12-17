//! Kaze 1.0 (P-K1) — Linux GPIO, zero dependencies.
//!
//! Two backends, one API:
//!
//! * **sysfs** (`/sys/class/gpio`) — the portable one. Works on every kernel with
//!   `CONFIG_GPIO_SYSFS`, needs no ioctl and no `unsafe`, and is what the unit
//!   tests drive through a fake root.
//! * **chardev** (`/dev/gpiochip*`, the v2 line ABI) — what a Raspberry Pi 5 ships
//!   by default, since sysfs export is deprecated there. Compiled only on Linux;
//!   used when sysfs cannot export the line.
//!
//! The safety posture is the same as everywhere else in Kaze: a pin must be named
//! by the operator (`--pin fan=17`) before a script can touch it, and an unnamed
//! device is refused — never guessed.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use serde_json::{json, Value};

/// The default sysfs root. Overridable so the tests (and a container) can point
/// it at a plain directory.
pub const SYSFS_ROOT: &str = "/sys/class/gpio";

/// A named set of GPIO lines.
pub struct GpioBus {
    root: PathBuf,
    /// `device name -> BCM line number`, from `--pin`. Empty means "no live
    /// device family": the device operations have no backend at all, and a
    /// simulator never answers them.
    pins: HashMap<String, u16>,
    /// Lines this process exported, so `drop` can release them.
    exported: Vec<u16>,
    /// Set once the chardev ABI had to be used.
    #[cfg(target_os = "linux")]
    chardev: bool,
    /// Open v2 line-request descriptors by line number. A chardev line is not
    /// exported in sysfs, so clearing this map is what releases it.
    #[cfg(target_os = "linux")]
    lines: HashMap<u16, chardev::LineRequest>,
    /// The last failure of a background pulse. A pulse that could not lower
    /// the line may have left it high, so the next operation reports it.
    pulse_error: Arc<Mutex<Option<String>>>,
}

impl GpioBus {
    /// `root` of `None` means the real `/sys/class/gpio`.
    pub fn new(pins: &[(String, u16)], root: Option<&Path>) -> GpioBus {
        GpioBus {
            root: root.map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from(SYSFS_ROOT)),
            pins: pins.iter().cloned().collect(),
            exported: Vec::new(),
            #[cfg(target_os = "linux")]
            chardev: false,
            #[cfg(target_os = "linux")]
            lines: HashMap::new(),
            pulse_error: Arc::new(Mutex::new(None)),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.pins.is_empty()
    }

    /// The pin a device name maps to, if the operator named it.
    pub fn pin_of(&self, name: &str) -> Option<u16> {
        self.pins.get(name).copied()
    }

    /// Drive a named line high or low.
    pub fn set(&mut self, name: &str, on: bool) -> Result<(), String> {
        self.pulse_failure()?;
        let pin = self
            .pin_of(name)
            .ok_or_else(|| format!("E_KAZE_LINK: no GPIO pin is configured for '{}' (--pin {}=<n>)", name, name))?;
        self.write_line(pin, on)
    }

    /// Read a named line.
    pub fn read(&mut self, name: &str) -> Result<bool, String> {
        self.pulse_failure()?;
        let pin = self
            .pin_of(name)
            .ok_or_else(|| format!("E_KAZE_LINK: no GPIO pin is configured for '{}'", name))?;
        #[cfg(target_os = "linux")]
        if self.chardev {
            return self.chardev_get(pin);
        }
        let sysfs = match self.exported_path(pin) {
            Ok(dir) => match std::fs::read_to_string(dir.join("value")) {
                Ok(raw) => return Ok(raw.trim() != "0"),
                Err(e) => format!("E_KAZE_LINK: read {}: {}", dir.display(), e),
            },
            Err(e) => e,
        };
        #[cfg(target_os = "linux")]
        {
            match self.chardev_get(pin) {
                Ok(on) => {
                    self.chardev = true;
                    Ok(on)
                }
                Err(chardev) => Err(format!("{}; chardev: {}", sysfs, chardev)),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(sysfs)
        }
    }

    /// Raise the line, then lower it after `seconds` from a background thread so
    /// the script (and the flight loop) never blocks on the timer.
    pub fn pulse(&mut self, name: &str, seconds: f64) -> Result<(), String> {
        self.pulse_failure()?;
        let pin = self
            .pin_of(name)
            .ok_or_else(|| format!("E_KAZE_LINK: no GPIO pin is configured for '{}'", name))?;
        self.write_line(pin, true)?;
        #[cfg(target_os = "linux")]
        let target = if self.chardev {
            PulseTarget::Chardev(self.lines.get(&pin).unwrap().try_clone()?)
        } else {
            PulseTarget::Sysfs(self.root.join(format!("gpio{}", pin)).join("value"))
        };
        #[cfg(not(target_os = "linux"))]
        let target = PulseTarget::Sysfs(self.root.join(format!("gpio{}", pin)).join("value"));
        let ms = (seconds.max(0.0) * 1000.0).round() as u64;
        let failure = Arc::clone(&self.pulse_error);
        let device = name.to_string();
        thread::Builder::new()
            .name(format!("kaze-gpio-pulse-{}", pin))
            .spawn(move || {
                thread::sleep(Duration::from_millis(ms));
                let lowered: Result<(), String> = match &target {
                    PulseTarget::Sysfs(path) => write_value_str(path, "0").map_err(|e| e.to_string()),
                    #[cfg(target_os = "linux")]
                    PulseTarget::Chardev(line) => line.set(false),
                };
                if let Err(e) = lowered {
                    // The line may still be high. Say so instead of losing the
                    // failure: a stuck relay is a physical fault, not a detail.
                    let message = format!(
                        "E_KAZE_LINK: the pulse of '{}' could not lower the line: {}; it may still be high",
                        device, e
                    );
                    if let Ok(mut slot) = failure.lock() {
                        *slot = Some(message);
                    }
                }
            })
            .map_err(|e| format!("E_KAZE_LINK: cannot start the pulse timer: {}", e))?;
        Ok(())
    }

    /// The failure of the last pulse, if the line could not be lowered. The
    /// next operation reports it rather than continuing as if the line were
    /// back where it belongs.
    fn pulse_failure(&self) -> Result<(), String> {
        let mut slot = self
            .pulse_error
            .lock()
            .map_err(|_| "E_KAZE_LINK: the GPIO bus state is poisoned".to_string())?;
        match slot.take() {
            Some(message) => Err(message),
            None => Ok(()),
        }
    }

    /// What the operator can see with `sofuu script run --json`.
    pub fn describe(&self) -> Value {
        let pins: Vec<Value> = self
            .pins
            .iter()
            .map(|(name, pin)| json!({ "name": name, "line": pin }))
            .collect();
        json!({ "backend": self.backend_name(), "pins": pins })
    }

    /// Which GPIO backend this bus drives, for provenance in a trace.
    pub fn backend_name(&self) -> &'static str {
        #[cfg(target_os = "linux")]
        {
            if self.chardev { "chardev" } else { "sysfs" }
        }
        #[cfg(not(target_os = "linux"))]
        {
            "sysfs"
        }
    }

    /* ── internals ─────────────────────────────────────────────────────── */

    fn exported_path(&mut self, pin: u16) -> Result<PathBuf, String> {
        let dir = self.root.join(format!("gpio{}", pin));
        if dir.join("value").exists() {
            return Ok(dir);
        }
        // Not exported yet: ask the kernel for it, then set the direction.
        let export = self.root.join("export");
        write_value(&export, pin as i32)
            .map_err(|e| format!("E_KAZE_LINK: cannot export GPIO {} via {}: {}", pin, export.display(), e))?;
        if !self.exported.contains(&pin) {
            self.exported.push(pin);
        }
        // The kernel creates the directory asynchronously on older Pi kernels.
        for _ in 0..20 {
            if dir.join("value").exists() {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        let direction = dir.join("direction");
        let _ = std::fs::write(&direction, "out");
        Ok(dir)
    }

    fn write_line(&mut self, pin: u16, on: bool) -> Result<(), String> {
        #[cfg(target_os = "linux")]
        if self.chardev {
            return self.chardev_set(pin, on);
        }
        let sysfs = match self.exported_path(pin) {
            Ok(dir) => {
                let path = dir.join("value");
                match write_value_str(&path, if on { "1" } else { "0" }) {
                    Ok(()) => return Ok(()),
                    Err(e) => format!("E_KAZE_LINK: write GPIO {}: {}", pin, e),
                }
            }
            Err(e) => e,
        };
        // sysfs is gone or unwritable (a Pi 5 ships without it): open the same
        // line through the v2 chardev ABI instead of failing on an old path.
        #[cfg(target_os = "linux")]
        {
            match self.chardev_set(pin, on) {
                Ok(()) => {
                    self.chardev = true;
                    Ok(())
                }
                Err(chardev) => Err(format!("{}; chardev: {}", sysfs, chardev)),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(sysfs)
        }
    }

    #[cfg(target_os = "linux")]
    fn chardev_line(&mut self, pin: u16, is_output: bool) -> Result<(), String> {
        if let Some(line) = self.lines.get(&pin) {
            if line.is_output() == is_output {
                return Ok(());
            }
            /* A v2 line request fixes the direction when the line is
             * requested. Reading a line that was driven as an output (or
             * driving one that was opened as an input) needs a fresh
             * request; dropping the old descriptor releases the line. */
            self.lines.remove(&pin);
        }
        let line = chardev::LineRequest::open(pin, is_output)?;
        self.lines.insert(pin, line);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn chardev_set(&mut self, pin: u16, on: bool) -> Result<(), String> {
        self.chardev_line(pin, true)?;
        self.lines.get(&pin).unwrap().set(on)
    }

    #[cfg(target_os = "linux")]
    fn chardev_get(&mut self, pin: u16) -> Result<bool, String> {
        self.chardev_line(pin, false)?;
        self.lines.get(&pin).unwrap().get()
    }
}

impl Drop for GpioBus {
    fn drop(&mut self) {
        // Closing a v2 line request releases the line.
        #[cfg(target_os = "linux")]
        self.lines.clear();
        // Release only what we exported; leave the operator's lines alone.
        for pin in self.exported.drain(..) {
            let _ = write_value(&self.root.join("unexport"), pin as i32);
        }
    }
}

/// What the background pulse timer has to lower once the delay has passed.
enum PulseTarget {
    Sysfs(PathBuf),
    #[cfg(target_os = "linux")]
    Chardev(chardev::LineRequest),
}

fn write_value(path: &Path, value: i32) -> std::io::Result<()> {
    write_value_str(path, &value.to_string())
}

fn write_value_str(path: &Path, value: &str) -> std::io::Result<()> {
    let mut file = std::fs::OpenOptions::new().write(true).truncate(false).open(path)?;
    file.write_all(value.as_bytes())?;
    file.flush()
}

/// True when a pulse timer is still armed (used by the status surface).
pub fn pulse_pending(flag: &Arc<AtomicBool>) -> bool {
    flag.load(Ordering::SeqCst)
}

/// The Linux GPIO v2 line ABI (`<linux/gpio.h>`), spoken directly so the
/// runtime needs no libgpiod dependency: one line request, then get/set-value
/// ioctls on the returned descriptor.
#[cfg(target_os = "linux")]
mod chardev {
    use std::fs::{File, OpenOptions};
    use std::os::unix::io::{AsRawFd, FromRawFd};

    // _IOWR(0xB4, 0x07, struct gpio_v2_line_request) and the two line-value
    // ioctls from uapi/linux/gpio.h. `libc::Ioctl` is `c_ulong` on glibc and
    // `c_int` on musl, so converting via u32 avoids target-ABI drift.
    const GPIO_V2_GET_LINE_IOCTL: libc::Ioctl = 0xC250_B407_u32 as libc::Ioctl;
    const GPIO_V2_LINE_GET_VALUES_IOCTL: libc::Ioctl = 0xC010_B40E_u32 as libc::Ioctl;
    const GPIO_V2_LINE_SET_VALUES_IOCTL: libc::Ioctl = 0xC010_B40F_u32 as libc::Ioctl;
    /* uapi/linux/gpio.h enum gpio_v2_line_flag: ACTIVE_LOW is bit 1,
     * INPUT bit 2, OUTPUT bit 3. Numeric values rather than bindings so the
     * same code builds against glibc and musl headers alike. */
    const GPIO_V2_LINE_FLAG_INPUT: u64 = 1 << 2;
    const GPIO_V2_LINE_FLAG_OUTPUT: u64 = 1 << 3;
    const GPIO_V2_LINES_MAX: usize = 64;
    const GPIO_V2_LINE_NUM_ATTRS_MAX: usize = 10;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct LineAttribute {
        id: u32,
        padding: u32,
        value: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct LineConfigAttribute {
        attr: LineAttribute,
        mask: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LineConfig {
        flags: u64,
        num_attrs: u32,
        padding: [u32; 5],
        attrs: [LineConfigAttribute; GPIO_V2_LINE_NUM_ATTRS_MAX],
    }

    impl Default for LineConfig {
        fn default() -> Self {
            LineConfig {
                flags: 0,
                num_attrs: 0,
                padding: [0; 5],
                attrs: [LineConfigAttribute::default(); GPIO_V2_LINE_NUM_ATTRS_MAX],
            }
        }
    }

    #[repr(C)]
    struct LineRequestRaw {
        offsets: [u32; GPIO_V2_LINES_MAX],
        consumer: [u8; 32],
        config: LineConfig,
        num_lines: u32,
        event_buffer_size: u32,
        padding: [u32; 5],
        fd: i32,
    }

    impl Default for LineRequestRaw {
        fn default() -> Self {
            LineRequestRaw {
                offsets: [0; GPIO_V2_LINES_MAX],
                consumer: [0; 32],
                config: LineConfig::default(),
                num_lines: 0,
                event_buffer_size: 0,
                padding: [0; 5],
                fd: -1,
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct LineValues {
        bits: u64,
        mask: u64,
    }

    // The ioctl numbers above only mean anything if these layouts match the
    // kernel's uapi structs (uapi/linux/gpio.h, v2 ABI).
    const _: () = assert!(std::mem::size_of::<LineAttribute>() == 16);
    const _: () = assert!(std::mem::size_of::<LineConfigAttribute>() == 24);
    const _: () = assert!(std::mem::size_of::<LineConfig>() == 272);
    const _: () = assert!(std::mem::size_of::<LineRequestRaw>() == 592);
    const _: () = assert!(std::mem::size_of::<LineValues>() == 16);

    /// The descriptor of one requested line; dropping it releases the line.
    pub(super) struct LineRequest {
        file: File,
        is_output: bool,
    }

    impl LineRequest {
        pub(super) fn open(pin: u16, is_output: bool) -> Result<LineRequest, String> {
            let path = std::env::var("KAZE_GPIO_CHIP")
                .unwrap_or_else(|_| "/dev/gpiochip0".to_string());
            let chip = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .map_err(|e| format!("cannot open GPIO chip {}: {}", path, e))?;
            let mut req = LineRequestRaw::default();
            req.offsets[0] = u32::from(pin);
            let consumer = b"sofuu-kaze-gpio";
            req.consumer[..consumer.len()].copy_from_slice(consumer);
            req.num_lines = 1;
            req.config.flags = if is_output {
                GPIO_V2_LINE_FLAG_OUTPUT
            } else {
                GPIO_V2_LINE_FLAG_INPUT
            };

            let rc = unsafe { libc::ioctl(chip.as_raw_fd(), GPIO_V2_GET_LINE_IOCTL, &mut req) };
            if rc < 0 {
                return Err(format!(
                    "GPIO_V2_GET_LINE_IOCTL for line {} on {}: {}",
                    pin,
                    path,
                    std::io::Error::last_os_error()
                ));
            }
            if req.fd < 0 {
                return Err(format!(
                    "GPIO_V2_GET_LINE_IOCTL for line {} on {} returned no descriptor",
                    pin, path
                ));
            }
            // SAFETY: the kernel wrote a fresh line descriptor into `req.fd`;
            // this `File` now owns it and closes it when dropped.
            Ok(LineRequest { file: unsafe { File::from_raw_fd(req.fd) }, is_output })
        }

        pub(super) fn is_output(&self) -> bool {
            self.is_output
        }

        pub(super) fn set(&self, on: bool) -> Result<(), String> {
            let mut values = LineValues { bits: u64::from(on), mask: 1 };
            let rc = unsafe {
                libc::ioctl(self.file.as_raw_fd(), GPIO_V2_LINE_SET_VALUES_IOCTL, &mut values)
            };
            if rc < 0 {
                return Err(format!(
                    "GPIO_V2_LINE_SET_VALUES_IOCTL: {}",
                    std::io::Error::last_os_error()
                ));
            }
            Ok(())
        }

        pub(super) fn get(&self) -> Result<bool, String> {
            let mut values = LineValues { bits: 0, mask: 1 };
            let rc = unsafe {
                libc::ioctl(self.file.as_raw_fd(), GPIO_V2_LINE_GET_VALUES_IOCTL, &mut values)
            };
            if rc < 0 {
                return Err(format!(
                    "GPIO_V2_LINE_GET_VALUES_IOCTL: {}",
                    std::io::Error::last_os_error()
                ));
            }
            Ok(values.bits & 1 != 0)
        }

        pub(super) fn try_clone(&self) -> Result<LineRequest, String> {
            self.file
                .try_clone()
                .map(|file| LineRequest { file, is_output: self.is_output })
                .map_err(|e| format!("E_KAZE_LINK: cannot share the chardev line: {}", e))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// A throwaway directory that stands in for `/sys/class/gpio`.
    fn fake_root(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("kaze-gpio-{}-{}", tag, std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("gpio17")).expect("fake sysfs");
        fs::write(root.join("export"), "").expect("export file");
        fs::write(root.join("gpio17").join("value"), "0").expect("value file");
        root
    }

    #[test]
    fn a_named_pin_is_driven_through_sysfs() {
        let root = fake_root("drive");
        let mut bus = GpioBus::new(&[("fan".to_string(), 17u16)], Some(&root));
        bus.set("fan", true).expect("pin is configured");
        assert_eq!(fs::read_to_string(root.join("gpio17").join("value")).unwrap(), "1");
        bus.set("fan", false).expect("pin is configured");
        assert_eq!(fs::read_to_string(root.join("gpio17").join("value")).unwrap(), "0");
        assert!(!bus.read("fan").expect("readable"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn an_unnamed_device_is_refused_not_guessed() {
        let root = fake_root("refuse");
        let mut bus = GpioBus::new(&[("fan".to_string(), 17u16)], Some(&root));
        let err = bus.set("mister", true).expect_err("no pin for mister");
        assert!(err.contains("no GPIO pin is configured for 'mister'"), "{err}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_pulse_lowers_the_line_by_itself() {
        let root = fake_root("pulse");
        let mut bus = GpioBus::new(&[("fan".to_string(), 17u16)], Some(&root));
        bus.pulse("fan", 0.05).expect("pulse arms");
        assert_eq!(fs::read_to_string(root.join("gpio17").join("value")).unwrap(), "1");
        thread::sleep(Duration::from_millis(200));
        assert_eq!(fs::read_to_string(root.join("gpio17").join("value")).unwrap(), "0");
        let _ = fs::remove_dir_all(&root);
    }

    /// A pulse that cannot lower the line may have left it high. The failure
    /// is reported instead of being lost, so the next operation knows.
    #[test]
    fn a_pulse_that_cannot_lower_the_line_is_reported() {
        let root = fake_root("stuck");
        let mut bus = GpioBus::new(&[("fan".to_string(), 17u16)], Some(&root));
        bus.pulse("fan", 0.05).expect("pulse arms");
        // Take the line away while the pulse timer is still running: the
        // lowering write cannot succeed.
        fs::remove_dir_all(root.join("gpio17")).expect("remove the line");
        thread::sleep(Duration::from_millis(200));
        let err = bus.read("fan").expect_err("the stuck line must be reported");
        assert!(err.contains("could not lower the line"), "{err}");
        let _ = fs::remove_dir_all(&root);
    }
}

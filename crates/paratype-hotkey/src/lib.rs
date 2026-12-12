use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use evdev::{Device, InputEventKind, Key};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotkeyMode {
    Hold,
    Toggle,
}

impl Default for HotkeyMode {
    fn default() -> Self {
        Self::Hold
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotkeyBinding {
    pub keys: Vec<String>,
    pub mode: HotkeyMode,
}

impl Default for HotkeyBinding {
    fn default() -> Self {
        Self {
            keys: vec!["KEY_LEFTALT".to_string(), "KEY_LEFTMETA".to_string()],
            mode: HotkeyMode::Hold,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotkeyEvent {
    StartRecording,
    StopRecording,
}

#[derive(Debug, Clone)]
pub struct InputDoctorReport {
    pub readable_keyboards: usize,
    pub denied_devices: usize,
    pub total_event_nodes: usize,
    pub hint: Option<String>,
}

#[derive(Debug, Error)]
pub enum HotkeyError {
    #[error("hotkey binding must contain at least one valid key")]
    EmptyBinding,
    #[error("unknown Linux evdev key name: {0}")]
    UnknownKey(String),
    #[error("no readable keyboard devices under /dev/input (add user to the 'input' group and re-login)")]
    NoReadableKeyboards,
}

pub fn default_binding() -> HotkeyBinding {
    HotkeyBinding::default()
}

pub fn parse_key_name(raw: &str) -> Option<Key> {
    let norm = raw.trim().to_ascii_uppercase();
    let k = match norm.as_str() {
        "KEY_LEFTALT" | "LEFTALT" | "ALT" => Key::KEY_LEFTALT,
        "KEY_RIGHTALT" | "RIGHTALT" | "ALTGR" => Key::KEY_RIGHTALT,
        "KEY_LEFTMETA" | "LEFTMETA" | "SUPER" | "WIN" | "START" => Key::KEY_LEFTMETA,
        "KEY_RIGHTMETA" | "RIGHTMETA" => Key::KEY_RIGHTMETA,
        "KEY_LEFTCTRL" | "LEFTCTRL" | "CTRL" => Key::KEY_LEFTCTRL,
        "KEY_RIGHTCTRL" | "RIGHTCTRL" => Key::KEY_RIGHTCTRL,
        "KEY_LEFTSHIFT" | "LEFTSHIFT" | "SHIFT" => Key::KEY_LEFTSHIFT,
        "KEY_RIGHTSHIFT" | "RIGHTSHIFT" => Key::KEY_RIGHTSHIFT,
        "KEY_CAPSLOCK" | "CAPSLOCK" => Key::KEY_CAPSLOCK,
        "KEY_SCROLLLOCK" | "SCROLLLOCK" => Key::KEY_SCROLLLOCK,
        "KEY_PAUSE" | "PAUSE" => Key::KEY_PAUSE,
        "KEY_SPACE" | "SPACE" => Key::KEY_SPACE,
        "KEY_F1" | "F1" => Key::KEY_F1,
        "KEY_F2" | "F2" => Key::KEY_F2,
        "KEY_F3" | "F3" => Key::KEY_F3,
        "KEY_F4" | "F4" => Key::KEY_F4,
        "KEY_F5" | "F5" => Key::KEY_F5,
        "KEY_F6" | "F6" => Key::KEY_F6,
        "KEY_F7" | "F7" => Key::KEY_F7,
        "KEY_F8" | "F8" => Key::KEY_F8,
        "KEY_F9" | "F9" => Key::KEY_F9,
        "KEY_F10" | "F10" => Key::KEY_F10,
        "KEY_F11" | "F11" => Key::KEY_F11,
        "KEY_F12" | "F12" => Key::KEY_F12,
        "KEY_A" | "A" => Key::KEY_A,
        "KEY_B" | "B" => Key::KEY_B,
        "KEY_C" | "C" => Key::KEY_C,
        "KEY_D" | "D" => Key::KEY_D,
        "KEY_E" | "E" => Key::KEY_E,
        "KEY_F" | "F" => Key::KEY_F,
        "KEY_G" | "G" => Key::KEY_G,
        "KEY_H" | "H" => Key::KEY_H,
        "KEY_I" | "I" => Key::KEY_I,
        "KEY_J" | "J" => Key::KEY_J,
        "KEY_K" | "K" => Key::KEY_K,
        "KEY_L" | "L" => Key::KEY_L,
        "KEY_M" | "M" => Key::KEY_M,
        "KEY_N" | "N" => Key::KEY_N,
        "KEY_O" | "O" => Key::KEY_O,
        "KEY_P" | "P" => Key::KEY_P,
        "KEY_Q" | "Q" => Key::KEY_Q,
        "KEY_R" | "R" => Key::KEY_R,
        "KEY_S" | "S" => Key::KEY_S,
        "KEY_T" | "T" => Key::KEY_T,
        "KEY_U" | "U" => Key::KEY_U,
        "KEY_V" | "V" => Key::KEY_V,
        "KEY_W" | "W" => Key::KEY_W,
        "KEY_X" | "X" => Key::KEY_X,
        "KEY_Y" | "Y" => Key::KEY_Y,
        "KEY_Z" | "Z" => Key::KEY_Z,
        _ => return None,
    };
    Some(k)
}

pub fn resolve_keys(binding: &HotkeyBinding) -> Result<Vec<Key>, HotkeyError> {
    if binding.keys.is_empty() {
        return Err(HotkeyError::EmptyBinding);
    }
    let mut keys = Vec::with_capacity(binding.keys.len());
    for name in &binding.keys {
        let key = parse_key_name(name).ok_or_else(|| HotkeyError::UnknownKey(name.clone()))?;
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    Ok(keys)
}

pub fn diagnose_input_permissions() -> InputDoctorReport {
    let mut readable_keyboards = 0usize;
    let mut denied_devices = 0usize;
    let mut total_event_nodes = 0usize;

    if let Ok(entries) = fs::read_dir(Path::new("/dev/input")) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if !name.to_string_lossy().starts_with("event") {
                continue;
            }
            total_event_nodes += 1;
            match Device::open(entry.path()) {
                Ok(dev) => {
                    if is_keyboard_device(&dev) {
                        readable_keyboards += 1;
                    }
                }
                Err(_) => denied_devices += 1,
            }
        }
    }

    let hint = if readable_keyboards == 0 {
        Some("Run `sudo usermod -aG input $USER` and log out/in for global hotkeys.".to_string())
    } else {
        None
    };

    InputDoctorReport {
        readable_keyboards,
        denied_devices,
        total_event_nodes,
        hint,
    }
}

fn is_keyboard_device(dev: &Device) -> bool {
    dev.supported_keys()
        .map(|keys| keys.contains(Key::KEY_ENTER) || keys.contains(Key::KEY_LEFTALT))
        .unwrap_or(false)
}

pub struct HotkeyStateMachine {
    combo: Vec<Key>,
    mode: HotkeyMode,
    pressed: HashSet<Key>,
    combo_active: bool,
    toggled_on: bool,
}

impl HotkeyStateMachine {
    pub fn new(combo: Vec<Key>, mode: HotkeyMode) -> Self {
        Self {
            combo,
            mode,
            pressed: HashSet::new(),
            combo_active: false,
            toggled_on: false,
        }
    }

    /// Processes a raw evdev key value (`0 = release`, `1 = press`, `2 = repeat`).
    pub fn on_key(&mut self, key: Key, value: i32) -> Option<HotkeyEvent> {
        match value {
            1 => {
                self.pressed.insert(key);
            }
            0 => {
                self.pressed.remove(&key);
            }
            _ => return None,
        }

        let all_down = !self.combo.is_empty() && self.combo.iter().all(|k| self.pressed.contains(k));
        match self.mode {
            HotkeyMode::Hold => {
                if all_down && !self.combo_active {
                    self.combo_active = true;
                    Some(HotkeyEvent::StartRecording)
                } else if !all_down && self.combo_active {
                    self.combo_active = false;
                    Some(HotkeyEvent::StopRecording)
                } else {
                    None
                }
            }
            HotkeyMode::Toggle => {
                if all_down && !self.combo_active {
                    self.combo_active = true;
                    self.toggled_on = !self.toggled_on;
                    if self.toggled_on {
                        Some(HotkeyEvent::StartRecording)
                    } else {
                        Some(HotkeyEvent::StopRecording)
                    }
                } else if !all_down {
                    self.combo_active = false;
                    None
                } else {
                    None
                }
            }
        }
    }
}

pub struct HotkeyHandle {
    stop_flag: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
}

impl Drop for HotkeyHandle {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

pub fn spawn_listener(
    binding: &HotkeyBinding,
    tx: Sender<HotkeyEvent>,
) -> Result<HotkeyHandle, HotkeyError> {
    let combo = resolve_keys(binding)?;
    let mut devices = Vec::new();
    for (_path, dev) in evdev::enumerate() {
        if is_keyboard_device(&dev) {
            devices.push(dev);
        }
    }
    if devices.is_empty() {
        return Err(HotkeyError::NoReadableKeyboards);
    }

    let stop_flag = Arc::new(AtomicBool::new(false));
    let machine = Arc::new(std::sync::Mutex::new(HotkeyStateMachine::new(
        combo,
        binding.mode,
    )));
    let mut threads = Vec::with_capacity(devices.len());

    for dev in devices {
        let stop = Arc::clone(&stop_flag);
        let sm = Arc::clone(&machine);
        let sender = tx.clone();

        // Set nonblocking on fd via nix-free fcntl? Wait: evdev Device implements AsRawFd.
        // Instead of pulling libc/nix, we check fetch_events after setting non-blocking or poll cleanly.
        // Actually evdev::Device::fetch_events is blocking unless nonblocking, so let's keep a
        // helper thread that drops cleanly when process exits or uses a short timeout check if needed.
        // Better yet: check if libc / O_NONBLOCK isn't needed on Linux via standard `std::os::fd`.
        let handle = thread::spawn(move || {
            let mut dev = dev;
            let _ = set_nonblocking(&dev);
            while !stop.load(Ordering::Acquire) {
                match dev.fetch_events() {
                    Ok(events) => {
                        for ev in events {
                            if let InputEventKind::Key(k) = ev.kind() {
                                if let Ok(mut guard) = sm.lock() {
                                    if let Some(out) = guard.on_key(k, ev.value()) {
                                        let _ = sender.send(out);
                                    }
                                }
                            }
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(12));
                    }
                    Err(_) => break,
                }
            }
        });
        threads.push(handle);
    }

    Ok(HotkeyHandle { stop_flag, threads })
}

#[cfg(unix)]
fn set_nonblocking(dev: &Device) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    const F_GETFL: i32 = 3;
    const F_SETFL: i32 = 4;
    const O_NONBLOCK: i32 = 0o4000;
    let fd = dev.as_raw_fd();
    unsafe {
        let flags = fcntl(fd, F_GETFL);
        if flags < 0 {
            return Err(std::io::Error::last_os_error());
        }
        if fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_default_alt_super_binding() {
        let keys = resolve_keys(&default_binding()).expect("valid default keys");
        assert_eq!(keys, vec![Key::KEY_LEFTALT, Key::KEY_LEFTMETA]);
    }

    #[test]
    fn hold_mode_starts_and_stops_cleanly() {
        let mut sm = HotkeyStateMachine::new(
            vec![Key::KEY_LEFTALT, Key::KEY_LEFTMETA],
            HotkeyMode::Hold,
        );
        assert_eq!(sm.on_key(Key::KEY_LEFTALT, 1), None);
        assert_eq!(sm.on_key(Key::KEY_LEFTMETA, 1), Some(HotkeyEvent::StartRecording));
        // Auto-repeat must not re-trigger
        assert_eq!(sm.on_key(Key::KEY_LEFTMETA, 2), None);
        assert_eq!(sm.on_key(Key::KEY_LEFTALT, 0), Some(HotkeyEvent::StopRecording));
        assert_eq!(sm.on_key(Key::KEY_LEFTMETA, 0), None);
    }

    #[test]
    fn toggle_mode_flips_on_each_full_chord() {
        let mut sm = HotkeyStateMachine::new(
            vec![Key::KEY_F8],
            HotkeyMode::Toggle,
        );
        assert_eq!(sm.on_key(Key::KEY_F8, 1), Some(HotkeyEvent::StartRecording));
        assert_eq!(sm.on_key(Key::KEY_F8, 0), None);
        assert_eq!(sm.on_key(Key::KEY_F8, 1), Some(HotkeyEvent::StopRecording));
        assert_eq!(sm.on_key(Key::KEY_F8, 0), None);
    }
}

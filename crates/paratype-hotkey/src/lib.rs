use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use evdev::{Device, InputEventKind, Key};
use serde::{Deserialize, Serialize};
use thiserror::Error;

fn default_tap_threshold_ms() -> u64 {
    350
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotkeyMode {
    #[default]
    Hold,
    Toggle,
    /// Short tap latches recording on/off; longer hold stops on release.
    Hybrid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingKind {
    Dictate,
    Rewrite,
    Repaste,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HotkeyBinding {
    pub keys: Vec<String>,
    pub mode: HotkeyMode,
    #[serde(default = "default_tap_threshold_ms")]
    pub tap_threshold_ms: u64,
}

impl Default for HotkeyBinding {
    fn default() -> Self {
        Self {
            keys: vec!["KEY_LEFTALT".to_string(), "KEY_LEFTMETA".to_string()],
            mode: HotkeyMode::Hold,
            tap_threshold_ms: default_tap_threshold_ms(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotkeyEvent {
    StartRecording,
    StopRecording,
    /// Toggle mode: the listener does not know whether a recording is running
    /// (the HUD or `paratype stop` may have ended it), so the app decides.
    ToggleRecording,
    StartRewrite,
    StopRewrite,
    ToggleRewrite,
    RepasteLast,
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
    tap_threshold: Duration,
    kind: BindingKind,
    pressed: HashSet<Key>,
    combo_active: bool,
    pressed_at: Option<Instant>,
    latched: bool,
}

impl HotkeyStateMachine {
    pub fn new(combo: Vec<Key>, mode: HotkeyMode) -> Self {
        Self::with_options(
            combo,
            mode,
            Duration::from_millis(default_tap_threshold_ms()),
            BindingKind::Dictate,
        )
    }

    pub fn with_options(
        combo: Vec<Key>,
        mode: HotkeyMode,
        tap_threshold: Duration,
        kind: BindingKind,
    ) -> Self {
        Self {
            combo,
            mode,
            tap_threshold,
            kind,
            pressed: HashSet::new(),
            combo_active: false,
            pressed_at: None,
            latched: false,
        }
    }

    fn start_event(&self) -> HotkeyEvent {
        match self.kind {
            BindingKind::Dictate => HotkeyEvent::StartRecording,
            BindingKind::Rewrite => HotkeyEvent::StartRewrite,
            BindingKind::Repaste => HotkeyEvent::RepasteLast,
        }
    }

    fn stop_event(&self) -> HotkeyEvent {
        match self.kind {
            BindingKind::Dictate => HotkeyEvent::StopRecording,
            BindingKind::Rewrite => HotkeyEvent::StopRewrite,
            BindingKind::Repaste => HotkeyEvent::RepasteLast,
        }
    }

    fn toggle_event(&self) -> HotkeyEvent {
        match self.kind {
            BindingKind::Dictate => HotkeyEvent::ToggleRecording,
            BindingKind::Rewrite => HotkeyEvent::ToggleRewrite,
            BindingKind::Repaste => HotkeyEvent::RepasteLast,
        }
    }

    /// Processes a raw evdev key value (`0 = release`, `1 = press`, `2 = repeat`).
    pub fn on_key(&mut self, key: Key, value: i32) -> Option<HotkeyEvent> {
        self.on_key_at(key, value, Instant::now())
    }

    /// Deterministic version of `on_key` accepting an explicit timestamp for tests.
    pub fn on_key_at(&mut self, key: Key, value: i32, now: Instant) -> Option<HotkeyEvent> {
        match value {
            1 => {
                self.pressed.insert(key);
            }
            0 => {
                self.pressed.remove(&key);
            }
            _ => return None,
        }

        let all_down =
            !self.combo.is_empty() && self.combo.iter().all(|k| self.pressed.contains(k));
        if self.kind == BindingKind::Repaste {
            if all_down && !self.combo_active {
                self.combo_active = true;
                return Some(HotkeyEvent::RepasteLast);
            } else if !all_down {
                self.combo_active = false;
            }
            return None;
        }
        match self.mode {
            HotkeyMode::Hold => {
                if all_down && !self.combo_active {
                    self.combo_active = true;
                    Some(self.start_event())
                } else if !all_down && self.combo_active {
                    self.combo_active = false;
                    Some(self.stop_event())
                } else {
                    None
                }
            }
            HotkeyMode::Toggle => {
                if all_down && !self.combo_active {
                    self.combo_active = true;
                    Some(self.toggle_event())
                } else if !all_down {
                    self.combo_active = false;
                    None
                } else {
                    None
                }
            }
            HotkeyMode::Hybrid => {
                if all_down && !self.combo_active {
                    self.combo_active = true;
                    if self.latched {
                        self.latched = false;
                        self.pressed_at = None;
                        Some(self.toggle_event())
                    } else {
                        self.pressed_at = Some(now);
                        Some(self.start_event())
                    }
                } else if !all_down && self.combo_active {
                    self.combo_active = false;
                    if let Some(down_at) = self.pressed_at.take() {
                        if now.saturating_duration_since(down_at) < self.tap_threshold {
                            self.latched = true;
                            None
                        } else {
                            Some(self.stop_event())
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        }
    }
}

/// Evaluates multiple chords on a shared evdev stream, preferring the longest
/// matching chord so e.g. `Alt+Shift+Super` never misfires `Alt+Super`.
pub struct MultiHotkeyStateMachine {
    slots: Vec<HotkeySlot>,
    pressed: HashSet<Key>,
    active_slot: Option<usize>,
}

struct HotkeySlot {
    combo: Vec<Key>,
    mode: HotkeyMode,
    tap_threshold: Duration,
    kind: BindingKind,
    pressed_at: Option<Instant>,
    latched: bool,
    swallow_release: bool,
}

impl HotkeySlot {
    fn start_event(&self) -> HotkeyEvent {
        match self.kind {
            BindingKind::Dictate => HotkeyEvent::StartRecording,
            BindingKind::Rewrite => HotkeyEvent::StartRewrite,
            BindingKind::Repaste => HotkeyEvent::RepasteLast,
        }
    }

    fn stop_event(&self) -> HotkeyEvent {
        match self.kind {
            BindingKind::Dictate => HotkeyEvent::StopRecording,
            BindingKind::Rewrite => HotkeyEvent::StopRewrite,
            BindingKind::Repaste => HotkeyEvent::RepasteLast,
        }
    }

    fn toggle_event(&self) -> HotkeyEvent {
        match self.kind {
            BindingKind::Dictate => HotkeyEvent::ToggleRecording,
            BindingKind::Rewrite => HotkeyEvent::ToggleRewrite,
            BindingKind::Repaste => HotkeyEvent::RepasteLast,
        }
    }
}

impl MultiHotkeyStateMachine {
    pub fn new(bindings: Vec<(BindingKind, Vec<Key>, HotkeyMode, Duration)>) -> Self {
        let mut slots: Vec<HotkeySlot> = bindings
            .into_iter()
            .filter(|(_, combo, _, _)| !combo.is_empty())
            .map(|(kind, combo, mode, tap_threshold)| HotkeySlot {
                combo,
                mode,
                tap_threshold,
                kind,
                pressed_at: None,
                latched: false,
                swallow_release: false,
            })
            .collect();
        // Longest chord first so supersets win on press.
        slots.sort_by_key(|a| std::cmp::Reverse(a.combo.len()));
        Self {
            slots,
            pressed: HashSet::new(),
            active_slot: None,
        }
    }

    pub fn on_key(&mut self, key: Key, value: i32) -> Option<HotkeyEvent> {
        self.on_key_at(key, value, Instant::now())
    }

    pub fn on_key_at(&mut self, key: Key, value: i32, now: Instant) -> Option<HotkeyEvent> {
        match value {
            1 => {
                self.pressed.insert(key);
            }
            0 => {
                self.pressed.remove(&key);
            }
            _ => return None,
        }

        // If a slot is currently active, watch for its chord breaking (or promotion to a longer chord).
        if let Some(active_idx) = self.active_slot {
            let active_all_down = self.slots[active_idx]
                .combo
                .iter()
                .all(|k| self.pressed.contains(k));
            if value == 1 && active_all_down {
                // Allow promoting from a shorter chord (e.g. Alt+Super held briefly) to a strict superset
                // (e.g. Alt+Shift+Super) only if the longer chord matches right now.
                if let Some(sup_idx) = self.slots.iter().position(|slot| {
                    let active = &self.slots[active_idx];
                    slot.kind != BindingKind::Repaste
                        && slot.combo.len() > active.combo.len()
                        && active.combo.iter().all(|k| slot.combo.contains(k))
                        && slot.combo.iter().all(|k| self.pressed.contains(k))
                }) {
                    let prev = &mut self.slots[active_idx];
                    prev.pressed_at = None;
                    prev.swallow_release = false;
                    let slot = &mut self.slots[sup_idx];
                    self.active_slot = Some(sup_idx);
                    return Some(Self::activate_slot(slot, now));
                }
                return None;
            }
            if !active_all_down {
                let active_combo = self.slots[active_idx].combo.clone();
                let slot = &mut self.slots[active_idx];
                self.active_slot = None;
                let event = Self::deactivate_slot(slot, now);
                // Mark shorter subset chords as swallowed until their keys release so
                // lifting Shift before Alt+Super doesn't trigger Dictate.
                for (idx, other) in self.slots.iter_mut().enumerate() {
                    if idx != active_idx
                        && !other.combo.is_empty()
                        && other.combo.len() < active_combo.len()
                        && other.combo.iter().all(|k| active_combo.contains(k))
                        && other.combo.iter().all(|k| self.pressed.contains(k))
                    {
                        other.swallow_release = true;
                    }
                }
                return event;
            }
            return None;
        }

        // Clear swallow flags once a chord is no longer fully pressed.
        for slot in &mut self.slots {
            if slot.swallow_release && !slot.combo.iter().all(|k| self.pressed.contains(k)) {
                slot.swallow_release = false;
            }
        }

        if value == 1 {
            if let Some(idx) = self.slots.iter().position(|slot| {
                !slot.swallow_release && slot.combo.iter().all(|k| self.pressed.contains(k))
            }) {
                self.active_slot = Some(idx);
                return Some(Self::activate_slot(&mut self.slots[idx], now));
            }
        }
        None
    }

    fn activate_slot(slot: &mut HotkeySlot, now: Instant) -> HotkeyEvent {
        if slot.kind == BindingKind::Repaste {
            return HotkeyEvent::RepasteLast;
        }
        match slot.mode {
            HotkeyMode::Hold => slot.start_event(),
            HotkeyMode::Toggle => slot.toggle_event(),
            HotkeyMode::Hybrid => {
                if slot.latched {
                    slot.latched = false;
                    slot.pressed_at = None;
                    slot.toggle_event()
                } else {
                    slot.pressed_at = Some(now);
                    slot.start_event()
                }
            }
        }
    }

    fn deactivate_slot(slot: &mut HotkeySlot, now: Instant) -> Option<HotkeyEvent> {
        if slot.kind == BindingKind::Repaste {
            return None;
        }
        match slot.mode {
            HotkeyMode::Hold => Some(slot.stop_event()),
            HotkeyMode::Toggle => None,
            HotkeyMode::Hybrid => {
                if let Some(down_at) = slot.pressed_at.take() {
                    if now.saturating_duration_since(down_at) < slot.tap_threshold {
                        slot.latched = true;
                        None
                    } else {
                        Some(slot.stop_event())
                    }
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
    spawn_multi_listener(vec![(BindingKind::Dictate, binding.clone())], tx)
}

pub fn spawn_multi_listener(
    bindings: Vec<(BindingKind, HotkeyBinding)>,
    tx: Sender<HotkeyEvent>,
) -> Result<HotkeyHandle, HotkeyError> {
    let mut resolved = Vec::new();
    for (kind, binding) in bindings {
        if binding.keys.is_empty() {
            if kind == BindingKind::Dictate {
                return Err(HotkeyError::EmptyBinding);
            }
            continue;
        }
        let combo = resolve_keys(&binding)?;
        resolved.push((
            kind,
            combo,
            binding.mode,
            Duration::from_millis(binding.tap_threshold_ms.max(80)),
        ));
    }
    if resolved.is_empty() {
        return Err(HotkeyError::EmptyBinding);
    }

    let keyboards: Vec<_> = evdev::enumerate()
        .filter(|(_, dev)| is_keyboard_device(dev))
        .collect();
    if keyboards.is_empty() {
        return Err(HotkeyError::NoReadableKeyboards);
    }

    let stop_flag = Arc::new(AtomicBool::new(false));
    let machine = Arc::new(Mutex::new(MultiHotkeyStateMachine::new(resolved)));
    let open_paths = Arc::new(Mutex::new(HashSet::new()));

    let stop = Arc::clone(&stop_flag);
    // Rescans so keyboards plugged in or reconnected later (Bluetooth, resume
    // from suspend) keep working.
    let supervisor = thread::spawn(move || {
        let mut pending = keyboards;
        while !stop.load(Ordering::Acquire) {
            for (path, dev) in pending.drain(..) {
                let is_new = open_paths
                    .lock()
                    .is_ok_and(|mut set| set.insert(path.clone()));
                if is_new {
                    spawn_reader(
                        path,
                        dev,
                        Arc::clone(&stop),
                        Arc::clone(&machine),
                        tx.clone(),
                        Arc::clone(&open_paths),
                    );
                }
            }
            for _ in 0..20 {
                if stop.load(Ordering::Acquire) {
                    return;
                }
                thread::sleep(Duration::from_millis(100));
            }
            pending = evdev::enumerate()
                .filter(|(path, dev)| {
                    is_keyboard_device(dev)
                        && open_paths.lock().is_ok_and(|set| !set.contains(path))
                })
                .collect();
        }
    });

    Ok(HotkeyHandle {
        stop_flag,
        threads: vec![supervisor],
    })
}

fn spawn_reader(
    path: PathBuf,
    mut dev: Device,
    stop: Arc<AtomicBool>,
    machine: Arc<Mutex<MultiHotkeyStateMachine>>,
    tx: Sender<HotkeyEvent>,
    open_paths: Arc<Mutex<HashSet<PathBuf>>>,
) {
    thread::spawn(move || {
        let _ = set_nonblocking(&dev);
        let mut held = HashSet::new();
        let feed = |key: Key, value: i32| {
            if let Ok(mut guard) = machine.lock() {
                if let Some(event) = guard.on_key(key, value) {
                    let _ = tx.send(event);
                }
            }
        };
        while !stop.load(Ordering::Acquire) {
            match dev.fetch_events() {
                Ok(events) => {
                    for ev in events {
                        if let InputEventKind::Key(key) = ev.kind() {
                            match ev.value() {
                                1 => held.insert(key),
                                0 => held.remove(&key),
                                _ => false,
                            };
                            feed(key, ev.value());
                        }
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(12));
                }
                Err(_) => break,
            }
        }
        // A keyboard that vanishes mid-chord must not leave keys stuck down.
        for key in held {
            feed(key, 0);
        }
        if let Ok(mut set) = open_paths.lock() {
            set.remove(&path);
        }
    });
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
        let mut sm =
            HotkeyStateMachine::new(vec![Key::KEY_LEFTALT, Key::KEY_LEFTMETA], HotkeyMode::Hold);
        assert_eq!(sm.on_key(Key::KEY_LEFTALT, 1), None);
        assert_eq!(
            sm.on_key(Key::KEY_LEFTMETA, 1),
            Some(HotkeyEvent::StartRecording)
        );
        // Auto-repeat must not re-trigger
        assert_eq!(sm.on_key(Key::KEY_LEFTMETA, 2), None);
        assert_eq!(
            sm.on_key(Key::KEY_LEFTALT, 0),
            Some(HotkeyEvent::StopRecording)
        );
        assert_eq!(sm.on_key(Key::KEY_LEFTMETA, 0), None);
    }

    #[test]
    fn toggle_mode_leaves_start_or_stop_to_the_app() {
        let mut sm = HotkeyStateMachine::new(vec![Key::KEY_F8], HotkeyMode::Toggle);
        // Every press is the same request, so a recording stopped elsewhere cannot
        // leave the chord one step behind.
        assert_eq!(
            sm.on_key(Key::KEY_F8, 1),
            Some(HotkeyEvent::ToggleRecording)
        );
        assert_eq!(sm.on_key(Key::KEY_F8, 0), None);
        assert_eq!(
            sm.on_key(Key::KEY_F8, 1),
            Some(HotkeyEvent::ToggleRecording)
        );
        assert_eq!(sm.on_key(Key::KEY_F8, 0), None);
    }

    #[test]
    fn hybrid_mode_latches_on_short_tap_and_stops_on_long_hold() {
        let t0 = Instant::now();
        let mut sm = HotkeyStateMachine::with_options(
            vec![Key::KEY_LEFTALT, Key::KEY_LEFTMETA],
            HotkeyMode::Hybrid,
            Duration::from_millis(350),
            BindingKind::Dictate,
        );
        // Short tap -> latches open
        assert_eq!(sm.on_key_at(Key::KEY_LEFTALT, 1, t0), None);
        assert_eq!(
            sm.on_key_at(Key::KEY_LEFTMETA, 1, t0),
            Some(HotkeyEvent::StartRecording)
        );
        assert_eq!(
            sm.on_key_at(Key::KEY_LEFTMETA, 0, t0 + Duration::from_millis(120)),
            None
        );
        assert_eq!(
            sm.on_key_at(Key::KEY_LEFTALT, 0, t0 + Duration::from_millis(140)),
            None
        );
        // Second tap -> emits ToggleRecording to stop cleanly even if HUD changed state
        assert_eq!(
            sm.on_key_at(Key::KEY_LEFTALT, 1, t0 + Duration::from_millis(500)),
            None
        );
        assert_eq!(
            sm.on_key_at(Key::KEY_LEFTMETA, 1, t0 + Duration::from_millis(500)),
            Some(HotkeyEvent::ToggleRecording)
        );
        assert_eq!(
            sm.on_key_at(Key::KEY_LEFTALT, 0, t0 + Duration::from_millis(550)),
            None
        );
        assert_eq!(
            sm.on_key_at(Key::KEY_LEFTMETA, 0, t0 + Duration::from_millis(550)),
            None
        );

        // Long hold -> stops on release
        let t1 = t0 + Duration::from_secs(2);
        assert_eq!(sm.on_key_at(Key::KEY_LEFTALT, 1, t1), None);
        assert_eq!(
            sm.on_key_at(Key::KEY_LEFTMETA, 1, t1),
            Some(HotkeyEvent::StartRecording)
        );
        assert_eq!(
            sm.on_key_at(Key::KEY_LEFTALT, 0, t1 + Duration::from_millis(500)),
            Some(HotkeyEvent::StopRecording)
        );
    }

    #[test]
    fn multi_listener_disambiguates_rewrite_superset_chord() {
        let t0 = Instant::now();
        let mut mm = MultiHotkeyStateMachine::new(vec![
            (
                BindingKind::Dictate,
                vec![Key::KEY_LEFTALT, Key::KEY_LEFTMETA],
                HotkeyMode::Hold,
                Duration::from_millis(350),
            ),
            (
                BindingKind::Rewrite,
                vec![Key::KEY_LEFTALT, Key::KEY_LEFTSHIFT, Key::KEY_LEFTMETA],
                HotkeyMode::Hold,
                Duration::from_millis(350),
            ),
        ]);
        // Press Alt, Shift, Super -> only Rewrite fires
        assert_eq!(mm.on_key_at(Key::KEY_LEFTALT, 1, t0), None);
        assert_eq!(mm.on_key_at(Key::KEY_LEFTSHIFT, 1, t0), None);
        assert_eq!(
            mm.on_key_at(Key::KEY_LEFTMETA, 1, t0),
            Some(HotkeyEvent::StartRewrite)
        );
        // Releasing Shift first must NOT misfire Dictate
        assert_eq!(
            mm.on_key_at(Key::KEY_LEFTSHIFT, 0, t0 + Duration::from_millis(500)),
            Some(HotkeyEvent::StopRewrite)
        );
        assert_eq!(
            mm.on_key_at(Key::KEY_LEFTALT, 0, t0 + Duration::from_millis(520)),
            None
        );
        assert_eq!(
            mm.on_key_at(Key::KEY_LEFTMETA, 0, t0 + Duration::from_millis(520)),
            None
        );
        // Now plain Alt+Super triggers Dictate normally
        assert_eq!(
            mm.on_key_at(Key::KEY_LEFTALT, 1, t0 + Duration::from_secs(1)),
            None
        );
        assert_eq!(
            mm.on_key_at(Key::KEY_LEFTMETA, 1, t0 + Duration::from_secs(1)),
            Some(HotkeyEvent::StartRecording)
        );
        assert_eq!(
            mm.on_key_at(Key::KEY_LEFTMETA, 0, t0 + Duration::from_secs(2)),
            Some(HotkeyEvent::StopRecording)
        );
    }

    #[test]
    fn multi_listener_supports_one_shot_repaste_chord() {
        let t0 = Instant::now();
        let mut mm = MultiHotkeyStateMachine::new(vec![
            (
                BindingKind::Dictate,
                vec![Key::KEY_LEFTALT, Key::KEY_LEFTMETA],
                HotkeyMode::Hold,
                Duration::from_millis(350),
            ),
            (
                BindingKind::Rewrite,
                vec![Key::KEY_LEFTALT, Key::KEY_LEFTSHIFT, Key::KEY_LEFTMETA],
                HotkeyMode::Hold,
                Duration::from_millis(350),
            ),
            (
                BindingKind::Repaste,
                vec![Key::KEY_LEFTCTRL, Key::KEY_LEFTALT, Key::KEY_V],
                HotkeyMode::Hold,
                Duration::from_millis(350),
            ),
        ]);
        assert_eq!(mm.on_key_at(Key::KEY_LEFTCTRL, 1, t0), None);
        assert_eq!(mm.on_key_at(Key::KEY_LEFTALT, 1, t0), None);
        assert_eq!(
            mm.on_key_at(Key::KEY_V, 1, t0),
            Some(HotkeyEvent::RepasteLast)
        );
        // Auto-repeat & release must not fire again
        assert_eq!(mm.on_key_at(Key::KEY_V, 2, t0), None);
        assert_eq!(
            mm.on_key_at(Key::KEY_V, 0, t0 + Duration::from_millis(600)),
            None
        );
        assert_eq!(
            mm.on_key_at(Key::KEY_LEFTALT, 0, t0 + Duration::from_millis(610)),
            None
        );
        assert_eq!(
            mm.on_key_at(Key::KEY_LEFTCTRL, 0, t0 + Duration::from_millis(620)),
            None
        );
    }

    #[test]
    fn non_superset_repaste_chord_does_not_steal_active_dictation() {
        let t0 = Instant::now();
        let mut mm = MultiHotkeyStateMachine::new(vec![
            (
                BindingKind::Dictate,
                vec![Key::KEY_LEFTALT, Key::KEY_LEFTMETA],
                HotkeyMode::Hold,
                Duration::from_millis(350),
            ),
            (
                BindingKind::Repaste,
                vec![Key::KEY_LEFTCTRL, Key::KEY_LEFTALT, Key::KEY_V],
                HotkeyMode::Hold,
                Duration::from_millis(350),
            ),
        ]);
        assert_eq!(mm.on_key_at(Key::KEY_LEFTALT, 1, t0), None);
        assert_eq!(
            mm.on_key_at(Key::KEY_LEFTMETA, 1, t0),
            Some(HotkeyEvent::StartRecording)
        );
        // Pressing Ctrl+V while Alt+Super is held must not promote to Repaste or swallow StopRecording.
        assert_eq!(mm.on_key_at(Key::KEY_LEFTCTRL, 1, t0), None);
        assert_eq!(mm.on_key_at(Key::KEY_V, 1, t0), None);
        assert_eq!(
            mm.on_key_at(Key::KEY_V, 0, t0 + Duration::from_millis(100)),
            None
        );
        assert_eq!(
            mm.on_key_at(Key::KEY_LEFTMETA, 0, t0 + Duration::from_millis(200)),
            Some(HotkeyEvent::StopRecording)
        );
    }
}

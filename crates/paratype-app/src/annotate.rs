//! Voice + Screen + Ink annotation bundles (`.ptnote`).
//!
//! Captures a read-only screenshot (via `spectacle`, `grim`, `gnome-screenshot`,
//! `scrot`, or `import`), lets the user draw vector strokes while speaking, and
//! publishes an atomic directory package under `~/.local/share/paratype/annotations/`
//! (`0o700` dir, `0o600` files) with `annotation.json` written last via rename.

use std::cell::{Cell, RefCell};
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::rc::Rc;
use std::sync::mpsc;
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use gtk4::gdk::Key;
use gtk4::prelude::*;
use gtk4::{
    Application, Box as GtkBox, Button, DrawingArea, EventControllerKey, GestureDrag, Label,
    Orientation, Window,
};
use paratype_audio::AudioRecorder;
use paratype_inject::{
    active_window, copy_to_clipboard, displayable, encode_wav_pcm16, ActiveWindow,
};
use serde::{Deserialize, Serialize};

use crate::history;
use crate::local_api::generate_random_token;
use crate::pill::{PillPhase, PillWidgets};
use crate::pipeline::recognise;
use crate::RuntimeState;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureMode {
    Screen,
    Window,
    Region,
}

impl CaptureMode {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "window" => Self::Window,
            "region" | "area" => Self::Region,
            _ => Self::Screen,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InkPoint {
    /// Normalized `[0.0, 1.0]` X coordinate relative to capture width.
    pub x: f64,
    /// Normalized `[0.0, 1.0]` Y coordinate relative to capture height.
    pub y: f64,
    pub t_secs: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InkStroke {
    pub color: String,
    pub width: f64,
    pub points: Vec<InkPoint>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnnotationManifest {
    #[serde(default)]
    pub format_version: u32,
    pub id: String,
    #[serde(default)]
    pub created_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_window: Option<ActiveWindow>,
    #[serde(default)]
    pub duration_secs: f32,
    #[serde(default)]
    pub transcript: String,
    #[serde(default)]
    pub strokes: Vec<InkStroke>,
    #[serde(default)]
    pub clean_frame: String,
    #[serde(default)]
    pub annotated_frame: String,
    #[serde(default)]
    pub audio_file: String,
    #[serde(default)]
    pub summary_file: String,
}

pub fn dir() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from(".local/share"))
        .join("paratype/annotations")
}

/// Returns normalized `[0.0, 1.0]` bounding box `(min_x, min_y, max_x, max_y)` for a stroke.
pub fn stroke_bbox(stroke: &InkStroke) -> Option<(f64, f64, f64, f64)> {
    let first = stroke.points.first()?;
    let (mut min_x, mut max_x) = (first.x, first.x);
    let (mut min_y, mut max_y) = (first.y, first.y);
    for pt in &stroke.points[1..] {
        min_x = min_x.min(pt.x);
        max_x = max_x.max(pt.x);
        min_y = min_y.min(pt.y);
        max_y = max_y.max(pt.y);
    }
    Some((
        min_x.clamp(0.0, 1.0),
        min_y.clamp(0.0, 1.0),
        max_x.clamp(0.0, 1.0),
        max_y.clamp(0.0, 1.0),
    ))
}

pub fn is_safe_bundle_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

pub fn is_safe_bundle_rel_path(path: &str) -> bool {
    if path.is_empty() {
        return false;
    }
    let p = Path::new(path);
    if p.is_absolute() {
        return false;
    }
    let mut saw_normal = false;
    for comp in p.components() {
        match comp {
            Component::Normal(_) => saw_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    saw_normal
}

pub fn format_annotation_summary(manifest: &AnnotationManifest) -> String {
    let mut out = format!("# Annotation `{}`\n\n", displayable(&manifest.id));
    out.push_str(&format!(
        "- **Created:** {}\n- **Duration:** {:.1} s\n",
        history::format_timestamp_short(manifest.created_ms),
        manifest.duration_secs
    ));
    if let Some(win) = &manifest.target_window {
        out.push_str(&format!(
            "- **Window:** `{}` — {}\n",
            displayable(&win.app_id),
            displayable(win.title.trim())
        ));
    }
    out.push_str(&format!(
        "- **Files:** `{}` · `{}` · `{}`\n\n",
        manifest.annotated_frame, manifest.clean_frame, manifest.audio_file
    ));
    out.push_str("## Transcript\n\n");
    if manifest.transcript.trim().is_empty() {
        out.push_str("_No speech captured._\n\n");
    } else {
        out.push_str(manifest.transcript.trim());
        out.push_str("\n\n");
    }
    if !manifest.strokes.is_empty() {
        out.push_str("## Marked Regions (normalized 0..1)\n\n");
        for (idx, stroke) in manifest.strokes.iter().enumerate() {
            if let Some((x0, y0, x1, y1)) = stroke_bbox(stroke) {
                out.push_str(&format!(
                    "- Mark {} (`{}`): `({x0:.2}, {y0:.2}) → ({x1:.2}, {y1:.2})`\n",
                    idx + 1,
                    stroke.color
                ));
            }
        }
    }
    out
}

fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)?
        .write_all(bytes)
}

/// Writes a `.ptnote` bundle atomically by publishing `annotation.json` last via rename.
pub fn write_bundle(
    base_dir: &Path,
    manifest: &AnnotationManifest,
    clean_png: &[u8],
    annotated_png: &[u8],
    wav_bytes: &[u8],
) -> std::io::Result<PathBuf> {
    if !is_safe_bundle_id(&manifest.id) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "invalid annotation bundle id",
        ));
    }
    for rel in [
        &manifest.clean_frame,
        &manifest.annotated_frame,
        &manifest.audio_file,
        &manifest.summary_file,
    ] {
        if !is_safe_bundle_rel_path(rel) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("unsafe bundle path: {rel}"),
            ));
        }
    }
    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(base_dir)?;
    let _ = fs::set_permissions(base_dir, fs::Permissions::from_mode(0o700));
    let bundle_dir = base_dir.join(format!("{}.ptnote", manifest.id));
    let frames_dir = bundle_dir.join("frames");
    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&frames_dir)?;
    let _ = fs::set_permissions(&bundle_dir, fs::Permissions::from_mode(0o700));
    let _ = fs::set_permissions(&frames_dir, fs::Permissions::from_mode(0o700));

    write_private(&bundle_dir.join(&manifest.clean_frame), clean_png)?;
    write_private(&bundle_dir.join(&manifest.annotated_frame), annotated_png)?;
    write_private(&bundle_dir.join(&manifest.audio_file), wav_bytes)?;
    write_private(
        &bundle_dir.join(&manifest.summary_file),
        format_annotation_summary(manifest).as_bytes(),
    )?;

    let manifest_bytes = serde_json::to_vec_pretty(manifest).map_err(std::io::Error::other)?;
    let temp = bundle_dir.join("annotation.json.tmp");
    let final_manifest = bundle_dir.join("annotation.json");
    let res = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&temp)
        .and_then(|mut f| {
            f.write_all(&manifest_bytes)?;
            f.sync_all()
        })
        .and_then(|()| fs::rename(&temp, &final_manifest));
    if let Err(err) = res {
        let _ = fs::remove_file(&temp);
        return Err(err);
    }
    Ok(bundle_dir)
}

/// Lists completed `.ptnote` bundles newest-first (ignoring incomplete dirs without `annotation.json`).
pub fn list_bundles(base_dir: &Path, limit: usize) -> Vec<(PathBuf, AnnotationManifest)> {
    let Ok(entries) = fs::read_dir(base_dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let bundle = entry.path();
        if bundle.extension().and_then(|s| s.to_str()) != Some("ptnote") || !bundle.is_dir() {
            continue;
        }
        let manifest_path = bundle.join("annotation.json");
        let Ok(raw) = fs::read(&manifest_path) else {
            continue;
        };
        if let Ok(manifest) = serde_json::from_slice::<AnnotationManifest>(&raw) {
            out.push((bundle, manifest));
        }
    }
    out.sort_by_key(|(_, m)| std::cmp::Reverse(m.created_ms));
    out.truncate(limit);
    out
}

fn command_exists(bin: &str) -> bool {
    std::env::var_os("PATH")
        .is_some_and(|p| std::env::split_paths(&p).any(|d| d.join(bin).is_file()))
}

pub fn capture_screenshot(mode: CaptureMode, out_png: &Path) -> Result<(), String> {
    let out_str = out_png.to_string_lossy().into_owned();
    let run = |bin: &str, args: &[&str]| -> Result<(), String> {
        let status = Command::new(bin)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map_err(|e| format!("{bin}: {e}"))?;
        if status.success() && out_png.is_file() {
            Ok(())
        } else {
            Err(format!("{bin} exited with {status}"))
        }
    };

    if command_exists("spectacle") {
        let mode_flag = match mode {
            CaptureMode::Screen => "-f",
            CaptureMode::Window => "-a",
            CaptureMode::Region => "-r",
        };
        if run("spectacle", &["-b", "-n", mode_flag, "-o", &out_str]).is_ok() {
            return Ok(());
        }
    }
    if command_exists("grim") {
        if mode == CaptureMode::Region && command_exists("slurp") {
            let geom = Command::new("slurp")
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_default();
            if !geom.is_empty() && run("grim", &["-g", &geom, &out_str]).is_ok() {
                return Ok(());
            }
        }
        if run("grim", &[&out_str]).is_ok() {
            return Ok(());
        }
    }
    if command_exists("gnome-screenshot") {
        let args: Vec<&str> = match mode {
            CaptureMode::Window => vec!["-w", "-f", &out_str],
            CaptureMode::Region => vec!["-a", "-f", &out_str],
            CaptureMode::Screen => vec!["-f", &out_str],
        };
        if run("gnome-screenshot", &args).is_ok() {
            return Ok(());
        }
    }
    if command_exists("scrot") {
        let args: Vec<&str> = match mode {
            CaptureMode::Window => vec!["-u", &out_str],
            CaptureMode::Region => vec!["-s", &out_str],
            CaptureMode::Screen => vec![&out_str],
        };
        if run("scrot", &args).is_ok() {
            return Ok(());
        }
    }
    Err(
        "no screenshot tool succeeded (install spectacle, grim, gnome-screenshot, or scrot)"
            .to_string(),
    )
}

fn parse_hex_rgb(hex: &str) -> (f64, f64, f64) {
    let h = hex.trim_start_matches('#');
    if h.len() != 6 {
        return (0.94, 0.27, 0.27);
    }
    let r = u8::from_str_radix(&h[0..2], 16).unwrap_or(240) as f64 / 255.0;
    let g = u8::from_str_radix(&h[2..4], 16).unwrap_or(68) as f64 / 255.0;
    let b = u8::from_str_radix(&h[4..6], 16).unwrap_or(68) as f64 / 255.0;
    (r, g, b)
}

fn draw_strokes(cr: &gtk4::cairo::Context, strokes: &[InkStroke], width: f64, height: f64) {
    cr.set_line_cap(gtk4::cairo::LineCap::Round);
    cr.set_line_join(gtk4::cairo::LineJoin::Round);
    for stroke in strokes {
        let Some(first) = stroke.points.first() else {
            continue;
        };
        let (r, g, b) = parse_hex_rgb(&stroke.color);
        cr.set_source_rgba(r, g, b, 0.92);
        cr.set_line_width(stroke.width.max(1.5));
        cr.move_to(first.x * width, first.y * height);
        for pt in &stroke.points[1..] {
            cr.line_to(pt.x * width, pt.y * height);
        }
        let _ = cr.stroke();
    }
}

fn render_annotated_png(clean_png_path: &Path, strokes: &[InkStroke]) -> Result<Vec<u8>, String> {
    let clean_bytes = fs::read(clean_png_path).map_err(|e| e.to_string())?;
    if strokes.is_empty() {
        return Ok(clean_bytes);
    }
    let pixbuf = gtk4::gdk_pixbuf::Pixbuf::from_file(clean_png_path)
        .map_err(|e| format!("pixbuf load png: {e}"))?;
    let w = pixbuf.width();
    let h = pixbuf.height();
    let mut surface = gtk4::cairo::ImageSurface::create(gtk4::cairo::Format::ARgb32, w, h)
        .map_err(|e| format!("cairo surface: {e}"))?;
    {
        let cr = gtk4::cairo::Context::new(&surface).map_err(|e| e.to_string())?;
        cr.set_source_pixbuf(&pixbuf, 0.0, 0.0);
        let _ = cr.paint();
        draw_strokes(&cr, strokes, w as f64, h as f64);
    }
    let stride = surface.stride() as usize;
    let data = surface
        .data()
        .map_err(|e| format!("cairo surface data: {e}"))?;
    let mut rgba = Vec::with_capacity((w as usize) * (h as usize) * 4);
    for y in 0..h as usize {
        let row = &data[y * stride..y * stride + (w as usize) * 4];
        for px in row.as_chunks::<4>().0 {
            // Cairo ARgb32 on little-endian is BGRA premultiplied.
            let (b, g, r, a) = (px[0], px[1], px[2], px[3]);
            if a == 0 || a == 255 {
                rgba.extend_from_slice(&[r, g, b, a]);
            } else {
                let un = |c: u8| ((u16::from(c) * 255) / u16::from(a)).min(255) as u8;
                rgba.extend_from_slice(&[un(r), un(g), un(b), a]);
            }
        }
    }
    let out_pb = gtk4::gdk_pixbuf::Pixbuf::from_bytes(
        &gtk4::glib::Bytes::from_owned(rgba),
        gtk4::gdk_pixbuf::Colorspace::Rgb,
        true,
        8,
        w,
        h,
        w * 4,
    );
    out_pb
        .save_to_bufferv("png", &[])
        .map_err(|e| format!("pixbuf save png: {e}"))
}

pub(crate) fn show_annotate_overlay(
    app: &Application,
    state: Rc<RefCell<RuntimeState>>,
    mode: CaptureMode,
    pill_holder: Rc<RefCell<Option<Rc<PillWidgets>>>>,
) {
    let target_window = active_window();
    let created_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    let suffix = match generate_random_token(4) {
        Ok(tok) => tok,
        Err(err) => {
            if let Some(p) = pill_holder.borrow().as_ref() {
                p.set_state(PillPhase::Error, &format!("✕ Annotate: {err}"), "entropy");
            }
            return;
        }
    };
    let id = format!("{created_ms}-{suffix}");
    let tmp_dir = dir().join(".tmp");
    if let Err(err) = DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&tmp_dir)
    {
        if let Some(p) = pill_holder.borrow().as_ref() {
            p.set_state(PillPhase::Error, &format!("✕ Annotate: {err}"), "tmpdir");
        }
        return;
    }
    let _ = fs::set_permissions(&tmp_dir, fs::Permissions::from_mode(0o700));
    let temp_png = tmp_dir.join(format!("paratype-ann-{id}.png"));

    if let Err(err) = capture_screenshot(mode, &temp_png) {
        if let Some(p) = pill_holder.borrow().as_ref() {
            p.set_state(PillPhase::Error, &format!("✕ Annotate: {err}"), "capture");
        }
        return;
    }

    let pixbuf = match gtk4::gdk_pixbuf::Pixbuf::from_file(&temp_png) {
        Ok(pb) => pb,
        Err(_) => {
            let _ = fs::remove_file(&temp_png);
            if let Some(p) = pill_holder.borrow().as_ref() {
                p.set_state(
                    PillPhase::Error,
                    "✕ Annotate: could not load captured PNG",
                    "png",
                );
            }
            return;
        }
    };

    let preferred = {
        let st = state.borrow();
        (!st.cfg.audio_device.is_empty()).then(|| st.cfg.audio_device.clone())
    };
    let recorder = Rc::new(RefCell::new(
        AudioRecorder::start(preferred.as_deref()).ok(),
    ));
    let started = Instant::now();

    let win = Window::builder()
        .application(app)
        .title("Paratype Annotate — Draw & speak (Enter to save, Esc to cancel)")
        .default_width(1100)
        .default_height(700)
        .build();
    win.add_css_class("paratype-settings");

    let root = GtkBox::new(Orientation::Vertical, 8);
    let toolbar = GtkBox::new(Orientation::Horizontal, 8);
    toolbar.set_margin_top(8);
    toolbar.set_margin_start(10);
    toolbar.set_margin_end(10);

    let status_lbl = Label::new(Some(if recorder.borrow().is_some() {
        "● Recording voice — drag to draw, Enter to save, Esc to cancel"
    } else {
        "Mic unavailable — drag to draw, Enter to save, Esc to cancel"
    }));
    status_lbl.set_hexpand(true);
    status_lbl.set_halign(gtk4::Align::Start);

    let active_color = Rc::new(RefCell::new("#ef4444".to_string()));
    for (label, hex) in [
        ("Red", "#ef4444"),
        ("Amber", "#f59e0b"),
        ("Cyan", "#06b6d4"),
    ] {
        let btn = Button::with_label(label);
        btn.add_css_class("paratype-icon-btn");
        let ac = Rc::clone(&active_color);
        let h = hex.to_string();
        btn.connect_clicked(move |_| *ac.borrow_mut() = h.clone());
        toolbar.append(&btn);
    }

    let undo_btn = Button::with_label("Undo");
    undo_btn.add_css_class("paratype-icon-btn");
    let clear_btn = Button::with_label("Clear");
    clear_btn.add_css_class("paratype-icon-btn");
    let cancel_btn = Button::with_label("Cancel (Esc)");
    cancel_btn.add_css_class("paratype-icon-btn");
    let finish_btn = Button::with_label("Finish & Save (Enter)");
    finish_btn.add_css_class("suggested-action");

    toolbar.insert_child_after(&status_lbl, None::<&gtk4::Widget>);
    toolbar.append(&undo_btn);
    toolbar.append(&clear_btn);
    toolbar.append(&cancel_btn);
    toolbar.append(&finish_btn);

    let area = DrawingArea::builder().hexpand(true).vexpand(true).build();
    let strokes: Rc<RefCell<Vec<InkStroke>>> = Rc::new(RefCell::new(Vec::new()));
    let surf_w = pixbuf.width().max(1) as f64;
    let surf_h = pixbuf.height().max(1) as f64;

    {
        let strokes_draw = Rc::clone(&strokes);
        let pb_draw = pixbuf.clone();
        area.set_draw_func(move |_, cr, w, h| {
            let sx = w as f64 / surf_w;
            let sy = h as f64 / surf_h;
            let scale = sx.min(sy);
            let ox = (w as f64 - surf_w * scale) * 0.5;
            let oy = (h as f64 - surf_h * scale) * 0.5;
            cr.translate(ox, oy);
            cr.scale(scale, scale);
            cr.set_source_pixbuf(&pb_draw, 0.0, 0.0);
            let _ = cr.paint();
            draw_strokes(cr, &strokes_draw.borrow(), surf_w, surf_h);
        });
    }

    let drag = GestureDrag::new();
    let drag_start = Rc::new(RefCell::new((0.0f64, 0.0f64)));
    {
        let strokes_d = Rc::clone(&strokes);
        let ds = Rc::clone(&drag_start);
        let ac = Rc::clone(&active_color);
        let area_d = area.clone();
        drag.connect_drag_begin(move |_, x, y| {
            *ds.borrow_mut() = (x, y);
            let w = area_d.width().max(1) as f64;
            let h = area_d.height().max(1) as f64;
            let scale = (w / surf_w).min(h / surf_h);
            let ox = (w - surf_w * scale) * 0.5;
            let oy = (h - surf_h * scale) * 0.5;
            let nx = ((x - ox) / (surf_w * scale)).clamp(0.0, 1.0);
            let ny = ((y - oy) / (surf_h * scale)).clamp(0.0, 1.0);
            strokes_d.borrow_mut().push(InkStroke {
                color: ac.borrow().clone(),
                width: (surf_w / 320.0).max(3.0),
                points: vec![InkPoint {
                    x: nx,
                    y: ny,
                    t_secs: started.elapsed().as_secs_f32(),
                }],
            });
            area_d.queue_draw();
        });
    }
    {
        let strokes_d = Rc::clone(&strokes);
        let ds = Rc::clone(&drag_start);
        let area_d = area.clone();
        drag.connect_drag_update(move |_, dx, dy| {
            let (sx0, sy0) = *ds.borrow();
            let (x, y) = (sx0 + dx, sy0 + dy);
            let w = area_d.width().max(1) as f64;
            let h = area_d.height().max(1) as f64;
            let scale = (w / surf_w).min(h / surf_h);
            let ox = (w - surf_w * scale) * 0.5;
            let oy = (h - surf_h * scale) * 0.5;
            let nx = ((x - ox) / (surf_w * scale)).clamp(0.0, 1.0);
            let ny = ((y - oy) / (surf_h * scale)).clamp(0.0, 1.0);
            if let Some(last) = strokes_d.borrow_mut().last_mut() {
                last.points.push(InkPoint {
                    x: nx,
                    y: ny,
                    t_secs: started.elapsed().as_secs_f32(),
                });
            }
            area_d.queue_draw();
        });
    }
    area.add_controller(drag);

    {
        let s = Rc::clone(&strokes);
        let a = area.clone();
        undo_btn.connect_clicked(move |_| {
            s.borrow_mut().pop();
            a.queue_draw();
        });
    }
    {
        let s = Rc::clone(&strokes);
        let a = area.clone();
        clear_btn.connect_clicked(move |_| {
            s.borrow_mut().clear();
            a.queue_draw();
        });
    }

    let cleaned_up = Rc::new(Cell::new(false));
    let do_cancel: Rc<dyn Fn()> = {
        let rec = Rc::clone(&recorder);
        let win_w = win.downgrade();
        let tp = temp_png.clone();
        let done = Rc::clone(&cleaned_up);
        Rc::new(move || {
            if done.replace(true) {
                return;
            }
            if let Some(r) = rec.borrow_mut().take() {
                let _ = r.stop();
            }
            let _ = fs::remove_file(&tp);
            if let Some(w) = win_w.upgrade() {
                w.close();
            }
        })
    };

    let do_finish: Rc<dyn Fn()> = {
        let rec = Rc::clone(&recorder);
        let strokes_f = Rc::clone(&strokes);
        let win_w = win.downgrade();
        let tp = temp_png.clone();
        let done = Rc::clone(&cleaned_up);
        let state_f = Rc::clone(&state);
        let pill_f = Rc::clone(&pill_holder);
        let id_f = id.clone();
        let target_win = target_window.clone();
        Rc::new(move || {
            if done.replace(true) {
                return;
            }
            let captured = rec.borrow_mut().take().and_then(|r| r.stop().ok());
            let stroke_list = strokes_f.borrow().clone();
            let clean_bytes = fs::read(&tp).unwrap_or_default();
            let annotated_bytes =
                render_annotated_png(&tp, &stroke_list).unwrap_or_else(|_| clean_bytes.clone());
            let _ = fs::remove_file(&tp);
            if let Some(w) = win_w.upgrade() {
                w.close();
            }

            let (cfg_snap, eng_snap) = {
                let st = state_f.borrow();
                (st.cfg.clone(), st.engine.clone())
            };
            if let Some(p) = pill_f.borrow().as_ref() {
                p.set_state(PillPhase::Transcribing, "● Saving annotation…", "annotate");
            }
            let (tx, rx) = mpsc::channel::<Result<PathBuf, String>>();
            let id_bg = id_f.clone();
            let win_bg = target_win.clone();
            thread::spawn(move || {
                let (duration_secs, wav_bytes, transcript) = if let Some(audio) = captured {
                    let wav = encode_wav_pcm16(&audio.samples, audio.sample_rate);
                    let eng = eng_snap.and_then(|s| s.get().ok());
                    let text =
                        recognise(&cfg_snap, eng.as_deref(), &audio.samples, audio.sample_rate)
                            .ok()
                            .and_then(|(h, _)| h.into_iter().next())
                            .unwrap_or_default();
                    (audio.duration_secs, wav, text)
                } else {
                    (0.0, Vec::new(), String::new())
                };

                let manifest = AnnotationManifest {
                    format_version: 1,
                    id: id_bg,
                    created_ms,
                    target_window: win_bg,
                    duration_secs,
                    transcript,
                    strokes: stroke_list,
                    clean_frame: "frames/clean.png".to_string(),
                    annotated_frame: "frames/annotated.png".to_string(),
                    audio_file: "audio.wav".to_string(),
                    summary_file: "summary.md".to_string(),
                };
                let res = write_bundle(
                    &dir(),
                    &manifest,
                    &clean_bytes,
                    &annotated_bytes,
                    &wav_bytes,
                )
                .map_err(|e| e.to_string());
                let _ = tx.send(res);
            });

            let pill_poll = Rc::clone(&pill_f);
            gtk4::glib::timeout_add_local(std::time::Duration::from_millis(80), move || {
                match rx.try_recv() {
                    Ok(Ok(bundle_dir)) => {
                        let summary_path = bundle_dir.join("summary.md");
                        let _ = copy_to_clipboard(&summary_path.to_string_lossy());
                        eprintln!("[paratype] annotation saved: {}", bundle_dir.display());
                        if let Some(p) = pill_poll.borrow().as_ref() {
                            p.set_state(
                                PillPhase::Done,
                                "✓ Annotation saved (path copied)",
                                "ptnote",
                            );
                        }
                        gtk4::glib::ControlFlow::Break
                    }
                    Ok(Err(err)) => {
                        if let Some(p) = pill_poll.borrow().as_ref() {
                            p.set_state(PillPhase::Error, &format!("✕ Annotation: {err}"), "err");
                        }
                        gtk4::glib::ControlFlow::Break
                    }
                    Err(mpsc::TryRecvError::Empty) => gtk4::glib::ControlFlow::Continue,
                    Err(mpsc::TryRecvError::Disconnected) => gtk4::glib::ControlFlow::Break,
                }
            });
        })
    };

    {
        let c = Rc::clone(&do_cancel);
        cancel_btn.connect_clicked(move |_| c());
    }
    {
        let f = Rc::clone(&do_finish);
        finish_btn.connect_clicked(move |_| f());
    }

    let key_ctrl = EventControllerKey::new();
    {
        let c = Rc::clone(&do_cancel);
        let f = Rc::clone(&do_finish);
        key_ctrl.connect_key_pressed(move |_, key, _, _| match key {
            Key::Escape => {
                c();
                gtk4::glib::Propagation::Stop
            }
            Key::Return | Key::KP_Enter => {
                f();
                gtk4::glib::Propagation::Stop
            }
            _ => gtk4::glib::Propagation::Proceed,
        });
    }
    win.add_controller(key_ctrl);
    {
        let rec = Rc::clone(&recorder);
        let tp = temp_png.clone();
        let done = Rc::clone(&cleaned_up);
        win.connect_close_request(move |_| {
            if !done.replace(true) {
                if let Some(r) = rec.borrow_mut().take() {
                    let _ = r.stop();
                }
                let _ = fs::remove_file(&tp);
            }
            gtk4::glib::Propagation::Proceed
        });
    }

    root.append(&toolbar);
    root.append(&area);
    win.set_child(Some(&root));
    win.present();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn computes_stroke_bbox_and_formats_summary() {
        let stroke = InkStroke {
            color: "#ef4444".to_string(),
            width: 3.0,
            points: vec![
                InkPoint {
                    x: 0.2,
                    y: 0.3,
                    t_secs: 0.1,
                },
                InkPoint {
                    x: 0.7,
                    y: 0.5,
                    t_secs: 0.4,
                },
            ],
        };
        assert_eq!(stroke_bbox(&stroke), Some((0.2, 0.3, 0.7, 0.5)));

        let manifest = AnnotationManifest {
            format_version: 1,
            id: "100-abcd".to_string(),
            created_ms: 1000,
            target_window: Some(ActiveWindow {
                app_id: "firefox".to_string(),
                title: "PR #42".to_string(),
            }),
            duration_secs: 3.5,
            transcript: "Fix the padding on this button.".to_string(),
            strokes: vec![stroke],
            clean_frame: "frames/clean.png".to_string(),
            annotated_frame: "frames/annotated.png".to_string(),
            audio_file: "audio.wav".to_string(),
            summary_file: "summary.md".to_string(),
        };
        let md = format_annotation_summary(&manifest);
        assert!(md.contains("Fix the padding on this button."));
        assert!(md.contains("(0.20, 0.30) → (0.70, 0.50)"));
        assert!(md.contains("firefox"));
    }

    #[test]
    fn writes_atomic_private_ptnote_bundle_and_lists_only_complete() {
        let base = std::env::temp_dir().join(format!("paratype-ann-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);

        // Incomplete dir without annotation.json must be ignored by list_bundles
        fs::create_dir_all(base.join("partial.ptnote")).unwrap();

        let manifest = AnnotationManifest {
            format_version: 1,
            id: "200-deadbeef".to_string(),
            created_ms: 2000,
            target_window: None,
            duration_secs: 2.0,
            transcript: "Check alignment".to_string(),
            strokes: Vec::new(),
            clean_frame: "frames/clean.png".to_string(),
            annotated_frame: "frames/annotated.png".to_string(),
            audio_file: "audio.wav".to_string(),
            summary_file: "summary.md".to_string(),
        };
        let bundle = write_bundle(&base, &manifest, b"clean", b"ann", b"wav").unwrap();
        assert_eq!(
            fs::metadata(&bundle).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(bundle.join("annotation.json"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        assert!(bundle.join("frames/clean.png").is_file());
        assert!(bundle.join("summary.md").is_file());

        let found = list_bundles(&base, 10);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].1.id, "200-deadbeef");
        let _ = fs::remove_dir_all(&base);
    }
}

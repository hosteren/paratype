use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Instant;

use gtk4::gdk::Key;
use gtk4::prelude::*;
use gtk4::{
    Align, Box as GtkBox, Button, DrawingArea, Entry, EventControllerKey, GestureClick, Label,
    Orientation, Window, WindowHandle,
};
use gtk4_layer_shell::{Edge, KeyboardMode, Layer, LayerShell};
use paratype_audio::METER_BARS;

use crate::config::{PillPosition, PreviewSize, PreviewStyle, ThemeMode};
use crate::theme::{rgb, Theme, WaveStyle};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PillPhase {
    Ready,
    Recording,
    Transcribing,
    Error,
}

pub struct PillWidgets {
    pub window: Window,
    is_layer_shell: bool,
    preview_box: GtkBox,
    view_row: GtkBox,
    edit_row: GtkBox,
    preview_label: Label,
    edit_btn: Button,
    clear_btn: Button,
    raw_preview_text: Rc<RefCell<String>>,
    is_live_preview: Rc<Cell<bool>>,
    is_editing: Rc<Cell<bool>>,
    root_box: GtkBox,
    status_tab: GtkBox,
    status_label: Label,
    telemetry_label: Label,
    profile_btn: Button,
    record_btn: Button,
    waveform: DrawingArea,
    bars: Rc<RefCell<[f32; METER_BARS]>>,
    wave: Rc<Cell<WaveLook>>,
    stack: GtkBox,
    settings_btn: Button,
    quit_btn: Button,
    phase: Cell<PillPhase>,
    status_shown_at: RefCell<Option<Instant>>,
}

#[derive(Clone, Copy)]
struct WaveLook {
    style: WaveStyle,
    color: (f64, f64, f64),
}

fn draw_wave(cr: &gtk4::cairo::Context, width: f64, height: f64, data: &[f32], look: WaveLook) {
    let (r, g, b) = look.color;
    cr.set_source_rgb(r, g, b);
    let count = data.len() as f64;
    let level = |v: f32| f64::from(v.clamp(0.08, 1.0));
    match look.style {
        WaveStyle::Bars => {
            let gap = 2.0;
            let bar_w = (width - gap * (count - 1.0)) / count;
            for (i, &val) in data.iter().enumerate() {
                let h = (height * level(val)).max(2.0);
                let x = i as f64 * (bar_w + gap);
                cr.rectangle(x, (height - h) * 0.5, bar_w.max(1.5), h);
            }
            let _ = cr.fill();
        }
        WaveStyle::Line => {
            cr.set_line_width(1.5);
            let step = width / (count - 1.0);
            for (i, &val) in data.iter().enumerate() {
                let swing = if i % 2 == 0 { -0.5 } else { 0.5 };
                let y = height * 0.5 + swing * (height - 2.0) * level(val);
                if i == 0 {
                    cr.move_to(0.0, y);
                } else {
                    cr.line_to(i as f64 * step, y);
                }
            }
            let _ = cr.stroke();
        }
        WaveStyle::Dots => {
            // Every other sample, so the dots are large enough to read.
            let step = width / (count / 2.0).ceil();
            for (i, &val) in data.iter().step_by(2).enumerate() {
                let radius = (step * 0.5 * (0.35 + 0.65 * level(val))).min(height * 0.5);
                cr.new_sub_path();
                cr.arc(
                    (i as f64 + 0.5) * step,
                    height * 0.5,
                    radius,
                    0.0,
                    std::f64::consts::TAU,
                );
            }
            let _ = cr.fill();
        }
    }
}

impl PillWidgets {
    pub fn build(
        app: &gtk4::Application,
        position: PillPosition,
        on_toggle_record: Rc<dyn Fn()>,
        on_open_settings: Rc<dyn Fn()>,
        on_quit: Rc<dyn Fn()>,
        on_correct_speech: Rc<dyn Fn(String)>,
        on_cycle_profile: Rc<dyn Fn()>,
    ) -> Self {
        let window = Window::builder()
            .application(app)
            .title("Paratype")
            .decorated(false)
            .resizable(false)
            .build();
        window.add_css_class("paratype-pill-window");

        let is_layer_shell = position != PillPosition::Floating && gtk4_layer_shell::is_supported();
        if is_layer_shell {
            window.init_layer_shell();
            window.set_layer(Layer::Overlay);
            match position {
                PillPosition::Bottom => {
                    window.set_anchor(Edge::Bottom, true);
                    window.set_margin(Edge::Bottom, 24);
                }
                PillPosition::Top => {
                    window.set_anchor(Edge::Top, true);
                    window.set_margin(Edge::Top, 18);
                }
                PillPosition::Floating => {}
            }
            window.set_keyboard_mode(KeyboardMode::None);
        }

        // Zero spacing so top Speech Tab, center HUD bar, and bottom status tab attach seamlessly.
        let stack = GtkBox::builder()
            .orientation(Orientation::Vertical)
            .spacing(0)
            .halign(Align::Center)
            .build();
        stack.add_css_class("paratype-hud-stack");

        // 1. Persistent Speech Tab above the HUD bar (live preview while speaking, click-to-correct after)
        let preview_box = GtkBox::builder()
            .orientation(Orientation::Vertical)
            .halign(Align::Center)
            .visible(false)
            .build();
        preview_box.add_css_class("paratype-preview");

        let view_row = GtkBox::builder()
            .orientation(Orientation::Horizontal)
            .spacing(6)
            .halign(Align::Center)
            .valign(Align::Center)
            .build();

        let preview_label = Label::new(None);
        preview_label.set_wrap(true);
        preview_label.set_max_width_chars(56);
        preview_label.add_css_class("paratype-preview-text");

        let edit_btn = Button::with_label("✎");
        edit_btn.set_tooltip_text(Some("Correct text & auto-learn vocabulary"));
        edit_btn.add_css_class("paratype-mini-btn");

        let clear_btn = Button::with_label("✕");
        clear_btn.set_tooltip_text(Some("Dismiss speech tab"));
        clear_btn.add_css_class("paratype-mini-btn");

        view_row.append(&preview_label);
        view_row.append(&edit_btn);
        view_row.append(&clear_btn);

        let edit_row = GtkBox::builder()
            .orientation(Orientation::Horizontal)
            .spacing(4)
            .halign(Align::Center)
            .valign(Align::Center)
            .visible(false)
            .build();

        let edit_entry = Entry::new();
        edit_entry.add_css_class("paratype-edit-entry");

        let apply_btn = Button::with_label("✓");
        apply_btn.set_tooltip_text(Some("Save correction & add to vocabulary"));
        apply_btn.add_css_class("paratype-mini-btn");

        let cancel_btn = Button::with_label("✕");
        cancel_btn.set_tooltip_text(Some("Cancel edit (Esc)"));
        cancel_btn.add_css_class("paratype-mini-btn");

        edit_row.append(&edit_entry);
        edit_row.append(&apply_btn);
        edit_row.append(&cancel_btn);

        preview_box.append(&view_row);
        preview_box.append(&edit_row);

        let raw_preview_text = Rc::new(RefCell::new(String::new()));
        let is_live_preview = Rc::new(Cell::new(false));
        let is_editing = Rc::new(Cell::new(false));

        let enter_edit: Rc<dyn Fn()> = {
            let view_r = view_row.clone();
            let edit_r = edit_row.clone();
            let entry = edit_entry.clone();
            let raw_ref = Rc::clone(&raw_preview_text);
            let live_ref = Rc::clone(&is_live_preview);
            let editing_ref = Rc::clone(&is_editing);
            let win_ref = window.clone();
            Rc::new(move || {
                if live_ref.get() || editing_ref.get() {
                    return;
                }
                let text = raw_ref.borrow().trim().to_string();
                if text.is_empty() {
                    return;
                }
                editing_ref.set(true);
                entry.set_text(&text);
                view_r.set_visible(false);
                edit_r.set_visible(true);
                if is_layer_shell {
                    win_ref.set_keyboard_mode(KeyboardMode::OnDemand);
                }
                entry.grab_focus();
                entry.select_region(0, -1);
            })
        };

        let leave_edit: Rc<dyn Fn()> = {
            let view_r = view_row.clone();
            let edit_r = edit_row.clone();
            let editing_ref = Rc::clone(&is_editing);
            let win_ref = window.clone();
            Rc::new(move || {
                if !editing_ref.get() {
                    return;
                }
                editing_ref.set(false);
                edit_r.set_visible(false);
                view_r.set_visible(true);
                if is_layer_shell {
                    win_ref.set_keyboard_mode(KeyboardMode::None);
                }
            })
        };

        let submit_edit: Rc<dyn Fn()> = {
            let entry = edit_entry.clone();
            let leave = Rc::clone(&leave_edit);
            let on_corr = Rc::clone(&on_correct_speech);
            Rc::new(move || {
                let updated = entry.text().trim().to_string();
                leave();
                if !updated.is_empty() {
                    on_corr(updated);
                }
            })
        };

        {
            let enter = Rc::clone(&enter_edit);
            edit_btn.connect_clicked(move |_| enter());
        }
        {
            let enter = Rc::clone(&enter_edit);
            let click = GestureClick::new();
            click.connect_released(move |_, _, _, _| enter());
            preview_label.add_controller(click);
        }
        {
            let pbox = preview_box.clone();
            let raw_ref = Rc::clone(&raw_preview_text);
            let leave = Rc::clone(&leave_edit);
            clear_btn.connect_clicked(move |_| {
                leave();
                raw_ref.borrow_mut().clear();
                pbox.set_visible(false);
            });
        }
        {
            let submit = Rc::clone(&submit_edit);
            edit_entry.connect_activate(move |_| submit());
        }
        {
            let submit = Rc::clone(&submit_edit);
            apply_btn.connect_clicked(move |_| submit());
        }
        {
            let leave = Rc::clone(&leave_edit);
            cancel_btn.connect_clicked(move |_| leave());
        }
        {
            let leave = Rc::clone(&leave_edit);
            let key_ctrl = EventControllerKey::new();
            key_ctrl.connect_key_pressed(move |_, key, _, _| {
                if key == Key::Escape {
                    leave();
                    gtk4::glib::Propagation::Stop
                } else {
                    gtk4::glib::Propagation::Proceed
                }
            });
            edit_entry.add_controller(key_ctrl);
        }

        // 2. Main compact HUD bar
        let root_box = GtkBox::builder()
            .orientation(Orientation::Horizontal)
            .spacing(10)
            .halign(Align::Center)
            .valign(Align::Center)
            .build();
        root_box.add_css_class("paratype-pill");

        let record_btn = Button::with_label("●");
        record_btn.set_tooltip_text(Some("Start / Stop recording"));
        record_btn.add_css_class("paratype-icon-btn");
        record_btn.connect_clicked(move |_| on_toggle_record());

        let bars = Rc::new(RefCell::new([0.08f32; METER_BARS]));
        let wave = Rc::new(Cell::new(WaveLook {
            style: WaveStyle::Bars,
            color: (0.5, 0.5, 0.5),
        }));

        let waveform = DrawingArea::builder()
            .content_width(92)
            .content_height(20)
            .build();
        {
            let bars_draw = Rc::clone(&bars);
            let wave_draw = Rc::clone(&wave);
            waveform.set_draw_func(move |_area, cr, width, height| {
                draw_wave(
                    cr,
                    f64::from(width),
                    f64::from(height),
                    &bars_draw.borrow()[..],
                    wave_draw.get(),
                );
            });
        }

        let telemetry_label = Label::new(Some("ready"));
        telemetry_label.add_css_class("paratype-mono");

        let profile_btn = Button::with_label("ASR");
        profile_btn.set_tooltip_text(Some("Click to switch speech model profile"));
        profile_btn.add_css_class("paratype-profile-btn");
        profile_btn.connect_clicked(move |_| on_cycle_profile());

        // Always available, so themes may hide the buttons.
        {
            let open = Rc::clone(&on_open_settings);
            let right_click = GestureClick::new();
            right_click.set_button(3);
            right_click.connect_pressed(move |_, _, _, _| open());
            root_box.add_controller(right_click);
        }

        let settings_btn = Button::with_label("⚙");
        settings_btn.set_tooltip_text(Some("Paratype Settings"));
        settings_btn.add_css_class("paratype-icon-btn");
        settings_btn.connect_clicked(move |_| on_open_settings());

        let quit_btn = Button::with_label("✕");
        quit_btn.set_tooltip_text(Some("Quit Paratype"));
        quit_btn.add_css_class("paratype-icon-btn");
        quit_btn.add_css_class("paratype-quit-btn");
        quit_btn.connect_clicked(move |_| on_quit());

        root_box.append(&record_btn);
        root_box.append(&waveform);
        root_box.append(&telemetry_label);
        root_box.append(&profile_btn);
        root_box.append(&settings_btn);
        root_box.append(&quit_btn);

        // 3. Auto-vanishing status tab beneath the HUD bar (stays fixed-height via CSS opacity!)
        let status_tab = GtkBox::builder()
            .orientation(Orientation::Horizontal)
            .halign(Align::Center)
            .visible(true)
            .build();
        status_tab.add_css_class("paratype-status-tab");

        let status_label = Label::new(Some("✓ Ready · Hold Alt+Super"));
        status_label.add_css_class("paratype-status");
        status_label.add_css_class("ready");
        status_tab.append(&status_label);

        stack.append(&preview_box);
        stack.append(&root_box);
        stack.append(&status_tab);

        if position == PillPosition::Floating || !gtk4_layer_shell::is_supported() {
            let handle = WindowHandle::new();
            handle.set_child(Some(&stack));
            window.set_child(Some(&handle));
        } else {
            window.set_child(Some(&stack));
        }

        Self {
            window,
            is_layer_shell,
            preview_box,
            view_row,
            edit_row,
            preview_label,
            edit_btn,
            clear_btn,
            raw_preview_text,
            is_live_preview,
            is_editing,
            root_box,
            status_tab,
            status_label,
            telemetry_label,
            profile_btn,
            record_btn,
            waveform,
            bars,
            wave,
            stack,
            settings_btn,
            quit_btn,
            phase: Cell::new(PillPhase::Ready),
            status_shown_at: RefCell::new(Some(Instant::now())),
        }
    }

    /// Applies the parts of a theme CSS cannot express.
    pub fn apply_theme(&self, theme: &Theme, mode: ThemeMode) {
        let color = rgb(&theme.palette(mode).accent).unwrap_or((0.5, 0.5, 0.5));
        self.wave.set(WaveLook {
            style: theme.waveform.style,
            color,
        });
        self.waveform
            .set_content_width(i32::from(theme.waveform.width));
        self.waveform
            .set_content_height(i32::from(theme.waveform.height));
        self.waveform.set_visible(theme.show.waveform);
        self.telemetry_label.set_visible(theme.show.timer);
        self.profile_btn.set_visible(theme.show.profile);
        self.settings_btn.set_visible(theme.show.settings);
        self.quit_btn.set_visible(theme.show.quit);
        self.status_tab.set_visible(theme.show.status);
        self.stack.set_spacing(i32::from(theme.shape.gap));
        let (first, last): (&GtkBox, &GtkBox) = if theme.shape.preview_below {
            (&self.status_tab, &self.preview_box)
        } else {
            (&self.preview_box, &self.status_tab)
        };
        self.stack.reorder_child_after(first, None::<&GtkBox>);
        self.stack.reorder_child_after(&self.root_box, Some(first));
        self.stack.reorder_child_after(last, Some(&self.root_box));
        self.waveform.queue_draw();
    }

    pub fn set_profile_label(&self, label: &str, switchable: bool) {
        self.profile_btn.set_label(label);
        if switchable {
            self.profile_btn
                .set_tooltip_text(Some("Click to switch ASR model profile"));
            self.profile_btn.set_sensitive(true);
        } else {
            self.profile_btn
                .set_tooltip_text(Some("Active ASR model (add more models in Settings)"));
            self.profile_btn.set_sensitive(false);
        }
    }

    pub fn set_flair(&self, style: PreviewStyle, size: PreviewSize) {
        for cls in [
            "flair-editorial",
            "flair-terminal",
            "flair-typewriter",
            "flair-caption",
            "size-compact",
            "size-standard",
            "size-large",
        ] {
            self.preview_label.remove_css_class(cls);
        }

        match style {
            PreviewStyle::Theme => {}
            PreviewStyle::Editorial => self.preview_label.add_css_class("flair-editorial"),
            PreviewStyle::Terminal => self.preview_label.add_css_class("flair-terminal"),
            PreviewStyle::Typewriter => self.preview_label.add_css_class("flair-typewriter"),
            PreviewStyle::Caption => self.preview_label.add_css_class("flair-caption"),
            PreviewStyle::Off => {
                self.preview_box.set_visible(false);
            }
        }

        match size {
            PreviewSize::Compact => self.preview_label.add_css_class("size-compact"),
            PreviewSize::Standard => self.preview_label.add_css_class("size-standard"),
            PreviewSize::Large => self.preview_label.add_css_class("size-large"),
        }
    }

    pub fn exit_edit_mode(&self) {
        if self.is_editing.get() {
            self.is_editing.set(false);
            self.edit_row.set_visible(false);
            self.view_row.set_visible(true);
            if self.is_layer_shell {
                self.window.set_keyboard_mode(KeyboardMode::None);
            }
        }
    }

    pub fn set_preview(
        &self,
        style: PreviewStyle,
        prefix: &str,
        text: Option<&str>,
        is_live: bool,
    ) {
        self.exit_edit_mode();
        self.is_live_preview.set(is_live);

        if style == PreviewStyle::Off {
            self.raw_preview_text.borrow_mut().clear();
            self.preview_box.set_visible(false);
            return;
        }
        let Some(body) = text.map(str::trim).filter(|t| !t.is_empty()) else {
            self.raw_preview_text.borrow_mut().clear();
            self.preview_box.set_visible(false);
            return;
        };

        *self.raw_preview_text.borrow_mut() = body.to_string();
        self.edit_btn.set_visible(!is_live);
        self.clear_btn.set_visible(!is_live);

        self.preview_box.remove_css_class("live");
        if is_live {
            self.preview_box.add_css_class("live");
        }

        let formatted = if is_live && style == PreviewStyle::Terminal {
            format!("{prefix}{body} ▍")
        } else {
            format!("{prefix}{body}")
        };
        self.preview_label.set_text(&formatted);
        self.preview_box.set_visible(true);
    }

    pub fn update_bars(&self, next: [f32; METER_BARS]) {
        *self.bars.borrow_mut() = next;
        self.waveform.queue_draw();
    }

    pub fn set_state(&self, phase: PillPhase, status_text: &str, telemetry: &str) {
        self.phase.set(phase);
        self.root_box.remove_css_class("recording");
        self.root_box.remove_css_class("error");
        self.status_label.remove_css_class("ready");
        self.status_label.remove_css_class("listening");
        self.status_label.remove_css_class("error");
        self.record_btn.remove_css_class("recording");

        match phase {
            PillPhase::Ready => {
                self.status_label.add_css_class("ready");
                self.record_btn.set_label("●");
            }
            PillPhase::Recording => {
                self.root_box.add_css_class("recording");
                self.status_label.add_css_class("listening");
                self.record_btn.add_css_class("recording");
                self.record_btn.set_label("■");
            }
            PillPhase::Transcribing => {
                self.status_label.add_css_class("listening");
                self.record_btn.set_label("●");
            }
            PillPhase::Error => {
                self.root_box.add_css_class("error");
                self.status_label.add_css_class("error");
                self.record_btn.set_label("●");
            }
        }

        self.status_label.set_text(status_text);
        self.status_tab.remove_css_class("hidden");
        self.status_tab.set_can_target(true);
        *self.status_shown_at.borrow_mut() = Some(Instant::now());
        self.telemetry_label.set_text(telemetry);
    }

    pub fn tick_auto_hide(&self, timeout_secs: u64) {
        if timeout_secs == 0 {
            return;
        }
        let phase = self.phase.get();
        if phase == PillPhase::Recording || phase == PillPhase::Transcribing {
            return;
        }
        let should_hide = self
            .status_shown_at
            .borrow()
            .is_some_and(|t| t.elapsed().as_secs() >= timeout_secs);
        if should_hide {
            // Keep layout box height fixed via opacity=0 so HUD never jumps vertically,
            // and keep top Speech Tab persistent so user can click to correct anytime.
            self.status_tab.add_css_class("hidden");
            self.status_tab.set_can_target(false);
            *self.status_shown_at.borrow_mut() = None;
        }
    }
}

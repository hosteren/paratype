use std::cell::RefCell;
use std::rc::Rc;

use gtk4::prelude::*;
use gtk4::{Align, Box as GtkBox, Button, DrawingArea, Label, Orientation, Window, WindowHandle};
use gtk4_layer_shell::{Edge, KeyboardMode, Layer, LayerShell};
use paratype_audio::METER_BARS;

use crate::config::{PillPosition, ThemeMode};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PillPhase {
    Ready,
    Recording,
    Transcribing,
    Error,
}

pub struct PillWidgets {
    pub window: Window,
    root_box: GtkBox,
    status_label: Label,
    telemetry_label: Label,
    record_btn: Button,
    waveform: DrawingArea,
    bars: Rc<RefCell<[f32; METER_BARS]>>,
    theme: Rc<RefCell<ThemeMode>>,
}

impl PillWidgets {
    pub fn build(
        app: &gtk4::Application,
        position: PillPosition,
        on_toggle_record: Rc<dyn Fn()>,
        on_open_settings: Rc<dyn Fn()>,
        on_quit: Rc<dyn Fn()>,
    ) -> Self {
        let window = Window::builder()
            .application(app)
            .title("Paratype")
            .decorated(false)
            .resizable(false)
            .build();
        window.add_css_class("paratype-pill-window");

        if position != PillPosition::Floating && gtk4_layer_shell::is_supported() {
            window.init_layer_shell();
            window.set_layer(Layer::Overlay);
            match position {
                PillPosition::Bottom => {
                    window.set_anchor(Edge::Bottom, true);
                    window.set_margin(Edge::Bottom, 28);
                }
                PillPosition::Top => {
                    window.set_anchor(Edge::Top, true);
                    window.set_margin(Edge::Top, 20);
                }
                PillPosition::Floating => {}
            }
            window.set_keyboard_mode(KeyboardMode::None);
        }

        let root_box = GtkBox::builder()
            .orientation(Orientation::Horizontal)
            .spacing(10)
            .valign(Align::Center)
            .build();
        root_box.add_css_class("paratype-pill");

        let record_btn = Button::with_label("●");
        record_btn.set_tooltip_text(Some("Start / Stop recording"));
        record_btn.add_css_class("paratype-icon-btn");
        record_btn.connect_clicked(move |_| on_toggle_record());

        let status_label = Label::new(Some("✓ Ready · Hold Alt+Super"));
        status_label.add_css_class("paratype-status");
        status_label.add_css_class("ready");

        let bars = Rc::new(RefCell::new([0.08f32; METER_BARS]));
        let theme = Rc::new(RefCell::new(ThemeMode::Dark));

        let waveform = DrawingArea::builder()
            .content_width(76)
            .content_height(20)
            .build();
        {
            let bars_draw = Rc::clone(&bars);
            let theme_draw = Rc::clone(&theme);
            waveform.set_draw_func(move |_area, cr, width, height| {
                let data = bars_draw.borrow();
                let is_dark = *theme_draw.borrow() == ThemeMode::Dark;
                let (r, g, b) = if is_dark {
                    (0.878, 0.471, 0.337) // #E07856
                } else {
                    (0.722, 0.263, 0.149) // #B84326
                };
                let count = METER_BARS as f64;
                let gap = 2.0;
                let bar_w = ((width as f64) - gap * (count - 1.0)) / count;
                cr.set_source_rgb(r, g, b);
                for (i, &val) in data.iter().enumerate() {
                    let h = (height as f64 * val.clamp(0.08, 1.0) as f64).max(2.0);
                    let x = i as f64 * (bar_w + gap);
                    let y = (height as f64 - h) * 0.5;
                    cr.rectangle(x, y, bar_w.max(1.5), h);
                }
                let _ = cr.fill();
            });
        }

        let telemetry_label = Label::new(Some("local"));
        telemetry_label.add_css_class("paratype-mono");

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
        root_box.append(&status_label);
        root_box.append(&waveform);
        root_box.append(&telemetry_label);
        root_box.append(&settings_btn);
        root_box.append(&quit_btn);

        if position == PillPosition::Floating || !gtk4_layer_shell::is_supported() {
            let handle = WindowHandle::new();
            handle.set_child(Some(&root_box));
            window.set_child(Some(&handle));
        } else {
            window.set_child(Some(&root_box));
        }

        Self {
            window,
            root_box,
            status_label,
            telemetry_label,
            record_btn,
            waveform,
            bars,
            theme,
        }
    }

    pub fn set_theme(&self, mode: ThemeMode) {
        *self.theme.borrow_mut() = mode;
        self.waveform.queue_draw();
    }

    pub fn update_bars(&self, next: [f32; METER_BARS]) {
        *self.bars.borrow_mut() = next;
        self.waveform.queue_draw();
    }

    pub fn set_state(&self, phase: PillPhase, status_text: &str, telemetry: &str) {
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
        self.telemetry_label.set_text(telemetry);
    }
}

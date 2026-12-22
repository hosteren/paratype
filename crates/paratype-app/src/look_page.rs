//! Settings → Look: pick a theme from moving pictures, or describe a new one.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use gtk4::cairo::Context;
use gtk4::prelude::*;
use gtk4::{gio, glib, Box as GtkBox, Button, DrawingArea, Entry, FlowBox, Label, Orientation};
use paratype_audio::METER_BARS;
use paratype_core_sys::FlowEngine;

use crate::canvas::{self, Moment, State};
use crate::config::{AppConfig, ThemeMode};
use crate::maker;
use crate::pipeline::describe_look;
use crate::settings::{card, note};
use crate::sleeper::Sleeper;
use crate::theme::{self, rgb, Theme};

const CARD: (i32, i32) = (184, 64);

/// Sample speech: a loudness that rises and falls like a voice.
pub fn sample_bars(time: f32) -> [f32; METER_BARS] {
    std::array::from_fn(|i| {
        let t = time * 6.0 + i as f32 * 0.9;
        0.15 + 0.75 * (t.sin() * (t * 0.41).cos()).abs()
    })
}

struct Look {
    /// The theme's name in the settings. Empty for one that is not saved yet.
    id: String,
    theme: Theme,
    /// The file to write if this one is chosen.
    unsaved: Option<String>,
    button: Button,
}

pub struct LookPage {
    looks: RefCell<Vec<Rc<Look>>>,
    chosen: RefCell<Option<Rc<Look>>>,
    grid: FlowBox,
    mode: Rc<dyn Fn() -> ThemeMode>,
    try_on: Rc<dyn Fn(&Theme)>,
}

/// A small HUD: button, canvas and the theme's colours, always listening.
fn draw_card(cr: &Context, theme: &Theme, mode: ThemeMode, time: f64) {
    let palette = theme.palette(mode);
    let paint = |hex: &str| {
        let (r, g, b) = rgb(hex).unwrap_or((0.5, 0.5, 0.5));
        cr.set_source_rgb(r, g, b);
    };
    let rounded = |x: f64, y: f64, w: f64, h: f64| {
        use std::f64::consts::PI;
        let r = f64::from(theme.shape.radius).min(h / 2.0);
        cr.new_sub_path();
        cr.arc(x + w - r, y + r, r, -PI / 2.0, 0.0);
        cr.arc(x + w - r, y + h - r, r, 0.0, PI / 2.0);
        cr.arc(x + r, y + h - r, r, PI / 2.0, PI);
        cr.arc(x + r, y + r, r, PI, PI * 1.5);
        cr.close_path();
    };
    let (w, h) = (f64::from(CARD.0), f64::from(CARD.1));
    let line = f64::from(theme.shape.border.max(1));
    rounded(line / 2.0, line / 2.0, w - line, h - line);
    paint(&palette.surface);
    let _ = cr.fill_preserve();
    paint(&palette.accent);
    cr.set_line_width(line);
    let _ = cr.stroke();
    rounded(10.0, h / 2.0 - 11.0, 26.0, 22.0);
    let _ = cr.fill();
    paint(&palette.accent_ink);
    cr.rectangle(19.0, h / 2.0 - 4.0, 8.0, 8.0);
    let _ = cr.fill();

    let room = (w - 46.0 - 12.0, h - 12.0);
    let size = (
        f64::from(theme.waveform.width),
        f64::from(theme.waveform.height),
    );
    let scale = (room.0 / size.0).min(room.1 / size.1).min(1.0);
    let bars = sample_bars(time as f32);
    let now = Moment {
        state: State::Listening,
        time,
        level: 0.5 + 0.45 * (time * 1.7).sin(),
        bars: &bars,
    };
    cr.translate(
        46.0 + (room.0 - size.0 * scale) / 2.0,
        (h - size.1 * scale) / 2.0,
    );
    cr.scale(scale, scale);
    canvas::draw(cr, size, &theme.layers(), palette, now);
}

impl LookPage {
    fn add(self: &Rc<Self>, id: String, theme: Theme, unsaved: Option<String>) -> Rc<Look> {
        let picture = DrawingArea::builder()
            .content_width(CARD.0)
            .content_height(CARD.1)
            .halign(gtk4::Align::Center)
            .build();
        {
            let (theme, mode, started) = (theme.clone(), Rc::clone(&self.mode), Instant::now());
            picture.set_draw_func(move |_, cr, _, _| {
                draw_card(cr, &theme, mode(), started.elapsed().as_secs_f64());
            });
        }
        let moving = gtk4::Settings::default().is_none_or(|s| s.is_gtk_enable_animations());
        let weak = picture.downgrade();
        glib::timeout_add_local(Duration::from_millis(80), move || match weak.upgrade() {
            Some(picture) => {
                if moving && picture.is_mapped() {
                    picture.queue_draw();
                }
                glib::ControlFlow::Continue
            }
            None => glib::ControlFlow::Break,
        });
        let content = GtkBox::new(Orientation::Vertical, 4);
        content.append(&picture);
        content.append(&Label::new(Some(&theme.name)));
        let button = Button::builder().child(&content).build();
        button.add_css_class("paratype-look");
        if !theme.description.is_empty() {
            button.set_tooltip_text(Some(&theme.description));
        }
        let look = Rc::new(Look {
            id,
            theme,
            unsaved,
            button: button.clone(),
        });
        {
            let (page, look) = (Rc::downgrade(self), Rc::downgrade(&look));
            button.connect_clicked(move |_| {
                if let (Some(page), Some(look)) = (page.upgrade(), look.upgrade()) {
                    page.choose(&look);
                }
            });
        }
        let first = if look.unsaved.is_some() { 0 } else { -1 };
        self.grid.insert(&button, first);
        self.looks.borrow_mut().push(Rc::clone(&look));
        look
    }

    fn mark(&self, look: &Rc<Look>) {
        for other in self.looks.borrow().iter() {
            other.button.remove_css_class("chosen");
        }
        look.button.add_css_class("chosen");
        *self.chosen.borrow_mut() = Some(Rc::clone(look));
    }

    fn choose(&self, look: &Rc<Look>) {
        self.mark(look);
        (self.try_on)(&look.theme);
    }

    /// Shows the chosen look again, for instance after switching to light colours.
    pub fn refresh(&self) {
        if let Some(look) = self.chosen.borrow().as_ref() {
            (self.try_on)(&look.theme);
        }
    }

    /// The chosen theme's name, writing its file first if it is new.
    pub fn finish(&self) -> Result<Option<String>, String> {
        let chosen = self.chosen.borrow();
        let Some(look) = chosen.as_ref() else {
            return Ok(None);
        };
        let Some(raw) = &look.unsaved else {
            return Ok(Some(look.id.clone()));
        };
        let dir = theme::user_theme_dir();
        let id = maker::free_id(raw, &theme::list_ids(&dir));
        theme::install(&id, raw, &dir)?;
        Ok(Some(id))
    }
}

pub fn build(
    page: &GtkBox,
    cfg: &AppConfig,
    loaded: Option<Arc<Sleeper<FlowEngine>>>,
    mode: Rc<dyn Fn() -> ThemeMode>,
    try_on: Rc<dyn Fn(&Theme)>,
) -> Rc<LookPage> {
    let wish_card = card(page, "Describe a look");
    let wish = Entry::new();
    wish.set_placeholder_text(Some("an old radio with a green glow"));
    wish.set_tooltip_text(Some(
        "Colours, a mood, a place, a joke: anything. Your own cleanup model turns it into three looks.",
    ));
    wish_card.append(&wish);
    let make = Button::with_label("Make three looks");
    make.add_css_class("paratype-icon-btn");
    make.set_halign(gtk4::Align::Start);
    wish_card.append(&make);
    let status = note(&wish_card, "Made on this computer by your cleanup model.");

    let themes = card(page, "Pick one");
    note(
        &themes,
        "Click a look to try it on the real bar. It is kept when you save.",
    );
    let grid = FlowBox::builder()
        .selection_mode(gtk4::SelectionMode::None)
        .max_children_per_line(3)
        .column_spacing(6)
        .row_spacing(6)
        .homogeneous(true)
        .build();
    themes.append(&grid);

    let looks = Rc::new(LookPage {
        looks: RefCell::default(),
        chosen: RefCell::default(),
        grid,
        mode,
        try_on,
    });
    let dir = theme::user_theme_dir();
    for id in theme::list_ids(&dir) {
        // A broken file is reported by `paratype theme check`, not shown here.
        if let Ok(theme) = theme::load(&id, &dir) {
            let look = looks.add(id.clone(), theme, None);
            if id == cfg.hud_theme {
                looks.mark(&look);
            }
        }
    }

    let run = {
        // The handlers live as long as the widgets, which `looks` holds too.
        let looks = Rc::downgrade(&looks);
        let cfg = cfg.clone();
        move |make: &Button, wish: &Entry| {
            let text = wish.text().trim().to_string();
            let text = if text.is_empty() {
                wish.placeholder_text().unwrap_or_default().to_string()
            } else {
                text
            };
            make.set_sensitive(false);
            status.set_text("Sketching three looks…");
            let (cfg, loaded, looks) = (cfg.clone(), loaded.clone(), looks.clone());
            let (make, status) = (make.clone(), status.clone());
            glib::spawn_future_local(async move {
                let made = gio::spawn_blocking(move || describe_look(&cfg, loaded, &text)).await;
                make.set_sensitive(true);
                let Some(looks) = looks.upgrade() else {
                    return;
                };
                match made.unwrap_or_else(|_| Err("The model stopped unexpectedly.".into())) {
                    Ok(made) => {
                        let mut newest = None;
                        for raw in made.into_iter().rev() {
                            if let Ok(theme) = Theme::parse(&raw) {
                                newest = Some(looks.add(String::new(), theme, Some(raw)));
                            }
                        }
                        if let Some(look) = newest {
                            looks.choose(&look);
                        }
                        status.set_text(
                            "The new looks are first in the list below. Save keeps the one you pick.",
                        );
                    }
                    Err(err) => status.set_text(&err),
                }
            });
        }
    };
    let run = Rc::new(run);
    let (run_enter, make_enter, wish_click) = (Rc::clone(&run), make.clone(), wish.clone());
    wish.connect_activate(move |wish| {
        if make_enter.is_sensitive() {
            run_enter(&make_enter, wish);
        }
    });
    make.connect_clicked(move |make| run(make, &wish_click));
    looks
}

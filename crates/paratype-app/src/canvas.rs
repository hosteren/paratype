//! The animated part of a HUD theme: layers drawn from data (see `docs/THEMES.md`).
//!
//! A layer can only draw shapes and text-art pixels in palette colours inside its own
//! box. It cannot load files, run code or hide what the bar and status say.

use std::f64::consts::TAU;

use gtk4::cairo::{Antialias, Context, LinearGradient};
use serde::Deserialize;

use crate::theme::{rgb, Palette};

/// What the HUD is doing, as a theme sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Ready,
    Listening,
    Thinking,
    Done,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Bars,
    Line,
    Dots,
    Meter,
    Ring,
    Stars,
    Beam,
    Sprite,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Motion {
    #[default]
    Still,
    /// Slowly fades in and out.
    Pulse,
    /// On and off once a second.
    Blink,
    /// Floats up and down a little.
    Bob,
    /// Rises with the voice.
    Lift,
    /// Turns round (rings only).
    Spin,
}

/// A palette colour, or `state`: the colour that means the current state.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Token {
    #[default]
    State,
    Accent,
    Text,
    Muted,
    Border,
    Ok,
    Warn,
    Error,
    Well,
    Surface,
    Chip,
}

impl Token {
    fn of(self, palette: &Palette, state: State) -> (f64, f64, f64) {
        let hex = match self {
            Token::State => match state {
                State::Ready | State::Done => &palette.ok,
                State::Listening => &palette.accent,
                State::Thinking => &palette.warn,
                State::Error => &palette.error,
            },
            Token::Accent => &palette.accent,
            Token::Text => &palette.text,
            Token::Muted => &palette.muted,
            Token::Border => &palette.border,
            Token::Ok => &palette.ok,
            Token::Warn => &palette.warn,
            Token::Error => &palette.error,
            Token::Well => &palette.well,
            Token::Surface => &palette.surface,
            Token::Chip => &palette.chip,
        };
        rgb(hex).unwrap_or((0.5, 0.5, 0.5))
    }

    /// One sprite character. `None`: not a colour.
    fn from_char(c: char, own: Token) -> Option<Token> {
        Some(match c {
            '#' => own,
            'a' => Token::Accent,
            't' => Token::Text,
            'm' => Token::Muted,
            'b' => Token::Border,
            'o' => Token::Ok,
            'w' => Token::Warn,
            'e' => Token::Error,
            'k' => Token::Well,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Layer {
    pub kind: Kind,
    pub color: Token,
    /// States that show this layer. Empty: all of them.
    pub when: Vec<State>,
    /// The layer's box, in percent of the canvas.
    pub x: u8,
    pub y: u8,
    pub w: u8,
    pub h: u8,
    pub opacity: u8,
    pub motion: Motion,
    /// 1 slow, 12 fast: frames per second for a sprite.
    pub speed: u8,
    /// Stars, or segments in a meter.
    pub count: u8,
    /// Degrees of a ring that are drawn.
    pub sweep: u16,
    pub thickness: u8,
    /// Sprite pictures, one character per pixel.
    pub frames: Vec<String>,
    /// Pick the sprite's frame by loudness instead of time.
    pub voice: bool,
}

impl Default for Layer {
    fn default() -> Self {
        Self {
            kind: Kind::Bars,
            color: Token::State,
            when: Vec::new(),
            x: 0,
            y: 0,
            w: 100,
            h: 100,
            opacity: 100,
            motion: Motion::Still,
            speed: 4,
            count: 12,
            sweep: 360,
            thickness: 2,
            frames: Vec::new(),
            voice: false,
        }
    }
}

const MAX_FRAMES: usize = 8;
const MAX_COLS: usize = 48;
const MAX_ROWS: usize = 32;

fn rows(frame: &str) -> Vec<&str> {
    frame.trim_matches('\n').lines().collect()
}

impl Layer {
    fn shown(&self, state: State) -> bool {
        self.when.is_empty() || self.when.contains(&state)
    }

    fn moves(&self) -> bool {
        self.kind == Kind::Stars
            || !matches!(self.motion, Motion::Still | Motion::Lift)
            || (self.frames.len() > 1 && !self.voice)
    }

    /// Columns and rows of the pictures.
    fn sprite_size(&self) -> (usize, usize) {
        let all = || self.frames.iter().map(|f| rows(f));
        let cols = all().flatten().map(|r| r.chars().count()).max();
        (cols.unwrap_or(0), all().map(|f| f.len()).max().unwrap_or(0))
    }

    pub fn problems(&self, canvas: (u16, u16)) -> Vec<String> {
        let mut out = Vec::new();
        if u16::from(self.x) + u16::from(self.w) > 100
            || u16::from(self.y) + u16::from(self.h) > 100
            || self.w == 0
            || self.h == 0
        {
            out.push("x + w and y + h must stay within 1-100 percent".to_string());
        }
        if self.opacity > 100 || !(1..=12).contains(&self.speed) {
            out.push("limits: opacity 0-100, speed 1-12".to_string());
        }
        if !(1..=60).contains(&self.count)
            || !(10..=360).contains(&self.sweep)
            || !(1..=8).contains(&self.thickness)
        {
            out.push("limits: count 1-60, sweep 10-360, thickness 1-8".to_string());
        }
        if self.motion == Motion::Spin && self.kind != Kind::Ring {
            out.push("motion \"spin\" works on a ring only".to_string());
        }
        if self.kind != Kind::Sprite {
            if !self.frames.is_empty() || self.voice {
                out.push("frames and voice belong to kind \"sprite\"".to_string());
            }
            return out;
        }
        let (cols, height) = self.sprite_size();
        if self.frames.is_empty() || self.frames.len() > MAX_FRAMES || cols == 0 {
            out.push(format!("a sprite needs 1-{MAX_FRAMES} frames"));
            return out;
        }
        if cols > MAX_COLS || height > MAX_ROWS {
            out.push(format!(
                "a frame may be {MAX_COLS} wide and {MAX_ROWS} high"
            ));
        }
        for (i, frame) in self.frames.iter().enumerate() {
            let lines = rows(frame);
            if lines.len() != height || lines.iter().any(|r| r.chars().count() != cols) {
                out.push(format!(
                    "frame {}: every row must be {cols} characters and every frame {height} rows",
                    i + 1
                ));
            }
            let bad = |c: &char| {
                !matches!(c, '.' | ' ' | '\n') && Token::from_char(*c, self.color).is_none()
            };
            if let Some(c) = frame.chars().find(bad) {
                out.push(format!(
                    "frame {}: {c:?} is not one of . # a t m b o w e k",
                    i + 1
                ));
            }
        }
        let room = |canvas: u16, percent: u8| usize::from(canvas) * usize::from(percent) / 100;
        let (w, h) = (room(canvas.0, self.w), room(canvas.1, self.h));
        if w < cols || h < height {
            out.push(format!(
                "the {cols}x{height} sprite needs a bigger box than {w}x{h} pixels"
            ));
        }
        out
    }
}

/// One moment to draw.
#[derive(Clone, Copy)]
pub struct Moment<'a> {
    pub state: State,
    /// Seconds since the state began.
    pub time: f64,
    /// Loudness, 0-1.
    pub level: f64,
    pub bars: &'a [f32],
}

pub fn animated(layers: &[Layer], state: State) -> bool {
    layers.iter().any(|l| l.shown(state) && l.moves())
}

pub fn draw(
    cr: &Context,
    (width, height): (f64, f64),
    layers: &[Layer],
    palette: &Palette,
    now: Moment,
) {
    for layer in layers.iter().filter(|l| l.shown(now.state)) {
        let percent = |v: u8, of: f64| f64::from(v) / 100.0 * of;
        let (w, h) = (percent(layer.w, width), percent(layer.h, height));
        let _ = cr.save();
        cr.translate(percent(layer.x, width), percent(layer.y, height));
        cr.rectangle(0.0, 0.0, w, h);
        cr.clip();
        let mut alpha = f64::from(layer.opacity) / 100.0;
        match layer.motion {
            Motion::Pulse => alpha *= 0.65 + 0.35 * (now.time * 3.0).sin(),
            Motion::Blink if now.time.fract() >= 0.5 => alpha = 0.0,
            _ => {}
        }
        let color = layer.color.of(palette, now.state);
        cr.set_source_rgba(color.0, color.1, color.2, alpha);
        match layer.kind {
            Kind::Bars | Kind::Line | Kind::Dots => wave(cr, layer.kind, w, h, now.bars),
            Kind::Meter => meter(cr, layer, w, h, now.level),
            Kind::Ring => ring(cr, layer, w, h, now.time),
            Kind::Stars => stars(cr, layer, w, h, color, alpha, now),
            Kind::Beam => beam(cr, w, h, color, alpha),
            Kind::Sprite => sprite(cr, layer, w, h, palette, alpha, now),
        }
        let _ = cr.restore();
    }
}

/// Loudness over time, in the current source colour.
pub fn wave(cr: &Context, kind: Kind, width: f64, height: f64, data: &[f32]) {
    let count = data.len() as f64;
    let level = |v: f32| f64::from(v.clamp(0.08, 1.0));
    match kind {
        Kind::Line => {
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
        Kind::Dots => {
            // Every other sample, so the dots are large enough to read.
            let step = width / (count / 2.0).ceil();
            for (i, &val) in data.iter().step_by(2).enumerate() {
                let radius = (step * 0.5 * (0.35 + 0.65 * level(val))).min(height * 0.5);
                cr.new_sub_path();
                cr.arc((i as f64 + 0.5) * step, height * 0.5, radius, 0.0, TAU);
            }
            let _ = cr.fill();
        }
        _ => {
            let gap = 2.0;
            let bar_w = (width - gap * (count - 1.0)) / count;
            for (i, &val) in data.iter().enumerate() {
                let h = (height * level(val)).max(2.0);
                let x = i as f64 * (bar_w + gap);
                cr.rectangle(x, (height - h) * 0.5, bar_w.max(1.5), h);
            }
            let _ = cr.fill();
        }
    }
}

/// Segments that light up from the left, or from the bottom in a tall box.
fn meter(cr: &Context, layer: &Layer, w: f64, h: f64, level: f64) {
    let count = f64::from(layer.count);
    let along = if w >= h { w } else { h };
    let size = (along + 2.0) / count - 2.0;
    let lit = (level * count).ceil().max(1.0);
    for i in 0..layer.count {
        if f64::from(i) >= lit {
            break;
        }
        let at = f64::from(i) * (size + 2.0);
        if w >= h {
            cr.rectangle(at, 0.0, size.max(1.0), h);
        } else {
            cr.rectangle(0.0, h - at - size, w, size.max(1.0));
        }
    }
    let _ = cr.fill();
}

fn ring(cr: &Context, layer: &Layer, w: f64, h: f64, time: f64) {
    let thickness = f64::from(layer.thickness);
    let radius = (w.min(h) - thickness) * 0.5;
    if radius <= 0.0 {
        return;
    }
    let from = if layer.motion == Motion::Spin {
        time * f64::from(layer.speed) * 0.8
    } else {
        -TAU / 4.0
    };
    cr.set_line_width(thickness);
    let sweep = f64::from(layer.sweep).to_radians();
    cr.arc(w * 0.5, h * 0.5, radius, from, from + sweep);
    let _ = cr.stroke();
}

/// Drifting stars, which streak while the app is thinking.
fn stars(
    cr: &Context,
    layer: &Layer,
    w: f64,
    h: f64,
    (r, g, b): (f64, f64, f64),
    alpha: f64,
    now: Moment,
) {
    let warp = now.state == State::Thinking;
    let speed = f64::from(layer.speed) * if warp { 24.0 } else { 2.0 };
    // A fixed scatter: the golden ratio spreads points without visible rows.
    let scatter = |i: u8, step: f64| (f64::from(i) * step + 0.37).fract();
    for i in 0..layer.count {
        let depth = 0.35 + 0.65 * scatter(i, 0.754_877);
        let x = w - (scatter(i, 0.618_034) * w + now.time * speed * depth).rem_euclid(w);
        let y = scatter(i, 0.569_840) * (h - 1.5);
        let length = if warp { 14.0 * depth } else { 1.5 };
        cr.set_source_rgba(r, g, b, alpha * depth);
        cr.rectangle(x, y, length, 1.5);
        let _ = cr.fill();
    }
}

/// Light from the top centre, wider and fainter towards the bottom.
fn beam(cr: &Context, w: f64, h: f64, (r, g, b): (f64, f64, f64), alpha: f64) {
    let light = LinearGradient::new(0.0, 0.0, 0.0, h);
    light.add_color_stop_rgba(0.0, r, g, b, alpha * 0.8);
    light.add_color_stop_rgba(1.0, r, g, b, alpha * 0.15);
    let _ = cr.set_source(&light);
    cr.move_to(w * 0.38, 0.0);
    cr.line_to(w * 0.62, 0.0);
    cr.line_to(w, h);
    cr.line_to(0.0, h);
    cr.close_path();
    let _ = cr.fill();
}

fn sprite(cr: &Context, layer: &Layer, w: f64, h: f64, palette: &Palette, alpha: f64, now: Moment) {
    let (cols, height) = layer.sprite_size();
    let count = layer.frames.len();
    if count == 0 || cols == 0 || height == 0 {
        return;
    }
    let index = if layer.voice {
        ((now.level * count as f64) as usize).min(count - 1)
    } else {
        (now.time * f64::from(layer.speed)) as usize % count
    };
    // Whole pixels only, so the art stays crisp.
    let cell = (w / cols as f64).min(h / height as f64).floor().max(1.0);
    let left = ((w - cell * cols as f64) * 0.5).floor();
    let spare = h - cell * height as f64;
    let top = match layer.motion {
        Motion::Lift => spare * (1.0 - now.level),
        Motion::Bob => spare * (0.5 + 0.5 * (now.time * 2.2).sin()),
        _ => spare * 0.5,
    };
    cr.set_antialias(Antialias::None);
    for (y, row) in rows(&layer.frames[index]).iter().enumerate() {
        for (x, c) in row.chars().enumerate() {
            let Some(token) = Token::from_char(c, layer.color) else {
                continue;
            };
            let (r, g, b) = token.of(palette, now.state);
            cr.set_source_rgba(r, g, b, alpha);
            let (px, py) = (x as f64 * cell, y as f64 * cell);
            cr.rectangle(left + px, top.round() + py, cell, cell);
            let _ = cr.fill();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::Theme;
    use gtk4::cairo::{Format, ImageSurface};

    fn picture(theme: &Theme, state: State, time: f64, level: f64) -> Vec<u8> {
        let (w, h) = (
            i32::from(theme.waveform.width),
            i32::from(theme.waveform.height),
        );
        let mut surface = ImageSurface::create(Format::ARgb32, w, h).unwrap();
        {
            let cr = Context::new(&surface).unwrap();
            let now = Moment {
                state,
                time,
                level,
                bars: &[level as f32; 20],
            };
            draw(
                &cr,
                (f64::from(w), f64::from(h)),
                &theme.layer,
                &theme.dark,
                now,
            );
        }
        let pixels = surface.data().unwrap().to_vec();
        pixels
    }

    /// A joke must not cost the reader what the app is doing.
    #[test]
    fn layered_builtins_look_different_in_every_state() {
        use State::{Done, Error, Listening, Ready, Thinking};
        for (id, raw) in crate::theme::BUILTIN {
            let theme = Theme::parse(raw).unwrap();
            if theme.layer.is_empty() {
                continue;
            }
            let looks = [Ready, Listening, Thinking, Done, Error]
                .map(|state| picture(&theme, state, 0.1, 0.5));
            for a in 0..looks.len() {
                for b in a + 1..looks.len() {
                    assert!(
                        looks[a] != looks[b],
                        "{id}: states {a} and {b} look the same"
                    );
                }
            }
            let quiet = picture(&theme, Listening, 0.1, 0.0);
            let loud = picture(&theme, Listening, 0.1, 1.0);
            assert!(quiet != loud, "{id}: does not react to the voice");
        }
    }

    #[test]
    fn a_sprite_is_checked_before_it_is_drawn() {
        let layer = |frames: &[&str]| Layer {
            kind: Kind::Sprite,
            frames: frames.iter().map(ToString::to_string).collect(),
            ..Layer::default()
        };
        let problems = |l: Layer| l.problems((100, 40)).join("\n");
        assert_eq!(problems(layer(&["#.#\n.#.", "...\n###"])), "");
        assert!(problems(layer(&["#.#\n.#"])).contains("every row must be 3"));
        assert!(problems(layer(&["#?#"])).contains("'?' is not one of"));
        assert!(problems(layer(&[])).contains("needs 1-8 frames"));
        let mut small = layer(&["########"]);
        small.w = 5;
        assert!(problems(small).contains("needs a bigger box"));
        let outside = Layer {
            x: 60,
            w: 50,
            ..Layer::default()
        };
        assert!(problems(outside).contains("within 1-100"));
    }
}

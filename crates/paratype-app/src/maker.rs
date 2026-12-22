//! "Describe a look": a language model picks colours, a character and words, and this
//! file builds the theme. The model never writes the theme itself, so a small local
//! model is enough and every result is readable.

use std::collections::HashMap;
use std::fmt::Write as _;

use crate::theme::{contrast, rgb, Theme};

type Rgb = (f64, f64, f64);

/// Characters with a calm and a talking picture.
const ART: &[(&str, &str)] = &[
    ("cat", include_str!("../../../art/cat.txt")),
    ("ghost", include_str!("../../../art/ghost.txt")),
    ("robot", include_str!("../../../art/robot.txt")),
    ("radio", include_str!("../../../art/radio.txt")),
    ("rocket", include_str!("../../../art/rocket.txt")),
    ("coffee", include_str!("../../../art/coffee.txt")),
    ("fish", include_str!("../../../art/fish.txt")),
];

const CHECK: &str = ".......#\n......##\n#....##.\n##..##..\n.####...\n..##....";
const BANG: &str = "##\n##\n##\n##\n..\n##";

/// Room for three looks.
pub const MAX_TOKENS: i32 = 420;

pub const INSTRUCTIONS: &str = "\
You design looks for a small floating bar that shows when someone is dictating. \
Read the wish and answer with three clearly different looks that all fit it. \
Separate them with a line of three dashes. Write each look as exactly these lines:
name: two or three words
background: a dark colour as #rrggbb
accent: a bright colour as #rrggbb, very different from the background
shape: square, soft or round
font: mono, sans or serif
character: cat, ghost, robot, radio, rocket, coffee, fish or none
wave: bars, line, dots or meter
stars: yes or no
listening: what it says while listening, at most four words, playful
thinking: what it says while working, at most four words, playful
Pick real colours that match the wish. Use the wish's language for the words. Output nothing else.";

pub fn examples() -> Vec<(String, String)> {
    vec![(
        "a haunted library at night".to_string(),
        "name: Quiet Haunting
background: #17131f
accent: #b7a3ff
shape: soft
font: serif
character: ghost
wave: dots
stars: no
listening: The walls listen…
thinking: Consulting the dead…
---
name: Candle Archive
background: #1e140c
accent: #ffb454
shape: square
font: serif
character: none
wave: line
stars: no
listening: Whisper, please…
thinking: Turning old pages…
---
name: Midnight Librarian
background: #0c1a1c
accent: #6fe3c4
shape: round
font: sans
character: cat
wave: bars
stars: yes
listening: Ears are up…
thinking: Checking the shelves…"
            .to_string(),
    )]
}

/// The themes in a model's answer, as TOML. Lines that make no sense fall back to a
/// default, so only an answer without any colours gives nothing.
pub fn themes(answer: &str, wish: &str) -> Vec<String> {
    answer
        .split("---")
        .filter_map(|look| build(look, wish))
        .take(3)
        .collect()
}

fn build(look: &str, wish: &str) -> Option<String> {
    let fields: HashMap<String, String> = look
        .lines()
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_lowercase(), v.trim().to_string()))
        .collect();
    let get = |key: &str| fields.get(key).map_or("", String::as_str);
    let accent = rgb(get("accent"))?;
    let background = rgb(get("background")).unwrap_or((0.08, 0.08, 0.1));

    let plain = |text: &str, limit: usize| -> String {
        let kept = text
            .chars()
            .filter(|c| !c.is_control() && !matches!(c, '"' | '\\'));
        kept.take(limit).collect::<String>().trim().to_string()
    };
    let radius = match get("shape") {
        "square" => 0,
        "round" => 20,
        _ => 8,
    };
    let (ui, preview) = match get("font") {
        "mono" => ("JetBrains Mono, monospace", "JetBrains Mono, monospace"),
        "serif" => ("Inter, sans-serif", "Georgia, serif"),
        _ => ("Inter, sans-serif", "Inter, sans-serif"),
    };
    let name = plain(get("name"), 40);
    let mut out = format!(
        "name = \"{}\"\ndescription = \"{}\"\n\n\
         [shape]\nradius = {radius}\npadding_x = 12\npadding_y = 6\ngap = {}\n\n\
         [fonts]\nui = \"{ui}\"\npreview = \"{preview}\"\n\n\
         [waveform]\nwidth = 150\nheight = 40\n\n\
         [words]\nlistening = \"{}\"\nthinking = \"{}\"\n",
        if name.is_empty() { "New look" } else { &name },
        plain(&format!("Made from: {wish}"), 100),
        if radius == 0 { 0 } else { 5 },
        plain(get("listening"), 32),
        plain(get("thinking"), 32),
    );
    layers(
        &mut out,
        get("character"),
        get("wave"),
        get("stars") == "yes",
    );
    out.push_str(&palette("dark", background, accent));
    out.push_str(&palette("light", background, accent));
    // The guarantee this file makes; also covered by a test.
    Theme::parse(&out).ok().map(|_| out)
}

fn layers(out: &mut String, character: &str, wave: &str, stars: bool) {
    let mut layer = |body: &str| {
        let _ = write!(out, "\n[[layer]]\n{body}\n");
    };
    if stars {
        layer("kind = \"stars\"\ncolor = \"muted\"\ncount = 18\nspeed = 3");
    }
    let art = ART.iter().find(|(name, _)| *name == character);
    // Where the wave and the signs go: beside the character, or the whole canvas.
    let (x, w) = if art.is_some() { (32, 66) } else { (2, 96) };
    if let Some((_, pictures)) = art {
        let (calm, talking) = pictures.split_once("\n\n").unwrap_or((pictures, pictures));
        let spot = "kind = \"sprite\"\ncolor = \"accent\"\nx = 2\ny = 0\nw = 26\nh = 100";
        let still = format!("frames = [\"\"\"\n{calm}\n\"\"\"]");
        layer(&format!(
            "{spot}\nwhen = [\"ready\", \"done\", \"error\"]\n{still}"
        ));
        layer(&format!(
            "{spot}\nwhen = [\"thinking\"]\nmotion = \"bob\"\n{still}"
        ));
        layer(&format!(
            "{spot}\nwhen = [\"listening\"]\nvoice = true\n\
             frames = [\"\"\"\n{calm}\n\"\"\", \"\"\"\n{}\n\"\"\"]",
            talking.trim_end()
        ));
    }
    let wave = match wave {
        "line" | "dots" | "meter" => wave,
        _ => "bars",
    };
    let wide = format!("x = {x}\nw = {w}");
    layer(&format!(
        "kind = \"line\"\ncolor = \"border\"\nwhen = [\"ready\"]\n{wide}\ny = 25\nh = 50"
    ));
    layer(&format!(
        "kind = \"{wave}\"\ncolor = \"accent\"\nwhen = [\"listening\"]\n{wide}\ny = 20\nh = 60"
    ));
    let middle = x + w / 2 - 12;
    let sign = format!("x = {middle}\nw = 24\ny = 15\nh = 70");
    layer(&format!(
        "kind = \"ring\"\ncolor = \"warn\"\nwhen = [\"thinking\"]\nmotion = \"spin\"\n\
         sweep = 250\nthickness = 3\n{sign}"
    ));
    layer(&format!(
        "kind = \"sprite\"\ncolor = \"ok\"\nwhen = [\"done\"]\n{sign}\nframes = [\"\"\"\n{CHECK}\n\"\"\"]"
    ));
    layer(&format!(
        "kind = \"sprite\"\ncolor = \"error\"\nwhen = [\"error\"]\nmotion = \"blink\"\n{sign}\n\
         frames = [\"\"\"\n{BANG}\n\"\"\"]"
    ));
}

fn mix(a: Rgb, b: Rgb, t: f64) -> Rgb {
    let one = |x: f64, y: f64| x + (y - x) * t;
    (one(a.0, b.0), one(a.1, b.1), one(a.2, b.2))
}

const BLACK: Rgb = (0.0, 0.0, 0.0);
const WHITE: Rgb = (1.0, 1.0, 1.0);

/// `color`, moved towards black or white until it can be read on every ground.
fn readable(color: Rgb, grounds: &[Rgb], ratio: f64, towards: Rgb) -> Rgb {
    let steps = (0..=50).map(|i| mix(color, towards, f64::from(i) / 50.0));
    // A little over the limit, because the colour is rounded to #rrggbb.
    let clear = |c: &Rgb| grounds.iter().all(|g| contrast(*c, *g) >= ratio + 0.1);
    steps.into_iter().find(clear).unwrap_or(towards)
}

fn palette(mode: &str, background: Rgb, accent: Rgb) -> String {
    let dark = mode == "dark";
    let (far, near) = if dark { (WHITE, BLACK) } else { (BLACK, WHITE) };
    // The surface keeps the wish's hue but is always really dark or really light.
    let surface = if dark {
        let limit = |c: &Rgb| contrast(*c, WHITE) >= 14.0;
        let steps = (0..=50).map(|i| mix(background, BLACK, f64::from(i) / 50.0));
        steps.into_iter().find(limit).unwrap_or(BLACK)
    } else {
        mix(mix(background, accent, 0.3), WHITE, 0.95)
    };
    let well = mix(surface, near, if dark { 0.35 } else { 0.5 });
    let chip = mix(surface, far, 0.08);
    let grounds = [surface, well];
    let strong = readable(accent, &[surface, chip], 3.0, far);
    let ink = if contrast(strong, BLACK) >= contrast(strong, WHITE) {
        BLACK
    } else {
        WHITE
    };
    let status = |c: Rgb| readable(c, &grounds, 4.5, far);
    let colors = [
        ("well", well),
        ("surface", surface),
        ("chip", chip),
        ("text", readable(mix(accent, far, 0.85), &grounds, 9.0, far)),
        (
            "muted",
            readable(mix(accent, far, 0.45), &grounds, 4.6, far),
        ),
        ("border", mix(surface, strong, 0.3)),
        ("accent", strong),
        ("accent_ink", ink),
        ("ok", status((0.29, 0.87, 0.5))),
        ("warn", status((0.98, 0.75, 0.14))),
        ("error", status((0.98, 0.44, 0.52))),
    ];
    let mut out = format!("\n[{mode}]\n");
    for (token, (r, g, b)) in colors {
        let byte = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        let _ = writeln!(
            out,
            "{token} = \"#{:02x}{:02x}{:02x}\"",
            byte(r),
            byte(g),
            byte(b)
        );
    }
    out
}

/// A file name for the theme: its name in plain letters, numbered if taken.
pub fn free_id(theme: &str, taken: &[String]) -> String {
    let name = Theme::parse(theme).map(|t| t.name).unwrap_or_default();
    let words: Vec<String> = name
        .to_lowercase()
        .replace('æ', "ae")
        .replace('ø', "oe")
        .replace('å', "aa")
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect();
    let base = if words.is_empty() {
        "new-look".to_string()
    } else {
        words.join("-")
    };
    let numbered = (2..).map(|n| format!("{base}-{n}"));
    std::iter::once(base.clone())
        .chain(numbered)
        .find(|id| !taken.contains(id))
        .unwrap_or(base)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_example_answer_becomes_three_themes() {
        let (wish, answer) = examples().remove(0);
        assert_eq!(themes(&answer, &wish).len(), 3);
    }

    #[test]
    fn every_choice_of_colour_and_character_is_readable() {
        let shades = [
            "#000000", "#ffffff", "#ff0000", "#00ff00", "#0000ff", "#808080", "#ffff00",
        ];
        let characters = ART.iter().map(|(name, _)| *name).chain(["none", "dragon"]);
        for character in characters {
            for background in shades {
                for accent in shades {
                    let look = format!(
                        "background: {background}\naccent: {accent}\ncharacter: {character}\nstars: yes"
                    );
                    let made = themes(&look, "x");
                    assert_eq!(made.len(), 1, "{character} {background} {accent}");
                }
            }
        }
    }

    #[test]
    fn a_hostile_answer_cannot_leave_its_string() {
        let look = "name: a\"\n[shape]\nradius = 99\naccent: #ff0000\nlistening: \\u001b\" x";
        let made = themes(look, "say \"hi\" \\ \u{1b}");
        assert_eq!(Theme::parse(&made[0]).unwrap().shape.radius, 8);
        assert!(themes("I cannot do that.", "x").is_empty());
    }

    #[test]
    fn ids_are_plain_and_never_taken() {
        let made = themes("name: Ærlig Cat!\naccent: #ff8800", "x").remove(0);
        assert_eq!(free_id(&made, &[]), "aerlig-cat");
        assert_eq!(free_id(&made, &["aerlig-cat".into()]), "aerlig-cat-2");
    }
}

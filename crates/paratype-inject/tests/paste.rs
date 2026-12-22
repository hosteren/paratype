//! Pasting where nothing can type directly (KDE and GNOME Wayland), checked with
//! stand-in tools. One test function: it changes this process's environment.

use std::fs;
use std::os::unix::fs::PermissionsExt;

use paratype_inject::inject_text;

#[test]
fn paste_reaches_terminals_and_puts_both_selections_back() {
    let dir = std::env::temp_dir().join(format!("paratype-paste-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let tool = |name: &str, body: &str| {
        let path = dir.join(name);
        let script = format!("#!/bin/sh\ncd '{}' || exit 1\n{body}\n", dir.display());
        fs::write(&path, script).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    };
    tool(
        "wl-copy",
        r#"f=clipboard; [ "$1" = --primary ] && { f=primary; shift; }
[ "$1" = --clear ] && { : > $f; exit 0; }
/bin/cat > $f"#,
    );
    tool(
        "wl-paste",
        r#"f=clipboard; [ "$1" = --primary ] && { f=primary; shift; }
[ -s $f ] || exit 1
[ "$1" = -l ] && { echo text/plain; exit 0; }
/bin/cat $f"#,
    );
    // What a terminal would find in each selection when the keys arrive.
    tool(
        "ydotool",
        r#"echo "$@" > keys; /bin/cat clipboard > seen-clipboard; /bin/cat primary > seen-primary"#,
    );
    std::env::set_var("PATH", &dir);
    std::env::set_var("WAYLAND_DISPLAY", "test");

    let read = |name: &str| fs::read_to_string(dir.join(name)).unwrap_or_default();
    let set = |name: &str, text: &str| fs::write(dir.join(name), text).unwrap();

    set("clipboard", "old copy");
    set("primary", "old selection");
    assert_eq!(inject_text("dictated", true).unwrap(), "wl-copy+ydotool");
    // Shift+Insert: Ctrl+V is not paste in a terminal.
    assert_eq!(read("keys").trim(), "key 42:1 110:1 110:0 42:0");
    assert_eq!(read("seen-clipboard"), "dictated");
    assert_eq!(read("seen-primary"), "dictated");
    assert_eq!(read("clipboard"), "old copy");
    assert_eq!(read("primary"), "old selection");

    // Nothing was selected: the dictation must not stay behind on middle click.
    set("primary", "");
    inject_text("dictated", true).unwrap();
    assert_eq!(read("seen-primary"), "dictated");
    assert_eq!(read("primary"), "");

    // The keys could not be pressed: the text stays on the clipboard to paste by hand.
    tool("ydotool", "exit 1");
    assert_eq!(inject_text("dictated", true).unwrap(), "wl-copy");
    assert_eq!(read("clipboard"), "dictated");

    fs::remove_dir_all(dir).unwrap();
}

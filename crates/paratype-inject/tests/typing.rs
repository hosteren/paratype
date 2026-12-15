//! What actually reaches another window, checked with a stand-in `xdotool`.
//! One test function: it changes this process's environment.

use std::fs;
use std::os::unix::fs::PermissionsExt;

use paratype_inject::inject_text;

#[test]
fn typed_text_cannot_run_commands_or_become_options() {
    let dir = std::env::temp_dir().join(format!("paratype-typing-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let log = dir.join("args");
    let tool = dir.join("xdotool");
    fs::write(
        &tool,
        format!("#!/bin/sh\nprintf '%s\\0' \"$@\" > '{}'\n", log.display()),
    )
    .unwrap();
    fs::set_permissions(&tool, fs::Permissions::from_mode(0o755)).unwrap();
    std::env::set_var("PATH", &dir);
    std::env::set_var("DISPLAY", ":0");
    std::env::remove_var("WAYLAND_DISPLAY");

    let typed = |text: &str| {
        inject_text(text, false).unwrap();
        let raw = fs::read_to_string(&log).unwrap();
        raw.split_terminator('\0')
            .map(str::to_string)
            .collect::<Vec<_>>()
    };

    let args = typed("--workspace");
    assert_eq!(args[args.len() - 2..], ["--", "--workspace"]);

    let args = typed("echo hi\r\nrm -rf ~\u{1b}[A\u{2028}done\n");
    assert_eq!(args.last().unwrap(), "echo hi rm -rf ~[A done");

    fs::remove_dir_all(dir).unwrap();
}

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
    let input = dir.join("stdin");
    let tool = dir.join("xdotool");
    fs::write(
        &tool,
        format!(
            "#!/bin/sh\nprintf '%s\\0' \"$@\" > '{}'\n/bin/cat > '{}'\n",
            log.display(),
            input.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&tool, fs::Permissions::from_mode(0o755)).unwrap();
    std::env::set_var("PATH", &dir);
    std::env::set_var("DISPLAY", ":0");
    std::env::remove_var("WAYLAND_DISPLAY");

    let typed = |text: &str| {
        inject_text(text, false).unwrap();
        let raw = fs::read_to_string(&log).unwrap();
        let args = raw
            .split_terminator('\0')
            .map(str::to_string)
            .collect::<Vec<_>>();
        (args, fs::read_to_string(&input).unwrap())
    };

    // The text is on stdin: it is never an option, and never in argv for other
    // users to read from /proc.
    let (args, stdin) = typed("--workspace");
    assert_eq!(args[args.len() - 2..], ["--file", "-"]);
    assert!(!args.iter().any(|a| a.contains("workspace")));
    assert_eq!(stdin, "--workspace");

    let (_, stdin) = typed("echo hi\r\nrm -rf ~\u{1b}[A\u{2028}done\n");
    assert_eq!(stdin, "echo hi rm -rf ~[A done");

    // A tab would make zsh expand the word under the cursor.
    let (_, stdin) = typed("$(id)\t.");
    assert_eq!(stdin, "$(id) .");

    fs::remove_dir_all(dir).unwrap();
}

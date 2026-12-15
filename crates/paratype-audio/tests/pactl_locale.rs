//! `pactl` translates its field names, so it must be read in the C locale.

use std::fs;
use std::os::unix::fs::PermissionsExt;

use paratype_audio::list_input_devices;

const GERMAN_PACTL: &str = r#"#!/bin/sh
if [ "$1" = get-default-source ]; then echo mic; exit 0; fi
if [ "$LC_ALL" = C ]; then
    printf 'Source #1\n\tName: mic\n\tDescription: Test mic\n'
else
    printf 'Quelle #1\n\tName: mic\n\tBeschreibung: Test mic\n'
fi
"#;

#[test]
fn device_names_survive_a_translated_desktop() {
    let dir = std::env::temp_dir().join(format!("paratype-pactl-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let tool = dir.join("pactl");
    fs::write(&tool, GERMAN_PACTL).unwrap();
    fs::set_permissions(&tool, fs::Permissions::from_mode(0o755)).unwrap();
    std::env::set_var("PATH", &dir);
    std::env::set_var("LC_ALL", "de_DE.UTF-8");

    let devices = list_input_devices().unwrap();
    assert_eq!(devices.len(), 1);
    assert_eq!(devices[0].name, "Test mic");
    assert!(devices[0].is_default);

    fs::remove_dir_all(dir).unwrap();
}

//! What the app keeps between runs (`settings`): the theme, the pages seen and the problems solved, saved by one
//! shell and read by the next; a file that can't be read put aside; and the tests' own shells keeping nothing.

use std::path::PathBuf;

use egui_kittest::Harness;
use vib_app::look;
use vib_app::settings::{FILE, Saved, Settings};
use vib_app::shell::Shell;

/// A folder of the test's own, empty.
fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vib-app-settings-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn harness(settings: Settings) -> Harness<'static, Shell> {
    let mut settings = Some(settings);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_eframe(move |cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {})).with_settings(settings.take().expect("built once"))
    });
    h.run();
    h
}

fn read(path: &std::path::Path) -> Saved {
    serde_json::from_str(&std::fs::read_to_string(path).expect("saved")).expect("parses")
}

#[test]
fn the_theme_the_pages_seen_and_the_problems_solved_carry_to_the_next_run() {
    let path = folder("carry").join(FILE);
    let mut h = harness(Settings::at(path.clone()));
    let first = h.state().order()[0].attr.clone();
    let second = h.state().order()[1].attr.clone();
    assert!(h.state().seen(&first), "the page it opens on is seen");
    assert_eq!(read(&path).seen, [first.clone()].into(), "saved as soon as it's shown");

    h.state_mut().set_theme("Dark");
    h.state_mut().show(&second);
    h.state_mut().practice().mark_solved(&first, "a-problem");
    h.run();
    let saved = read(&path);
    assert_eq!(saved.theme.as_deref(), Some("Dark"));
    assert_eq!(saved.seen, [first.clone(), second.clone()].into());
    assert_eq!(saved.solved[&first], ["a-problem".to_string()].into());
    drop(h);

    let h = harness(Settings::at(path.clone()));
    assert_eq!(h.state().theme().name, "Dark", "the next run starts in the theme left");
    assert!(h.state().seen(&second));
    assert!(h.state().practice_solved(&first, "a-problem"));
}

#[test]
fn a_file_that_cant_be_read_is_put_aside_not_written_over() {
    let dir = folder("bad");
    let path = dir.join(FILE);
    std::fs::write(&path, "{ not json").unwrap();
    let h = harness(Settings::at(path.clone()));
    assert_eq!(h.state().theme().name, "Light", "the defaults");
    assert_eq!(
        std::fs::read_to_string(dir.join(format!("{FILE}.bad"))).unwrap(),
        "{ not json",
        "kept beside it"
    );
    assert!(
        read(&path).seen.contains(&h.state().current().attr),
        "a fresh file in its place"
    );
}

#[test]
fn a_shell_without_settings_keeps_nothing() {
    let mut h = harness(Settings::none());
    h.state_mut().set_theme("Dark");
    h.run();
    assert!(h.state().settings().path().is_none());
    assert_eq!(h.state().settings().saved(), &Saved::default(), "nothing kept");
}

#[test]
fn the_file_is_found_where_vib_settings_points() {
    // the only test here that reads the environment, which it doesn't change
    if let Some(dir) = std::env::var_os("VIB_SETTINGS").filter(|d| !d.is_empty()) {
        assert_eq!(vib_app::settings::default_path(), Some(PathBuf::from(dir).join(FILE)));
    } else if let Some(path) = vib_app::settings::default_path() {
        assert!(
            path.ends_with(PathBuf::from("vib-tutorial").join(FILE)),
            "{}",
            path.display()
        );
    }
}

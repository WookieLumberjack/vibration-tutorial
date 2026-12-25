//! What the app keeps between runs (`settings`): the theme, the pages seen and the problems solved, saved by one
//! shell and read by the next; a file that can't be read put aside; and the tests' own shells keeping nothing.

use std::path::PathBuf;

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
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

#[test]
fn a_pages_first_visit_puts_up_its_strip_once() {
    let path = folder("strip").join(FILE);
    let mut h = harness(Settings::at(path.clone()));
    assert!(h.state().strip_showing(), "the first page, first shown");
    h.get_by_label("The course starts here.");
    h.get_by_label("F1 opens the page's notes.");
    h.get_by_label("Close the first-visit strip").click();
    h.run();
    assert!(!h.state().strip_showing(), "closed");

    let second = h.state().order()[1].clone();
    h.state_mut().set_list(false); // the course list names the pages too
    h.state_mut().show(&second.attr);
    h.run();
    h.run();
    assert!(h.state().strip_showing(), "the next page's first visit");
    let built_on = &second.builds_on[0];
    let title = h
        .state()
        .order()
        .iter()
        .find(|p| &p.attr == built_on)
        .unwrap()
        .title
        .clone();
    h.get_by_label(&title).click(); // back to the page it builds on, by its link
    h.run();
    h.run();
    assert_eq!(&h.state().current().attr, built_on);
    assert!(
        !h.state().strip_showing(),
        "seen already: no strip, and the other page's went when it was left"
    );
    drop(h);

    let mut h = harness(Settings::at(path));
    h.state_mut().show(&second.attr);
    h.run();
    h.run();
    assert!(!h.state().strip_showing(), "seen in an earlier run");
}

#[test]
fn try_it_sets_up_the_first_goals_trial() {
    let mut h = harness(Settings::none());
    let goal = h.state().current().goals[0].clone();
    h.get_by_label("Try it").click();
    h.step(); // a frame: running, it keeps repainting
    h.step();
    assert!(!h.state().strip_showing(), "done with it");
    assert!(
        h.state_mut().page_mut().running(),
        "trial {} set up and running",
        goal.trial
    );
}

#[test]
fn every_pages_goals_and_what_it_builds_on_are_there() {
    let h = harness(Settings::none());
    let order: Vec<_> = h.state().order().to_vec();
    for (i, page) in order.iter().enumerate() {
        assert_eq!(
            page.builds_on.is_empty(),
            i == 0,
            "{}: builds on an earlier page",
            page.attr
        );
        for attr in &page.builds_on {
            let at = order.iter().position(|p| &p.attr == attr);
            assert!(at.is_some_and(|j| j < i), "{}: {attr} is an earlier page", page.attr);
        }
        assert!(!page.goals.is_empty(), "{}: its goals", page.attr);
        let made = vib_app::page::make(page);
        let trials = made.trial_names().len();
        for goal in &page.goals {
            assert!(
                (1..=trials).contains(&goal.trial),
                "{}: trial {} of {trials}",
                page.attr,
                goal.trial
            );
        }
    }
}

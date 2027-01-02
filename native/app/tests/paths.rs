//! A path through the course (`links.PATHS`, #950 B8 C-2): Previous and Next follow its pages, a group's progress
//! and recap count its pages in the group, its end shows once with a Review of its problems, and the path followed
//! is kept between runs.

use std::path::PathBuf;

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::look;
use vib_app::settings::{FILE, Saved, Settings};
use vib_app::shell::Shell;

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vib-app-paths-{name}-{}", std::process::id()));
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
    h.state_mut().set_list(true); // the list shown, as a reader who opened it (a 1280 px window starts it folded)
    h.run();
    h
}

fn at(h: &Harness<'_, Shell>, attr: &str) -> usize {
    h.state().order().iter().position(|p| p.attr == attr).expect("a page")
}

/// What's saved when `attrs` have every goal met, following `path`.
fn done(attrs: &[String], path: Option<&str>) -> Saved {
    let pages: Vec<_> = vib_app::data::course()
        .into_iter()
        .flat_map(|g| g.pages)
        .filter(|p| attrs.contains(&p.attr))
        .collect();
    Saved {
        seen: pages.iter().map(|p| p.attr.clone()).collect(),
        trials_tried: pages
            .iter()
            .map(|p| {
                (
                    p.attr.clone(),
                    p.goals.iter().map(|g| named(&p.attr, g.trial)).collect(),
                )
            })
            .collect(),
        solved: pages
            .iter()
            .map(|p| (p.attr.clone(), p.goals.iter().map(|g| g.problem.clone()).collect()))
            .collect(),
        path: path.map(Into::into),
        ..Saved::default()
    }
}

fn essentials() -> Vec<String> {
    vib_app::data::paths()
        .into_iter()
        .find(|p| p.name == "Essentials")
        .expect("Essentials")
        .pages
}

#[test]
fn next_and_previous_follow_the_path() {
    let mut h = harness(Settings::none());
    assert!(h.query_by_label("Path:").is_some(), "the picker over the course list");
    h.state_mut().set_path(Some("Essentials"));
    let path = essentials();
    for pair in path.windows(2) {
        h.state_mut().show(&pair[0]);
        assert_eq!(h.state().step_page(1), Some(at(&h, &pair[1])), "Next from {}", pair[0]);
        h.state_mut().show(&pair[1]);
        assert_eq!(
            h.state().step_page(-1),
            Some(at(&h, &pair[0])),
            "Previous from {}",
            pair[1]
        );
    }
    assert_eq!(h.state().step_page(1), None, "the path's last page: no Next");
    // a page off the path: the nearest on it either way
    let off = h
        .state()
        .order()
        .iter()
        .position(|p| !path.contains(&p.attr))
        .expect("a page off it");
    let attr = h.state().order()[off].attr.clone();
    h.state_mut().show(&attr);
    let next = h.state().step_page(1).expect("on along the path");
    assert!(next > off && path.contains(&h.state().order()[next].attr));
    h.state_mut().set_path(None);
    assert_eq!(h.state().step_page(1), Some(off + 1), "the whole course: the next page");
}

#[test]
fn a_groups_recap_on_a_path_needs_only_its_pages_on_the_path() {
    let path = essentials();
    let course = vib_app::data::course();
    // a group the path covers in part
    let (g, group) = course
        .iter()
        .enumerate()
        .find(|(_, g)| {
            let on = g.pages.iter().filter(|p| path.contains(&p.attr)).count();
            on > 0 && on < g.pages.len()
        })
        .expect("a group the path covers in part");
    let on: Vec<String> = group
        .pages
        .iter()
        .map(|p| p.attr.clone())
        .filter(|a| path.contains(a))
        .collect();
    for (followed, recaps) in [(Some("Essentials"), true), (None, false)] {
        let file = folder(&format!("recap-{recaps}")).join(FILE);
        std::fs::write(&file, serde_json::to_string(&done(&on, followed)).unwrap()).unwrap();
        let mut h = harness(Settings::at(file.clone()));
        h.run();
        let (d, total) = h.state().group_progress(g);
        assert_eq!(d == total, recaps, "{}: {d}/{total}", group.name);
        assert_eq!(
            h.state().recap_showing() == Some(group.name.as_str()),
            recaps,
            "{followed:?}"
        );
        if recaps {
            // #1073 CRS1-2: it recaps the pages read, names the rest, and reviews only the pages read
            let text = h.state().recap_text(g);
            let skipped = group
                .pages
                .iter()
                .find(|p| !on.contains(&p.attr))
                .expect("a page skipped");
            assert!(text.starts_with("On this path,"), "{text}");
            assert!(text.contains(&format!("Not on it: {}", skipped.title)), "{text}");
            h.get_by_label(&format!("Review: {}", group.name)).click();
            h.run();
            let queue: Vec<String> = h
                .state_mut()
                .practice()
                .review_queue()
                .into_iter()
                .map(|(a, _)| a.to_string())
                .collect();
            assert!(!queue.is_empty() && queue.iter().all(|a| on.contains(a)), "{queue:?}");
            drop(h);
            // the whole group done later, on the whole course: its own recap, once
            let all: Vec<String> = group.pages.iter().map(|p| p.attr.clone()).collect();
            let mut saved = done(&all, None);
            saved.recapped = [format!("{} · Essentials", group.name)].into();
            std::fs::write(&file, serde_json::to_string(&saved).unwrap()).unwrap();
            let mut h = harness(Settings::at(file.clone()));
            h.run();
            assert_eq!(h.state().recap_showing(), Some(group.name.as_str()));
            assert_eq!(h.state().recap_text(g), group.recap, "the group's own");
        }
    }
}

#[test]
fn a_path_done_shows_its_end_once_with_a_review() {
    let file = folder("end").join(FILE);
    std::fs::write(
        &file,
        serde_json::to_string(&done(&essentials(), Some("Essentials"))).unwrap(),
    )
    .unwrap();
    let mut h = harness(Settings::at(file.clone()));
    h.run();
    assert_eq!(h.state().path_end_showing(), Some("Essentials"));
    let saved: Saved = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    assert!(saved.paths_done.contains("Essentials"), "kept: it shows once");
    h.get_by_label("Review: Essentials").click();
    h.run();
    assert_eq!(h.state().path_end_showing(), None);
    assert!(
        h.state_mut().practice().review().is_some(),
        "a round of the path's problems"
    );
    drop(h);
    let mut h = harness(Settings::at(file));
    h.run();
    assert_eq!(h.state().path_end_showing(), None, "not again");
}

#[test]
fn the_path_followed_carries_to_the_next_run() {
    let file = folder("carry").join(FILE);
    let mut h = harness(Settings::at(file.clone()));
    h.state_mut().set_path(Some("Testing"));
    h.run();
    drop(h);
    let h = harness(Settings::at(file));
    assert_eq!(h.state().path(), Some("Testing"));
}

/// Page `attr`'s trial `n` (from 1, as a goal numbers it) by name, as the settings keep it.
fn named(attr: &str, n: usize) -> String {
    vib_app::page::trial_names(attr)[n - 1].clone()
}

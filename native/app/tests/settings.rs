//! What the app keeps between runs (`settings`): the theme, the pages seen and the problems solved, saved by one
//! shell and read by the next; a file that can't be read put aside; and the tests' own shells keeping nothing.

use std::path::PathBuf;

use eframe::egui;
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
fn the_size_carries_to_the_next_run() {
    let path = folder("size").join(FILE);
    let mut h = harness(Settings::at(path.clone()));
    assert_eq!(read(&path).size, None, "100 % isn't written");
    h.ctx.set_zoom_factor(1.5); // as the Size box or Ctrl+= sets it
    h.run();
    assert_eq!(read(&path).size, Some(150));
    drop(h);
    let h = harness(Settings::at(path.clone()));
    assert_eq!(h.state().size(), 1.5);
    assert_eq!(h.ctx.zoom_factor(), 1.5, "the next run opens at the size left");
}

#[test]
fn the_notes_server_is_on_unless_the_file_turns_it_off() {
    // the switch shows in the file the app writes, an older file without it keeps the server on, and a reader's
    // "serve_notes": false stays false as the app saves the rest round it
    let path = folder("serve").join(FILE);
    let mut h = harness(Settings::at(path.clone()));
    h.ctx.set_zoom_factor(1.5);
    h.run();
    let written = std::fs::read_to_string(&path).unwrap();
    assert!(
        written.contains("\"serve_notes\": true"),
        "the file shows the switch:\n{written}"
    );
    drop(h);
    let older: Saved = serde_json::from_str(r#"{"theme": "Dark"}"#).unwrap();
    assert!(older.serve_notes.0, "an older file: the server on");
    std::fs::write(
        &path,
        written.replace("\"serve_notes\": true", "\"serve_notes\": false"),
    )
    .unwrap();
    let mut h = harness(Settings::at(path.clone()));
    h.ctx.set_zoom_factor(1.0);
    h.run();
    assert!(!read(&path).serve_notes.0, "kept as the reader set it");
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
    assert!(
        h.query_by_label("F1 opens the page's notes.").is_none(),
        "no notes here (this shell has no folder of them): no F1 to name"
    );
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
    // Deriving's first goal's trial predicts, its second's doesn't: before play the strip offers the second (#1073
    // WLK-3), which would otherwise run and show the first's answer unasked.
    let mut h = harness(Settings::none());
    h.state_mut().show("deriving_page");
    h.run();
    let goals = h.state().current().goals.clone();
    let b = h.state_mut().page_mut().trial_box().unwrap();
    assert!(b.predicts(goals[0].trial - 1) && !b.predicts(goals[1].trial - 1));
    h.get_by_label("Try it").click();
    h.step(); // a frame: running, it keeps repainting
    h.step();
    assert!(!h.state().strip_showing(), "done with it");
    assert!(
        h.state().trial_tried("deriving_page", goals[1].trial - 1),
        "the second goal's trial"
    );
    assert!(h.state_mut().page_mut().running(), "set up and running");
}

#[test]
fn before_play_the_strip_offers_no_trial_that_would_answer_a_prediction() {
    // Every goal's trial on the Single oscillator predicts: the strip asks the reader to handle it first.
    let mut h = harness(Settings::none());
    h.run();
    assert!(h.state().strip_showing());
    assert!(h.query_by_label("Try it").is_none(), "no Try it before play");
    h.get_by_label_contains("First, handle it");
    h.state_mut().page_mut().trial_box().unwrap().played = true;
    h.run();
    h.get_by_label("Try it"); // after play: its prediction is asked first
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

#[test]
fn the_trials_tried_carry_to_the_next_run() {
    let path = folder("tried").join(FILE);
    let mut h = harness(Settings::at(path.clone()));
    h.state_mut().show("deriving_page");
    h.run();
    let page = h.state().current().clone();
    let goal = page.goals[1].clone(); // the first whose trial asks nothing, which the strip offers
    h.get_by_label("Try it").click(); // the strip's: as if picked in Things to try
    h.step();
    h.step();
    assert!(h.state().trial_tried(&page.attr, goal.trial - 1));
    let kept = read(&path);
    assert_eq!(
        kept.trials_tried[&page.attr],
        [named(&page.attr, goal.trial)].into(),
        "kept by its name"
    );
    assert!(
        !std::fs::read_to_string(&path).unwrap().contains("\"tried\""),
        "and not by number"
    );
    drop(h);

    let mut h = harness(Settings::at(path));
    assert!(
        h.state().trial_tried(&page.attr, goal.trial - 1),
        "known before the page is built"
    );
    h.state_mut().show(&page.attr);
    h.run();
    let tried = h.state_mut().page_mut().trial_box().map(|b| b.tried.clone());
    assert_eq!(
        tried,
        Some([goal.trial - 1].into()),
        "and put back in its Things to try"
    );
}

#[test]
fn a_file_that_kept_the_trials_by_number_carries_over_by_name() {
    // 0.5.0 numbered Simulation's twelve trials; 0.6.0 cut 5, 7 and 10 (#1073 TST1).
    let path = folder("tried-then").join(FILE);
    let old = r#"{"seen": ["sdof_page", "sim_page"], "tried": {"sdof_page": [1, 3], "sim_page": [1, 5, 8, 12, 99]}}"#;
    std::fs::write(&path, old).unwrap();
    let mut h = harness(Settings::at(path.clone()));
    let sim = vib_app::page::trial_names("sim_page");
    let at = |name: &str| sim.iter().position(|n| n == name).expect(name);
    let mut expect = vec![
        0,
        at("Friction: a straight-line decay"),
        at("Tuned mass damper (Den Hartog)"),
    ];
    expect.sort_unstable();
    for (n, name) in sim.iter().enumerate() {
        assert_eq!(
            h.state().trial_tried("sim_page", n),
            expect.contains(&n),
            "Simulation's trial {} ({name})",
            n + 1
        );
    }
    assert!(h.state().trial_tried("sdof_page", 0) && h.state().trial_tried("sdof_page", 2));
    assert!(!h.state().trial_tried("sdof_page", 1));

    h.state_mut().show("pendulum_page"); // a page newly seen: the file is written
    h.run();
    drop(h);
    let kept = read(&path);
    assert!(kept.tried.is_empty(), "the numbers aren't written back");
    let names = |ns: &[usize]| {
        ns.iter()
            .map(|&n| sim[n].clone())
            .collect::<std::collections::BTreeSet<_>>()
    };
    assert_eq!(kept.trials_tried["sim_page"], names(&expect), "a cut trial dropped");
    assert!(kept.trials_tried["sdof_page"].contains(&named("sdof_page", 3)));
}

#[test]
fn a_page_is_ticked_once_every_goal_is_met() {
    let h = harness(Settings::none());
    let page = h.state().order()[2].clone();
    drop(h);
    let all = |skip_last: bool| {
        let goals = &page.goals[..page.goals.len() - usize::from(skip_last)];
        Saved {
            seen: [page.attr.clone()].into(),
            trials_tried: [(
                page.attr.clone(),
                goals.iter().map(|g| named(&page.attr, g.trial)).collect(),
            )]
            .into(),
            solved: [(
                page.attr.clone(),
                page.goals.iter().map(|g| g.problem.clone()).collect(),
            )]
            .into(),
            ..Saved::default()
        }
    };
    for (skip_last, ticked) in [(true, false), (false, true)] {
        let path = folder(&format!("tick-{skip_last}")).join(FILE);
        std::fs::write(&path, serde_json::to_string(&all(skip_last)).unwrap()).unwrap();
        let mut h = harness(Settings::at(path));
        h.state_mut().show(&page.attr);
        h.run();
        assert_eq!(
            h.state().page_done(2),
            ticked,
            "every goal's trial tried and problem solved"
        );
        let label = format!("✓ {}", page.title);
        assert_eq!(h.query_by_label(&label).is_some(), ticked, "{label} in the course list");
    }
}

/// What's saved when `pages` have every goal met.
fn done(pages: &[vib_app::data::PageInfo]) -> Saved {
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
        ..Saved::default()
    }
}

#[test]
fn a_group_counts_its_pages_done_and_is_ticked_once_all_are() {
    let group = vib_app::data::course().remove(0);
    let n = group.pages.len();
    assert!(n > 1, "a group of several pages, so 1/N shows between none and all");
    for (k, label) in [
        (0, group.name.clone()),
        (1, format!("{} 1/{n}", group.name)),
        (n, format!("✓ {}", group.name)),
    ] {
        let path = folder(&format!("group-{k}")).join(FILE);
        std::fs::write(&path, serde_json::to_string(&done(&group.pages[..k])).unwrap()).unwrap();
        let mut h = harness(Settings::at(path));
        h.run();
        assert_eq!(h.state().group_progress(0), (k, n), "{k} of the group's pages done");
        assert_eq!(h.state().group_label(0), label);
        assert!(
            h.query_by_label(&label).is_some(),
            "{label} heads the group in the course list"
        );
    }
}

#[test]
fn a_finished_group_recaps_once_and_its_review_is_kept() {
    let group = vib_app::data::course().remove(0);
    let path = folder("recap").join(FILE);
    std::fs::write(&path, serde_json::to_string(&done(&group.pages)).unwrap()).unwrap();
    let mut h = harness(Settings::at(path.clone()));
    h.run();
    assert_eq!(
        h.state().recap_showing(),
        Some(group.name.as_str()),
        "the group done: its recap"
    );
    h.get_by_label_contains(&group.recap[..40]);
    assert!(read(&path).recapped.contains(&group.name), "kept: it shows once");
    h.get_by_label(&format!("Review: {}", group.name)).click();
    h.run();
    assert_eq!(h.state().recap_showing(), None, "the review started: the strip goes");
    assert!(h.state_mut().practice().open, "in Practice");
    assert!(h.state_mut().practice().review().is_some(), "a round under way");
    for _ in 0..vib_app::practice::ROUND {
        h.state_mut().practice().next_in_review();
    }
    h.run();
    assert_eq!(read(&path).reviewed.get(&group.name), Some(&1), "the round kept");
    drop(h);
    let mut h = harness(Settings::at(path));
    h.run();
    assert_eq!(h.state().recap_showing(), None, "shown once, not every run");
    assert_eq!(h.state_mut().practice().reviewed().get(&group.name), Some(&1));
}

#[test]
fn a_done_groups_recap_reopens_from_the_course_list() {
    let course = vib_app::data::course();
    let path = folder("reopen").join(FILE);
    let mut saved = done(&course[0].pages);
    saved.recapped = [course[0].name.clone()].into(); // shown in an earlier run
    std::fs::write(&path, serde_json::to_string(&saved).unwrap()).unwrap();
    let mut h = harness(Settings::at(path));
    h.state_mut().set_list(true);
    h.run();
    assert_eq!(h.state().recap_showing(), None, "not put up again by itself");
    let buttons = h.query_all_by_label("Recap").count();
    assert_eq!(buttons, 1, "only the group done has one (its header open)");
    h.get_by_label("Recap").click();
    h.run();
    assert_eq!(
        h.state().recap_showing(),
        Some(course[0].name.as_str()),
        "back on asking"
    );
}

#[test]
fn every_page_done_shows_the_courses_end_once() {
    let pages: Vec<_> = vib_app::data::course().into_iter().flat_map(|g| g.pages).collect();
    let path = folder("end").join(FILE);
    std::fs::write(&path, serde_json::to_string(&done(&pages[..pages.len() - 1])).unwrap()).unwrap();
    let mut h = harness(Settings::at(path.clone()));
    h.run();
    assert!(!h.state().ending_showing(), "not while a page is left");
    drop(h);
    std::fs::write(&path, serde_json::to_string(&done(&pages)).unwrap()).unwrap();
    let mut h = harness(Settings::at(path.clone()));
    h.run();
    assert!(h.state().ending_showing(), "every page done: the course's end");
    assert!(read(&path).finished, "kept: it shows once");
    h.get_by_label("The closing note").click();
    h.run();
    assert_eq!(
        h.state().current().attr,
        pages.last().unwrap().attr,
        "on the last page, its note"
    );
    assert!(!h.state().ending_showing());
    drop(h);
    let mut h = harness(Settings::at(path));
    h.run();
    assert!(!h.state().ending_showing(), "shown once, not every run");
}

#[test]
fn the_windows_place_is_kept_as_it_closes() {
    // #950 B7 (U-5): the window's size (and where the platform says, its corner) written as the app closes, for
    // main.rs to open it there next time
    use eframe::App;
    let path = folder("place").join(FILE);
    let mut h = harness(Settings::at(path.clone()));
    // where the platform says the window is (kittest says nothing of it)
    let info = h.input_mut().viewports.entry(egui::ViewportId::ROOT).or_default();
    info.inner_rect = Some(egui::Rect::from_min_size(
        egui::pos2(108.0, 90.0),
        egui::vec2(1280.0, 800.0),
    ));
    info.outer_rect = Some(egui::Rect::from_min_size(
        egui::pos2(100.0, 60.0),
        egui::vec2(1296.0, 838.0),
    ));
    h.run_steps(2);
    let place = h.state().place().expect("the window's place noted");
    assert_eq!(
        (place.x, place.y, place.width, place.height),
        (Some(100.0), Some(60.0), 1280.0, 800.0)
    );
    h.state_mut().on_exit();
    assert_eq!(read(&path).window, Some(place));
    assert_eq!(
        Settings::at(path).saved().window,
        Some(place),
        "read back by the next run"
    );
}

#[test]
fn the_windows_place_is_kept_at_100_percent_whatever_the_size() {
    // #950 U3-1: the platform's rectangles are in points, which Size scales, and main.rs opens the window at 100 %
    // before Size is applied: kept in points, a 1500 px window at 150 % came back 1000 px, then 667 px.
    let path = folder("place-zoom").join(FILE);
    let mut h = harness(Settings::at(path.clone()));
    h.ctx.set_zoom_factor(1.5);
    h.run();
    let info = h.input_mut().viewports.entry(egui::ViewportId::ROOT).or_default();
    info.inner_rect = Some(egui::Rect::from_min_size(
        egui::pos2(72.0, 60.0),
        egui::vec2(1000.0, 600.0),
    ));
    info.outer_rect = Some(egui::Rect::from_min_size(
        egui::pos2(66.0, 40.0),
        egui::vec2(1012.0, 626.0),
    ));
    h.run_steps(2);
    let place = h.state().place().expect("the window's place noted");
    assert_eq!(
        (place.x, place.y, place.width, place.height),
        (Some(99.0), Some(60.0), 1500.0, 900.0),
        "1000 × 600 points at 150 % is a 1500 × 900 window"
    );
}

#[test]
fn the_strip_names_f1_where_the_page_has_notes() {
    // #950 B7 (U-7): a folder holding the first page's notes, so F1 has something to open
    let notes = folder("strip-notes");
    let mut settings = Some(Settings::at(folder("strip-notes-settings").join(FILE)));
    let first = vib_app::data::course()[0].pages[0].attr.clone();
    std::fs::write(
        notes.join(format!("{first}.html")),
        "<!doctype html><title>notes</title>",
    )
    .unwrap();
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_eframe(move |cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(Some(notes.clone()), Box::new(|_| {})).with_settings(settings.take().expect("built once"))
    });
    h.run();
    assert!(h.state().strip_showing());
    h.get_by_label("F1 opens the page's notes.");
}

/// Page `attr`'s trial `n` (from 1, as a goal numbers it) by name, as the settings keep it.
fn named(attr: &str, n: usize) -> String {
    vib_app::page::trial_names(attr)[n - 1].clone()
}

#[test]
fn every_pages_trials_have_names_of_their_own() {
    // The settings keep a trial tried by its name, so two with one name would share a ✓.
    for built in vib_app::page::PAGES {
        let names = vib_app::page::trial_names(built.attr);
        let unique: std::collections::BTreeSet<_> = names.iter().collect();
        assert_eq!(unique.len(), names.len(), "{}: {names:?}", built.attr);
        assert!(!names.is_empty(), "{} has Things to try", built.attr);
    }
}

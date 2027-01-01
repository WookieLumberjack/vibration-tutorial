//! The Practice window, run headless in the shell and read through AccessKit (egui_kittest): a number marked (right, out by a slip, not a number), a
//! prediction run on the page once it's answered, a spec checked on the page and its design, the hint's link into
//! the notes, Next unsolved, the filter, following the page, and every control named.

use std::cell::RefCell;
use std::f64::consts::TAU;
use std::rc::Rc;

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use vib_app::look;
use vib_app::shell::{Opener, Shell};

fn harness(notes: Option<std::path::PathBuf>, opener: Opener) -> Harness<'static, Shell> {
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_eframe(move |cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(notes, opener)
    });
    h.run();
    h
}

fn quiet() -> Opener {
    Box::new(|_| {})
}

/// The Practice window open at the Single oscillator's problem `key`, from the draws of `seed`.
fn asking(key: &str, seed: u64) -> Harness<'static, Shell> {
    let mut h = harness(None, quiet());
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::F2);
    h.run();
    h.state_mut().practice().show_problem("sdof_page", key, Some(seed));
    h.run();
    h
}

fn answer(h: &Harness<'_, Shell>, text: &str) {
    h.get_by_label("Your answer").click();
    h.get_by_label("Your answer").type_text(text);
}

#[test]
fn it_opens_on_the_pages_problems_and_marks_a_number() {
    let mut h = harness(None, quiet());
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::F2);
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("sdof_page", "natural-frequency")));
    h.get_by_label("1. Single oscillator  (0/19)");
    let mut h = asking("natural-frequency", 3);
    assert!(
        h.get_by_label("Your answer").accesskit_node().is_focused(),
        "the answer box takes the focus"
    );
    let right = h.state_mut().practice().asked().unwrap().answer();
    answer(&h, &format!("{}", right * TAU));
    h.get_by_label("Check").click();
    h.run();
    h.get_by_label_contains("you're out by a factor of 2π");
    assert!(
        !h.get_by_label("Solution").accesskit_node().is_disabled(),
        "offered once checked"
    );
    h.get_by_label("New numbers").click();
    h.run();
    let right = h.state_mut().practice().asked().unwrap().answer();
    answer(&h, &format!("{right}"));
    h.key_press(egui::Key::Enter);
    h.run();
    h.get_by_label_contains("Right: ");
    h.get_by_label("✓ Natural frequency");
    h.get_by_label("1. Single oscillator  (1/19)");
    assert!(h.state_mut().practice().is_solved("sdof_page", "natural-frequency"));
    h.get_by_label("New numbers").click();
    h.run();
    answer(&h, "abc");
    h.get_by_label("Check").click();
    h.run();
    h.get_by_label("That isn't a number.");
}

#[test]
fn a_prediction_runs_on_the_page_once_its_answered() {
    let mut h = asking("heavier", 0);
    assert!(
        h.get_by_label("Show on the page").accesskit_node().is_disabled(),
        "predict first"
    );
    h.get_by_label("Check").click();
    h.run();
    h.get_by_label("Pick one first.");
    let practice = h.state_mut().practice();
    let q = practice.asked().unwrap();
    let wrong = (0..q.choices().len()).find(|&i| i as f64 != q.answer()).unwrap();
    let choice = q.choices()[wrong].clone();
    h.get_by_label(&choice).click();
    h.run();
    h.get_by_label("Check").click();
    h.run_steps(3);
    h.get_by_label("Not that one.");
    h.get_by_label_contains("Solution:");
    // Predicted: the page runs it, plucked.
    h.get_by_label("Pause");
    assert!(!h.get_by_label("Show on the page").accesskit_node().is_disabled());
    assert!(!h.state_mut().practice().is_solved("sdof_page", "heavier"));
}

#[test]
fn a_spec_is_checked_on_the_page_and_its_design_meets_it() {
    let mut h = asking("settle-spec", 0);
    assert!(h.query_by_label("Your answer").is_none(), "answered on the page");
    h.get_by_label("Show on the page").click();
    h.run_steps(3);
    h.get_by_label("Check").click();
    h.run_steps(3);
    h.get_by_label_contains("Not yet: 1 of 3 not met.");
    h.get_by_label_contains("Time to settle within 2 %");
    h.get_by_label("Solution").click();
    h.run_steps(3);
    h.get_by_label("Show a design on the page").click();
    h.run_steps(3);
    h.get_by_label("Check").click();
    h.run_steps(3);
    h.get_by_label("It meets the spec.");
}

#[test]
fn the_hint_opens_the_notes_at_its_section() {
    let folder = std::env::temp_dir().join(format!("vib-app-practice-notes-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("sdof_page.html"), "<p>notes</p>").unwrap();
    let opened = Rc::new(RefCell::new(Vec::<String>::new()));
    let sink = opened.clone();
    let mut h = harness(
        Some(folder.clone()),
        Box::new(move |url| sink.borrow_mut().push(url.to_owned())),
    );
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::F2);
    h.run();
    h.get_by_label("Hint").click();
    h.run();
    h.get_by_label_contains("Hint: See Free vibration");
    assert!(
        !h.get_by_label("Solution").accesskit_node().is_disabled(),
        "offered after the hint"
    );
    h.get_by_label("Read it in the notes").click();
    h.run();
    // the URL as `notes_link` spells it (`file:///C:/…` on Windows, its unit tests)
    let at = vib_app::notes_link::file_url(&folder.join("sdof_page.html"), "free-vibration").unwrap();
    let want = vib_app::notes_link::with_theme(&at, "Light");
    assert_eq!(*opened.borrow(), vec![want]);
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn next_unsolved_the_filter_and_following_the_page() {
    let mut h = asking("natural-frequency", 0);
    h.get_by_label("Next unsolved").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("sdof_page", "critical-damping")));
    h.get_by_label("Filter").click();
    h.get_by_label("Filter").type_text("friction");
    h.run();
    assert!(h.query_by_label("Natural frequency").is_none(), "filtered out");
    h.get_by_label("Friction from a decay").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("sdof_page", "friction-decay")));
    // Following: the next page's problems come up at its first unsolved one; a page without problems leaves the
    // window as it is.
    h.get_by_label("Follow the page").click();
    h.run();
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("pendulum_page", "simple-period")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(
        h.state_mut().practice().at(),
        Some(("isolation_page", "mount-frequency"))
    );
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("forcing_page", "impulse-peak")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("deriving_page", "rolling-mass")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("bases_page", "symmetric-pair")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("state_page", "damping-ratio")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("rigid_body_page", "box-moment")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("sim_page", "lowest-frequency")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("frf_page", "static-compliance")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("mounts_page", "bounce")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("coupling_page", "tip-mass")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("cms_page", "reduced-dofs")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(
        h.state_mut().practice().at(),
        Some(("integration_page", "central-limit"))
    );
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(
        h.state_mut().practice().at(),
        Some(("continuum_page", "string-fundamental"))
    );
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("frame_page", "bar-entry")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("signals_page", "alias")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("random_page", "grms")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("gyroscope_page", "moments")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("torsional_page", "two-discs")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("rotor_page", "critical")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("stability_page", "oil-whip")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("bearings_page", "attitude")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(
        h.state_mut().practice().at(),
        Some(("rotor_builder_page", "section-inertia"))
    );
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("diagnostics_page", "mesh")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("test_page", "half-power")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("oma_page", "line-spacing")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("rotor_measurements_page", "af")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("updating_page", "mac")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("planning_page", "one-mode-share")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("variability_page", "one-mass")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("shock_page", "velocity-change")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("quarter_car_page", "road-psd")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("fatigue_page", "basquin")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("acoustics_page", "critical")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("duffing_page", "backbone")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("fluid_page", "sphere")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("self_excited_page", "belt-onset")));
    h.get_by_label("Next").click();
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("active_control_page", "one-mass")));
    h.get_by_label("Next").click(); // the course's last problem: it stays
    h.run();
    assert_eq!(h.state_mut().practice().at(), Some(("active_control_page", "one-mass")));
}

#[test]
fn every_control_is_named() {
    let mut h = asking("heavier", 0);
    h.check_accessibility();
    let mut h2 = asking("natural-frequency", 0);
    h2.get_by_label("Hint").click();
    h2.run();
    h2.check_accessibility();
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::F2); // closes it
    h.run();
    assert!(h.query_by_label("Next unsolved").is_none());
}

#[test]
fn every_problems_names_are_its_and_its_text_has_its_glyphs() {
    let (infos, _) = vib_app::practice::problems("sdof_page").unwrap();
    let keys: Vec<&str> = infos.iter().map(|i| i.key.as_str()).collect();
    let ported: Vec<&str> = vib_models::sdof_problems::PROBLEMS.iter().map(|p| p.key).collect();
    assert_eq!(keys, ported, "the exported names in the problems' order");
    // kittest fails on a glyph no font has: each problem's question, hint and solution drawn in turn.
    let mut h = asking("natural-frequency", 0);
    for key in ported {
        for seed in 0..3 {
            h.state_mut().practice().show_problem("sdof_page", key, Some(seed));
            h.run();
            h.get_by_label("Hint").click();
            h.run();
            h.get_by_label("Solution").click();
            h.run();
        }
    }
}

#[test]
fn rotor_stabilitys_problems_are_its_and_its_prediction_runs_on_the_page() {
    let (infos, _) = vib_app::practice::problems("stability_page").unwrap();
    let keys: Vec<&str> = infos.iter().map(|i| i.key.as_str()).collect();
    let ported: Vec<&str> = vib_models::stability_problems::PROBLEMS.iter().map(|p| p.key).collect();
    assert_eq!(keys, ported, "the exported names in the problems' order");
    let mut h = asking("natural-frequency", 0);
    for key in &ported {
        for seed in 0..3 {
            h.state_mut().practice().show_problem("stability_page", key, Some(seed));
            h.run();
            h.get_by_label("Hint").click();
            h.run();
            h.get_by_label("Solution").click();
            h.run();
        }
    }
    // the prediction: answered, the page runs its setup
    h.state_mut()
        .practice()
        .show_problem("stability_page", "oil-damping", Some(0));
    h.run();
    let choice = h.state_mut().practice().asked().unwrap().choices()[0].clone();
    h.get_by_label(&choice).click();
    h.run();
    h.get_by_label("Check").click();
    h.run_steps(3);
    h.get_by_label_contains("Solution:");
    h.get_by_label("Pause");
    assert_eq!(h.state().current().attr, "stability_page", "it shows the page");
}

#[test]
fn pendulums_problems_are_its_and_its_pivot_spec_is_checked_on_the_page() {
    let (infos, _) = vib_app::practice::problems("pendulum_page").unwrap();
    let keys: Vec<&str> = infos.iter().map(|i| i.key.as_str()).collect();
    let ported: Vec<&str> = vib_models::pendulum_problems::PROBLEMS.iter().map(|p| p.key).collect();
    assert_eq!(keys, ported, "the exported names in the problems' order");
    let mut h = asking("natural-frequency", 0);
    for key in ported.iter().filter(|k| **k != "pivot-spec") {
        for seed in 0..3 {
            h.state_mut().practice().show_problem("pendulum_page", key, Some(seed));
            h.run();
            h.get_by_label("Hint").click();
            h.run();
            h.get_by_label("Solution").click();
            h.run();
        }
    }
    // the spec: its setup fails on the page, its design passes
    h.state_mut()
        .practice()
        .show_problem("pendulum_page", "pivot-spec", Some(0));
    h.run();
    h.get_by_label("Show on the page").click();
    h.run_steps(3);
    assert_eq!(h.state().current().attr, "pendulum_page", "it shows the page");
    h.get_by_label("Check").click();
    h.run_steps(3);
    h.get_by_label_contains("Not yet");
    h.get_by_label("Solution").click();
    h.run_steps(3);
    h.get_by_label("Show a design on the page").click();
    h.run_steps(3);
    h.get_by_label("Check").click();
    h.run_steps(3);
    h.get_by_label("It meets the spec.");
}

#[test]
fn review_asks_a_round_of_the_groups_problems_mixed_and_counts_it() {
    let mut h = harness(None, quiet());
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::F2);
    h.run();
    h.get_by_label("Review: One oscillator").click();
    h.run();
    let group: Vec<String> = vib_app::data::course()[0]
        .pages
        .iter()
        .map(|p| p.attr.clone())
        .collect();
    let queue: Vec<(String, String)> = h
        .state_mut()
        .practice()
        .review_queue()
        .into_iter()
        .map(|(a, k)| (a.to_string(), k.to_string()))
        .collect();
    assert_eq!(queue.len(), vib_app::practice::ROUND, "a full round");
    assert!(
        queue.iter().all(|(a, _)| group.contains(a)),
        "the group's problems only"
    );
    assert!(
        queue.windows(2).all(|w| w[0].0 != w[1].0),
        "mixed: never one page's twice running"
    );
    let mut unique = queue.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), queue.len(), "no problem twice in a round");
    for (n, (attr, key)) in queue.iter().enumerate() {
        assert_eq!(h.state_mut().practice().at(), Some((attr.as_str(), key.as_str())));
        h.get_by_label(&format!("Review: One oscillator, {} of {}", n + 1, queue.len()));
        let q = h.state_mut().practice().asked().unwrap();
        assert!(!q.is_spec(), "a spec is tuned on its page, not asked in a round");
        let (choices, right) = (q.choices().to_vec(), q.answer());
        if choices.is_empty() {
            answer(&h, &format!("{right}"));
        } else {
            h.get_by_label(&vib_app::rich::plain(&choices[right as usize])).click();
        }
        h.get_by_label("Check").click();
        h.run_steps(3); // a prediction checked runs on its page, which keeps repainting
        let next = if n + 1 < queue.len() {
            "Next in review"
        } else {
            "Finish the review"
        };
        h.get_by_label(next).click();
        h.run_steps(3);
    }
    let done = format!(
        "Review of One oscillator done: {0} of {0} right first time.",
        queue.len()
    );
    h.get_by_label(&done);
    assert_eq!(h.state_mut().practice().reviewed().get("One oscillator"), Some(&1));
    assert_eq!(h.state_mut().practice().review(), None, "the round is over");
    h.get_by_label("reviewed 1×");
}

/// Every problem key a page exports is one its Rust asks (#950 A-7): a key the data and the port disagree on would
/// panic in `practice.rs` only when a reader opened it.
#[test]
fn every_exported_problem_key_is_asked_on_every_page() {
    let mut asked = 0;
    for attr in vib_app::page::PAGES.iter().map(|p| p.attr) {
        let (infos, ask) = vib_app::practice::problems(attr).unwrap_or_else(|| panic!("{attr}: no problems"));
        assert!(
            infos.len() >= 6,
            "{attr}: {} problems, under the floor of 6",
            infos.len()
        );
        for info in &infos {
            let a = std::panic::catch_unwind(|| ask(&info.key, 1));
            assert!(a.is_ok(), "{attr}: problem {} isn't asked", info.key);
            asked += 1;
        }
    }
    assert!(asked > 400, "{asked} problems");
}

/// `page::PAGES` holds every page of the course, once, and nothing else (#950 A3-4): a page missing from it would open
/// as the placeholder, and one listed twice would hide the second.
#[test]
fn every_course_page_is_built_once() {
    let course: Vec<String> = vib_app::data::course()
        .into_iter()
        .flat_map(|g| g.pages.into_iter().map(|p| p.attr))
        .collect();
    let mut built: Vec<&str> = vib_app::page::PAGES.iter().map(|p| p.attr).collect();
    assert_eq!(built.len(), course.len(), "{built:?}");
    built.sort();
    built.dedup();
    assert_eq!(built.len(), course.len(), "a page listed twice");
    for attr in &course {
        assert!(built.contains(&attr.as_str()), "{attr} isn't built");
    }
}

#[test]
fn a_numbers_setup_waits_until_its_right_or_the_solution_shows() {
    // #1073 PRB-1: critical-damping's setup puts c at its answer, so Show on the page waits.
    let disabled = |h: &Harness<'_, Shell>| h.get_by_label("Show on the page").accesskit_node().is_disabled();
    let mut h = asking("critical-damping", 1);
    assert!(disabled(&h), "before an answer");
    answer(&h, "1");
    h.get_by_label("Check").click();
    h.run();
    assert!(disabled(&h), "a wrong answer doesn't open it");
    let mut h = asking("critical-damping", 1); // a fresh box
    let right = h.state_mut().practice().asked().unwrap().answer();
    answer(&h, &format!("{right}"));
    h.get_by_label("Check").click();
    h.run();
    h.get_by_label_contains("Right: ");
    assert!(!disabled(&h), "right: it shows on the page");

    h.get_by_label("New numbers").click();
    h.run();
    assert!(disabled(&h), "new numbers: asked again");
    h.get_by_label("Hint").click();
    h.run();
    h.get_by_label("Solution").click();
    h.run();
    assert!(!disabled(&h), "the solution shown");
}

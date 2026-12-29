//! Rotor builder: run headless. Its controls are found
//! through AccessKit, as a screen reader finds them; a trial, a part built and dragged, the Hand's push and tap, a
//! change as it runs, Undo and Redo, the sweeps on the worker, a rotor that can't be worked out and a practice setup
//! are driven through the page itself.

use crate::helpers::page_harness;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::builder_page::{BuilderPage, TABS, Tool};
use vib_app::page::Page;
use vib_models::rotor_builder::{AnyPart, Bearing};
use vib_models::rotor_builder_trials::{TAB_ASSEMBLY, TAB_CAMPBELL, TAB_RESPONSE};

fn harness() -> Harness<'static, BuilderPage> {
    page_harness(BuilderPage::new())
}

fn trial(page: &BuilderPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name == name)
        .unwrap_or_else(|| panic!("no trial {name}"))
}

fn t(page: &BuilderPage) -> f64 {
    page.live.as_ref().map_or(0.0, |l| l.t())
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let h = harness();
    for name in [
        "Beams:",
        "Rotor:",
        "Internal damping τi",
        "Grid:",
        "Speed",
        "Ramp",
        "Sweep to",
        "Response at node",
        "Matrix:",
        "Trial",
        "Undo",
        "Redo",
        "Clear",
        "Playback speed",
        "r against z",
        "The whirl shape along the shaft",
        "The forces on the picked part",
        // the opening's disk is picked: its boxes
        "At z",
        "Library:",
        "Mass m",
        "Unbalance",
        "Heavy spot at",
        "Delete",
    ] {
        h.get_by_label(name);
    }
    assert_eq!(h.get_all_by_label("Challenge").count(), 2, "its heading and its combo");
    for tool in ["Hand", "Select", "Split", "Disk", "Bearing", "Seal"] {
        h.get_by_label(tool);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    let page = h.state();
    assert!(!page.running && t(page) == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert_eq!(page.state.tab, TAB_RESPONSE);
    assert!(
        page.has_steady() && matches!(page.sweep(), Some(Ok(_))),
        "its tab worked out as it opens"
    );
    assert!(!page.rows().is_empty(), "the modes' table");
}

#[test]
fn a_trial_runs_with_its_tab_worked_out() {
    let mut h = harness();
    let i = trial(h.state(), "An overhung fan run up");
    h.state_mut().load_trial(i);
    let page = h.state();
    assert!(page.running, "a trial starts it");
    assert_eq!(page.state.tab, TAB_RESPONSE);
    assert!(page.has_steady() && matches!(page.sweep(), Some(Ok(_))));
    h.state_mut().step(2.0);
    h.run();
    let page = h.state();
    assert!((t(page) - 2.0).abs() < 1e-6, "{}", t(page));
    assert!(page.rpm_now() > 900.0, "running up at 500 rpm/s: {}", page.rpm_now());
    h.get_by_label("Orbit against Speed (rpm)");
    h.get_by_label("Lag against Speed (rpm)");
    for k in [TAB_CAMPBELL, TAB_ASSEMBLY] {
        h.state_mut().set_tab(k);
        h.run();
    }
    assert!(
        h.get_all_by_label_contains("matrix,").count() >= 2,
        "the global matrix and the part's"
    );
}

#[test]
fn a_disk_put_on_and_dragged_along_stops_the_run_and_undo_takes_it_back() {
    let mut h = harness();
    let i = trial(h.state(), "A stepped compressor rotor");
    h.state_mut().load_trial(i);
    h.state_mut().step(0.5);
    h.run();
    let page = h.state_mut();
    let before = page.rotor().clone();
    let discs = before.discs.len();
    page.set_tool(Tool::Disc);
    let z = 0.5 * before.length();
    page.press([z, 0.0]);
    page.release();
    assert_eq!(page.rotor().discs.len(), discs + 1, "a disk put on");
    assert!(!page.running, "a part added stops the run");
    assert_eq!(page.selection, Some(("disc", discs)));
    assert!(page.can_undo());
    // dragged along with Select
    page.set_tool(Tool::Select);
    let at = page.rotor().discs[discs].z;
    page.press([at, 0.0]);
    page.drag_to([at - 0.05, 0.0]); // to 0.40: the next disk's at 0.55
    page.release();
    let moved = page.rotor().discs[discs].z;
    assert!((moved - at + 0.05).abs() < 1e-9, "a grid step: {at} → {moved}");
    page.undo();
    assert!((page.rotor().discs[discs].z - at).abs() < 1e-12);
    page.undo();
    assert_eq!(*page.rotor(), before);
    page.redo();
    assert_eq!(page.rotor().discs.len(), discs + 1);
}

#[test]
fn the_hand_taps_and_pushes_a_node() {
    let mut h = harness();
    h.run();
    let page = h.state_mut();
    page.set_tool(Tool::Hand);
    let z = 0.5 * page.rotor().length();
    let node = page.rotor().node_at(z);
    let at = page.rotor().nodes()[node];
    page.press([at, 0.0]);
    page.release();
    assert!(page.running, "a tap sets it going");
    page.step(0.2);
    let q = page.live.as_ref().unwrap().q();
    assert!(q.iter().any(|x| x.abs() > 1e-9), "it rings");
    // a pull, held, then let go
    page.press([at, 0.0]);
    page.drag_to([at, 0.05]);
    assert!(page.live.as_ref().unwrap().held(), "the hand holds it");
    page.release();
    assert!(!page.live.as_ref().unwrap().held(), "let go");
}

#[test]
fn a_box_change_carries_the_run_on_and_the_sweeps_come_from_the_worker() {
    let mut h = harness();
    let i = trial(h.state(), "A stepped compressor rotor");
    h.state_mut().load_trial(i);
    h.state_mut().step(0.5);
    h.run();
    let page = h.state_mut();
    let before = t(page);
    let mut r = page.rotor().clone();
    let b = Bearing {
        kxx: 2.0 * r.bearings[0].kxx,
        ..r.bearings[0]
    };
    r = r.replace_part(0, AnyPart::Bearing(b));
    page.set_rotor(r, true, Some(("bearing", 0)), false);
    assert!(page.running, "a value changed: the run carries on");
    assert!(t(page) >= before);
    assert!(page.sweep().is_none(), "the sweep is stale");
    // the tab asks the worker; its result comes in a later frame
    h.run_steps(3);
    assert!(h.state().working() || h.state().sweep().is_some());
    h.state_mut().settle();
    h.run();
    assert!(matches!(h.state().sweep(), Some(Ok(_))));
    assert!(!h.state().working());
}

#[test]
fn clear_leaves_a_bare_free_shaft_and_undo_brings_the_rotor_back() {
    let mut h = harness();
    let before = h.state().rotor().clone();
    h.state_mut().clear();
    h.run_steps(2);
    h.state_mut().settle();
    h.run();
    let page = h.state();
    let r = page.rotor();
    assert!(r.bearings.is_empty() && r.discs.is_empty() && r.sections.len() == 1);
    assert!(page.live.is_some() && !page.running, "a free shaft, at rest");
    assert!(page.has_steady() && !page.working(), "its sweeps from the worker");
    h.state_mut().undo();
    h.run_steps(2);
    h.state_mut().settle();
    h.run();
    assert_eq!(*h.state().rotor(), before);
}

#[test]
fn the_parts_boxes_follow_the_selection() {
    let mut h = harness();
    let i = trial(h.state(), "A pedestal resonance");
    h.state_mut().load_trial(i);
    h.state_mut().select(Some(("bearing", 0)));
    h.run();
    h.get_by_label("Kind:");
    h.get_by_label("On a pedestal");
    h.get_by_label("Pedestal mx");
    h.get_by_label("Support kx");
    h.state_mut().select(Some(("section", 0)));
    h.run();
    h.get_by_label("Diameter D");
    h.get_by_label("Elements");
    h.get_by_label("Add a section after the shaft's end");
    h.state_mut().select(None);
    h.run();
    h.get_by_label_contains("Nothing picked");
}

#[test]
fn a_spec_problem_sets_the_page_up() {
    let mut h = harness();
    let problem = vib_models::rotor_builder_problems::PROBLEMS
        .iter()
        .find(|p| p.key == "stiffen-spec")
        .unwrap();
    let q = problem.ask(&mut vib_models::practice::Rng::new(0));
    h.state_mut().load_setup(q.setup.as_ref().unwrap());
    h.run();
    let goal = q.goal.as_ref().unwrap();
    assert!(!goal(&h.state().practice()).iter().all(|r| r.met));
    h.state_mut().load_setup(q.design.as_ref().unwrap());
    assert!(goal(&h.state().practice()).iter().all(|r| r.met));
}

#[test]
fn defaults_puts_the_page_back() {
    let mut h = harness();
    let opening = h.state().practice();
    let i = trial(h.state(), "Internal damping");
    h.state_mut().load_trial(i);
    h.state_mut().step(0.5);
    h.state_mut().defaults();
    h.run();
    let page = h.state();
    assert!(!page.running && t(page) == 0.0);
    assert_eq!(page.practice().rotor, opening.rotor);
    assert_eq!(page.practice().rpm, opening.rpm);
}

#[test]
fn a_challenge_met_on_the_page_counts_as_solved() {
    let mut h = harness();
    let setup = h
        .state_mut()
        .challenge
        .pick("stiffen-spec", Some(3))
        .expect("a spec's setup");
    h.state_mut().apply_trial(&setup, true);
    h.run();
    h.get_by_label_contains("Not yet");
    assert!(h.state_mut().take_solved().is_none());
    let design = h.state().challenge.question.as_ref().unwrap().design.clone().unwrap();
    h.state_mut().apply_trial(&design, true);
    h.run();
    h.get_by_label_contains("It meets the spec");
    assert_eq!(h.state_mut().take_solved().as_deref(), Some("stiffen-spec"));
    h.state_mut().defaults();
    h.run();
    assert!(h.state().challenge.picked.is_none(), "Defaults clears it");
}

#[test]
fn paused_the_strip_scrubs_the_rotor_back() {
    let mut h = harness();
    let page = h.state_mut();
    let node = page.rotor().node_at(0.5 * page.rotor().length());
    page.tap(node);
    page.step(0.6);
    let now = t(page);
    let shape_now = page.side_view().q.expect("running");
    page.set_running(false);
    assert_eq!(page.scrub, Some(now), "paused: the scrub at now");
    assert_eq!(page.scrubbed(), None, "which is now");
    let live = page.live.as_ref().unwrap();
    let strip = vib_models::builder_views::strip_view(&page.state, Some(live));
    assert!(strip.t.len() > 10 && strip.t.len() <= vib_models::builder_views::STRIP_POINTS);
    assert!(strip.x.iter().any(|x| x.abs() > 0.0), "the tap shows on the strip");
    page.scrub = Some(0.5 * now);
    assert_eq!(page.scrubbed(), Some(0.5 * now));
    let then = page.side_view();
    assert_ne!(then.q.expect("kept"), shape_now, "the rotor as it was then");
    assert!(
        then.pushes.is_empty(),
        "no bearing pushes: the shapes keep no velocities"
    );
    assert!(then.text.contains("then"), "{}", then.text);
    assert!(page.clock().contains("paused at"), "{}", page.clock());
    page.set_running(true);
    assert_eq!(page.scrub, None, "running: back to now");
    h.run(); // the Response tab's strip drawn without a panic
}

#[test]
fn the_shapes_keep_the_last_two_seconds() {
    let mut h = harness();
    let page = h.state_mut();
    let node = page.rotor().node_at(0.5 * page.rotor().length());
    page.tap(node);
    page.step(5.0);
    let live = page.live.as_ref().unwrap();
    let kept = &live.shapes;
    let (first, last) = (kept.t[0], *kept.t.last().unwrap());
    let span = vib_models::live_builder::SHAPE_SECONDS;
    assert!(
        last - first >= span - 0.01 && last - first <= 2.0 * span + 0.01,
        "{first}..{last}"
    );
    assert!(
        kept.t
            .windows(2)
            .all(|w| w[1] - w[0] >= vib_models::live_builder::SHAPE_GAP - 1e-12)
    );
    assert_eq!(kept.q.len(), kept.len() * kept.columns);
    assert!(kept.at(first - 1e-3).is_none(), "nothing before what's kept");
    let mid = kept.at(0.5 * (first + last)).unwrap();
    assert_eq!(mid.len(), kept.columns);
}

#[test]
fn a_rotor_at_rest_has_no_forces_on_its_disk() {
    // as it opens, "Still, at 0 rpm": nothing acts yet, though the ramp will push U Ω̇ from its first step
    // (#950 A11: it read 9.42 mN on the disk)
    let page = BuilderPage::new();
    let mut display = vib_models::builder_views::Display::default();
    let (fb, _) = vib_models::builder_views::free_body(&page.state, page.live.as_ref(), &mut display);
    let fb = fb.expect("the disk is picked as it opens");
    for a in fb.arrows.iter().chain([&fb.net]) {
        assert_eq!(a.value, 0.0, "{} at rest", a.name);
    }
}

#[test]
fn ctrl_z_undoes_and_ctrl_shift_z_redoes() {
    // #950 U3-2: Ctrl+Z's shortcut matched Ctrl+Shift+Z too, so redo undid again.
    let mut h = harness();
    let i = trial(h.state(), "A stepped compressor rotor"); // its middle is clear for a disk
    h.state_mut().load_trial(i);
    h.run();
    let page = h.state_mut();
    let discs = page.rotor().discs.len();
    page.set_tool(Tool::Disc);
    let z = 0.5 * page.rotor().length();
    page.press([z, 0.0]);
    page.release();
    h.run();
    h.key_press_modifiers(eframe::egui::Modifiers::COMMAND, eframe::egui::Key::Z);
    h.run();
    assert_eq!(h.state().rotor().discs.len(), discs, "undone");
    h.key_press_modifiers(
        eframe::egui::Modifiers::COMMAND | eframe::egui::Modifiers::SHIFT,
        eframe::egui::Key::Z,
    );
    h.run();
    assert_eq!(h.state().rotor().discs.len(), discs + 1, "redone");
}

//! The Virtual modal test, ported: run headless, as `tests/test_modal_test_page.py` runs the Python page. Its
//! controls are found through AccessKit, as a screen reader finds them; a grip is dragged with the pointer on the
//! drawn chain; a hammer test filling its blocks, a hit inside a block, the live changes and the friction box, the
//! accelerometers, the modes and their poles picked, the scrub, predictions after play, Defaults, a practice setup
//! and following the course's chain are driven through the page.

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_app::test_page::{CHAIN_NAME, Changed, FORCES_NAME, ModalTestPage, TABS};
use vib_models::chain::ChainSystem;
use vib_models::identification::Method;
use vib_models::live_modal_test::Exciter;
use vib_models::measurement::Window;
use vib_models::modal_test_trials::{ModalTestState, TAB_MODES, TAB_STABILIZATION};
use vib_models::practice::Draw;

fn harness() -> Harness<'static, ModalTestPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut ModalTestPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        ModalTestPage::new(),
    );
    h.run();
    h
}

fn trial(page: &ModalTestPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name == name)
        .unwrap_or_else(|| panic!("no trial {name}"))
}

/// A handle's place on the screen.
fn on_chain(h: &Harness<'static, ModalTestPage>, at: (f64, f64)) -> egui::Pos2 {
    let rect = h.get_by_label(CHAIN_NAME).rect();
    let (to, _) = h.state().chain_view.mapping(rect);
    to(at)
}

/// The opening test run until its averages are in.
fn measured(h: &mut Harness<'static, ModalTestPage>) {
    h.state_mut().set_running(true);
    for _ in 0..200 {
        if h.state().live.done() {
            break;
        }
        h.state_mut().step(10.0);
    }
    assert!(h.state().live.done(), "the averages in");
    h.run();
}

struct Fixed(usize);

impl Draw for Fixed {
    fn below(&mut self, n: usize) -> usize {
        self.0 % n
    }
    fn permutation(&mut self, n: usize) -> Vec<usize> {
        (0..n).collect()
    }
    fn choose(&mut self, n: usize, k: usize) -> Vec<usize> {
        (0..n).take(k).collect()
    }
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let mut h = harness();
    for name in [
        "Masses",
        "Element",
        "Its mass m",
        "Its spring k",
        "Its damper c",
        "Friction",
        "Exciter",
        "On mass",
        "Blow lasts",
        "Force",
        "An accelerometer on m1",
        "An accelerometer on m4",
        "Block",
        "Averages",
        "Trial",
        "Playback speed",
        "Hit",
        "Measure again",
        "Show the response of",
        "Window",
        "The exponential window at the block's end",
        "Estimator",
        "Noise on the force",
        "Noise on the responses",
        CHAIN_NAME,
        FORCES_NAME,
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    for plot in [
        "Force against Time",
        "acceleration against Time",
        "|A| against Frequency",
        "Phase against Frequency",
        "Coherence against Frequency",
    ] {
        assert!(h.get_all_by_label_contains(plot).count() > 0, "a plot of {plot}");
    }
    let page = h.state();
    assert!(!page.running && page.live.t == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert_eq!(page.live.test.exciter, Exciter::Hammer);
    assert_eq!(
        page.state.window,
        Some(Window::ForceExponential),
        "a hammer's usual window"
    );
    h.state_mut().set_tab(TAB_MODES);
    h.run();
    for name in [
        "Method",
        "Highest model order",
        "Real modes",
        "The identified mode whose shape is drawn",
        "The modes found against the exact ones",
        "MAC: identified vs exact shapes",
    ] {
        h.get_by_label(name);
    }
    h.check_accessibility();
}

#[test]
fn a_hammer_test_fills_its_blocks_and_finds_the_modes() {
    let mut h = harness();
    h.state_mut().state.block = 512;
    h.state_mut().state.averages = 3;
    h.state_mut().changed(Changed::Run);
    measured(&mut h);
    let page = h.state_mut();
    assert_eq!(page.live.blocks.len(), 3);
    let mv = page.modes_view().clone();
    assert_eq!(mv.count, 4, "LSCF finds the four modes");
    assert!(mv.note.contains("4 matched"), "{}", mv.note);
    page.set_tab(TAB_MODES);
    h.run();
    assert!(h.get_all_by_label_contains("All 3 blocks in").count() > 0);
    h.state_mut().set_tab(TAB_STABILIZATION);
    h.run();
    h.get_by_label("Pick automatically");
    h.get_by_label("Clear the poles");
    assert!(h.get_all_by_label_contains("poles used, picked automatically").count() > 0);
}

#[test]
fn poles_are_picked_by_hand_and_automatically() {
    let mut h = harness();
    h.state_mut().state.block = 512;
    h.state_mut().state.averages = 2;
    h.state_mut().changed(Changed::Run);
    measured(&mut h);
    let auto = h.state_mut().modes_view().count;
    h.state_mut().set_tab(TAB_STABILIZATION);
    h.run();
    h.get_by_label("Clear the poles").click();
    h.run();
    assert_eq!(h.state().picked, Some(vec![]));
    assert_eq!(h.state_mut().modes_view().count, 0, "none used");
    let stab = {
        h.state_mut().picked = None;
        h.state_mut()
            .modes_view()
            .stabilization
            .clone()
            .expect("LSCF's diagram")
    };
    let (f, order) = (stab.used.x[0], stab.used.y[0] as usize);
    h.state_mut().picked = Some(vec![]);
    h.state_mut().toggle_pole(order, f);
    assert_eq!(h.state_mut().modes_view().count, 1, "the one clicked");
    h.state_mut().toggle_pole(order, f);
    assert_eq!(h.state_mut().modes_view().count, 0, "clicked again, dropped");
    h.get_by_label("Pick automatically").click();
    h.run();
    assert_eq!(h.state().picked, None);
    assert_eq!(h.state_mut().modes_view().count, auto);
    h.state_mut().state.method = Method::Peak;
    h.state_mut().picked = Some(vec![]);
    h.state_mut().changed(Changed::Method);
    assert_eq!(h.state().picked, None, "another method drops the poles picked");
}

#[test]
fn a_second_blow_inside_a_block_rejects_it() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(2.0);
    assert!(h.state().live.filled() > 0.0, "a block filling after the first blow");
    h.get_by_label("Hit").click();
    h.run();
    h.state_mut().step(1.0);
    assert_eq!(h.state().live.rejected, 1);
    h.run();
    assert!(h.get_all_by_label_contains("rejected: a second blow inside it").count() > 0);
    h.get_by_label("Measure again").click();
    h.run();
    assert_eq!(h.state().live.rejected, 0, "measured again");
}

#[test]
fn a_grip_changes_the_chain_as_it_runs_and_the_test_starts_again() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(1.0);
    h.run();
    let before = h.state().live.system.masses()[1];
    let spot = h.state().chain_view.spot("mass", 1).expect("a handle on mass 2");
    let (from, to) = (on_chain(&h, spot), on_chain(&h, (spot.0 + 0.1, spot.1 + 0.2)));
    h.hover_at(from);
    h.run();
    h.drag_at(from);
    h.run();
    for k in 1..=5 {
        h.hover_at(from + (to - from) * (k as f32 / 5.0));
        h.run();
    }
    h.drop_at(to);
    h.run();
    let page = h.state();
    let after = page.live.system.masses()[1];
    assert!(after > 1.2 * before, "heavier: {after}");
    assert_eq!(page.element, 1, "the grip picked its element");
    assert_eq!(page.state.masses[1], after, "the state has it");
    assert_eq!(page.followed.masses()[1], before, "the course's chain left as it was");
    assert!(!page.live.edits.is_empty(), "the change marked");
    assert!(page.live.blocks.is_empty(), "the test starts again");
    assert!(page.live.t >= 1.0, "the run carries on: {}", page.live.t);
}

#[test]
fn the_friction_box_turns_it_on_changes_it_and_off() {
    let mut h = harness();
    for (f, nonlinear) in [(0.5, true), (0.2, true), (0.0, false)] {
        h.state_mut().state.friction = f;
        h.state_mut().changed(Changed::Run);
        let page = h.state();
        assert_eq!(page.live.system.friction(), &[f; 4], "{f} N on every mass");
        assert_eq!(page.live.nonlinear(), nonlinear);
        assert_eq!(page.state.friction, f);
    }
    h.state_mut().state.friction = 0.5;
    h.state_mut().changed(Changed::Run);
    h.state_mut().set_running(true);
    h.state_mut().step(1.0);
    let fb = vib_models::modal_test_views::free_body(&h.state().live, None);
    assert!(
        fb.arrows.iter().any(|a| a.name == "friction"),
        "friction's row on the free body"
    );
}

#[test]
fn the_accelerometers_and_another_exciter() {
    let mut h = harness();
    h.get_by_label("An accelerometer on m1").click();
    h.run();
    assert_eq!(h.state().live.sensors(), vec![1, 2, 3]);
    assert_eq!(h.state().state.sensors, vec![1, 2, 3]);
    for name in [
        "An accelerometer on m2",
        "An accelerometer on m3",
        "An accelerometer on m4",
    ] {
        h.get_by_label(name).click();
        h.run();
    }
    assert_eq!(h.state().live.sensors(), vec![3], "the last one stays");
    h.state_mut().state.exciter = Exciter::Random;
    h.state_mut().changed(Changed::Exciter);
    let page = h.state();
    assert_eq!(page.live.test.exciter, Exciter::Random);
    assert_eq!(page.state.window, Some(Window::Hann), "random's usual window");
}

#[test]
fn paused_it_scrubs_back() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(4.0);
    h.state_mut().set_running(false);
    let t = h.state().live.t;
    assert_eq!(h.state().scrub, Some(t), "paused: the scrub at the end");
    h.state_mut().scrub = Some(t - 2.0);
    h.run();
    assert!(
        h.get_all_by_label_contains("paused at").count() > 0,
        "the clock reads the time scrubbed to"
    );
}

#[test]
fn a_trial_starts_it_and_predictions_come_after_play() {
    let mut h = harness();
    let i = trial(h.state(), "A short block");
    h.state_mut().load_trial(i);
    let page = h.state();
    assert!(page.running, "the trial starts it");
    assert_eq!(page.state.block, 256);
    assert_eq!(page.state.method, Method::Peak);
    assert_eq!(page.state.tab, TAB_MODES);
    assert!(!h.state().trial_box.played);
    h.state_mut().hit();
    h.state_mut().step(5.0);
    assert!(!h.state().trial_box.played, "not yet: 10 s of run");
    h.state_mut().step(6.0);
    assert!(h.state().trial_box.played, "played once it's run 10 s past a change");
}

#[test]
fn it_follows_the_course_chain_and_masses_resize_it() {
    let mut h = harness();
    let three = ChainSystem::uniform(3, 2.0, 800.0, 1.0).unwrap();
    h.state_mut().follow_chain(&three);
    h.run();
    let page = h.state();
    assert_eq!(page.live.n(), 3);
    assert_eq!(page.live.system.masses(), three.masses());
    assert!(page.chain().unwrap().same_as(&three));
    assert!(!page.running && page.live.t == 0.0, "at rest");
    let five = page.followed.resized(5).unwrap();
    h.state_mut().follow_chain(&five);
    assert_eq!(h.state().live.n(), 5);
    assert_eq!(h.state().state.masses.len(), 5);
}

#[test]
fn defaults_put_it_back_at_rest() {
    let mut h = harness();
    let i = trial(h.state(), "Two accelerometers");
    h.state_mut().load_trial(i);
    h.state_mut().step(3.0);
    h.state_mut().set_tab(TAB_STABILIZATION);
    h.state_mut().defaults();
    h.run();
    let opened = ModalTestPage::new();
    let page = h.state();
    assert_eq!(
        page.state,
        ModalTestState {
            tab: TAB_STABILIZATION,
            ..opened.state.clone()
        },
        "as it opened, the tab kept"
    );
    assert_eq!(page.live.t, 0.0);
    assert!(!page.running, "at rest, waiting for Start");
}

#[test]
fn a_practice_design_meets_its_goal_on_the_page() {
    let mut h = harness();
    let problem = vib_models::modal_test_problems::PROBLEMS
        .iter()
        .find(|p| p.key == "acquisition-spec")
        .unwrap();
    let q = (problem.make)(&mut Fixed(1));
    let (goal, design, setup) = (q.goal.unwrap(), q.design.unwrap(), q.setup.unwrap());
    let state = |h: &Harness<'static, ModalTestPage>| {
        h.state()
            .practice_state()
            .unwrap()
            .downcast_ref::<ModalTestState>()
            .unwrap()
            .clone()
    };
    h.state_mut().load_setup(&setup);
    h.run_steps(2);
    assert!(
        h.state().chain().unwrap().same_as(&setup.system()),
        "handed to the course"
    );
    assert!(!goal(&state(&h)).iter().all(|r| r.met), "its setup doesn't meet it");
    h.state_mut().load_setup(&design);
    h.run_steps(2);
    assert!(goal(&state(&h)).iter().all(|r| r.met), "its design does");
}

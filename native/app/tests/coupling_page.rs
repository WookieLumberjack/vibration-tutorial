//! Modal coupling: run headless. Its
//! controls are found through AccessKit, as a screen reader finds them; the trials, a split, a mode picked from its
//! row, each tab, a new chain, Defaults and a practice design are driven through the page.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::coupling_page::{CouplingPage, SECONDS_PER_CYCLE, TABS, nodes};
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_models::coupling_views::{CouplingTrial, TAB_MATRICES, TAB_SHAPES, TAB_VEERING, summary};
use vib_models::practice::Draw;

fn harness() -> Harness<'static, CouplingPage> {
    harness_of(800.0)
}

/// The page in a window `height` px tall (tall enough to click the left column's last table without scrolling).
fn harness_of(height: f32) -> Harness<'static, CouplingPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, height]).build_ui_state(
        move |ui, page: &mut CouplingPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        CouplingPage::new(),
    );
    h.run_steps(3);
    h
}

/// Draws that always pick the same: a problem's `k`th choices.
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

fn trial(page: &CouplingPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

#[test]
fn every_control_is_named_and_it_opens_whole() {
    let mut h = harness();
    for name in [
        "Number of masses",
        "Split after m1",
        "Split after m3",
        "A's mode",
        "B's mode",
        "Mass of A's oscillator",
        "Add B's residual mass to A",
        "Trial",
        "The two subsystems and their coupling",
        "Sweep",
    ] {
        h.get_by_label(name);
    }
    for tab in 0..TABS.len() {
        h.state_mut().set_tab(tab);
        h.run_steps(3);
        h.check_accessibility();
    }
    h.state_mut().set_tab(2);
    h.run_steps(2);
    h.get_by_label("Force and response at");
    let page = h.state();
    assert!(!page.has_motion(), "nothing for the run bar off the Mode shapes tab");
    let state = page.practice();
    assert_eq!(
        (state.split, state.mode_a, state.mode_b),
        (2, 0, 0),
        "split in the middle"
    );
    let model = page.model().expect("the default chain couples");
    assert!(model.rayleigh_ritz());
    // the Python's opening numbers (`tests/golden/coupling_views.json`, "opening")
    assert!(summary(&page.coupling).contains("Joined, they become <b>1.117</b> and <b>3.339 Hz</b>"));
    let errors: Vec<_> = page.coupling.comparisons.iter().map(|c| c.error().unwrap()).collect();
    assert!(
        (errors[0] - 0.0107).abs() < 5e-5 && (errors[1] - 0.0488).abs() < 5e-5,
        "{errors:?}"
    );
}

#[test]
fn every_trial_loads_and_every_tab_draws() {
    let mut h = harness();
    for i in 0..h.state().trials.len() {
        h.state_mut().load_trial(i);
        for tab in 0..TABS.len() {
            h.state_mut().set_tab(tab);
            h.run_steps(2);
        }
        let t = h.state().trials[i].clone();
        let page = h.state();
        let state = page.practice();
        assert_eq!(state.split, t.split, "{}", t.name);
        assert_eq!(state.masses, t.masses, "{}: its chain", t.name);
        assert_eq!(state.a_mass, t.a_mass, "{}", t.name);
        assert!(page.model().is_some(), "{}: it couples", t.name);
    }
    let i = trial(h.state(), "A mode left out");
    h.state_mut().set_tab(TAB_VEERING);
    h.state_mut().load_trial(i);
    h.run_steps(2);
    assert_eq!(h.state().shown.tab, TAB_SHAPES, "the trial opens its tab");
    assert_eq!(h.state().practice().mode_a, 1);
    let i = trial(h.state(), "The wrong mass for A");
    h.state_mut().load_trial(i);
    h.run_steps(2);
    assert!(!h.state().model().unwrap().rayleigh_ritz());
}

#[test]
fn a_split_and_a_mode_picked_from_its_row() {
    let mut h = harness_of(1800.0);
    h.get_by_label("Split after m3").click();
    h.run_steps(2);
    assert_eq!(h.state().practice().split, 3);
    h.get_by_label("Split after m1").click();
    h.run_steps(2);
    assert_eq!(h.state().practice().split, 1);
    // A is one mass now: its mode 2 is gone, B has three
    h.get_by_label("B3").click();
    h.run_steps(2);
    assert_eq!(h.state().practice().mode_b, 2);
    let model = h.state().model().unwrap();
    assert_eq!((model.split, model.mode_b), (1, 2));
    // back to an even split: B's mode 3 clips to its 2
    h.get_by_label("Split after m2").click();
    h.run_steps(2);
    assert_eq!(h.state().practice().mode_b, 1);
    h.get_by_label("Add B's residual mass to A").click();
    h.run_steps(2);
    assert!(!h.state().practice().residual);
    assert!(!h.state().model().unwrap().rayleigh_ritz());
}

#[test]
fn a_new_chain_keeps_the_split_as_far_as_it_has_it() {
    let mut h = harness();
    h.state_mut().set_split(3);
    let six = h.state().system.resized(6).unwrap();
    h.state_mut().follow_chain(&six);
    h.run_steps(2);
    assert_eq!(h.state().practice().split, 3);
    let two = h.state().system.resized(2).unwrap();
    h.state_mut().follow_chain(&two);
    h.run_steps(2);
    assert_eq!(h.state().practice().split, 1, "clipped to the chain");
    let one = h.state().system.resized(1).unwrap();
    h.state_mut().follow_chain(&one);
    h.state_mut().set_tab(TAB_MATRICES);
    h.run_steps(2);
    assert!(h.state().model().is_none());
    assert_eq!(
        h.state().coupling.reason,
        "Modal coupling needs two subsystems: use at least 2 masses."
    );
    for tab in 0..TABS.len() {
        h.state_mut().set_tab(tab);
        h.run_steps(2);
    }
}

#[test]
fn defaults_put_it_back_and_keep_the_tab() {
    let mut h = harness();
    let i = trial(h.state(), "The wrong mass for A");
    h.state_mut().load_trial(i);
    h.state_mut().set_split(3);
    h.state_mut().set_tab(TAB_MATRICES);
    h.run_steps(2);
    h.state_mut().defaults();
    h.run_steps(2);
    let page = h.state();
    let opening = CouplingTrial::default();
    let state = page.practice();
    assert_eq!(
        (state.masses.clone(), state.split, state.a_mass.clone(), state.residual),
        (opening.masses, opening.split, opening.a_mass, opening.residual)
    );
    assert_eq!(page.shown.tab, TAB_MATRICES, "the tab the reader is on stays");
}

#[test]
fn a_practice_design_meets_its_goal_on_the_page() {
    let mut h = harness();
    let problem = vib_models::coupling_problems::PROBLEMS
        .iter()
        .find(|p| p.key == "split-spec")
        .unwrap();
    let q = (problem.make)(&mut Fixed(1));
    let (goal, design, setup) = (q.goal.unwrap(), q.design.unwrap(), q.setup.unwrap());
    let state = |h: &Harness<'static, CouplingPage>| {
        h.state()
            .practice_state()
            .unwrap()
            .downcast_ref::<CouplingTrial>()
            .unwrap()
            .clone()
    };
    h.state_mut().load_setup(&setup);
    h.run_steps(2);
    assert!(!goal(&state(&h)).iter().all(|r| r.met), "its setup doesn't meet it");
    h.state_mut().load_setup(&design);
    h.run_steps(2);
    assert!(goal(&state(&h)).iter().all(|r| r.met), "its design does");
}

#[test]
fn the_shapes_swing_and_their_nodes_stay_put() {
    let mut h = harness();
    h.state_mut().set_tab(TAB_SHAPES);
    h.run_steps(2);
    let before = h.state().wall;
    h.state_mut().frame(SECONDS_PER_CYCLE / 4.0);
    h.run_steps(1);
    assert!(h.state().wall > before);
    // a real mode is a standing wave: its node stays where it is as it swings
    let (x, y) = ([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, -1.0, -0.5]);
    for scale in [1.0, 0.5, -0.3] {
        let now: Vec<f64> = y.iter().map(|v| v * scale).collect();
        assert_eq!(nodes(&x, &now, 1.0), vec![1.5]);
    }
    assert!(nodes(&x, &[0.0; 4], 1.0).is_empty(), "flat, as it passes through zero");
}

#[test]
fn the_shapes_swing_from_the_start_and_pause_on_the_run_bar() {
    // #950 B6: mode shapes move on their own (#184), and the run bar pauses them; paused, the page settles (`run`
    // fails on a page that keeps repainting)
    let mut h = harness();
    h.state_mut().set_tab(TAB_SHAPES);
    h.run_steps(2);
    assert!(h.state().has_motion() && h.state().running(), "swinging as it shows");
    h.state_mut().set_running(false);
    h.run();
    let before = h.state().wall;
    h.state_mut().frame(0.5);
    assert_eq!(h.state().wall, before, "paused, still");
    h.state_mut().set_running(true);
    h.state_mut().frame(0.5);
    assert!(h.state().wall > before);
    h.state_mut().reset();
    assert!(
        !h.state().running() && h.state().wall == 0.0,
        "Reset: at the peak, still"
    );
    h.state_mut().set_tab(TAB_MATRICES);
    assert!(!h.state().has_motion(), "nothing to run off the Mode shapes tab");
}

#[test]
fn its_predictions_wait_for_play_then_ask() {
    // #1073 WLK-4: a page with no clock counts the reader's own change as play, not a trial's or Defaults'.
    let mut h = harness();
    for i in 0..h.state().trials.len() {
        h.state_mut().load_trial(i);
        h.run_steps(3);
        assert!(
            !h.state().trial_box.played,
            "{}: a trial isn't play",
            h.state().trials[i].name
        );
    }
    h.state_mut().defaults();
    h.run_steps(3);
    assert!(!h.state().trial_box.played, "nor is Defaults");
    h.state_mut().set_split(1); // the reader moves the split
    h.run_steps(2);
    assert!(h.state().trial_box.played, "the reader's change is");
    let b = &h.state().trial_box;
    let asked = (0..b.names.len()).find(|&i| b.predicts(i)).expect("a prediction");
    assert!(b.asks(asked), "{} asks first", b.names[asked]);
}

//! FRF matrix: run headless. Its controls
//! are found through AccessKit, as a screen reader finds them; the trials, the cells, the build-up, the tabs, the
//! Forces tab's α buttons, Defaults and a practice design are driven through the page, and the chain it shares with
//! the Simulation page through the shell.

use crate::helpers::page_harness_stepped;
use eframe::egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::frf_page::{BUILD_S, FrfPage, TAB_ANTIRESONANCES, TAB_FORCES, TAB_SELECTED, TABS};
use vib_app::look;
use vib_app::page::Page;
use vib_app::shell::{Opener, Shell};
use vib_models::force_id::{Method, Output};
use vib_models::frf_views::FrfTrial;
use vib_models::practice::Draw;

fn harness() -> Harness<'static, FrfPage> {
    page_harness_stepped(FrfPage::new())
}

fn trial(page: &FrfPage, name: &str) -> usize {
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
        "Show:",
        "Modal terms:",
        "Modes summed, from the first",
        "Draw each mode's term in the grid too",
        "Response of",
        "Trial",
        "The FRF matrix: each force to each response",
    ] {
        h.get_by_label(name);
    }
    for tab in [TAB_ANTIRESONANCES, TAB_FORCES] {
        h.state_mut().set_tab(tab);
        h.run_steps(3);
        h.check_accessibility();
    }
    for name in ["Force:", "Lasting", "Sensor reads:", "Noise", "Solved by:", "log₁₀ α"] {
        h.get_by_label(name);
    }
    h.get_by_role_and_label(Role::Button, "α at the corner");
    let page = h.state();
    assert!(!page.running(), "it waits for Start");
    assert_eq!((page.shown.output, page.shown.inputs.clone()), (0, vec![0]), "H11");
    assert_eq!(page.selected(), vec![true; 4], "every term summed");
    assert_eq!(page.build_count(), "4 of 4");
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
        assert_eq!(page.shown.output, t.output, "{}", t.name);
        assert_eq!(page.shown.inputs, t.inputs, "{}", t.name);
        assert_eq!(page.practice().unticked, t.unticked, "{}", t.name);
    }
}

#[test]
fn a_cell_picked_and_forces_added_in_its_row() {
    let mut h = harness();
    h.state_mut().pick_cell(1, 2, false);
    assert_eq!((h.state().shown.output, h.state().shown.inputs.clone()), (1, vec![2]));
    h.state_mut().pick_cell(1, 3, true);
    assert_eq!(h.state().shown.inputs, vec![2, 3], "Ctrl adds a force in the row");
    h.state_mut().pick_cell(1, 2, true);
    h.state_mut().pick_cell(1, 3, true);
    assert_eq!(h.state().shown.inputs, vec![3], "the last force stays");
    h.state_mut().pick_cell(0, 1, true);
    assert_eq!(
        (h.state().shown.output, h.state().shown.inputs.clone()),
        (0, vec![1]),
        "another row: picked"
    );
    h.state_mut().set_input(1, false);
    assert_eq!(h.state().shown.inputs, vec![1], "at least one force");
    h.run_steps(2);
}

#[test]
fn build_h_sums_a_term_each_step_and_stops_whole() {
    let mut h = harness();
    h.state_mut().set_running(true);
    assert_eq!(h.state().build_count(), "1 of 4", "Start begins at one term");
    h.state_mut().frame(BUILD_S + 0.01);
    assert_eq!(h.state().build_count(), "2 of 4");
    h.state_mut().set_running(false);
    assert!(h.state().started(), "paused mid-build: Resume");
    h.state_mut().frame(5.0);
    assert_eq!(h.state().build_count(), "2 of 4", "paused, it holds");
    h.state_mut().set_running(true);
    assert_eq!(h.state().build_count(), "2 of 4", "Resume carries on");
    h.state_mut().frame(3.0 * BUILD_S);
    assert!(!h.state().running(), "it stops once every term is summed");
    assert_eq!(h.state().build_count(), "4 of 4");
    h.state_mut().set_ticked(2, false);
    assert_eq!(h.state().build_count(), "a pick");
    h.state_mut().reset();
    assert_eq!(h.state().build_count(), "4 of 4", "Reset sums them all");
    h.run_steps(2);
}

#[test]
fn the_alpha_buttons_set_tikhonov() {
    let mut h = harness();
    let i = trial(h.state(), "Which force made it?");
    h.state_mut().load_trial(i);
    h.run_steps(2);
    assert_eq!(h.state().shown.method, Method::Inverse);
    h.state_mut().lam_at_corner();
    let corner = h.state_mut().identified().unwrap().found.curve.corner;
    assert_eq!(h.state().shown.method, Method::Tikhonov);
    assert!(
        (h.state().shown.log_lam - corner.log10()).abs() <= 0.005,
        "α at the corner, as the box holds it"
    );
    h.state_mut().lam_from_noise();
    let found = h.state_mut().identified().unwrap();
    assert!(found.found.error().is_finite() && found.found.error() < 1.0);
    h.state_mut().set_tab(TAB_FORCES);
    h.run_steps(2);
}

#[test]
fn defaults_put_it_back() {
    let mut h = harness();
    let i = trial(h.state(), "Truncate the high modes");
    h.state_mut().load_trial(i);
    h.state_mut().set_tab(TAB_FORCES);
    h.state_mut().defaults();
    h.run_steps(2);
    let page = h.state();
    assert_eq!(page.selected(), vec![true; 4]);
    assert_eq!((page.shown.output, page.shown.inputs.clone()), (0, vec![0]));
    assert_eq!(page.shown.tab, TAB_FORCES, "the tab the reader is on stays");
    let state = page.practice_state().unwrap().downcast_ref::<FrfTrial>().unwrap();
    assert_eq!(state.method, Method::Tikhonov);
    assert_eq!(state.damping, vec![2.0; 4]);
}

/// Draws from a fixed sequence: a practice problem's design, made on the page.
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
fn a_practice_design_meets_its_goal_on_the_page() {
    let mut h = harness();
    for key in ["identify-spec", "truncation-spec"] {
        let problem = vib_models::frf_problems::PROBLEMS
            .iter()
            .find(|p| p.key == key)
            .unwrap();
        let q = (problem.make)(&mut Fixed(1));
        let (goal, design, setup) = (q.goal.unwrap(), q.design.unwrap(), q.setup.unwrap());
        h.state_mut().load_setup(&setup);
        h.run_steps(2);
        let state = h
            .state()
            .practice_state()
            .unwrap()
            .downcast_ref::<FrfTrial>()
            .unwrap()
            .clone();
        assert!(!goal(&state).iter().all(|r| r.met), "{key}: its setup doesn't meet it");
        h.state_mut().load_setup(&design);
        h.run_steps(2);
        let state = h
            .state()
            .practice_state()
            .unwrap()
            .downcast_ref::<FrfTrial>()
            .unwrap()
            .clone();
        assert!(goal(&state).iter().all(|r| r.met), "{key}: its design does");
    }
    assert_eq!(h.state().shown.measure, Output::Displacement, "the last design's");
    h.state_mut().set_tab(TAB_SELECTED);
    h.run_steps(2);
}

fn quiet() -> Opener {
    Box::new(|_| {})
}

#[test]
fn the_chain_is_the_simulation_pages() {
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, quiet())
    });
    h.run_steps(2);
    // a trial here replaces the course's chain, and the Simulation page shows it
    h.state_mut().show("frf_page");
    h.run_steps(2);
    let i = trial_index("Opposite signs");
    h.state_mut().page_mut().load_trial(i);
    h.run_steps(2);
    assert_eq!(
        h.state().chain().stiffness()[0],
        200.0,
        "the trial's chain is the course's"
    );
    h.state_mut().show("sim_page");
    h.run_steps(2);
    assert_eq!(h.state_mut().page_mut().chain().unwrap().stiffness()[0], 200.0);
    // and one the Simulation page shows comes back here
    h.state_mut().page_mut().defaults();
    h.run_steps(2);
    h.state_mut().show("frf_page");
    h.run_steps(2);
    assert_eq!(h.state_mut().page_mut().chain().unwrap().stiffness()[0], 400.0);
}

fn trial_index(name: &str) -> usize {
    FrfPage::new()
        .trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap()
}

#[test]
fn the_selected_plot_keeps_the_lines_it_was_handed() {
    // #950 U3-10: the page builds its lines before the plot shows them; they're kept all the same, so the legend
    // finds a clear corner and the menu copies them
    let mut h = harness();
    h.state_mut().set_tab(TAB_SELECTED);
    h.run_steps(4);
    let csv = crate::helpers::copied_csv(&mut h, "|H|  [m/N]");
    let header = csv.lines().next().expect("a header");
    assert!(header.contains("Full solution"), "{header}");
    assert!(csv.lines().count() > 10, "a row a frequency");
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
    h.state_mut().pick_cell(1, 2, false); // the reader picks a cell
    h.run_steps(2);
    assert!(h.state().trial_box.played, "the reader's change is");
    let b = &h.state().trial_box;
    let asked = (0..b.names.len()).find(|&i| b.predicts(i)).expect("a prediction");
    assert!(b.asks(asked), "{} asks first", b.names[asked]);
}

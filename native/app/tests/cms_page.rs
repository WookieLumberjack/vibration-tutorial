//! Substructuring: run headless. Its
//! controls are found through AccessKit, as a screen reader finds them; the trials, a cut, the modes kept, a mode
//! picked from its row, a component drawn over it, the live tabs stepped, a new chain, Defaults and a practice
//! design are driven through the page.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::cms_page::{CmsPage, TABS};
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_models::cms_views::{CmsTrial, TAB_COMPARE, TAB_MATRICES, TAB_MODES, TAB_RECOVERY, TAB_TIME, summary};
use vib_models::forcing::ForceKind;
use vib_models::practice::Draw;

fn harness() -> Harness<'static, CmsPage> {
    harness_of(800.0)
}

/// The page in a window `height` px tall (tall enough to click the left column's tables without scrolling).
fn harness_of(height: f32) -> Harness<'static, CmsPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, height]).build_ui_state(
        move |ui, page: &mut CmsPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        CmsPage::new(),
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

fn trial(page: &CmsPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

fn state(h: &Harness<'static, CmsPage>) -> CmsTrial {
    h.state().practice().clone()
}

#[test]
fn every_control_is_named_and_it_opens_whole() {
    let mut h = harness();
    for name in [
        "Number of masses",
        "Method",
        "Interface at m1",
        "Interface at m7",
        "Modes kept in A",
        "Trial",
        "The substructures and their interfaces",
    ] {
        h.get_by_label(name);
    }
    for tab in 0..TABS.len() {
        h.state_mut().set_tab(tab);
        h.run_steps(3);
        h.check_accessibility();
    }
    for (tab, names) in [
        (
            TAB_TIME,
            &["Force at tip", "Force amplitude", "Speed", "Plot window"][..],
        ),
        (TAB_RECOVERY, &["Interior mass", "Spring", "Lower chain"][..]),
    ] {
        h.state_mut().set_tab(tab);
        h.run_steps(2);
        for name in names {
            h.get_by_label(name);
        }
    }
    h.state_mut().set_tab(TAB_MODES);
    let page = h.state();
    assert!(!page.has_motion(), "nothing for the run bar off the live tabs");
    let s = page.practice();
    assert_eq!(
        (s.interfaces.clone(), s.kept.clone()),
        (vec![], vec![1]),
        "one substructure, one mode"
    );
    // the Python's opening numbers (`tests/golden/cms_views.json`)
    let model = page.cms.model.as_ref().expect("the default chain reduces");
    assert_eq!(model.n_red(), 2);
    assert!(summary(&page.cms).contains("2 DOFs"), "{}", summary(&page.cms));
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
        let s = state(&h);
        assert_eq!(s.interfaces, t.interfaces, "{}", t.name);
        assert_eq!(s.method, t.method, "{}", t.name);
        assert_eq!(s.masses, t.masses, "{}: its chain", t.name);
        assert!(h.state().cms.model.is_some(), "{}: it reduces", t.name);
    }
    let i = trial(h.state(), "Three methods compared");
    h.state_mut().set_tab(TAB_MODES);
    h.state_mut().load_trial(i);
    h.run_steps(2);
    assert_eq!(h.state().shown.tab, TAB_COMPARE, "the trial opens its tab");
    assert_eq!(h.state().row, 2, "and picks mode 3");
}

#[test]
fn a_trial_with_a_force_drives_its_tab() {
    let mut h = harness();
    let i = trial(h.state(), "Driving at mode 4");
    h.state_mut().load_trial(i);
    h.run_steps(2);
    let page = h.state();
    assert_eq!(page.shown.tab, TAB_TIME);
    let force = &page.time.drive.force;
    assert!(force.on, "the force applied");
    assert_eq!(force.settings.kind, ForceKind::Harmonic);
    assert!(
        (force.settings.freq_hz - page.full.modes[3].fn_hz()).abs() < 1e-12,
        "tuned to mode 4"
    );
    h.state_mut().step(0.5);
    h.run_steps(2);
    assert!(h.state().time.t() > 0.4, "it runs while its tab shows");
    let i = trial(h.state(), "Back expansion after a step");
    h.state_mut().load_trial(i);
    h.state_mut().step(0.3);
    h.run_steps(2);
    let page = h.state();
    assert_eq!(
        (page.recovery.mass, page.recovery.spring),
        (Some(1), Some(1)),
        "m2 and k2"
    );
    assert!(page.recovery.drive.force.on);
    assert!(page.recovery.sim.as_ref().unwrap().run.t > 0.2);
    // the reader's own model change starts it from rest
    h.state_mut().set_all_kept(2);
    h.run_steps(2);
    assert_eq!(h.state().recovery.sim.as_ref().unwrap().run.t, 0.0);
    assert!(h.state().recovery.drive.force.on, "the force stays on");
}

#[test]
fn a_cut_the_modes_kept_and_a_row_picked() {
    let mut h = harness_of(1800.0);
    h.get_by_label("Interface at m4").click();
    h.run_steps(2);
    assert_eq!(state(&h).interfaces, vec![3]);
    assert_eq!(h.state().cms.model.as_ref().unwrap().substructures.len(), 2);
    h.get_by_label("Modes kept in B");
    h.state_mut().set_kept(1, 2);
    h.run_steps(2);
    assert_eq!(state(&h).kept, vec![1, 2]);
    h.get_by_label("Guyan (0 modes)").click();
    h.run_steps(2);
    assert_eq!(state(&h).kept, vec![0, 0]);
    h.state_mut().pick_row(1);
    h.run_steps(2);
    assert_eq!(h.state().row, 1);
    // a component mode drawn over the coupled one it becomes, and cleared
    h.state_mut().set_all_kept(1);
    let closest = h.state().cms.components[0].closest;
    h.state_mut().toggle_component(0);
    h.run_steps(2);
    assert_eq!((h.state().component, h.state().row), (Some(0), closest - 1));
    h.state_mut().toggle_component(0);
    assert_eq!(h.state().component, None);
    h.get_by_label("Interface at m4").click();
    h.run_steps(2);
    assert!(state(&h).interfaces.is_empty());
}

#[test]
fn a_new_chain_keeps_the_cuts_as_far_as_it_has_them() {
    let mut h = harness();
    h.state_mut().toggle_cut(2);
    h.state_mut().toggle_cut(5);
    let s = &h.state().system;
    let mut masses = s.masses().to_vec();
    masses[0] = 2.0;
    let heavier =
        vib_models::chain::ChainSystem::new(masses, s.stiffness().to_vec(), s.damping().to_vec(), vec![0.0; 8], 1.0)
            .unwrap();
    h.state_mut().follow_chain(&heavier);
    h.run_steps(2);
    assert_eq!(state(&h).interfaces, vec![2, 5], "the same number of masses keeps them");
    let six = h.state().system.resized(6).unwrap();
    h.state_mut().follow_chain(&six);
    h.run_steps(2);
    assert!(
        state(&h).interfaces.is_empty(),
        "a new number of masses starts from one substructure"
    );
    let one = h.state().system.resized(1).unwrap();
    h.state_mut().follow_chain(&one);
    for tab in 0..TABS.len() {
        h.state_mut().set_tab(tab);
        h.run_steps(2);
    }
    h.state_mut().set_tab(TAB_MATRICES);
    h.run_steps(2);
}

#[test]
fn defaults_put_it_back_and_keep_the_tab() {
    let mut h = harness();
    let i = trial(h.state(), "Free interface: Rubin");
    h.state_mut().load_trial(i);
    h.state_mut().set_kept(0, 2);
    h.state_mut().set_tab(TAB_MATRICES);
    h.run_steps(2);
    h.state_mut().defaults();
    h.run_steps(2);
    let page = h.state();
    let opening = CmsTrial::default();
    let s = page.practice();
    assert_eq!(
        (s.masses.clone(), s.interfaces.clone(), s.kept.clone(), s.method.clone()),
        (opening.masses, opening.interfaces, opening.kept, opening.method)
    );
    assert_eq!(page.shown.tab, TAB_MATRICES, "the tab the reader is on stays");
}

#[test]
fn a_practice_design_meets_its_goal_on_the_page() {
    let mut h = harness();
    let problem = vib_models::cms_problems::PROBLEMS
        .iter()
        .find(|p| p.key == "fewest-spec")
        .unwrap();
    let q = (problem.make)(&mut Fixed(1));
    let (goal, design, setup) = (q.goal.unwrap(), q.design.unwrap(), q.setup.unwrap());
    let state = |h: &Harness<'static, CmsPage>| {
        h.state()
            .practice_state()
            .unwrap()
            .downcast_ref::<CmsTrial>()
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
fn the_live_tabs_wait_for_start_and_ask_no_frames_paused() {
    // #950 B6: the run bar drives the live runs; at rest the page settles (`run` fails on a page that keeps
    // repainting)
    let mut h = harness();
    for tab in [TAB_TIME, TAB_RECOVERY] {
        h.state_mut().set_tab(tab);
        h.run();
        let page = h.state_mut();
        assert!(page.has_motion() && !page.running(), "tab {tab}: opens at rest");
        page.step(0.5);
        assert!(!page.started(), "tab {tab}: waits for Start");
        page.set_running(true);
        page.step(0.5);
        assert!(page.started(), "tab {tab}: Start runs it");
        page.set_running(false);
        h.run();
        page_reset(&mut h);
    }
    h.state_mut().set_tab(TAB_MODES);
    assert!(
        !h.state().has_motion() && !h.state().running(),
        "nothing to run off the live tabs"
    );
}

fn page_reset(h: &mut Harness<'static, CmsPage>) {
    h.state_mut().reset();
    assert!(
        !h.state().started() && !h.state().running(),
        "Reset: back at rest, stopped"
    );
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
    h.state_mut().pick_row(1); // the reader draws another mode
    h.run_steps(2);
    assert!(h.state().trial_box.played, "the reader's change is");
    let b = &h.state().trial_box;
    let asked = (0..b.names.len()).find(|&i| b.predicts(i)).expect("a prediction");
    assert!(b.asks(asked), "{} asks first", b.names[asked]);
}

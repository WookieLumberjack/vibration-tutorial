//! Simulation & modal analysis, ported: run headless, as `tests/smoke/test_smoke_modes.py` runs the Python page.
//! Its controls are found through AccessKit, as a screen reader finds them; a mass is dragged with the pointer; the
//! force, a release, the trials, the tabs, a preset, the Damping tab's landing, Defaults and a practice setup are
//! driven through the page.

use crate::helpers::page_harness_stepped;
use eframe::egui::accesskit::Role;
use eframe::egui::{Pos2, pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::page::Page;
use vib_app::sim_page::{SimPage, TAB_DAMPING, TAB_FRF, TAB_MODAL, TABS};
use vib_models::sim_trials::SimTrial;

const CHAIN: &str = "The chain of masses, moving";

fn harness() -> Harness<'static, SimPage> {
    page_harness_stepped(SimPage::new())
}

fn trial(page: &SimPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

fn peak(page: &SimPage) -> f64 {
    page.record
        .iter()
        .flat_map(|s| s.x.iter().map(|x| x.abs()))
        .fold(0.0, f64::max)
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let mut h = harness();
    for name in [
        "Preset",
        "Number of masses",
        "Mass 1",
        "Spring 4",
        "Damper 2",
        "Friction 3",
        "Static / sliding friction",
        "Input",
        "Apply to",
        "Type",
        "Force amplitude",
        "Frequency",
        "Tune to a natural frequency",
        "Speed",
        "Plot window",
        "Fit window cycles",
        "Fit window mode",
        "Energy view",
        "Plot coordinates",
        "Method",
        "Initial displacement",
        "Trial",
        CHAIN,
    ] {
        h.get_by_label(name);
    }
    h.get_by_role_and_label(Role::Button, "Apply force");
    h.get_by_role_and_label(Role::Button, "Release selected mode");
    for tab in [TAB_FRF, TAB_DAMPING] {
        h.state_mut().set_tab(tab);
        h.run_steps(3);
        h.check_accessibility();
    }
    h.get_by_label("Damper");
    let page = h.state();
    assert!(!page.running(), "it waits for Start");
    assert_eq!(page.t(), 0.0);
    assert_eq!(page.system().n(), 4);
    assert_eq!(page.tab_names(), TABS.map(String::from));
}

#[test]
fn the_force_applied_sets_the_chain_going() {
    let mut h = harness();
    h.get_by_role_and_label(Role::Button, "Apply force").click();
    h.run_steps(3);
    assert!(h.state().running(), "the force sets it going");
    assert!(h.state().sim.force.on);
    h.state_mut().step(2.0);
    h.run_steps(3);
    assert!(peak(h.state()) > 1e-4, "a 10 N force at 1 Hz moves m4");
    h.get_by_role_and_label(Role::Button, "Force ON — click to stop")
        .click();
    h.run_steps(3);
    assert!(!h.state().sim.force.on);
}

#[test]
fn a_released_mode_rings_in_its_shape() {
    let mut h = harness();
    h.state_mut().selected = Some(2);
    h.get_by_role_and_label(Role::Button, "Release selected mode").click();
    h.run_steps(3);
    let page = h.state();
    assert!(page.running());
    // 20 mm on the mass that moves most, the rest in mode 3's shape
    let x = page.sim.displacement().to_vec();
    let biggest = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!((biggest - 0.02).abs() < 1e-9, "{x:?}");
    let shape = &page.entries[2].shape;
    for (xi, s) in x.iter().zip(shape) {
        assert!((xi / 0.02 - s.re * x[0].signum() * shape[0].re.signum()).abs() < 1e-9 || s.re.abs() < 1e-9);
    }
    h.state_mut().step(1.0);
    assert!(h.state().t() >= 1.0 - 1e-6);
}

#[test]
fn the_strip_follows_the_motion_with_auto_scale_and_holds_without() {
    // #950 A2: at rest the strip shows its least span (±1 µm); a ringing mode outgrows it, and the axis follows
    let mut h = harness();
    h.run_steps(3);
    let rest = h.state().strip_y;
    assert!(rest.1 < 1e-5, "at rest: {rest:?}");
    h.state_mut().selected = Some(0);
    h.get_by_role_and_label(Role::Button, "Release selected mode").click();
    h.run_steps(3);
    h.state_mut().step(0.5);
    h.run_steps(3);
    let ringing = h.state().strip_y;
    let p = peak(h.state());
    assert!(ringing.1 >= p && ringing.1 < 3.0 * p, "{ringing:?} for a peak of {p}");
    // off: held, though the motion grows tenfold
    h.state_mut().auto_scale = false;
    h.run_steps(3);
    let held = h.state().strip_y;
    let (x, v) = (h.state().sim.displacement().to_vec(), h.state().sim.velocity().to_vec());
    let ten = |z: &[f64]| z.iter().map(|q| 10.0 * q).collect::<Vec<_>>();
    h.state_mut().sim.set_state(&ten(&x), &ten(&v));
    h.state_mut().step(0.5);
    h.run_steps(3);
    assert_eq!(h.state().strip_y, held, "Auto-scale off holds the range");
    // on again: it fits the larger motion
    h.state_mut().auto_scale = true;
    h.run_steps(3);
    assert!(
        h.state().strip_y.1 > 5.0 * held.1,
        "{:?} against {held:?}",
        h.state().strip_y
    );
}

#[test]
fn a_mass_dragged_holds_the_chain_and_lets_go() {
    let mut h = harness();
    let rect = h.get_by_label(CHAIN).rect();
    let (to, _) = h.state().chain.mapping(rect);
    let start: Pos2 = to(h.state().chain.mass_point(3));
    h.hover_at(start);
    h.run_steps(3);
    h.drag_at(start);
    h.run_steps(3);
    for k in 1..=5 {
        h.hover_at(pos2(start.x + 6.0 * k as f32, start.y));
        h.run_steps(3);
    }
    let held = h.state().sim.displacement().to_vec();
    assert!(held[3] > 0.0, "m4 pulled right: {held:?}");
    assert!(
        held[0] > 0.0 && held[0] < held[3],
        "the chain balanced behind it: {held:?}"
    );
    assert!(!h.state().running(), "time stands still while it's held");
    h.drop_at(pos2(start.x + 30.0, start.y));
    h.run_steps(3);
    assert!(h.state().running(), "let go, it rings");
}

#[test]
fn every_trial_runs_and_every_tab_draws() {
    let mut h = harness();
    for i in 0..h.state().trials.len() {
        h.state_mut().load_trial(i);
        h.state_mut().step(0.5);
        for tab in 0..TABS.len() {
            h.state_mut().set_tab(tab);
            h.run_steps(3);
        }
        let page = h.state();
        assert!(page.running(), "a trial starts it ({})", page.trials[i].name);
        assert!(page.t() > 0.4, "{} ran", page.trials[i].name);
    }
}

#[test]
fn a_preset_trial_loads_its_chain_and_tab() {
    let mut h = harness();
    let i = trial(h.state(), "Vibration absorber");
    h.state_mut().load_trial(i);
    h.run_steps(3);
    let page = h.state();
    assert_eq!(page.system().n(), 2);
    assert_eq!(page.tab, TAB_FRF, "an absorber shows its FRF");
    assert!(page.compare, "against the chain without it");
    assert!(
        page.preset_note
            .as_deref()
            .is_some_and(|n| n.contains("Vibration absorber"))
    );
}

#[test]
fn a_dampers_values_land_on_the_damping_tab() {
    let mut h = harness();
    let i = trial(h.state(), "One damper, from nothing");
    h.state_mut().load_trial(i);
    h.run_steps(3);
    assert_eq!(h.state().tab, TAB_DAMPING);
    assert_eq!(
        h.state().damper_record.points.len(),
        1,
        "the chain's value lands at once"
    );
    for c in [15.0, 200.0] {
        let mut d = h.state().system().damping().to_vec();
        d[0] = c;
        let s = h.state().system();
        let next = vib_models::chain::ChainSystem::new(
            s.masses().to_vec(),
            s.stiffness().to_vec(),
            d,
            s.friction().to_vec(),
            s.static_ratio(),
        )
        .unwrap();
        h.state_mut().set_system(next);
        h.state_mut().settle_damping(true);
    }
    h.run_steps(3);
    let page = h.state();
    assert_eq!(page.damper_record.points.len(), 3, "each value lands a point");
    let view = page.damping.as_ref().expect("drawn");
    assert_eq!(view.modes.len(), 4);
    assert_eq!(view.modes[0].now.0.len(), 3);
}

#[test]
fn defaults_put_it_back_waiting_for_start() {
    let mut h = harness();
    let i = trial(h.state(), "A complex mode");
    h.state_mut().load_trial(i);
    h.state_mut().step(1.0);
    h.state_mut().defaults();
    h.run_steps(3);
    let page = h.state();
    assert!(!page.running());
    assert_eq!(page.t(), 0.0);
    assert!(!page.shown.state_space);
    assert_eq!(page.tab, TAB_MODAL);
    assert_eq!(page.system().damping(), &[2.0; 4]);
    let state = page.practice_state().unwrap().downcast_ref::<SimTrial>().unwrap();
    assert_eq!(state.n, 4);
}

#[test]
fn a_practice_setup_loads() {
    let mut h = harness();
    let setup = SimTrial {
        masses: vec![2.0, 1.0],
        springs: vec![800.0, 400.0],
        dampers: vec![0.2, 0.2],
        release: Some(0),
        ..SimTrial::default()
    };
    h.state_mut().load_setup(&setup);
    h.run_steps(3);
    let page = h.state();
    assert_eq!(page.system().masses(), &[2.0, 1.0]);
    assert!(page.running(), "released");
    let state = page.practice_state().unwrap().downcast_ref::<SimTrial>().unwrap();
    assert_eq!(state.masses, vec![2.0, 1.0]);
}

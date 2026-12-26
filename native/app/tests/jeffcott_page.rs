//! The Jeffcott rotor, ported: run headless, as `tests/test_jeffcott_page.py` runs the Python page. Its controls are
//! found through AccessKit, as a screen reader finds them; its run, the Bode points it builds, a box changed as it
//! runs, a tap landing its rings, balancing by hand (blind), Defaults and a practice setup are driven through the
//! page itself.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::jeffcott_page::{JeffcottPage, TABS};
use vib_app::look;
use vib_app::page::Page;
use vib_models::jeffcott;
use vib_models::jeffcott_trials::{JeffcottTrial, TAB_BALANCING, TAB_CAMPBELL};
use vib_models::rotor_modes::OVERHUNG;

fn harness() -> Harness<'static, JeffcottPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut JeffcottPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        JeffcottPage::new(),
    );
    h.run();
    h
}

fn trial(page: &JeffcottPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let h = harness();
    for name in [
        "Rotor:",
        "Picked:",
        "Mass m",
        "Position a/L",
        "Unbalance U",
        "Trial",
        "Tap the disk",
        "Station",
        "Probe",
        "Show the theory",
        "Polar",
        "Clear points",
        "The rotor, whirling",
        "Disk's whirl against Time",
        "Amplitude against Speed",
        "Phase against Speed",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    assert_eq!(h.get_all_by_label("Speed").count(), 2, "the rotor's and the playback's");
    let page = h.state();
    assert!(!page.running && page.live.t() == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
}

#[test]
fn a_run_through_the_critical_builds_the_bode_plot_a_revolution_a_point() {
    let mut h = harness();
    let i = trial(h.state(), "Through the critical");
    h.state_mut().load_trial(i);
    assert!(h.state().running, "a trial starts it");
    h.state_mut().step(3.0);
    h.run();
    let page = h.state();
    let rv = jeffcott::response(&page.live, 1, "x", page.practice().top(), false).unwrap();
    let points: usize = rv.traces.iter().map(|t| t.rpm.len()).sum();
    // from rest at 200 rpm/s, 3 s turns it about 15 times
    assert!(points >= 12, "a point a revolution: {points}");
    h.get_by_label_contains("revolutions measured at the disk");
    h.get_by_label_contains("The rotor turns at");
    // the polar plot instead, from the same points
    h.state_mut().state.polar = true;
    h.run();
    h.get_by_label("Vertical against Horizontal");
}

#[test]
fn a_box_changed_as_it_runs_carries_on_and_marks_the_change() {
    let mut h = harness();
    let i = trial(h.state(), "Through the critical");
    h.state_mut().load_trial(i);
    h.state_mut().step(1.0);
    let before = h.state().live.edits.len();
    let s = jeffcott::edited(&h.state().system, 0, 0, 2.0); // the disk twice as heavy
    h.state_mut().set_system(s);
    h.state_mut().step(1.0);
    h.run();
    let page = h.state();
    assert_eq!(page.live.edits.len(), before + 1, "the change marked");
    assert_eq!(page.system.disc_mass, 2.0);
    assert!(
        page.live.sweeps.first().unwrap().stale,
        "the old rotor's points go stale"
    );
    assert!(
        page.practice().rotor.is_some(),
        "the rotor as changed is the page's state"
    );
}

#[test]
fn a_tap_at_rest_lands_what_it_rings_at_on_the_campbell_diagram() {
    let mut h = harness();
    let i = trial(h.state(), "Tap it at speed");
    h.state_mut().load_trial(i);
    assert_eq!(h.state().state.tab, TAB_CAMPBELL);
    h.state_mut().tap();
    h.state_mut().step(1.2);
    h.state_mut().state.theory = true;
    h.run();
    let page = h.state();
    assert!(
        page.live.rings.len() >= 2,
        "a whirl's forward and backward peaks: {:?}",
        page.live.rings
    );
    h.get_by_label("Whirl frequency against Speed");
    h.get_by_label_contains("landed");
}

#[test]
fn balancing_blind_by_hand_cancels_the_unbalance() {
    let mut h = harness();
    let i = trial(h.state(), "Balance it by hand");
    h.state_mut().load_trial(i);
    h.run();
    assert_eq!(h.state().state.tab, TAB_BALANCING);
    assert!(
        h.state().hidden() && !h.state().view.show_heavy,
        "the heavy spot hidden"
    );
    assert!(h.query_by_label("Unbalance U").is_none(), "and its box");
    for name in [
        "Planes:",
        "Trial weight",
        "At",
        "Read it",
        "Stick it on",
        "Put the correction on",
        "Start over",
    ] {
        h.get_by_label(name);
    }
    let page = h.state_mut();
    page.step(1.0);
    page.read_balance();
    assert!(
        page.log.runs.is_empty() && !page.balance_status.is_empty(),
        "not steady yet"
    );
    page.step(6.5);
    page.read_balance();
    assert_eq!(page.log.runs.len(), 1, "as found");
    page.trial_weight = 100.0;
    page.stick_weight();
    page.step(1.5);
    page.read_balance();
    assert_eq!(page.log.runs.len(), 2);
    assert!(
        jeffcott::balancing(&page.log).add.is_some(),
        "two runs give the correction"
    );
    page.put_correction();
    page.step(1.5);
    page.read_balance();
    let runs = &page.log.runs;
    let (first, last) = (runs[0].readings[0].norm(), runs[runs.len() - 1].readings[0].norm());
    assert!(last < 0.05 * first, "balanced: {last} from {first}");
    h.run();
    h.get_by_label_contains("Influence:");
    // start over: the weights off, the readings forgotten
    h.state_mut().start_over();
    assert!(h.state().log.runs.is_empty() && h.state().system.weights.is_empty());
}

#[test]
fn defaults_and_a_practice_setup_load_through_the_state() {
    let mut h = harness();
    let opening = h.state().practice();
    h.state_mut().load_setup(&JeffcottTrial {
        preset: OVERHUNG.into(),
        ..JeffcottTrial::default()
    });
    h.state_mut().step(0.5);
    h.run();
    assert_eq!(h.state().state.preset, OVERHUNG);
    assert!(h.state().running);
    h.state_mut().defaults();
    h.run();
    let page = h.state();
    assert_eq!(page.practice(), opening, "Defaults puts it back as it first showed");
    assert!(!page.running && page.live.t() == 0.0);
}

#[test]
fn a_run_shorter_than_the_rotors_step_comes_back() {
    // the rotor steps on its own grid: a slice under one of its steps used to loop for ever (found by the scrub test)
    let mut p = JeffcottPage::new();
    p.set_running(true);
    p.step(0.3);
    let before = p.live.t();
    p.run_for(1e-5);
    p.step(0.3);
    assert!(p.live.t() > before, "it ran on");
}

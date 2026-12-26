//! Rotor stability, ported: run headless, as `tests/test_stability_page.py` runs the Python page. Its controls are
//! found through AccessKit, as a screen reader finds them; its run, a tap landing its ζ, a box changed as it runs,
//! the trip and the start after it, the waterfall, Defaults and a practice setup are driven through the page itself.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_app::stability_page::{StabilityPage, TABS};
use vib_models::stability_trials::{StabilityTrial, TAB_WATERFALL};

fn harness() -> Harness<'static, StabilityPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut StabilityPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        StabilityPage::new(),
    );
    h.run();
    h
}

fn trial(page: &StabilityPage, name: &str) -> usize {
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
        "Mass m:",
        "Unbalance U:",
        "Trial",
        "Tap the disk",
        "Show the theory",
        "Clear points",
        "Mass m",
        "Unbalance U",
        "Disk's whirl against Time",
        "Damping ratio ζ against Speed",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    assert_eq!(h.get_all_by_label("Speed").count(), 2, "the rotor's and the playback's");
    let page = h.state();
    assert!(!page.running && page.session.live.t() == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 7, "all of the Python's trials");
}

#[test]
fn the_waterfall_tab_shows_the_runs_spectra() {
    let mut h = harness();
    let oil = trial(h.state(), "Oil whirl");
    h.state_mut().load_trial(oil);
    h.state_mut().run_for(2.0);
    h.state_mut().set_tab(TAB_WATERFALL);
    h.run();
    h.get_by_label("Log scale");
    h.get_by_label("Time against Whirl frequency (− backward, + forward)");
    let waterfall = h.state().session.live.waterfall.as_ref().expect("watched");
    assert!(!waterfall.blocks.is_empty(), "a spectrum each half second");
}

#[test]
fn a_tap_at_a_held_speed_lands_its_zeta() {
    let mut page = StabilityPage::new();
    let first = trial(&page, "Internal damping");
    page.load_trial(first);
    page.state.target_rpm = Some(300.0);
    let state = page.state.clone();
    page.session.set_speed(&state);
    page.run_for(2.0);
    page.tap();
    assert!(page.session.live.ringing());
    page.run_for(1.5);
    let decays = &page.session.live.decays;
    assert_eq!(decays.len(), 1, "the ring's ζ lands");
    assert!(
        decays[0].zeta > 0.0,
        "below the onset it dies away: ζ {}",
        decays[0].zeta
    );
    page.run_for(PLAYED_AFTER);
    assert!(page.trial_box.played, "predictions come after play");
}

const PLAYED_AFTER: f64 = 2.0;

#[test]
fn a_box_changes_the_rotor_as_it_runs() {
    let mut page = StabilityPage::new();
    page.set_running(true);
    page.run_for(0.5);
    let t = page.session.live.t();
    let before = page.session.system.clone();
    let changed = page.session.edit(0, 0, 2.0).expect("a mass of 2 kg");
    assert!(changed && page.session.system != before);
    assert_eq!(page.session.live.t(), t, "the run carries on");
    page.run_for(0.2);
    assert!(page.session.live.t() > t);
}

#[test]
fn a_trip_stops_the_run_and_start_runs_it_again() {
    let mut page = StabilityPage::new();
    let shaft = trial(&page, "A shaft stiffer one way");
    page.load_trial(shaft);
    assert!(page.running, "a trial starts it");
    for _ in 0..60 {
        if page.session.live.tripped {
            break;
        }
        page.run_for(0.5);
    }
    assert!(page.session.live.tripped, "the whirl grows until the run trips");
    assert!(!page.running && page.scrub.is_some(), "stopped, the scrub at the end");
    page.set_running(true);
    assert!(page.running && !page.session.live.tripped && page.session.live.t() == 0.0);
}

#[test]
fn defaults_and_a_practice_setup_round_trip() {
    let mut page = StabilityPage::new();
    let opening = page.practice();
    let rub = trial(&page, "Full rub");
    page.load_trial(rub);
    page.run_for(0.5);
    page.defaults();
    assert!(!page.running && page.session.live.t() == 0.0);
    assert_eq!(page.practice(), opening, "back as it opened");
    let state: StabilityTrial = page
        .practice_state()
        .unwrap()
        .downcast_ref::<StabilityTrial>()
        .unwrap()
        .clone();
    page.load_setup(&state);
    assert_eq!(page.state, state);
}

#[test]
fn a_run_shorter_than_the_rotors_step_comes_back() {
    // the rotor steps on its own grid: a slice under one of its steps used to loop for ever (found by the scrub test)
    let mut p = StabilityPage::new();
    p.set_running(true);
    p.step(0.3);
    let before = p.session.live.t();
    p.run_for(1e-5);
    p.step(0.3);
    assert!(p.session.live.t() > before, "it ran on");
}

//! Operational modal analysis, ported: run headless, as `tests/test_oma_page.py` runs the Python page. Its controls
//! are found through AccessKit, as a screen reader finds them; a grip is dragged with the pointer on the drawn chain;
//! a record building and its modes found, the live changes, the accelerometers, peaks and poles picked, Fit now, the
//! scrub, predictions after play, Defaults, a practice setup and following the course's chain are driven through the
//! page.

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::look;
use vib_app::oma_page::{CHAIN_NAME, Changed, FORCES_NAME, OmaPage, TABS};
use vib_app::page::Page;
use vib_models::chain::ChainSystem;
use vib_models::oma::Colour;
use vib_models::oma_trials::{OmaState, TAB_MODES, TAB_STABILIZATION};
use vib_models::practice::Draw;

fn harness() -> Harness<'static, OmaPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut OmaPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        OmaPage::new(),
    );
    h.run();
    h
}

fn trial(page: &OmaPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name == name)
        .unwrap_or_else(|| panic!("no trial {name}"))
}

/// A handle's place on the screen.
fn on_chain(h: &Harness<'static, OmaPage>, at: (f64, f64)) -> egui::Pos2 {
    let rect = h.get_by_label(CHAIN_NAME).rect();
    let (to, _) = h.state().chain_view.mapping(rect);
    to(at)
}

/// A short record (`duration` s, 1024-sample blocks) run until it's in.
fn recorded(h: &mut Harness<'static, OmaPage>, duration: f64) {
    h.state_mut().state.duration = duration;
    h.state_mut().state.block = 1024;
    h.state_mut().changed(Changed::Run);
    h.state_mut().set_running(true);
    for _ in 0..400 {
        if h.state().live.done() {
            break;
        }
        h.state_mut().step(10.0);
    }
    assert!(h.state().live.done(), "the record in");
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
        "Forces on",
        "The forces' spectrum",
        "The low-pass's corner",
        "The machine's frequency",
        "The machine's force",
        "An accelerometer on m1",
        "An accelerometer on m4",
        "Record",
        "Block",
        "Sensor noise",
        "Trial",
        "Playback speed",
        "Record again",
        "Fit now",
        CHAIN_NAME,
        FORCES_NAME,
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    for plot in ["Acceleration against Time", "Singular value against Frequency"] {
        assert!(h.get_all_by_label_contains(plot).count() > 0, "a plot of {plot}");
    }
    let page = h.state();
    assert!(!page.running && page.live.t == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert_eq!(page.live.ambient.colour, Colour::White);
    assert_eq!(page.element, 0, "m1's element, as the Python's list opens");
    h.state_mut().set_tab(TAB_MODES);
    h.run();
    for name in [
        "The modes found by EFDD and SSI against the exact ones",
        "The peak whose EFDD fit is drawn",
    ] {
        h.get_by_label(name);
    }
    for plot in ["s₁ against Frequency", "Autocorrelation against Lag"] {
        assert!(h.get_all_by_label_contains(plot).count() > 0, "a plot of {plot}");
    }
    h.state_mut().set_tab(TAB_STABILIZATION);
    h.run();
    h.get_by_label("Pick automatically");
    assert!(h.get_all_by_label_contains("Model order against Frequency").count() > 0);
    h.check_accessibility();
}

#[test]
fn a_record_builds_and_both_methods_find_the_modes() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(20.0);
    h.run();
    assert!(
        h.get_all_by_label_contains("settling from rest").count() > 0 || h.state().live.settling() == 0.0,
        "the readout says the record waits for the chain to settle"
    );
    recorded(&mut h, 600.0);
    let page = h.state_mut();
    let a = page.analysis().clone();
    assert!(a.blocks >= 10, "the blocks in: {}", a.blocks);
    assert!(a.found().len() >= 3, "EFDD finds the modes: {}", a.found().len());
    let ssi = page.ssi_now().cloned().expect("SSI runs once the record is in");
    assert!(ssi.found().len() >= 3, "SSI finds them: {}", ssi.found().len());
    page.set_tab(TAB_MODES);
    h.run();
    assert!(h.get_all_by_label_contains("SSI on 600 s of record").count() > 0);
    h.state_mut().set_tab(TAB_STABILIZATION);
    h.run();
    assert!(h.get_all_by_label_contains("poles used").count() > 0);
}

#[test]
fn fit_now_runs_ssi_on_the_record_so_far() {
    let mut h = harness();
    h.state_mut().state.block = 1024;
    h.state_mut().changed(Changed::Run);
    h.state_mut().set_running(true);
    h.state_mut().step(200.0);
    assert!(!h.state().live.done());
    assert!(h.state_mut().ssi_now().is_none(), "not till the record is in");
    h.get_by_label("Fit now").click();
    h.run();
    assert!(h.state_mut().ssi_now().is_some(), "on Fit now");
    h.state_mut().step(10.0);
    assert!(h.state_mut().ssi_now().is_some(), "kept as the record goes on");
    h.get_by_label("Record again").click();
    h.run();
    assert!(h.state_mut().ssi_now().is_none(), "a new record forgets it");
}

#[test]
fn peaks_and_poles_are_picked_by_hand_and_automatically() {
    let mut h = harness();
    recorded(&mut h, 600.0);
    let auto = h.state_mut().analysis().modes.clone();
    let first = auto[0].peak_hz;
    h.state_mut().click_spectrum(first);
    let picked = h.state().peaks.clone().expect("picked by hand");
    assert_eq!(picked.len(), auto.len() - 1, "a click near a peak drops it");
    assert_eq!(h.state_mut().analysis().modes.len(), auto.len() - 1);
    h.state_mut().click_spectrum(first);
    assert_eq!(
        h.state().peaks.as_ref().map(Vec::len),
        Some(auto.len()),
        "a click near none adds the highest line there"
    );
    let ssi = h.state_mut().ssi_now().cloned().expect("SSI's fit");
    let (order, i) = ssi.poles[0];
    let hz = ssi.stab.stab.pole(order, i).norm() / std::f64::consts::TAU;
    h.state_mut().toggle_pole(order, hz);
    assert_eq!(
        h.state_mut().ssi_now().map(|s| s.poles.len()),
        Some(ssi.poles.len() - 1),
        "a used pole clicked: dropped"
    );
    h.state_mut().toggle_pole(order, hz);
    assert_eq!(h.state_mut().ssi_now().map(|s| s.poles.len()), Some(ssi.poles.len()));
    h.state_mut().set_tab(TAB_STABILIZATION);
    h.run();
    h.get_by_label("Pick automatically").click();
    h.run();
    assert_eq!(h.state().peaks, None);
    assert_eq!(h.state().poles, None);
    h.state_mut().click_spectrum(first);
    h.state_mut().record_again();
    assert!(h.state_mut().analysis().fdd.is_none(), "a new record: nothing in");
    assert_eq!(
        h.state().peaks,
        None,
        "the picks belong to the record they were made on"
    );
}

#[test]
fn a_grip_changes_the_chain_as_it_runs_and_the_record_starts_again() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(2.0);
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
    assert!(page.live.t >= 2.0, "the run carries on: {}", page.live.t);
}

#[test]
fn the_accelerometers_the_forces_and_the_machine() {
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
    let page = h.state_mut();
    page.state.forces = 3;
    page.state.colour = Colour::LowPass;
    page.state.machine_hz = 2.2;
    page.changed(Changed::Run);
    let a = &h.state().live.ambient;
    assert_eq!((a.at, a.colour, a.machine_hz), (Some(2), Colour::LowPass, 2.2));
    h.state_mut().set_running(true);
    h.state_mut().step(1.0);
    let fb = vib_models::oma_views::free_body(&h.state().live, 0, None);
    assert!(fb.arrows.iter().any(|a| a.name == "machine"), "the machine's row on m1");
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
    let i = trial(h.state(), "A machine running");
    h.state_mut().load_trial(i);
    let page = h.state();
    assert!(page.running, "the trial starts it");
    assert!(page.state.machine_hz > 0.0, "its machine worked out from the chain");
    assert!(page.state.machine.is_empty());
    assert!(!h.state().trial_box.played);
    h.state_mut().record_again();
    h.state_mut().step(300.0);
    assert!(!h.state().trial_box.played, "not yet: 400 s of run");
    h.state_mut().step(110.0);
    assert!(h.state().trial_box.played, "played once it's run 400 s past a change");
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
    let i = trial(h.state(), "Colored forces");
    h.state_mut().load_trial(i);
    h.state_mut().step(3.0);
    h.state_mut().set_tab(TAB_STABILIZATION);
    h.state_mut().defaults();
    h.run();
    let opened = OmaPage::new();
    let page = h.state();
    assert_eq!(
        page.state,
        OmaState {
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
    let problem = vib_models::oma_problems::PROBLEMS
        .iter()
        .find(|p| p.key == "acquisition-spec")
        .unwrap();
    let q = (problem.make)(&mut Fixed(1));
    let (goal, design, setup) = (q.goal.unwrap(), q.design.unwrap(), q.setup.unwrap());
    let state = |h: &Harness<'static, OmaPage>| {
        h.state()
            .practice_state()
            .unwrap()
            .downcast_ref::<OmaState>()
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

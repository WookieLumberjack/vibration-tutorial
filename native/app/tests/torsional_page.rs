//! Torsional vibration, ported: run headless, as `tests/test_torsional_page.py` drives the Python page. Its
//! controls are found through AccessKit, as a screen reader finds them; a disk is twisted with the pointer on the
//! drawing; a trial's run up landing its points, a live change, Holzer's walk, add and remove, a preset and a motor
//! starting it again, Defaults and a practice setup are driven through the page.

use eframe::egui::{Pos2, pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_app::torsional_drawn::NAME;
use vib_app::torsional_page::{Field, TorsionalPage};
use vib_models::torsional_startup::MotorKind;
use vib_models::torsional_views::{COMPRESSOR_NAME, TAB_CRITICALS, TAB_MODES, TAB_THEORY, TABS, TorsionalState};

fn harness() -> Harness<'static, TorsionalPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut TorsionalPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        TorsionalPage::new(),
    );
    h.run();
    h
}

fn trial(page: &TorsionalPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name == name)
        .unwrap_or_else(|| panic!("no trial {name}"))
}

fn drag_px(h: &mut Harness<'static, TorsionalPage>, start: Pos2, by: (f32, f32)) {
    h.hover_at(start);
    h.run();
    h.drag_at(start);
    h.run();
    for k in 1..=6 {
        let f = k as f32 / 6.0;
        h.hover_at(pos2(start.x + f * by.0, start.y + f * by.1));
        h.run();
    }
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let mut h = harness();
    for name in [
        "Train",
        "Motor",
        "Speed",
        "Picked",
        "Inertia J",
        "Damping to ground",
        "Order",
        "Amplitude",
        "Add a disk",
        "Remove it",
        "Trial",
        "Reset",
        NAME,
        "The torques on the picked disk",
        "The picked shaft's torque",
    ] {
        assert!(h.get_all_by_label(name).count() > 0, "a control named {name}");
    }
    for tab in TABS {
        assert!(h.get_all_by_label(tab).count() > 0, "a tab {tab}");
    }
    let page = h.state();
    assert!(!page.running && page.live.t() == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert_eq!(page.state.element, 2, "the first trial picks the fan");
    assert_eq!(page.state.tab, TAB_MODES, "and opens on the Modes tab");
    for name in [
        "Holzer's frequency",
        "Walk the train",
        "Show the curve",
        "The mode shapes",
        "Holzer's walk",
    ] {
        h.get_by_label(name);
    }
    h.check_accessibility();
    h.state_mut().set_tab(TAB_CRITICALS);
    h.run();
    for name in [
        "The interference diagram",
        "The picked shaft's swing against speed",
        "Show the theory",
        "Clear points",
    ] {
        h.get_by_label(name);
    }
    h.check_accessibility();
    h.state_mut().set_tab(TAB_THEORY);
    h.run();
}

#[test]
fn a_run_up_lands_its_points_through_the_critical() {
    let mut h = harness();
    let i = trial(h.state(), "Run up through a critical");
    h.state_mut().load_trial(i);
    assert!(h.state().running, "the trial starts it");
    h.state_mut().step(9.5); // from rest at 200 rpm a second
    h.state_mut().running = false;
    h.state_mut().set_tab(TAB_CRITICALS);
    h.state_mut().state.theory = true;
    h.run();
    let page = h.state();
    assert!(
        page.live.sim.rpm() > 1700.0,
        "run up toward 1800 rpm: {}",
        page.live.sim.rpm()
    );
    let points = &page.live.tracker.points;
    assert!(points.len() > 20, "a point a block: {}", points.len());
    // the 2× swing peaks near the critical, 1569 rpm, at about 61 N·m (the trial's note)
    let two = vib_models::torsional::sources(&page.train)
        .iter()
        .position(|src| src.order == 2.0)
        .expect("the misalignment's 2×");
    let peak = points
        .iter()
        .filter(|p| p.rpm > 1000.0 && p.swing[two][0].is_finite())
        .max_by(|a, b| a.swing[two][0].total_cmp(&b.swing[two][0]))
        .unwrap();
    assert!(
        (1450.0..1750.0).contains(&peak.rpm),
        "peaks near 1569 rpm: {}",
        peak.rpm
    );
    assert!(
        (40.0..90.0).contains(&peak.swing[two][0]),
        "about 61 N·m: {}",
        peak.swing[two][0]
    );
    h.get_by_label_contains("measured in the coupling");
}

#[test]
fn a_live_change_carries_on_and_a_new_shape_starts_again() {
    let mut h = harness();
    let i = trial(h.state(), "Twist it by hand");
    h.state_mut().load_trial(i);
    h.state_mut().step(0.5);
    let t = h.state().live.t();
    h.state_mut().pick(1);
    h.state_mut().edit(0, 90.0); // the coupling's k, 180 → 90 kN·m/rad
    let page = h.state();
    assert!(page.live.t() >= t, "it carries on: {} from {t}", page.live.t());
    assert_eq!(page.train.links[0].stiffness(), 90e3);
    assert_eq!(page.live.train().links[0].stiffness(), 90e3, "the run has it");
    assert!(
        page.live.edits.last().is_some_and(|e| *e >= t - 1e-9),
        "the change is marked"
    );
    assert!(page.state.train.is_some(), "the state keeps the edited train");
    assert!(page.handled_yet());
    h.state_mut().step(2.1);
    assert!(h.state().trial_box.played, "played 2 s after the change");

    h.state_mut().pick(2);
    h.state_mut().add_disc();
    assert_eq!(h.state().train.n(), 3, "a disk added");
    assert_eq!(h.state().live.t(), 0.0, "started again");
    assert_eq!(h.state().state.element, 4, "the new disk picked");
    h.state_mut().remove_disc();
    assert_eq!(h.state().train.n(), 2, "and taken away");

    h.state_mut().state.preset = COMPRESSOR_NAME.into();
    h.state_mut().changed(Field::Preset);
    assert_eq!(h.state().train.n(), 4, "the compressor's train");
    assert!(h.state().state.train.is_none(), "the preset's own");
    h.state_mut().state.motor = MotorKind::Synchronous;
    h.state_mut().changed(Field::Motor);
    assert_eq!(h.state().live.motor().kind, MotorKind::Synchronous);
    h.run();
    h.check_accessibility();
}

#[test]
fn a_disk_twisted_by_hand_rings_when_let_go() {
    let mut h = harness();
    let i = trial(h.state(), "Twist it by hand");
    h.state_mut().load_trial(i);
    h.state_mut().step(0.5);
    h.state_mut().running = false;
    h.run();
    let rect = h.get_by_label(NAME).rect();
    let at = h.state().drawn.press_point(rect, 2);
    drag_px(&mut h, at, (0.0, -30.0));
    let page = h.state();
    assert_eq!(page.state.element, 2, "the fan picked");
    assert_eq!(page.live.sim.hand_disc, 1);
    assert!(
        page.live.sim.hand_torque > 0.0,
        "dragged up, a torque with the turning: {}",
        page.live.sim.hand_torque
    );
    assert!(page.handled_yet());
    h.state_mut().step(0.05);
    let held = h.state().live.value("hand");
    assert!(held > 0.0, "the record has the hand: {held}");
    h.drop_at(pos2(at.x, at.y - 30.0));
    h.run();
    assert_eq!(h.state().live.sim.hand_torque, 0.0, "let go");
    let link = h.state().drawn.press_point(rect, 1);
    h.hover_at(link);
    h.run();
    h.drag_at(link); // a press and release where it was: a click
    h.run();
    h.drop_at(link);
    h.run();
    assert_eq!(h.state().state.element, 1, "a press on the coupling picks it");
}

#[test]
fn holzers_walk_finds_the_mode() {
    let mut h = harness();
    h.state_mut().set_tab(TAB_MODES);
    h.state_mut().holzer_hz = 20.0;
    h.state_mut().walk();
    h.run();
    h.get_by_label_contains("not a mode yet");
    h.state_mut().holzer_hz = 52.3;
    h.state_mut().walk();
    h.state_mut().holzer_curve = true;
    h.run();
    h.get_by_label_contains("about zero, a mode.");
    h.get_by_label_contains("52.3 Hz, ζ = ");
}

#[test]
fn defaults_and_a_practice_setup_round_trip() {
    let mut h = harness();
    let i = trial(h.state(), "The gears' own mode");
    h.state_mut().load_trial(i);
    h.state_mut().step(0.2);
    h.state_mut().defaults();
    let page = h.state();
    assert!(!page.running && page.live.t() == 0.0);
    let first = TorsionalState {
        name: String::new(),
        note: String::new(),
        ..page.trials[0].clone()
    };
    assert_eq!(page.state, first, "back as it first showed");
    let setup = TorsionalState {
        preset: COMPRESSOR_NAME.into(),
        rpm: 1490.0,
        element: 6,
        tab: TAB_MODES,
        ..TorsionalState::default()
    };
    h.state_mut().load_setup(&setup);
    let page = h.state();
    assert!(page.running, "a setup runs");
    assert_eq!(page.state, setup, "the state is the setup's");
    assert_eq!(
        page.practice_state().unwrap().downcast_ref::<TorsionalState>(),
        Some(&setup)
    );
}

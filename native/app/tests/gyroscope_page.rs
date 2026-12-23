//! The Gyroscope, ported: run headless, as `tests/smoke/test_smoke_rotating.py` runs the Python page. Its controls
//! are found through AccessKit, as a screen reader finds them; the top is pushed and spun with the pointer on the 3D
//! view; a live change, a change that lets it go again, the dwell's points, the table, predictions after play,
//! Defaults and a practice setup are driven through the page.

use eframe::egui::{Pos2, pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::gyroscope_page::{Field, GyroscopePage};
use vib_app::look;
use vib_app::page::Page;
use vib_models::gyroscope::{Launch, Shape};
use vib_models::gyroscope_views::{GyroState, Setting, TAB_PATH, TAB_POTENTIAL, TAB_PRECESSION, TABS};
use vib_models::stepping::Stepper;

const TOP: &str = "The top in 3D";

fn harness() -> Harness<'static, GyroscopePage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut GyroscopePage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        GyroscopePage::new(),
    );
    h.run();
    h
}

fn trial(page: &GyroscopePage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name == name)
        .unwrap_or_else(|| panic!("no trial {name}"))
}

fn drag_px(h: &mut Harness<'static, GyroscopePage>, start: Pos2, by: (f32, f32)) {
    h.hover_at(start);
    h.run();
    h.drag_at(start);
    h.run();
    for k in 1..=6 {
        let f = k as f32 / 6.0;
        h.hover_at(pos2(start.x + f * by.0, start.y + f * by.1));
        h.run();
    }
    h.drop_at(pos2(start.x + by.0, start.y + by.1));
    h.run();
}

fn press_point(h: &Harness<'static, GyroscopePage>, name: &str) -> Pos2 {
    let rect = h.get_by_label(TOP).rect();
    h.state().view.press_point(rect, name)
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let mut h = harness();
    for name in [
        "Setting",
        "Shape",
        "Mass m",
        "Disk radius r",
        "Height l",
        "Gravity g",
        "Spin ω₃",
        "Tilt θ₀",
        "Trial",
        "Speed",
        "Vectors",
        TOP,
        "The forces on the top",
        "The end of the axis, seen from above",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        assert!(h.get_all_by_label(tab).count() > 0, "a tab {tab}");
    }
    assert_eq!(
        h.get_all_by_label("Precession").count(),
        2,
        "the launch's box and the tab"
    );
    for hidden in ["Tip radius R", "Friction μ", "I₁/I₃", "φ̇₀"] {
        assert!(h.query_by_label(hidden).is_none(), "the cup has no {hidden}");
    }
    let page = h.state();
    assert!(!page.running && page.live.t() == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    h.state_mut().set_tab(TAB_PRECESSION);
    h.run();
    h.get_by_label("Show the theory");
    h.get_by_label("Clear points");
    h.state_mut().set_tab(TAB_POTENTIAL);
    h.run();
    h.check_accessibility();
}

#[test]
fn let_go_at_rest_it_nods_and_its_precession_lands_as_a_point() {
    let mut h = harness();
    let i = trial(h.state(), "Let go at rest");
    h.state_mut().load_trial(i);
    assert!(h.state().running, "the trial starts it");
    h.state_mut().step(4.0);
    h.run();
    let page = h.state();
    assert_eq!(page.log.points.len(), 1, "one stretch, one point");
    let p = page.log.points[0];
    assert!((p.rate - 2.39).abs() < 0.02, "the trial's 2.39 rad/s: {}", p.rate);
    assert!((p.spin - 1500.0).abs() < 5.0, "at its spin: {}", p.spin);
    h.state_mut().set_tab(TAB_PRECESSION);
    h.state_mut().show_theory = true;
    h.run();
    h.get_by_label_contains("Your latest point: ");
}

#[test]
fn a_push_from_the_end_of_the_axis_and_a_spin_on_the_rim() {
    let mut h = harness();
    let i = trial(h.state(), "Steady precession");
    h.state_mut().load_trial(i);
    h.state_mut().step(0.5);
    h.state_mut().running = false;
    h.run();
    let before = h.state().live.edits.len();
    let l0 = h.state().live.last()[6..9].to_vec();
    let end = press_point(&h, "end");
    drag_px(&mut h, end, (30.0, -20.0));
    h.state_mut().step(0.1);
    let l1 = h.state().live.last()[6..9].to_vec();
    let moved: f64 = l0.iter().zip(&l1).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
    assert!(moved > 1e-4, "the push turned L: {moved}");
    assert!(h.state().handled_yet(), "a push is handling it");
    assert!(h.state().live.edits.len() > before, "the push is marked");

    // the rim's ring, held and dragged along the rim: spun up or down while held, then let go
    let mut held = false;
    for by in [(40.0f32, 0.0f32), (0.0, 40.0), (-40.0, 0.0), (0.0, -40.0)] {
        let rim = press_point(&h, "rim");
        h.hover_at(rim);
        h.run();
        h.drag_at(rim);
        h.run();
        for k in 1..=6 {
            let f = k as f32 / 6.0;
            h.hover_at(pos2(rim.x + f * by.0, rim.y + f * by.1));
            h.run();
        }
        held = h.state().live.held();
        h.drop_at(pos2(rim.x + by.0, rim.y + by.1));
        h.run();
        if held {
            break;
        }
    }
    assert!(held, "the hand on the rim spins it");
    h.state_mut().step(0.1);
    assert!(!h.state().live.held(), "let go, it spins freely");
    assert!(!h.state().view.held(), "let go");
}

#[test]
fn a_live_change_keeps_the_run_and_a_new_spin_lets_it_go_again() {
    let mut h = harness();
    let i = trial(h.state(), "Let go at rest");
    h.state_mut().load_trial(i);
    h.state_mut().step(1.0);
    h.run();
    let t = h.state().live.t();
    // a heavier top, as it runs: carried on, marked
    h.state_mut().state.mass = 0.8;
    h.state_mut().changed(Field::Live);
    assert!((h.state().live.t() - t).abs() < 1e-12, "the run goes on");
    assert_eq!(h.state().live.motion.top.mass, 0.8);
    // a new spin: let go again
    h.state_mut().state.spin_rpm = 900.0;
    h.state_mut().changed(Field::LetGo);
    assert_eq!(h.state().live.t(), 0.0, "let go again");
}

#[test]
fn on_a_table_it_rises_and_the_precession_tab_is_the_cups() {
    let mut h = harness();
    let i = trial(h.state(), "On a slippery table");
    h.state_mut().load_trial(i);
    h.run();
    for name in ["Tip radius R", "Friction μ"] {
        h.get_by_label(name);
    }
    assert_eq!(
        h.get_all_by_label("Precession").count(),
        1,
        "launched only in the cup: the tab alone"
    );
    h.state_mut().set_tab(TAB_PRECESSION);
    assert_eq!(h.state().state.tab, TAB_POTENTIAL, "no Precession tab on a table");
    h.state_mut().step(3.0);
    h.state_mut().set_tab(TAB_PATH);
    h.run();
    let tilt = h.state().live.last()[2].acos().to_degrees();
    assert!(tilt < 20.0, "friction raises it: {tilt}°");
    assert!(
        h.get_all_by_label_contains("Jellett's λ").count() > 0,
        "the readout's λ"
    );
    let i = trial(h.state(), "A tippe top spun fast");
    h.state_mut().load_trial(i);
    h.run();
    for name in ["Ball radius R", "Weight below center", "I₁/I₃"] {
        h.get_by_label(name);
    }
    assert!(h.query_by_label("Height l").is_none(), "a ball has no stem");
}

#[test]
fn predictions_wait_for_play_and_defaults_and_a_setup_round_trip() {
    let mut h = harness();
    h.state_mut().trial_box.played = false;
    let i = trial(h.state(), "Spun slowly");
    h.state_mut().load_trial(i);
    h.run();
    assert!(!h.state().handled_yet());
    h.state_mut().defaults();
    h.run();
    let opening = h.state().state.clone();
    assert_eq!(opening.spin_rpm, 1500.0);
    assert!(!h.state().running);
    let setup = GyroState {
        mass: 1.0,
        radius: 0.05,
        spin_rpm: 2000.0,
        tilt: 45.0,
        launch: Launch::Slow,
        shape: Shape::Square,
        tab: TAB_PRECESSION,
        ..GyroState::default()
    };
    h.state_mut().load_setup(&setup);
    h.run();
    let page = h.state();
    assert!(page.running, "a problem's setup starts it");
    let back = page
        .practice_state()
        .unwrap()
        .downcast_ref::<GyroState>()
        .unwrap()
        .clone();
    assert_eq!(
        back,
        GyroState {
            name: String::new(),
            note: String::new(),
            ..setup
        }
    );
    assert_eq!(page.live.motion.top.shape, Shape::Square);
    assert_eq!(Setting::Cup, page.state.setting);
}

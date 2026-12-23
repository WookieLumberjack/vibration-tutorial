//! Pendulums, ported: run headless, as `tests/test_pendulum_page.py` runs the Python page. Its controls are found
//! through AccessKit, as a screen reader finds them; a pluck and a grip are dragged with the pointer on the drawn
//! pendulum; a trial landing its swings, the theory, Defaults and a practice setup are driven through the page.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_app::pendulum_page::{PendulumPage, TABS};
use vib_models::pendulum::Kind;
use vib_models::pendulum_trials::{PendulumTrial, TAB_PERIOD, TAB_PHASE};

fn harness() -> Harness<'static, PendulumPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut PendulumPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        PendulumPage::new(),
    );
    h.run();
    h
}

fn trial(page: &PendulumPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

/// Drag on the drawn pendulum from `a` to `b` (meters), in steps, and let go.
fn drag(h: &mut Harness<'static, PendulumPage>, a: (f64, f64), b: (f64, f64)) {
    let rect = h.get_by_label("The pendulum, swinging").rect();
    let (to, _) = h.state().view.mapping(rect);
    h.hover_at(to(a));
    h.run();
    h.drag_at(to(a));
    h.run();
    for k in 1..=6 {
        let f = k as f64 / 6.0;
        h.hover_at(to((a.0 + f * (b.0 - a.0), a.1 + f * (b.1 - a.1))));
        h.run();
    }
    h.drop_at(to(b));
    h.run();
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let h = harness();
    for name in [
        "Kind:",
        "Mass m",
        "Length L",
        "Gravity g",
        "Damping ζ",
        "Trial",
        "Speed",
        "The pendulum, swinging",
        "The moments on the pendulum",
        "Show the theory",
        "Clear points",
        "Angle θ against Time",
        "Moment against Angle θ",
        "Period against Amplitude",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    let page = h.state();
    assert!(!page.running && page.live.t == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert!(
        h.query_by_label("Torsion spring").is_none(),
        "a simple pendulum has no spring"
    );
    assert!(h.query_by_label("Pivot from center").is_none(), "nor a pivot to move");
}

#[test]
fn each_kind_shows_its_own_boxes() {
    let mut h = harness();
    for (kind, shows, hides) in [
        (Kind::Rod, ["Pivot from center", "Gravity g"], "Torsion spring"),
        (Kind::Torsion, ["Torsion spring", "Radius r"], "Gravity g"),
        (Kind::Inverted, ["Torsion spring", "Gravity g"], "Pivot from center"),
    ] {
        let t = PendulumTrial {
            kind,
            ..PendulumTrial::default()
        };
        h.state_mut().apply_trial(&t);
        h.run();
        for name in shows {
            h.get_by_label(name);
        }
        assert!(h.query_by_label(hides).is_none(), "{kind:?}: no {hides}");
    }
}

#[test]
fn a_pluck_turns_it_and_lets_it_swing() {
    let mut h = harness();
    let handle = h.state().view.handle();
    let r = h.state().view.reach;
    let to = (r * 30f64.to_radians().sin(), -r * 30f64.to_radians().cos());
    drag(&mut h, handle, to);
    let page = h.state();
    assert!(page.running, "a pluck sets it going");
    assert!(page.live.held.is_none(), "let go");
    let released = page.live.released;
    let expected = 9.81 * (1.0 - 30f64.to_radians().cos());
    assert!(
        (released - expected).abs() < 0.05 * expected,
        "the hand put in mgL(1 − cos 30°): {released} J"
    );
    h.state_mut().run_for(5.0);
    let page = h.state();
    let points = &page.recorder.points;
    assert!(!points.is_empty(), "a whole swing lands its period");
    let p = &points[0];
    assert!(
        (p.amplitude.to_degrees() - 30.0).abs() < 1.5,
        "at its amplitude: {}°",
        p.amplitude.to_degrees()
    );
    assert!(
        (p.period - 2.04).abs() < 0.02,
        "30° takes 1.7 % longer than 2.006 s: {} s",
        p.period
    );
}

#[test]
fn the_length_grip_shortens_it_as_it_swings_keeping_its_angular_momentum() {
    let mut h = harness();
    let swinging = trial(h.state(), "Pump the swing");
    h.state_mut().load_trial(swinging);
    h.state_mut().run_for(1.6);
    h.state_mut().set_running(false);
    h.run();
    let (j, omega) = (h.state().live.pendulum.inertia(), h.state().live.omega);
    let grip = h.state().view.grip_spot("length");
    drag(&mut h, grip, (0.5 * grip.0, 0.5 * grip.1));
    let page = h.state();
    assert!(
        (page.state.length - 0.5).abs() < 0.03,
        "half the string: {} m",
        page.state.length
    );
    let jw = page.live.pendulum.inertia() * page.live.omega;
    assert!(
        (jw - j * omega).abs() < 1e-9 * (j * omega).abs().max(1e-9),
        "Jθ̇ kept: {jw} against {}",
        j * omega
    );
    assert!(page.live.changes.abs() > 0.0, "the change's work booked");
    assert_eq!(page.live.edits.len(), 1, "and marked");
}

#[test]
fn a_trial_lands_its_swings_and_the_theory_draws_over_them() {
    let mut h = harness();
    let quarter = trial(h.state(), "A quarter of the string");
    h.state_mut().load_trial(quarter);
    assert!(h.state().running, "a trial starts it");
    h.state_mut().run_for(6.0);
    let points = h.state().recorder.points.clone();
    assert!(
        !points.is_empty(),
        "a whole swing lands its period (the next, at the same amplitude, replaces it)"
    );
    for p in &points {
        assert!(
            (p.period - 1.005).abs() < 0.005,
            "1.005 s at 10°, as the notes say: {}",
            p.period
        );
    }
    h.state_mut().state.theory = true;
    h.state_mut().set_tab(TAB_PERIOD);
    h.run();
    h.get_by_label("Show the theory");
    h.state_mut().set_tab(TAB_PHASE);
    h.run();
    h.get_by_label("θ̇ against θ");
}

#[test]
fn defaults_put_it_back_as_it_opened() {
    let mut page = PendulumPage::new();
    let rod = trial(&page, "A rod");
    page.load_trial(rod);
    page.run_for(1.0);
    page.defaults();
    assert_eq!(page.state, PendulumTrial::default());
    assert!(!page.running && page.live.t == 0.0);
    assert_eq!(page.live.pendulum, PendulumTrial::default().pendulum());
}

#[test]
fn a_practice_setup_loads_as_its_state() {
    let mut page = PendulumPage::new();
    let setup = PendulumTrial {
        kind: Kind::Rod,
        length: 1.5,
        pivot: 0.3,
        angle: 10.0,
        ..PendulumTrial::default()
    };
    page.load_setup(&setup);
    let state = page.practice_state().unwrap().downcast_ref::<PendulumTrial>().unwrap();
    assert_eq!(state, &setup);
    assert!(page.running, "plucked from its angle");
}

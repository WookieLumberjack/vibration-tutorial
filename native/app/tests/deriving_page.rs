//! Deriving the equations, ported: run headless, as `tests/test_deriving_page.py` runs the Python page. Its
//! controls are found through AccessKit, as a screen reader finds them; plucks and grips are dragged with the pointer
//! on the drawn bodies; trials, the constraint forces, Defaults and a practice setup are driven through the page.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::deriving_page::{DerivingPage, TABS};
use vib_app::look;
use vib_app::page::Page;
use vib_models::deriving_trials::{DerivingTrial, PENDULUM, TAB_EQUATIONS, TAB_TWO_WAYS};

fn harness() -> Harness<'static, DerivingPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut DerivingPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        DerivingPage::new(),
    );
    h.run();
    h
}

fn trial(page: &DerivingPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

/// Drag on a drawn body (its accessible `name`) from `a` to `b` (meters), in steps, and let go.
fn drag(h: &mut Harness<'static, DerivingPage>, name: &str, a: (f64, f64), b: (f64, f64)) {
    let rect = h.get_by_label(name).rect();
    let disc = h.state().is_disc();
    let to = move |page: &DerivingPage, p: (f64, f64)| {
        if disc {
            (page.disc_view.mapping(rect).0)(p)
        } else {
            (page.pendulum_view.mapping(rect).0)(p)
        }
    };
    let start = to(h.state(), a);
    h.hover_at(start);
    h.run();
    h.drag_at(start);
    h.run();
    for k in 1..=6 {
        let f = k as f64 / 6.0;
        let at = to(h.state(), (a.0 + f * (b.0 - a.0), a.1 + f * (b.1 - a.1)));
        h.hover_at(at);
        h.run();
    }
    let end = to(h.state(), b);
    h.drop_at(end);
    h.run();
}

const DISC_VIEW: &str = "The disc rolling on the sliding block";
const PENDULUM_VIEW: &str = "The double pendulum, swinging";

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let mut h = harness();
    for name in [
        "System:",
        "Block m₁",
        "Disc m₂",
        "Rolling:",
        "Radius r",
        "Wall spring k₁",
        "Wall damper c₁",
        "Axle spring k₂",
        "Axle damper c₂",
        "Floor friction μ",
        "Trial",
        "Speed",
        DISC_VIEW,
        "The forces on the first body",
        "The forces on the second body",
        "Coordinates:",
        "Coordinates against Time",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    let page = h.state();
    assert!(!page.running && page.t() == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert!(
        h.query_by_label("Upper rod L₁").is_none(),
        "the pendulum's boxes hidden"
    );
    h.check_accessibility();
    // the other system shows its own boxes
    h.state_mut().apply_trial(&DerivingTrial {
        system: PENDULUM,
        ..DerivingTrial::default()
    });
    h.run();
    for name in [
        "Upper bob m₁",
        "Lower bob m₂",
        "Upper rod L₁",
        "Lower rod L₂",
        "Joint damping c",
        "Gravity g",
        "Angles:",
        PENDULUM_VIEW,
    ] {
        h.get_by_label(name);
    }
    assert!(h.query_by_label("Block m₁").is_none(), "the disc's boxes hidden");
    h.check_accessibility();
}

#[test]
fn the_equations_tab_draws_the_matrices_with_the_pages_numbers() {
    let mut h = harness();
    h.state_mut().set_tab(TAB_EQUATIONS);
    h.run();
    // relative coordinates: M = [[m₁ + m₂, m₂], [m₂, m₂ + J/r²]], K = diag(k₁, k₂), C = diag(c₁, c₂)
    h.get_by_label("M = [3, 1; 1, 1.5]");
    h.get_by_label("K = [400, 0; 0, 200]");
    h.get_by_label("C = [1, 0; 0, 0.5]");
    h.state_mut().state.coordinates = vib_models::disc_block::Coordinates::Absolute;
    h.run();
    h.get_by_label("M = [2.5, −0.5; −0.5, 1.5]");
    h.get_by_label("K = [600, −200; −200, 200]");
}

#[test]
fn a_pluck_of_the_block_stretches_the_wall_spring_and_lets_it_go() {
    let mut h = harness();
    let at = h.state().disc_view.press_point("block-body");
    drag(&mut h, DISC_VIEW, at, (at.0 + 0.05, at.1));
    let page = h.state();
    assert!(page.running, "a pluck sets it going");
    assert!(page.disc_live.held.is_none(), "let go");
    let released = page.disc_live.books.released;
    let expected = 0.5 * 400.0 * 0.05f64.powi(2);
    assert!(
        (released - expected).abs() < 0.1 * expected,
        "the hand put in ½k₁x²: {released} J"
    );
    h.state_mut().run_for(2.0);
    assert!(h.state().disc_live.s().abs() > 1e-4, "the disc takes up the motion");
}

#[test]
fn a_pluck_of_the_lower_bob_swings_the_pendulum() {
    let mut h = harness();
    h.state_mut().apply_trial(&DerivingTrial {
        system: PENDULUM,
        ..DerivingTrial::default()
    });
    h.run();
    let at = h.state().pendulum_view.press_point("lower-bob");
    let l2 = h.state().state.lower_length;
    let a = 30f64.to_radians();
    let upper = (0.0, -h.state().state.upper_length);
    drag(
        &mut h,
        PENDULUM_VIEW,
        at,
        (upper.0 + l2 * a.sin(), upper.1 - l2 * a.cos()),
    );
    let page = h.state();
    assert!(page.running && page.pendulum_live.held.is_none(), "plucked and let go");
    let th2 = page.pendulum_live.z[1];
    assert!(
        (th2 - a).abs() < 0.05,
        "the lower rod turned to 30°: {}",
        th2.to_degrees()
    );
    assert!(page.pendulum_live.z[0].abs() < 1e-9, "the upper kept");
    h.state_mut().run_for(1.0);
    assert!(
        h.state().pendulum_live.z[0].abs() > 1e-3,
        "the lower bob sets the upper swinging"
    );
}

#[test]
fn the_discs_grip_makes_it_heavier_as_it_runs_its_momenta_kept() {
    let mut h = harness();
    let no_friction = trial(h.state(), "No friction");
    h.state_mut().load_trial(no_friction);
    h.state_mut().run_for(0.7);
    h.state_mut().set_running(false);
    h.run();
    let p_before = {
        let live = &h.state().disc_live;
        let (m, _, _) = live.system.matrices(vib_models::disc_block::Coordinates::Relative);
        let z = live.z();
        [m[0][0] * z[2] + m[0][1] * z[3], m[1][0] * z[2] + m[1][1] * z[3]]
    };
    let grip = h.state().disc_view.press_point("disc");
    drag(&mut h, DISC_VIEW, grip, (grip.0, grip.1 + 0.03));
    let page = h.state();
    assert!(page.state.disc > 1.05, "heavier: {} kg", page.state.disc);
    let live = &page.disc_live;
    let (m, _, _) = live.system.matrices(vib_models::disc_block::Coordinates::Relative);
    let z = live.z();
    let p_after = [m[0][0] * z[2] + m[0][1] * z[3], m[1][0] * z[2] + m[1][1] * z[3]];
    for i in 0..2 {
        assert!(
            (p_after[i] - p_before[i]).abs() < 1e-9 * p_before[i].abs().max(1e-6),
            "∂T/∂q̇ kept: {p_after:?} against {p_before:?}"
        );
    }
    assert!(!live.edits.is_empty(), "the change marked");
}

#[test]
fn the_floor_holds_the_block_while_the_disc_rocks_and_the_two_ways_tab_shows_the_contact_force() {
    let mut h = harness();
    let held = trial(h.state(), "The floor holds the block");
    h.state_mut().load_trial(held);
    h.state_mut().set_tab(TAB_TWO_WAYS);
    h.state_mut().run_for(2.0);
    h.run();
    let live = &h.state().disc_live;
    assert!(live.x().abs() < 1e-12 && live.stuck(), "the block never moves");
    assert!(live.s().abs() > 1e-3, "the disc rolls on it");
    h.get_by_label("Force of constraint against Time");
    h.get_by_label_contains("The most rolling took");
    assert!(h.state().readout().contains("The floor holds the block with"));
}

#[test]
fn the_chaos_trial_parts_the_twins_and_the_rods_pulls_show() {
    let mut h = harness();
    let high = trial(h.state(), "Let go from 120°");
    h.state_mut().load_trial(high);
    assert!(h.state().running, "a trial starts it");
    h.state_mut().run_for(10.0);
    h.run();
    assert!(h.state().pendulum_live.apart() > 0.1, "the twins parted");
    h.get_by_label_contains("Hanging still, rod 1 holds both bobs up");
}

#[test]
fn defaults_put_it_back_as_it_opened() {
    let mut page = DerivingPage::new();
    let high = trial(&page, "Let go from 120°");
    page.load_trial(high);
    page.run_for(1.0);
    page.defaults();
    assert_eq!(page.state, DerivingTrial::default());
    assert!(!page.running && page.t() == 0.0);
    let setup = DerivingTrial {
        disc: 2.0,
        pull2: 20.0,
        ..DerivingTrial::default()
    };
    page.load_setup(&setup);
    assert_eq!(
        page.practice_state().unwrap().downcast_ref::<DerivingTrial>(),
        Some(&setup)
    );
    assert!(page.running, "a setup with a pull lets it go");
}

#[test]
fn scrubbing_back_shows_the_body_then() {
    let mut h = harness();
    let pull = trial(h.state(), "Pull the block");
    h.state_mut().load_trial(pull);
    h.state_mut().run_for(3.0);
    h.state_mut().set_running(false);
    h.state_mut().scrub = Some(0.5);
    h.run();
    h.get_by_label_contains("paused at 3 s");
    let x = h.state().disc_view.x;
    let then = h
        .state()
        .disc_live
        .record
        .interp(vib_models::live_disc_block::col("x"), 0.5)
        .unwrap();
    assert!((x - then).abs() < 2e-3, "the block drawn as it was: {x} against {then}");
}

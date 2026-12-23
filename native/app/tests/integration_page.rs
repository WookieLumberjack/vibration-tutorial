//! Numerical integration, ported: run headless, as `tests/test_integration_page.py` runs the Python page. Its
//! controls are found through AccessKit, as a screen reader finds them; the trials, a pluck with the pointer, the step
//! dragged landing points, a blow-up and a pluck after it, a live change of k keeping Δt, Defaults and a practice
//! design are driven through the page.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::integration_page::{Changed, IntegrationPage, TABS};
use vib_app::look;
use vib_app::page::Page;
use vib_models::integration::Scheme;
use vib_models::integration_views::{IntegrationTrial, TAB_DAMPING, scheme_rows};
use vib_models::live_integration::period;
use vib_models::practice::Draw;

fn harness() -> Harness<'static, IntegrationPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut IntegrationPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        IntegrationPage::new(),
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

fn trial(page: &IntegrationPage, name: &str) -> usize {
    page.trial_box
        .names
        .iter()
        .position(|t| t.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

#[test]
fn every_control_is_named_and_it_opens_whole() {
    let mut h = harness();
    for name in [
        "Mass m",
        "Stiffness k",
        "Damping c",
        "Stiff mode",
        "Force F",
        "at f",
        "Steps a period",
        "Scheme A",
        "Scheme B",
        "Trial",
        "The mass as scheme A steps it",
        "The mass as scheme B steps it",
        "Speed",
    ] {
        h.get_by_label(name);
    }
    assert!(!h.state().running, "it opens at rest, waiting for Start");
    for tab in 0..TABS.len() {
        h.state_mut().set_tab(tab);
        h.run_steps(3);
        h.check_accessibility();
    }
    let i = trial(h.state(), "HHT-α damps");
    h.state_mut().load_trial(i);
    h.run_steps(3);
    h.get_by_label("HHT α");
}

#[test]
fn every_trial_loads_and_every_tab_draws() {
    let mut h = harness();
    for i in 0..h.state().trials.len() {
        h.state_mut().load_trial(i);
        assert!(h.state().running, "a trial starts it");
        h.state_mut().run_for(0.5);
        for tab in 0..TABS.len() {
            h.state_mut().set_tab(tab);
            h.run_steps(2);
        }
        let page = h.state();
        let want = &page.trials[i];
        assert_eq!(page.live.schemes, want.schemes(), "{i}: the trial's schemes");
        assert!((page.live.h - want.step()).abs() < 1e-12, "{i}: the trial's step");
    }
}

#[test]
fn the_step_dragged_lands_points_at_each_step() {
    let mut page = IntegrationPage::new();
    page.running = true;
    page.run_for(1.0);
    assert_eq!(page.recorder.points.len(), 2, "each run lands a point at Δt = T/10");
    page.drag_step(0.25);
    assert!((page.state.per_period - 4.0).abs() < 1e-12, "the box follows the line");
    assert!((page.live.h - period(&page.live.model) / 4.0).abs() < 1e-12);
    page.run_for(2.0);
    assert_eq!(page.recorder.points.len(), 4, "and two more at Δt = T/4");
    page.clear_points();
    assert!(page.recorder.points.is_empty());
}

#[test]
fn central_difference_blows_up_past_its_limit_and_a_pluck_starts_it_again() {
    let mut page = IntegrationPage::new();
    let i = trial(&page, "Central difference's limit");
    page.load_trial(i);
    page.run_for(4.0);
    assert!(page.live.blew_at[0].is_some(), "past ωΔt = 2 it blows up");
    assert!(page.live.blew_at[1].is_none(), "average acceleration doesn't");
    assert!(scheme_rows(&page.live)[0].text.contains("<b>blew up</b>"));
    page.pluck(0.01);
    assert!(page.live.runs[0].is_some() && page.running, "a pluck starts it again");
}

#[test]
fn a_live_change_of_k_keeps_the_step_in_seconds() {
    let mut page = IntegrationPage::new();
    page.running = true;
    page.run_for(0.5);
    let h = page.live.h;
    page.state.stiffness = 1600.0;
    page.changed(Changed::System);
    assert_eq!(page.live.h, h, "Δt kept in seconds");
    assert!(
        (page.state.per_period - 5.0).abs() < 1e-9,
        "so a stiffer spring is fewer steps a period"
    );
    assert_eq!(page.live.edits.len(), 1, "the change is marked");
    page.state.scheme_b = Scheme::Rk4;
    page.changed(Changed::Schemes);
    assert_eq!(page.live.schemes, [Scheme::Central, Scheme::Rk4]);
}

#[test]
fn a_pluck_with_the_pointer_holds_both_masses_and_letting_go_runs_it() {
    let mut h = harness();
    let rect = h.get_by_label("The mass as scheme A steps it").rect();
    let gain = h.state().bodies[0].gain;
    let x0 = h.state().live.x();
    let (cx, cy) = (vib_app::drawn::REST_X + gain * x0, 0.0);
    let at = |p: (f64, f64)| vib_app::drawn::BodyView::screen(rect, p);
    let (from, to) = (at((cx, cy)), at((cx + 0.1, cy)));
    h.hover_at(from);
    h.run();
    h.drag_at(from);
    h.run();
    for k in 1..=4 {
        h.hover_at(from + (to - from) * (k as f32 / 4.0));
        h.run();
    }
    let held = h.state().live.held.expect("held under the hand");
    assert!(held > x0, "pulled right: {held}");
    h.drop_at(to);
    h.run();
    let page = h.state();
    assert!(page.live.held.is_none() && page.running, "a pluck sets it going");
}

#[test]
fn defaults_put_it_back_and_keep_the_tab() {
    let mut h = harness();
    let i = trial(h.state(), "RK4's numerical damping");
    h.state_mut().load_trial(i);
    h.state_mut().run_for(0.5);
    h.state_mut().set_tab(TAB_DAMPING);
    h.state_mut().defaults();
    h.run_steps(2);
    let page = h.state();
    assert_eq!(
        page.state,
        IntegrationTrial {
            tab: TAB_DAMPING,
            ..IntegrationTrial::default()
        }
    );
    assert_eq!(page.live.t, 0.0);
    assert!(!page.running, "at rest, as it opened");
}

#[test]
fn a_practice_design_meets_its_goal_on_the_page() {
    let mut h = harness();
    let problem = vib_models::integration_problems::PROBLEMS
        .iter()
        .find(|p| p.key == "step-spec")
        .unwrap();
    let q = (problem.make)(&mut Fixed(1));
    let (goal, design, setup) = (q.goal.unwrap(), q.design.unwrap(), q.setup.unwrap());
    let state = |h: &Harness<'static, IntegrationPage>| {
        h.state()
            .practice_state()
            .unwrap()
            .downcast_ref::<IntegrationTrial>()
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

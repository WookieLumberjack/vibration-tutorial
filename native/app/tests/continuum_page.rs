//! Continuous systems: run headless. Its controls are
//! found through AccessKit, as a screen reader finds them; the trials, a pluck with the pointer, a tap, a shaken string
//! landing points, the frequency moved, the length's grip, the plate, Defaults and a practice design are driven through
//! the page.

use crate::helpers::page_harness_stepped;
use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::continuum_page::{ContinuumPage, TABS};
use vib_app::page::Page;
use vib_models::continuum_views::{ContinuumState, Medium, TAB_ERRORS};
use vib_models::live_continuum::At;
use vib_models::practice::Draw;

fn harness() -> Harness<'static, ContinuumPage> {
    page_harness_stepped(ContinuumPage::new())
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

fn trial(page: &ContinuumPage, name: &str) -> usize {
    page.trial_box
        .names
        .iter()
        .position(|t| t.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

#[test]
fn every_control_is_named_and_it_opens_whole() {
    let mut h = harness();
    h.get_by_role_and_label(egui::accesskit::Role::ComboBox, "Medium");
    for name in [
        "Length L",
        "Tension T",
        "Mass per length μ",
        "Left end",
        "Right end",
        "Elements N",
        "Masses",
        "Frequency f",
        "Damping ζ",
        "Trial",
        "The continuum and its mesh",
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
}

#[test]
fn every_trial_loads_and_every_tab_draws() {
    let mut h = harness();
    for i in 0..h.state().trial_box.names.len() {
        h.state_mut().load_trial(i);
        h.state_mut().run_for(0.2);
        for tab in 0..TABS.len() {
            h.state_mut().set_tab(tab);
            h.run_steps(2);
        }
        let page = h.state();
        assert!(page.running, "a trial starts it");
        assert!(page.live.t > 0.0);
    }
}

#[test]
fn a_plate_trial_shows_the_plate_and_a_tap_on_it_sets_it_going() {
    let mut h = harness();
    let i = trial(h.state(), "A plate's nodal lines");
    h.state_mut().load_trial(i);
    h.run_steps(2);
    h.get_by_label("The plate, its deflection in color");
    h.state_mut().tap(At::Point(0.1, 0.1));
    h.state_mut().run_for(0.1);
    assert!(h.state().plate_scale.size > 0.0);
}

#[test]
fn a_shaken_string_lands_points_and_the_frequency_moves_on() {
    let mut h = harness();
    let i = trial(h.state(), "Building the dispersion curve");
    h.state_mut().load_trial(i);
    for _ in 0..100 {
        if h.state().live.all_landed() {
            break;
        }
        h.state_mut().run_for(0.25);
    }
    assert!(h.state().live.all_landed(), "both bodies' points land");
    let landed = h.state().live.recorder.points.len();
    assert!(landed >= 2, "{landed}");
    let f = h.state().state.freq_hz;
    h.state_mut().drag_freq(1.5 * f);
    assert!(!h.state().live.all_landed(), "a new frequency settles again");
    h.run_steps(2);
    h.get_by_label_contains("settling");
}

#[test]
fn a_pluck_with_the_pointer_holds_the_string_and_letting_go_runs_it() {
    let mut h = harness();
    let rect = h.get_by_label("The continuum and its mesh").rect();
    let l = h.state().state.length;
    let pad = 0.06 * l;
    let at = |x: f64, y: f64| {
        egui::pos2(
            rect.left() + ((x + pad) / (l + 2.0 * pad)) as f32 * rect.width(),
            rect.top() + ((2.1 - y) / 4.2) as f32 * rect.height(),
        )
    };
    let (from, to) = (at(0.4 * l, 1.0), at(0.4 * l, 1.5));
    h.hover_at(from);
    h.run();
    h.drag_at(from);
    h.run();
    for k in 1..=4 {
        h.hover_at(from + (to - from) * (k as f32 / 4.0));
        h.run();
    }
    let (_, value) = h.state().live.held.expect("held under the hand");
    assert!(value > 0.0, "pulled up: {value}");
    h.drop_at(to);
    h.run();
    let page = h.state();
    assert!(page.live.held.is_none() && page.running, "a pluck sets it going");
    assert!(page.handled(), "the reader has handled it");
}

#[test]
fn the_length_grip_scales_the_length() {
    let mut h = harness();
    let l = h.state().state.length;
    h.state_mut().take_grip("length");
    h.state_mut().grip("length", 1.25);
    assert!((h.state().state.length - 1.25 * l).abs() < 1e-12);
    match &h.state().live.setup.medium {
        vib_models::live_continuum::Medium::Continuum(c) => {
            assert!((c.length - 1.25 * l).abs() < 1e-12, "the run follows")
        }
        _ => panic!("a string"),
    }
}

#[test]
fn a_tap_sets_the_string_going() {
    let mut h = harness();
    h.state_mut().tap(At::Along(0.3));
    assert!(h.state().running);
    h.state_mut().run_for(0.05);
    assert!(h.state().scale.size > 0.0);
}

#[test]
fn defaults_put_it_back_and_keep_the_tab() {
    let mut h = harness();
    let i = trial(h.state(), "A thick beam");
    h.state_mut().load_trial(i);
    h.state_mut().run_for(0.2);
    h.state_mut().set_tab(TAB_ERRORS);
    h.state_mut().defaults();
    h.run_steps(2);
    let page = h.state();
    assert_eq!(
        page.state,
        ContinuumState {
            tab: TAB_ERRORS,
            ..ContinuumState::default()
        }
    );
    assert_eq!(page.state.medium, Medium::String);
    assert_eq!(page.live.t, 0.0);
    assert!(!page.running, "at rest, as it opened");
}

#[test]
fn a_practice_design_meets_its_goal_on_the_page() {
    for key in ["mesh-spec", "plate-spec"] {
        let mut h = harness();
        let problem = vib_models::continuum_problems::PROBLEMS
            .iter()
            .find(|p| p.key == key)
            .unwrap();
        let q = (problem.make)(&mut Fixed(1));
        let (goal, design, setup) = (q.goal.unwrap(), q.design.unwrap(), q.setup.unwrap());
        let state = |h: &Harness<'static, ContinuumPage>| {
            h.state()
                .practice_state()
                .unwrap()
                .downcast_ref::<ContinuumState>()
                .unwrap()
                .clone()
        };
        h.state_mut().load_setup(&setup);
        h.run_steps(2);
        assert!(
            !goal(&state(&h)).iter().all(|r| r.met),
            "{key}: its setup doesn't meet it"
        );
        h.state_mut().load_setup(&design);
        h.run_steps(2);
        assert!(goal(&state(&h)).iter().all(|r| r.met), "{key}: its design does");
    }
}

#[test]
fn paused_the_strip_scrubs_the_bodies_back() {
    let mut p = ContinuumPage::new();
    p.tap(vib_models::live_continuum::At::Along(0.4));
    p.step(0.5);
    let now = p.live.t;
    let shape_now = p.body_view().u;
    p.set_running(false);
    assert_eq!(p.scrub, Some(now), "paused: the scrub at now");
    assert_eq!(p.scrubbed(), None, "which is now");
    let strip = vib_models::continuum_views::strip_view(&p.history, &p.live);
    assert!(strip.t.len() > 10, "a drawing a frame: {}", strip.t.len());
    assert!(
        strip.continuum.iter().any(|u| u.abs() > 0.0),
        "the tap shows on the strip"
    );
    assert_eq!(
        strip.mesh.as_ref().map(Vec::len),
        Some(strip.t.len()),
        "the mesh's beside it"
    );
    let then = strip.t[strip.t.len() / 3];
    p.scrub = Some(then);
    assert_eq!(p.scrubbed(), Some(then));
    assert_ne!(p.body_view().u, shape_now, "the bodies as they were then");
    assert!(p.clock().contains("paused at"), "{}", p.clock());
    p.set_running(true);
    assert_eq!(p.scrub, None, "running: back to now");
}

#[test]
fn the_history_keeps_two_seconds_a_frame_apart() {
    let mut p = ContinuumPage::new();
    p.tap(vib_models::live_continuum::At::Along(0.4));
    p.step(3.0);
    let k = &p.history.kept;
    let span = vib_models::continuum_views::HISTORY_SECONDS;
    let (first, last) = (k.front().unwrap().run_time, k.back().unwrap().run_time);
    assert!(
        last - first <= span + 1e-9 && last - first >= span - 0.05,
        "{first}..{last}"
    );
    let gap = vib_models::continuum_views::HISTORY_GAP;
    assert!(
        k.iter()
            .zip(k.iter().skip(1))
            .all(|(a, b)| b.run_time - a.run_time >= gap - 1e-9)
    );
    p.reset();
    assert!(p.history.kept.is_empty(), "Reset starts it again");
}

#[test]
fn the_strips_menu_copies_its_record() {
    // #950 U3-3: the strip's curves went round `plots::line`, so its CSV was empty
    let mut h = harness();
    h.state_mut().tap(vib_models::live_continuum::At::Along(0.4));
    h.state_mut().step(0.5);
    h.run();
    let csv = crate::helpers::copied_csv(&mut h, "The probe's displacement against time");
    let mut lines = csv.lines();
    let header = lines.next().expect("a header");
    assert!(header.starts_with("Time (s),"), "{header}");
    assert!(lines.count() > 10, "a row a sample: {csv}");
}

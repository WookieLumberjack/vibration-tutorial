//! Random vibration, ported: run headless, as `tests/test_random_page.py` runs the Python page. Its controls are
//! found through AccessKit, as a screen reader finds them; a grip is dragged with the pointer on the drawn chain; the
//! run's estimates filling, a live change, the kinds of input, a band that can't be, predictions after play, Defaults,
//! a practice setup and following the course's chain are driven through the page.

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_app::random_page::{Changed, RandomPage, TABS};
use vib_models::chain::ChainSystem;
use vib_models::practice::Draw;
use vib_models::random_vibration::{Input, Quantity};
use vib_models::random_views::{self as view, RandomState, TAB_MILES, TAB_STATISTICS};

const CHAIN: &str = "The chain, shaken as it runs";

fn harness() -> Harness<'static, RandomPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut RandomPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        RandomPage::new(),
    );
    h.run();
    h
}

fn trial(page: &RandomPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name == name)
        .unwrap_or_else(|| panic!("no trial {name}"))
}

/// A handle's place on the screen.
fn on_chain(h: &Harness<'static, RandomPage>, at: (f64, f64)) -> egui::Pos2 {
    let rect = h.get_by_label(CHAIN).rect();
    let (to, _) = h.state().chain_view.mapping(rect);
    to(at)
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
        "Input",
        "Level",
        "From",
        "To",
        "Watch",
        "Of",
        "Welch's block",
        "Trial",
        "Playback speed",
        CHAIN,
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    for plot in [
        "against Time",
        "RMS so far",
        "Input PSD",
        "Response PSD",
        "Cumulative RMS",
    ] {
        assert!(h.get_all_by_label_contains(plot).count() > 0, "a plot of {plot}");
    }
    assert!(
        h.query_by_label("On mass").is_none(),
        "only a force on one mass has one"
    );
    let page = h.state();
    assert!(!page.running && page.live.t == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert_eq!(page.live.input.kind, Input::Base);
    h.state_mut().set_tab(TAB_STATISTICS);
    h.run();
    h.get_by_label("Largest value over");
    assert!(h.get_all_by_label_contains("Value / σ").count() > 0);
    h.state_mut().set_tab(TAB_MILES);
    h.run();
    h.get_by_label_contains("Miles' equation, the modes by SRSS");
    h.check_accessibility();
}

#[test]
fn a_trial_runs_and_its_estimates_fill() {
    let mut h = harness();
    let i = trial(h.state(), "Coarse lines");
    h.state_mut().load_trial(i);
    assert!(h.state().running, "the trial starts it");
    h.state_mut().step(120.0);
    h.run();
    let page = h.state();
    assert!(page.live.blocks >= 2, "{} blocks", page.live.blocks);
    let pv = view::psd_view(&page.live);
    assert!(!pv.estimate.x.is_empty(), "the estimate drawn");
    let (rms, exact) = (page.live.rms(), page.live.prediction.rms());
    assert!(
        (rms / exact - 1.0).abs() < 0.3,
        "the run's RMS {rms} near the exact {exact}"
    );
    h.get_by_label("Welch's estimate so far");
    assert!(h.get_all_by_label_contains("blocks averaged").count() > 0);
}

#[test]
fn a_grip_changes_the_chain_as_it_runs() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(1.0);
    h.run();
    let before = h.state().live.system.stiffness()[1];
    let spot = h.state().chain_view.spot("stiffness", 1).expect("a handle on spring 2");
    let (from, to) = (on_chain(&h, spot), on_chain(&h, (spot.0, spot.1 + 0.2)));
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
    let after = page.live.system.stiffness()[1];
    assert!(after > 1.5 * before, "stiffer: {after}");
    assert_eq!(page.element, 1, "the grip picked its element");
    assert_eq!(page.state.springs[1], after, "the state has it");
    assert_eq!(
        page.followed.stiffness()[1],
        before,
        "the course's chain left as it was"
    );
    assert!(!page.live.jumps.is_empty(), "the change booked");
    assert!(page.live.t > 0.0, "the run carries on");
}

#[test]
fn a_box_changes_the_run_and_predictions_come_after_play() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().state.quantity = Quantity::Spring;
    h.state_mut().changed(Changed::Run);
    assert!(h.state().handled_yet());
    assert_eq!(h.state().live.output.quantity, Quantity::Spring);
    assert!(!h.state().trial_box.played);
    h.state_mut().step(2.0);
    assert!(!h.state().trial_box.played, "not yet: 5 s of run");
    h.state_mut().step(4.0);
    assert!(h.state().trial_box.played, "played once it's run 5 s past the change");
}

#[test]
fn another_kind_of_input_takes_its_own_level_and_band() {
    let mut h = harness();
    h.state_mut().state.kind = Input::ForceOne;
    h.state_mut().changed(Changed::Kind);
    h.run();
    let page = h.state();
    assert_eq!(page.live.input.kind, Input::ForceOne);
    assert_eq!(page.state.level, Some(1.0), "a force's own level");
    assert_eq!(page.state.f_lo, Some(0.0), "a force's band from 0");
    h.get_by_label("On mass");
    h.state_mut().state.kind = Input::Base;
    h.state_mut().changed(Changed::Kind);
    assert!(h.state().live.input.f_lo > 0.0, "a base's band from above 0");
}

#[test]
fn a_band_that_cant_be_goes_back() {
    let mut h = harness();
    let before = h.state().live.input;
    h.state_mut().state.f_lo = Some(50.0); // over its top
    h.state_mut().changed(Changed::Run);
    let page = h.state();
    assert_eq!(page.live.input, before, "the run unchanged");
    assert_eq!(page.state.f_lo, Some(before.f_lo), "the box back as it was");
    h.state_mut().state.f_lo = Some(0.0); // a base shaken down to 0 Hz
    h.state_mut().changed(Changed::Run);
    assert_eq!(h.state().state.f_lo, Some(before.f_lo));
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
    let i = trial(h.state(), "Forces on every mass");
    h.state_mut().load_trial(i);
    h.state_mut().step(3.0);
    h.state_mut().set_tab(TAB_STATISTICS);
    h.state_mut().defaults();
    h.run();
    let opened = RandomPage::new();
    let page = h.state();
    assert_eq!(
        page.state,
        RandomState {
            tab: TAB_STATISTICS,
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
    let problem = vib_models::random_problems::PROBLEMS
        .iter()
        .find(|p| p.key == "welch-spec")
        .unwrap();
    let q = (problem.make)(&mut Fixed(1));
    let (goal, design, setup) = (q.goal.unwrap(), q.design.unwrap(), q.setup.unwrap());
    let state = |h: &Harness<'static, RandomPage>| {
        h.state()
            .practice_state()
            .unwrap()
            .downcast_ref::<RandomState>()
            .unwrap()
            .clone()
    };
    h.state_mut().load_setup(&setup);
    h.run_steps(2);
    assert_eq!(h.state().live.n(), 1, "the problem's own chain");
    assert!(
        h.state().chain().unwrap().same_as(&setup.system()),
        "handed to the course"
    );
    assert!(!goal(&state(&h)).iter().all(|r| r.met), "its setup doesn't meet it");
    h.state_mut().load_setup(&design);
    h.run_steps(2);
    assert!(goal(&state(&h)).iter().all(|r| r.met), "its design does");
}

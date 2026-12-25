//! Active control, ported: run headless, as `tests/test_control_page.py` runs the Python page. Its controls are
//! found through AccessKit, as a screen reader finds them; a mass is clicked (a tap), a sensor or actuator spot
//! clicked and a grip dragged with the pointer on the drawn chain; a tap landing its poles, a dwell and a sweep, the
//! locus following the gain, a pole dragged, the trials and predictions after play, Reset, Defaults, a practice
//! setup and following the course's chain are driven through the page.

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::control_page::{CHAIN_NAME, ControlPage, FORCES_NAME, TABS};
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_models::active_control::Law;
use vib_models::chain::ChainSystem;
use vib_models::control_trials::{ControlState, TAB_DAMPING, TAB_LOCUS, TAB_RESPONSE};
use vib_models::live_control::Kind;
use vib_models::practice::Draw;

fn harness() -> Harness<'static, ControlPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut ControlPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        ControlPage::new(),
    );
    h.run();
    h
}

fn trial(page: &ControlPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

fn shown(h: &Harness<'static, ControlPage>, text: &str) -> bool {
    h.query_all_by_label_contains(text).count() > 0
}

/// A place on the drawn chain, on the screen.
fn on_chain(h: &Harness<'static, ControlPage>, at: (f64, f64)) -> egui::Pos2 {
    let rect = h.get_by_label(CHAIN_NAME).rect();
    let (to, _) = h.state().chain_view.mapping(rect);
    to(at)
}

/// A press and a release in place: a click.
fn click(h: &mut Harness<'static, ControlPage>, at: egui::Pos2) {
    h.hover_at(at);
    h.run();
    h.drag_at(at);
    h.run();
    h.drop_at(at);
    h.run();
}

/// A press at `from`, moved in steps to `to`, released there.
fn drag(h: &mut Harness<'static, ControlPage>, from: egui::Pos2, to: egui::Pos2) {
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
    let h = harness();
    for name in [
        "Masses",
        "Sensor on mass",
        "Actuator on mass",
        "Feeds back",
        "Gain",
        "Lags τ",
        "Actuator's limit",
        "Loop on",
        "Disturbed by",
        "On mass",
        "Frequency",
        "Element",
        "Its mass m",
        "Its spring k",
        "Its damper c",
        "Trial",
        "Playback speed",
        "Tap",
        "Clear points",
        CHAIN_NAME,
        FORCES_NAME,
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    for plot in [
        "Displacement",
        "Push u against Time",
        "Damping ratio ζ (%) against Gain",
    ] {
        assert!(h.get_all_by_label_contains(plot).count() > 0, "a plot of {plot}");
    }
    let page = h.state();
    assert!(!page.running && page.live.t == 0.0, "it waits for Start");
    assert!(page.live.z.iter().all(|z| *z == 0.0), "at rest");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    let s = page.practice_state().unwrap().downcast_ref::<ControlState>().unwrap();
    assert_eq!((s.sensor, s.actuator, s.gain, s.kind), (3, 3, 20.0, Kind::Tap));
    assert_eq!(s.masses.len(), 4, "the chain as it runs, for Defaults and a spec");
    assert!(shown(&h, "Tap the chain"), "the damping tab's note");
    h.check_accessibility();
}

#[test]
fn a_trial_runs_and_its_tap_lands_on_the_damping_tab() {
    let mut h = harness();
    let i = trial(h.state(), "Velocity feedback");
    h.state_mut().load_trial(i);
    let page = h.state();
    assert!(page.running && page.live.tapped && page.state.tab == TAB_DAMPING);
    h.state_mut().step(6.0);
    h.run();
    let page = h.state();
    assert_eq!(page.landed.points.len(), 1);
    assert_eq!(page.landed.points[0].gain, 20.0);
    assert!(shown(&h, "1 gain measured"), "the note counts it");
    let state = ControlState {
        gain: 40.0,
        ..h.state().state.clone()
    };
    h.state_mut().apply(state); // a change mid-run: the next tap lands at the new gain
    h.state_mut().tap(None);
    h.state_mut().step(6.0);
    let mut gains: Vec<f64> = h.state().landed.points.iter().map(|p| p.gain).collect();
    gains.sort_by(f64::total_cmp);
    assert_eq!(gains, [20.0, 40.0]);
}

#[test]
fn a_click_taps_a_mass_and_the_spots_move_the_sensor_and_actuator() {
    let mut h = harness();
    let i = trial(h.state(), "Velocity feedback");
    h.state_mut().load_trial(i);
    h.state_mut().step(8.0);
    h.run();
    let at = on_chain(&h, h.state().chain_view.spot("sensor", 0).unwrap());
    click(&mut h, at);
    assert_eq!((h.state().state.sensor, h.state().live.control.sensor), (0, 0));
    let at = on_chain(&h, h.state().chain_view.spot("actuator", 1).unwrap());
    click(&mut h, at);
    assert_eq!((h.state().state.actuator, h.state().live.control.actuator), (1, 1));
    let before = h.state().live.v()[2];
    let at = on_chain(&h, h.state().chain_view.mass_point(2));
    click(&mut h, at); // the mass's middle: a tap
    let page = h.state();
    assert!(page.live.tapped && page.live.v()[2] != before);
    assert_eq!(page.element, 2, "and picked");
}

#[test]
fn the_handles_change_the_chain_as_it_runs_and_never_the_courses() {
    let mut h = harness();
    let i = trial(h.state(), "Velocity feedback");
    h.state_mut().load_trial(i);
    h.state_mut().step(2.0);
    h.run();
    let course = h.state().followed.clone();
    for name in ["mass", "stiffness", "damping"] {
        h.state_mut().step(0.5);
        h.run();
        let before = h.state().live.system.masses()[2];
        let value = h.state().element_value(name);
        let edits = h.state().live.edits.len();
        let spot = h.state().chain_view.spot(name, 2).expect("a handle on mass 3");
        let (from, to) = (on_chain(&h, spot), on_chain(&h, (spot.0, spot.1 + 0.15)));
        drag(&mut h, from, to);
        let page = h.state();
        assert_eq!(page.element, 2, "{name}: the grip picked its element");
        assert!(page.element_value(name) > value, "{name} grew");
        assert!(page.live.edits.len() > edits, "{name}: the change marked");
        if name != "mass" {
            assert_eq!(page.live.system.masses()[2], before);
        }
    }
    let page = h.state();
    assert_eq!(page.state.masses[2], page.live.system.masses()[2], "the state has it");
    assert!(page.followed.same_as(&course), "the course's chain untouched");
}

#[test]
fn a_dwell_lands_on_the_response_tab_and_a_sweep_steps_on() {
    let mut h = harness();
    let i = trial(h.state(), "Active against");
    h.state_mut().load_trial(i);
    h.run();
    let page = h.state();
    assert!(page.state.tab == TAB_RESPONSE && page.live.tmd.is_some() && !page.state.on);
    h.state_mut().step(200.0);
    h.run();
    assert!(!h.state().recorder.points.is_empty(), "a point landed");
    assert!(
        shown(&h, "no control") && shown(&h, "the absorber"),
        "the exact curves' legend"
    );
    h.state_mut().set_sweep(true);
    assert!(h.state().sweep.is_some());
    let first = h.state().state.hz;
    h.state_mut().step(120.0);
    let page = h.state();
    assert!(
        page.sweep.is_some() && page.state.hz != first,
        "it stepped on as points landed"
    );
    h.state_mut().set_sweep(false);
    assert!(h.state().sweep.is_none());
}

#[test]
fn the_locus_follows_the_gain_and_a_dragged_pole_sets_it() {
    let mut h = harness();
    let i = trial(h.state(), "Velocity feedback");
    h.state_mut().load_trial(i);
    h.state_mut().set_tab(TAB_LOCUS);
    h.run();
    assert!(h.get_all_by_label_contains("Im λ / 2π").count() > 0, "the locus plot");
    let state = ControlState {
        gain: 60.0,
        ..h.state().state.clone()
    };
    h.state_mut().apply(state);
    h.run();
    h.get_by_label("Show the whole locus").click();
    h.run();
    assert!(h.state().whole);
    // a pole dragged: from a drawn pole along its path, the gain set to the path's nearest point's
    let (from, to) = h.state().pole_on_screen(0).expect("the poles drawn");
    drag(&mut h, from, to);
    let gain = h.state().state.gain;
    assert!(gain != 60.0 && gain > 0.0, "the gain set by the drag: {gain}");
    let state = ControlState {
        on: false,
        ..h.state().state.clone()
    };
    h.state_mut().apply(state);
    h.run();
    assert!(shown(&h, "off"), "the note says the loop is off");
}

#[test]
fn every_trial_runs_and_predictions_come_after_play() {
    let mut h = harness();
    for i in 0..h.state().trials.len() {
        if h.state().trial_box.asks(i) {
            continue;
        }
        h.state_mut().load_trial(i);
        h.run();
        let page = h.state();
        assert!(page.running, "{} starts it", page.trials[i].name);
        assert_eq!(page.state.tab, page.trials[i].tab, "{}'s tab", page.trials[i].name);
    }
    let i = trial(h.state(), "Velocity feedback");
    h.state_mut().load_trial(i);
    assert!(!h.state().trial_box.played);
    let state = ControlState {
        gain: 30.0,
        ..h.state().state.clone()
    };
    h.state_mut().apply(state); // the reader handles it ...
    h.state_mut().step(4.0); // ... and watches
    assert!(h.state().trial_box.played, "played once it's run 3 s past a change");
    let asked = trial(h.state(), "Position instead");
    assert!(h.state().trial_box.asks(asked), "Position instead asks first");
    let t = h.state().trials[asked].clone();
    h.state_mut().apply_trial(&t);
    assert!(h.state().running);
    assert_eq!(h.state().live.control.law, Law::Position);
}

#[test]
fn paused_it_scrubs_back() {
    let mut h = harness();
    h.state_mut().tap(None);
    h.state_mut().step(4.0);
    h.state_mut().set_running(false);
    let t = h.state().live.t;
    assert_eq!(h.state().scrub, Some(t), "paused: the scrub at the end");
    h.state_mut().scrub = Some(t - 2.0);
    h.run();
    assert!(shown(&h, "paused at"), "the clock reads the time scrubbed to");
}

#[test]
fn reset_defaults_and_a_new_chain() {
    let mut h = harness();
    let i = trial(h.state(), "Skyhook");
    h.state_mut().load_trial(i);
    assert_eq!(h.state().live.n(), 1);
    assert_eq!(h.state().chain().unwrap().n(), 1, "its chain handed to the course");
    h.state_mut().step(5.0);
    h.state_mut().reset();
    let page = h.state();
    assert!(page.live.t == 0.0 && !page.running);
    h.state_mut().set_tab(TAB_LOCUS);
    h.state_mut().defaults();
    h.run();
    let opened = ControlPage::new();
    let page = h.state();
    assert_eq!(
        page.state,
        ControlState {
            tab: TAB_LOCUS,
            ..opened.state.clone()
        },
        "as it opened, the tab kept"
    );
    assert!(page.trial_box.picked.is_none());
    let five = ChainSystem::uniform(5, 1.0, 400.0, 2.0).unwrap();
    h.state_mut().follow_chain(&five);
    h.run();
    let page = h.state();
    assert!(page.live.n() == 5 && !page.running);
    assert_eq!(page.live.control.actuator, 4, "on the last mass still");
}

#[test]
fn a_practice_design_meets_its_goal_on_the_page() {
    let mut h = harness();
    let problem = vib_models::control_problems::PROBLEMS
        .iter()
        .find(|p| p.key == "gain-spec")
        .unwrap();
    let q = (problem.make)(&mut Fixed(1));
    let (goal, design, setup) = (q.goal.unwrap(), q.design.unwrap(), q.setup.unwrap());
    let state = |h: &Harness<'static, ControlPage>| {
        h.state()
            .practice_state()
            .unwrap()
            .downcast_ref::<ControlState>()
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

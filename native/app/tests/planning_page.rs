//! Test planning, ported: run headless, as `tests/test_planning_page.py` runs the Python page. Its controls are
//! found through AccessKit, as a screen reader finds them; a sensor spot is clicked and a grip dragged with the
//! pointer on the drawn chain; the ODS settling, the sensors placed by method and by hand, the operating point, the
//! trials and predictions after play, Reset, Defaults, a practice setup and following the course's chain are driven
//! through the page.

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_app::planning_page::{CHAIN_NAME, FORCES_NAME, PlanningPage, TABS};
use vib_models::chain::ChainSystem;
use vib_models::planning_trials::{PlanningState, TAB_ODS};
use vib_models::planning_views as view;
use vib_models::practice::Draw;
use vib_models::test_planning::Method;

fn harness() -> Harness<'static, PlanningPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut PlanningPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        PlanningPage::new(),
    );
    h.run();
    h
}

fn trial(page: &PlanningPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

fn shown(h: &Harness<'static, PlanningPage>, text: &str) -> bool {
    h.query_all_by_label_contains(text).count() > 0
}

/// A place on the drawn chain, on the screen.
fn on_chain(h: &Harness<'static, PlanningPage>, at: (f64, f64)) -> egui::Pos2 {
    let rect = h.get_by_label(CHAIN_NAME).rect();
    let (to, _) = h.state().chain_view.mapping(rect);
    to(at)
}

/// A press and a release in place: a click.
fn click(h: &mut Harness<'static, PlanningPage>, at: egui::Pos2) {
    h.hover_at(at);
    h.run();
    h.drag_at(at);
    h.run();
    h.drop_at(at);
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
fn every_control_is_named_and_it_opens_at_rest_driven_at_mode_1() {
    let mut h = harness();
    for name in [
        "Masses",
        "Target modes",
        "Placed by",
        "Force on mass",
        "Frequency",
        "At mode",
        "Reference on mass",
        "Element",
        "Its mass m",
        "Its spring k",
        "Its damper c",
        "Trial",
        "Playback speed",
        CHAIN_NAME,
        FORCES_NAME,
        "This placement against the methods'",
        "Effective independence's eliminations, step by step",
        "The target modes' auto-MAC at the sensors",
    ] {
        h.get_by_label(name);
    }
    assert_eq!(
        h.get_all_by_label("Sensors").count(),
        2,
        "the sensors' box, and the comparison's first row"
    );
    for tab in TABS {
        h.get_by_label(tab);
    }
    for plot in [
        "Displacement against Time",
        "ODS (largest 1) against Mass",
        "Mode (largest 1) against Mass",
    ] {
        assert!(h.get_all_by_label_contains(plot).count() > 0, "a plot of {plot}");
    }
    let page = h.state();
    assert!(!page.running && page.live.t == 0.0, "it waits for Start");
    assert!(page.live.z.iter().all(|z| *z == 0.0), "at rest");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    let s = page.practice_state().unwrap().downcast_ref::<PlanningState>().unwrap();
    assert_eq!(
        (s.targets, s.sensors, s.method, s.force, s.reference, s.hz),
        (3, 3, Method::Efi, 3, 3, Some(1.105)),
        "three targets and sensors by EfI, the force and the reference on the last mass, at mode 1"
    );
    assert_eq!(s.masses.len(), 4, "the chain as it runs, for Defaults and a spec");
    assert_eq!(page.plan.sensors().len(), 3);
    assert!(shown(&h, "Waiting for a whole period"), "the readout before it runs");
    assert!(shown(&h, "Targets: the lowest 3 modes"), "the targets' note");
    h.state_mut().set_tab(TAB_ODS);
    h.run();
    for plot in [
        "|X| per N against Frequency",
        "Share (of the ODS's largest) against Mode",
    ] {
        assert!(h.get_all_by_label_contains(plot).count() > 0, "a plot of {plot}");
    }
    assert!(shown(&h, "They add up"), "the parts' note");
    h.check_accessibility();
}

#[test]
fn the_ods_builds_and_settles_onto_the_steady_one() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(3.0);
    h.run();
    assert!(shown(&h, "Building:"), "straight after the start it's building");
    h.state_mut().step(80.0);
    h.run();
    let page = h.state();
    let ov = view::ods_view(&page.live, &page.plan);
    assert!(ov.error < view::SETTLED, "settled: {}", ov.error);
    assert_eq!(ov.mode, 0, "at mode 1's frequency, mode 1's shape");
    assert!(shown(&h, "Settled."), "the readout says so");
}

#[test]
fn a_click_on_a_sensor_spot_places_the_sensors_by_hand() {
    let mut h = harness();
    let before = h.state().plan.sensors().to_vec();
    let i = (0..4).find(|i| !before.contains(i)).expect("a mass with no sensor");
    let at = on_chain(&h, h.state().chain_view.sensor_point(i));
    click(&mut h, at);
    h.run();
    let page = h.state();
    assert_eq!(page.state.method, Method::Hand, "placed by hand now");
    let mut want = before.clone();
    want.push(i);
    want.sort_unstable();
    assert_eq!(page.plan.sensors(), want.as_slice(), "a sensor put on mass {}", i + 1);
    assert_eq!(page.live.sensors.iter().filter(|s| **s).count(), 4);
    assert!(page.live.edits.is_empty(), "the chain runs on unmarked");
    let at = on_chain(&h, h.state().chain_view.sensor_point(i));
    click(&mut h, at);
    h.run();
    assert_eq!(h.state().plan.sensors(), before.as_slice(), "and taken off again");
    let state = PlanningState {
        method: Method::Even,
        sensors: 2,
        ..h.state().state.clone()
    };
    h.state_mut().apply(state);
    h.run();
    assert_eq!(h.state().plan.sensors(), &[1, 3], "two evenly spaced");
    assert!(shown(&h, "Evenly spaced sensors have no steps"));
}

#[test]
fn the_operating_point_moves_the_drive_and_marks_the_change() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(5.0);
    let hz = h.state().plan.hz.clone();
    h.state_mut().at_mode(1);
    let page = h.state();
    assert_eq!(page.live.drive.freq, format!("{:.3}", hz[1]).parse::<f64>().unwrap());
    assert_eq!(page.live.edits.len(), 1, "the change marked");
    let state = PlanningState {
        force: 1,
        reference: 0,
        ..h.state().state.clone()
    };
    h.state_mut().apply(state);
    h.state_mut().step(20.0);
    h.run();
    let page = h.state();
    assert_eq!((page.live.drive.mass, page.live.reference), (1, 0));
    assert!(shown(&h, "a force on mass 2"), "the readout's");
    assert!(shown(&h, "The reference, mass 1"), "the readout's");
}

#[test]
fn a_grip_changes_the_chain_as_it_runs_and_never_the_courses() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(10.0);
    h.run();
    let course = h.state().followed.clone();
    let before = h.state().element_value("mass");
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
    assert_eq!(page.element, 1, "the grip picked its element");
    let after = page.live.system.masses()[1];
    assert!(after > 1.2 * before, "heavier: {after}");
    assert_eq!(page.state.masses[1], after, "the state has it");
    assert!(page.followed.same_as(&course), "the course's chain untouched");
    assert!(!page.live.edits.is_empty(), "the change marked");
    assert!(page.live.t >= 10.0, "the run carries on");
}

#[test]
fn every_trial_sets_it_going_and_predictions_come_after_play() {
    let mut h = harness();
    for i in 0..h.state().trials.len() {
        if h.state().trial_box.asks(i) {
            continue;
        }
        h.state_mut().load_trial(i);
        let page = h.state();
        assert!(page.running, "{} starts it", page.trials[i].name);
        assert_eq!(page.state.tab, page.trials[i].tab, "{}'s tab", page.trials[i].name);
        assert_eq!(page.live.n(), 8, "{} runs the eight-mass chain", page.trials[i].name);
    }
    let i = trial(h.state(), "Three sensors");
    h.state_mut().load_trial(i);
    assert_eq!(h.state().plan.sensors(), &[1, 4, 7], "EfI's masses 2, 5 and 8");
    assert!(!h.state().trial_box.played);
    h.state_mut().set_element("mass", 1.5); // the reader handles it ...
    h.state_mut().step(16.0); // ... and watches
    assert!(h.state().trial_box.played, "played once it's run 15 s past a change");
    let asked = trial(h.state(), "Sensors bunched");
    assert!(h.state().trial_box.asks(asked), "Sensors bunched asks first");
    let t = h.state().trials[asked].clone();
    h.state_mut().apply_trial(&t);
    assert!(h.state().running);
    assert_eq!(h.state().plan.sensors(), &[0, 1, 2]);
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
    assert!(shown(&h, "paused at"), "the clock reads the time scrubbed to");
}

#[test]
fn reset_and_defaults_put_it_back() {
    let mut h = harness();
    let i = trial(h.state(), "Move the force");
    h.state_mut().load_trial(i);
    h.state_mut().step(5.0);
    h.state_mut().reset();
    let page = h.state();
    assert!(page.live.t == 0.0 && !page.running && page.live.z.iter().all(|z| *z == 0.0));
    h.state_mut().set_tab(TAB_ODS);
    h.state_mut().defaults();
    h.run();
    let opened = PlanningPage::new();
    let page = h.state();
    assert_eq!(
        page.state,
        PlanningState {
            tab: TAB_ODS,
            ..opened.state.clone()
        },
        "as it opened, the tab kept"
    );
    assert_eq!(page.live.n(), 4);
    assert!(page.trial_box.picked.is_none());
}

#[test]
fn it_follows_the_course_chain_and_masses_resize_it() {
    let mut h = harness();
    let three = ChainSystem::uniform(3, 1.0, 400.0, 2.0).unwrap();
    h.state_mut().follow_chain(&three);
    h.run();
    let page = h.state();
    assert_eq!(page.live.n(), 3);
    assert!(page.chain().unwrap().same_as(&three));
    assert!(!page.running && page.live.t == 0.0, "at rest");
    assert_eq!(
        (page.state.force, page.state.reference),
        (2, 2),
        "the force and the reference on the last mass still"
    );
    assert_eq!(page.plan.sensors().len(), 3, "a sensor on every mass for three targets");
    let four = page.followed.resized(4).unwrap();
    h.state_mut().follow_chain(&four);
    assert_eq!(h.state().live.n(), 4);
}

#[test]
fn a_practice_design_meets_its_goal_on_the_page() {
    let mut h = harness();
    let problem = vib_models::planning_problems::PROBLEMS
        .iter()
        .find(|p| p.key == "hand-spec")
        .unwrap();
    let q = (problem.make)(&mut Fixed(1));
    let (goal, design, setup) = (q.goal.unwrap(), q.design.unwrap(), q.setup.unwrap());
    let state = |h: &Harness<'static, PlanningPage>| {
        h.state()
            .practice_state()
            .unwrap()
            .downcast_ref::<PlanningState>()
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

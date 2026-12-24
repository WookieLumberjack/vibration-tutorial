//! Model updating, ported: run headless, as `tests/test_updating_page.py` runs the Python page. Its controls are
//! found through AccessKit, as a screen reader finds them; a grip is dragged with the pointer on the drawn model; the
//! model settling against the structure and Update bringing it into step, the sensors and measuring, the updating's
//! settings and the mode driven, the trials and predictions after play, Reset, Defaults, a practice setup and
//! following the course's chain are driven through the page.

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_app::updating_page::{Changed, FORCES_NAME, MODEL_NAME, STRUCTURE_NAME, TABS, UpdatingPage};
use vib_models::chain::ChainSystem;
use vib_models::model_updating::{Kind, Source};
use vib_models::practice::Draw;
use vib_models::updating_trials::{TAB_SENSORS, TAB_UPDATING, UpdatingState};

fn harness() -> Harness<'static, UpdatingPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut UpdatingPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        UpdatingPage::new(),
    );
    h.run();
    h
}

fn trial(page: &UpdatingPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

fn shown(h: &Harness<'static, UpdatingPage>, text: &str) -> bool {
    h.query_all_by_label_contains(text).count() > 0
}

/// A handle's place on the screen.
fn on_model(h: &Harness<'static, UpdatingPage>, at: (f64, f64)) -> egui::Pos2 {
    let rect = h.get_by_label(MODEL_NAME).rect();
    let (to, _) = h.state().model_view.mapping(rect);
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
fn every_control_is_named_and_it_opens_at_rest_with_the_model_stiff() {
    let mut h = harness();
    for name in [
        "Masses",
        "Measured by",
        "A sensor on m1",
        "A sensor on m4",
        "Driven at test mode",
        "Element",
        "Its mass m",
        "Its spring k",
        "Its damper c",
        "Update the springs",
        "Update the masses",
        "Update the dampers",
        "Regularization λ",
        "Trial",
        "Playback speed",
        "Update",
        "Measure again",
        MODEL_NAME,
        FORCES_NAME,
        "MAC: test against model shapes",
        "The test's modes, the model modes they pair with, and their errors",
    ] {
        h.get_by_label(name);
    }
    assert_eq!(
        h.get_all_by_label(STRUCTURE_NAME).count(),
        2,
        "the structure, and its title above"
    );
    for tab in TABS {
        h.get_by_label(tab);
    }
    for plot in ["Displacement against Time", "Frequency error against Test mode"] {
        assert!(h.get_all_by_label_contains(plot).count() > 0, "a plot of {plot}");
    }
    let page = h.state();
    assert!(!page.running && page.live.t == 0.0, "it waits for Start");
    assert!(page.live.z.iter().all(|z| *z == 0.0), "at rest");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert_eq!(page.live.errors.stiffness, vec![1.0, 1.0, 1.3, 1.0]);
    assert!(shown(&h, "k3 × 1.3"), "the model's note says what's wrong");
    let s = page.practice_state().unwrap().downcast_ref::<UpdatingState>().unwrap();
    assert_eq!(
        (
            s.source,
            s.sensors.clone(),
            s.kinds.clone(),
            s.mode,
            s.spring_factors.clone()
        ),
        (Source::Exact, vec![], vec![Kind::Spring], 1, vec![1.0, 1.0, 1.3, 1.0])
    );
    assert!(shown(&h, "4 pairs."), "the pairs' note");
    let fb = vib_models::updating_views::free_body(&page.live, 0, None).unwrap();
    assert!(fb.arrows.iter().any(|a| a.symbol == "F"), "the drive, on m1");
    h.state_mut().set_tab(TAB_SENSORS);
    h.run();
    h.get_by_label("Auto-MAC: the test's shapes against each other");
    assert!(h.get_all_by_label_contains("COMAC against Sensor").count() > 0);
    h.state_mut().set_tab(TAB_UPDATING);
    h.run();
    h.get_by_label("Sensitivity ∂ln f/∂ln p");
    for plot in ["Model over structure against Press", "‖Residual‖ against Press"] {
        assert!(h.get_all_by_label_contains(plot).count() > 0, "a plot of {plot}");
    }
    h.check_accessibility();
}

#[test]
fn the_model_settles_ahead_of_the_structure_and_update_brings_it_into_step() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(100.0);
    h.run();
    assert!(shown(&h, "less behind than the structure"), "the stiff model leads");
    h.state_mut().set_tab(TAB_UPDATING);
    for _ in 0..3 {
        h.get_by_label("Update").click();
        h.run();
        h.state_mut().step(1.0);
    }
    h.run();
    let page = h.state();
    assert_eq!(page.live.history.len(), 4, "the start and three steps");
    assert!(shown(&h, "3 steps"), "the updating's note");
    let k3 = page.live.errors.stiffness[2];
    assert!((k3 - 1.0).abs() < 0.03, "k3 near the structure's: {k3}");
    assert_eq!(page.state.spring_factors[2], k3, "the state has it");
    h.state_mut().element = 2;
    let model = h.state().live.model().unwrap();
    assert_eq!(h.state().element_value("stiffness"), model.stiffness()[2]);
    h.state_mut().step(150.0);
    h.run();
    assert!(shown(&h, "in step with the structure"), "the updated model in step");
}

#[test]
fn a_grip_changes_the_model_as_it_runs_and_never_the_structure() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(20.0);
    h.run();
    let structure = h.state().live.structure.clone();
    let before = h.state().element_value("mass");
    let spot = h.state().model_view.spot("mass", 1).expect("a handle on mass 2");
    let (from, to) = (on_model(&h, spot), on_model(&h, (spot.0 + 0.1, spot.1 + 0.2)));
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
    let after = page.live.model().unwrap().masses()[1];
    assert!(after > 1.2 * before, "heavier: {after}");
    assert!(page.live.errors.mass[1] > 1.2, "the model's error");
    assert_eq!(page.state.mass_factors[1], page.live.errors.mass[1], "the state has it");
    assert!(page.live.structure.same_as(&structure), "the structure untouched");
    assert!(page.followed.same_as(&structure), "the course's chain too");
    assert!(!page.live.edits.is_empty(), "the change marked");
    assert!(page.live.t >= 20.0, "the run carries on");
}

#[test]
fn the_sensors_reread_the_test_and_a_hammer_test_is_measured() {
    let mut h = harness();
    let modes = h.state().live.test.modes.clone();
    h.get_by_label("A sensor on m2").click();
    h.run();
    let page = h.state();
    assert_eq!(page.state.sensors, vec![0, 2, 3]);
    assert_eq!(page.live.test.sensors, vec![true, false, true, true]);
    assert_eq!(
        page.live.test.modes, modes,
        "read at other sensors: nothing measured again"
    );
    assert!(shown(&h, "3 sensors"), "the test's note");
    h.state_mut().state.source = Source::Hammer;
    h.state_mut().changed(Changed::Source);
    let page = h.state();
    assert_eq!(page.live.test.source, Source::Hammer);
    assert_eq!(page.live.test.modes.len(), 3, "the hammer finds three");
    let measured = page.live.test.clone();
    h.get_by_label("Measure again").click();
    h.run();
    assert_eq!(h.state().seed, 2);
    assert_ne!(h.state().live.test, measured, "other noise");
}

#[test]
fn the_updating_settings_and_the_mode_driven() {
    let mut h = harness();
    h.get_by_label("Update the masses").click();
    h.run();
    assert_eq!(h.state().live.updating.kinds, vec![Kind::Spring, Kind::Mass]);
    h.state_mut().state.regularization = 1.0;
    h.state_mut().state.damping = true;
    h.state_mut().changed(Changed::Run);
    let u = &h.state().live.updating;
    assert_eq!((u.regularization, u.residuals.damping), (1.0, true));
    for name in ["Update the springs", "Update the masses"] {
        h.get_by_label(name).click();
        h.run();
    }
    h.run();
    assert!(
        h.get_by_label("Update").accesskit_node().is_disabled(),
        "nothing to fit"
    );
    let f = h.state().live.freq().unwrap();
    h.state_mut().state.mode = 3;
    h.state_mut().changed(Changed::Run);
    h.run();
    assert_eq!(h.state().live.drive.mode, 2);
    assert!(h.state().live.freq().unwrap() > f);
    assert!(shown(&h, "test mode 3"), "the test's note");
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
    }
    let i = trial(h.state(), "No error");
    h.state_mut().load_trial(i);
    assert!(!h.state().trial_box.played);
    h.state_mut().set_element("mass", 1.5); // the reader handles it ...
    h.state_mut().step(21.0); // ... and watches
    assert!(h.state().trial_box.played, "played once it's run 20 s past a change");
    let asked = trial(h.state(), "Two sensors");
    assert!(h.state().trial_box.asks(asked), "Two sensors asks first");
    let t = h.state().trials[asked].clone();
    h.state_mut().apply_trial(&t);
    assert!(h.state().running);
    assert_eq!(h.state().live.test.sensors, vec![true, false, false, true]);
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
    let i = trial(h.state(), "Update: masses");
    h.state_mut().load_trial(i);
    h.state_mut().step(5.0);
    h.state_mut().update_step();
    h.state_mut().reset();
    let page = h.state();
    assert!(page.live.t == 0.0 && !page.running && page.live.z.iter().all(|z| *z == 0.0));
    h.state_mut().set_tab(TAB_SENSORS);
    h.state_mut().defaults();
    h.run();
    let opened = UpdatingPage::new();
    let page = h.state();
    assert_eq!(
        page.state,
        UpdatingState {
            tab: TAB_SENSORS,
            ..opened.state.clone()
        },
        "as it opened, the tab kept"
    );
    assert_eq!(page.state.kinds, vec![Kind::Spring]);
    assert!(page.state.mass_factors.is_empty());
    assert!(page.live.history.is_empty() && page.trial_box.picked.is_none());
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
        page.live.errors.stiffness,
        vec![1.0, 1.0, 1.3],
        "the opening's error on the new chain"
    );
    assert!(shown(&h, "A sensor on m3") && !shown(&h, "A sensor on m4"));
    let four = page.followed.resized(4).unwrap();
    h.state_mut().follow_chain(&four);
    assert_eq!(h.state().live.n(), 4);
    assert!(h.state().live.test.sensors.iter().all(|s| *s));
}

#[test]
fn a_practice_design_meets_its_goal_on_the_page() {
    let mut h = harness();
    let problem = vib_models::updating_problems::PROBLEMS
        .iter()
        .find(|p| p.key == "sensor-spec")
        .unwrap();
    let q = (problem.make)(&mut Fixed(1));
    let (goal, design, setup) = (q.goal.unwrap(), q.design.unwrap(), q.setup.unwrap());
    let state = |h: &Harness<'static, UpdatingPage>| {
        h.state()
            .practice_state()
            .unwrap()
            .downcast_ref::<UpdatingState>()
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

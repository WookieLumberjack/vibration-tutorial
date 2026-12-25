//! Duffing & Mathieu, ported: run headless, as `tests/test_duffing_page.py` runs the Python page. Its controls are
//! found through AccessKit, as a screen reader finds them; a pluck and a grip are dragged with the pointer on the drawn
//! mass; a dwell landing a point, a sweep, a pluck on the backbone, a pump's point and a chart click, the predictions
//! after play, Defaults and a practice setup are driven through the page.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::duffing_page::{BODY_NAME, CHART_NAME, DuffingPage, TABS};
use vib_app::look;
use vib_app::page::Page;
use vib_app::trials::Run;
use vib_models::duffing::Sweep;
use vib_models::duffing_trials::{DuffingState, TAB_CHART, TAB_PHASE};
use vib_models::live_duffing::Mode;

fn harness() -> Harness<'static, DuffingPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut DuffingPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        DuffingPage::new(),
    );
    h.run();
    h
}

fn trial(page: &DuffingPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let mut h = harness();
    for name in [
        "Mass m",
        "Stiffness k",
        "Cubic k₃",
        "Damping c",
        "Mode",
        "Force F",
        "Frequency f",
        "Sweep",
        "Trial",
        "Speed",
        BODY_NAME,
        "The forces on the mass",
        "Displacement x against Time",
        "Show the theory",
        "Clear points",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    let page = h.state();
    assert!(!page.running && page.live.t() == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert!(h.query_by_label("Pump μ").is_none(), "only a pump has a depth");
    h.state_mut().set_mode(Mode::Pump);
    h.run();
    h.get_by_label("Pump μ");
    assert!(h.query_by_label("Force F").is_none(), "only a drive has a force");
    h.state_mut().set_tab(TAB_CHART);
    h.run();
    h.get_by_label(CHART_NAME);
}

#[test]
fn a_held_drive_lands_its_point_on_the_response() {
    let mut page = DuffingPage::new();
    page.set_mode(Mode::Drive);
    page.set_running(true);
    page.run_for(40.0);
    let landed = page.landed.expect("a held swing settles and lands");
    assert!((landed.freq_hz - 3.0).abs() < 1e-9 && landed.amplitude > 0.0);
    let v = page.response.as_ref().unwrap();
    assert_eq!(v.points.x.len(), 1, "one point, on this system");
    page.set_field("damping", 2.0); // a change: the point is now an earlier one
    let v = page.response.as_ref().unwrap();
    assert!(v.points.x.is_empty() && v.earlier.x.len() == 1);
    page.reset();
    assert!(page.landed.is_none() && page.dwell.earlier(&vib_models::live_duffing::key(&page.live)).len() == 1);
}

#[test]
fn a_sweep_draws_its_cycles_and_follows_the_frequency() {
    let mut page = DuffingPage::new();
    let i = trial(&page, "Hardening spring");
    page.load_trial(i);
    assert!(page.running && page.live.sweeping());
    page.run_for(10.0);
    assert!(
        page.state.freq_hz > 1.9,
        "the box follows the sweep: {}",
        page.state.freq_hz
    );
    let v = page.response.as_ref().unwrap();
    assert!(!v.up.x.is_empty() && v.down.x.is_empty(), "going up first");
    assert_eq!(page.state.sweep, Sweep::UpDown);
    page.set_field("freq_hz", 3.0); // the reader takes the frequency over
    assert!(!page.live.sweeping() && page.state.sweep == Sweep::Hold);
}

#[test]
fn a_pluck_holds_the_mass_and_letting_go_swings_it_on_the_backbone() {
    let mut h = harness();
    h.state_mut().set_mode(Mode::Free);
    h.run();
    let rect = h.get_by_label(BODY_NAME).rect();
    let at = |p: (f64, f64)| vib_app::drawn::BodyView::screen(rect, p);
    let (from, to) = (
        at((vib_app::drawn::REST_X, 0.0)),
        at((vib_app::drawn::REST_X + 0.2, 0.0)),
    );
    h.hover_at(from);
    h.run();
    h.drag_at(from);
    h.run();
    for k in 1..=4 {
        h.hover_at(from + (to - from) * (k as f32 / 4.0));
        h.run();
    }
    let held = h.state().live.held.expect("held under the hand");
    assert!(held > 0.0, "pulled right: {held}");
    h.drop_at(to);
    h.run();
    let page = h.state_mut();
    assert!(page.live.held.is_none() && page.running, "a pluck sets it going");
    page.run_for(3.0);
    let v = page.response.as_ref().unwrap();
    assert!(!v.bone.x.is_empty(), "its swings land on the backbone");
}

#[test]
fn a_softening_pluck_past_the_hilltop_runs_away_and_the_step_stops() {
    let mut page = DuffingPage::new();
    let i = trial(&page, "Over the hilltop");
    page.load_trial(i);
    page.run_for(20.0);
    assert!(page.live.escaped(), "over the hilltop");
    assert!(page.readout().contains("ran away"));
}

#[test]
fn the_spring_grip_stiffens_it_as_it_runs() {
    let mut h = harness();
    h.state_mut().set_mode(Mode::Drive);
    h.state_mut().set_running(true);
    h.state_mut().run_for(0.5);
    h.run();
    let before = h.state().state.stiffness;
    let spot = h.state().body.grip_spot("stiffness");
    let rect = h.get_by_label(BODY_NAME).rect();
    let at = |p: (f64, f64)| vib_app::drawn::BodyView::screen(rect, p);
    let (from, to) = (at(spot), at((spot.0, spot.1 + 0.2)));
    h.hover_at(from);
    h.run();
    h.drag_at(from);
    h.run();
    for k in 1..=6 {
        h.hover_at(from + (to - from) * (k as f32 / 6.0));
        h.run();
    }
    h.drop_at(to);
    h.run();
    let page = h.state();
    assert!(
        page.state.stiffness > before,
        "up: stiffer ({} N/m)",
        page.state.stiffness
    );
    assert_eq!(
        page.live.params.stiffness, page.state.stiffness,
        "the live mass follows"
    );
}

#[test]
fn a_pump_from_rest_lands_on_the_chart_and_a_click_pumps_there() {
    let mut page = DuffingPage::new();
    let i = trial(&page, "Pump a linear spring");
    page.load_trial(i);
    page.run_for(30.0);
    assert_eq!(page.pumped.len(), 1, "rest grew, or stayed: one point");
    assert!(page.pumped[0].grows, "inside the tongue it grows");
    page.pump_at(1.0, 0.2);
    assert_eq!(page.state.mode, Mode::Pump);
    assert_eq!(page.state.pump, 0.2);
    assert!((page.state.freq_hz - page.live.params.natural_hz()).abs() < 1e-3);
    page.pump_at(9.0, 0.2); // off the chart: nothing
    assert_eq!(page.state.pump, 0.2);
}

#[test]
fn the_chart_is_worked_out_when_its_tab_shows_the_theory() {
    let mut page = DuffingPage::new();
    page.state.theory = true;
    page.set_tab(TAB_CHART);
    let zeta = page.state.oscillator().zeta();
    assert_eq!(page.chart.as_ref().map(|c| c.zeta), Some(zeta));
}

#[test]
fn predictions_come_after_play() {
    let mut page = DuffingPage::new();
    let i = page
        .trial_box
        .asks
        .iter()
        .position(|a| a.is_some())
        .expect("a trial with a prediction");
    assert!(!page.trial_box.asks(i), "not before the reader has handled it");
    assert_eq!(page.trial_box.pick(i), Some(Run::Trial(i)));
    page.apply_trial(&page.trials[i].clone());
    page.set_field("damping", 2.0);
    page.set_running(true);
    page.step(2.5);
    assert!(page.trial_box.played);
    assert!(page.trial_box.asks(i));
}

#[test]
fn defaults_put_it_back_as_it_opened() {
    let mut page = DuffingPage::new();
    let opened = page.state.clone();
    page.load_trial(0);
    page.run_for(1.0);
    page.defaults();
    let mut want = opened;
    want.tab = page.state.tab;
    assert_eq!(page.state, want);
    // driven, it starts at once from rest, as the Python's `apply_trial` does
    assert!(page.live.t() == 0.0 && page.running == (want.mode != Mode::Free));
}

#[test]
fn a_practice_setup_loads_as_its_state() {
    let mut page = DuffingPage::new();
    let setup = DuffingState {
        mode: Mode::Drive,
        cubic: -2e4,
        force: 1.0,
        ..DuffingState::default()
    };
    page.load_setup(&setup);
    let state = page.practice_state().unwrap().downcast_ref::<DuffingState>().unwrap();
    assert_eq!(state, &setup);
    assert_eq!(page.live.params.cubic, -2e4);
}

#[test]
fn every_glyph_has_a_font_on_every_tab() {
    let mut h = harness();
    h.state_mut().load_trial(0);
    h.state_mut().run_for(6.0);
    h.state_mut().state.theory = true;
    for (i, _) in TABS.iter().enumerate() {
        h.state_mut().set_tab(i);
        h.run();
    }
    h.state_mut().set_tab(TAB_PHASE);
    h.run();
    h.check_accessibility();
}

#[test]
fn every_trials_and_tips_text_has_its_glyphs() {
    let data: serde_json::Value = serde_json::from_str(include_str!("../../data/duffing_page.json")).unwrap();
    let mut texts: Vec<String> = Vec::new();
    fn walk(v: &serde_json::Value, out: &mut Vec<String>) {
        match v {
            serde_json::Value::String(s) => out.push(s.clone()),
            serde_json::Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
            serde_json::Value::Object(o) => o.values().for_each(|x| walk(x, out)),
            _ => {}
        }
    }
    walk(&data["trials"], &mut texts);
    walk(&data["tips"], &mut texts);
    let mut h = Harness::builder().with_size([400.0, 20000.0]).build_ui(move |ui| {
        look::install_fonts(ui.ctx());
        for t in &texts {
            vib_app::rich::label(ui, t, false);
        }
    });
    h.run();
}

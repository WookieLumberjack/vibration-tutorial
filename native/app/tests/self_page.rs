//! Self-excited vibration, ported: run headless, as `tests/test_self_page.py` runs the Python page. Its controls are
//! found through AccessKit, as a screen reader finds them; a tap and a grip are dragged with the pointer on the drawn
//! body; a tap landing its onset, a steady swing its amplitude, the predictions after play, Defaults and a practice
//! setup are driven through the page.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_app::self_drawn::{NAME, SelfView};
use vib_app::self_page::{SelfPage, TABS};
use vib_app::trials::Run;
use vib_models::live_self::Body;
use vib_models::self_trials::{SelfState, TAB_AMPLITUDE, TAB_ONSET};
use vib_models::self_views::onset_view;

fn harness() -> Harness<'static, SelfPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut SelfPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        SelfPage::new(),
    );
    h.run();
    h
}

fn trial(page: &SelfPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

/// Drag on the drawn body from display-unit point `from` to `to`, in steps.
fn drag(h: &mut Harness<'static, SelfPage>, from: (f64, f64), to: (f64, f64)) {
    let rect = h.get_by_label(NAME).rect();
    let (a, b) = (SelfView::screen(rect, from), SelfView::screen(rect, to));
    h.hover_at(a);
    h.run();
    h.drag_at(a);
    h.run();
    for k in 1..=6 {
        h.hover_at(a + (b - a) * (k as f32 / 6.0));
        h.run();
    }
    h.drop_at(b);
    h.run();
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let mut h = harness();
    for name in [
        "Body",
        "Belt speed V",
        "Mass m",
        "Stiffness k",
        "Damping c",
        "Static μs",
        "Sliding μk",
        "Trial",
        "Speed",
        NAME,
        "The forces on the mass",
        "Block's x against Time",
        "Show the theory",
        "Clear points",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    let page = h.state();
    assert!(!page.running && page.live.t == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    for (body, boxes, tab) in [
        (Body::Gallop, ["Wind U", "Side D"], TAB_ONSET),
        (Body::Viv, ["Current U", "Diameter D"], TAB_AMPLITUDE),
        (Body::Wing, ["Airspeed U", "Center of mass xcg"], TAB_ONSET),
    ] {
        h.state_mut().set_body(body);
        h.run();
        for name in boxes {
            h.get_by_label(name);
        }
        assert!(
            h.query_by_label("Static μs").is_none(),
            "the belt's boxes only for the belt"
        );
        assert_eq!(h.state().state.tab, tab, "{body:?}: its tab");
        assert!(h.state().state.mass.is_some(), "the box shows the body's own mass");
    }
}

#[test]
fn a_tap_on_the_belt_grows_and_lands_its_negative_damping() {
    let mut page = SelfPage::new();
    let i = trial(&page, "Negative damping on a belt");
    page.load_trial(i);
    assert!(page.running, "a trial's tap starts it");
    page.run_for(8.0);
    let onsets = &page.lander.landed.points.onsets;
    assert_eq!(onsets.len(), 1, "its point lands once it has grown twenty-fold");
    assert!(
        (onsets[0].zeta[0] + 0.087).abs() < 0.002,
        "the notes' ζ = −0.087: {}",
        onsets[0].zeta[0]
    );
    let note = onset_view(&page.state, onsets, None).note;
    assert!(note.contains("ζ = -0.087"), "{note}");
    assert!(page.lander.fresh(&page.live).is_some(), "landed since the tap");
    page.run_for(20.0);
    let swings = &page.lander.landed.points.amplitudes;
    assert_eq!(swings.len(), 1, "then the stick-slip's steady swing");
    assert!(
        (swings[0].amplitude - 7.47e-3).abs() < 0.05e-3,
        "the notes' 7.47 mm: {}",
        swings[0].amplitude
    );
}

#[test]
fn the_cylinder_locks_in() {
    let mut page = SelfPage::new();
    let i = trial(&page, "Lock-in");
    page.load_trial(i);
    assert!(page.running, "a cylinder in a current just runs");
    assert_eq!(page.state.tab, TAB_AMPLITUDE);
    page.run_for(40.0);
    let swings = &page.lander.landed.points.amplitudes;
    assert_eq!(swings.len(), 1);
    let over_d = swings[0].amplitude / page.state.diameter;
    assert!((over_d - 0.21).abs() < 0.01, "the notes' 0.21 D: {over_d}");
}

#[test]
fn the_wing_flutters_past_its_speed() {
    let mut page = SelfPage::new();
    let i = trial(&page, "A wing speeding up");
    page.load_trial(i);
    page.run_for(4.0);
    let onsets = &page.lander.landed.points.onsets;
    assert_eq!(onsets.len(), 1);
    assert_eq!(onsets[0].zeta.len(), 2, "both modes land");
    assert!(
        onsets[0].zeta.iter().all(|z| *z > 0.0),
        "at 18 m/s both die: {:?}",
        onsets[0].zeta
    );
}

#[test]
fn the_block_is_tapped_by_hand() {
    let mut h = harness();
    let from = h.state().body.press_point("body");
    drag(&mut h, from, (from.0 + 0.2, from.1));
    let page = h.state_mut();
    assert!(page.live.held.is_none() && page.running, "a tap sets it going");
    page.set_running(false);
    let rest = page.live.params.rest();
    assert!(page.live.x() != rest, "let go away from rest");
}

#[test]
fn the_section_is_tapped_by_hand_up_and_down() {
    let mut h = harness();
    h.state_mut().set_body(Body::Gallop);
    h.run();
    let at = h.state().body.press_point("body");
    let rect = h.get_by_label(NAME).rect();
    let (a, b) = (SelfView::screen(rect, at), SelfView::screen(rect, (at.0, at.1 + 0.1)));
    h.hover_at(a);
    h.run();
    h.drag_at(a);
    h.run();
    for k in 1..=4 {
        h.hover_at(a + (b - a) * (k as f32 / 4.0));
        h.run();
    }
    let y = h.state().live.held.expect("held under the hand");
    assert!(y > h.state().live.params.rest(), "pulled up: {y}");
    h.drop_at(b);
    h.run();
    assert!(h.state().live.held.is_none() && h.state().running);
}

#[test]
fn the_speed_grip_speeds_the_belt_as_it_runs() {
    let mut h = harness();
    let i = trial(h.state(), "Negative damping on a belt");
    h.state_mut().load_trial(i);
    h.state_mut().run_for(0.5);
    h.run();
    let before = h.state().state.speed.unwrap();
    let spot = h.state().body.press_point("speed");
    drag(&mut h, spot, (spot.0 + 0.1, spot.1));
    let page = h.state();
    let after = page.state.speed.unwrap();
    assert!(after > before, "right: faster ({after} m/s)");
    assert_eq!(page.live.params.speed, after, "the live belt follows");
    assert!(page.live.t > 0.4, "the run carried on");
}

#[test]
fn predictions_come_after_play() {
    let mut page = SelfPage::new();
    let i = page
        .trial_box
        .asks
        .iter()
        .position(|a| a.is_some())
        .expect("a trial with a prediction");
    assert!(!page.trial_box.asks(i), "not before the reader has handled it");
    assert_eq!(page.trial_box.pick(i), Some(Run::Trial(i)));
    page.apply_trial(&page.trials[i].clone());
    page.set_field("damping", 0.2);
    page.set_running(true);
    page.step(2.5);
    assert!(page.trial_box.played);
    assert!(page.trial_box.asks(i));
}

#[test]
fn defaults_put_it_back_as_it_opened() {
    let mut page = SelfPage::new();
    let opened = page.state.clone();
    page.load_trial(6);
    page.run_for(1.0);
    page.defaults();
    let mut want = opened;
    want.tab = page.state.tab;
    assert_eq!(page.state, want);
    assert!(page.live.t == 0.0 && !page.running, "at rest, waiting for Start");
}

#[test]
fn a_practice_setup_loads_as_its_state() {
    let mut page = SelfPage::new();
    let setup = SelfState {
        body: Body::Gallop,
        side: 0.2,
        mass: Some(5.0),
        speed: Some(9.0),
        tab: TAB_ONSET,
        ..SelfState::default()
    };
    page.load_setup(&setup);
    let state = page.practice_state().unwrap().downcast_ref::<SelfState>().unwrap();
    assert_eq!(state, &setup.resolved(), "the boxes show what the body gives");
    assert_eq!(page.live.params.side, 0.2);
    assert_eq!(page.live.params.speed, 9.0);
}

#[test]
fn every_glyph_has_a_font_on_every_tab() {
    let mut h = harness();
    for body in [Body::Belt, Body::Gallop, Body::Viv, Body::Wing] {
        h.state_mut().set_body(body);
        h.state_mut().state.theory = true;
        let i = match body {
            Body::Belt => 0,
            Body::Gallop => 2,
            Body::Viv => 4,
            Body::Wing => 6,
        };
        h.state_mut().load_trial(i);
        h.state_mut().state.theory = true;
        h.state_mut().run_for(4.0);
        for (t, _) in TABS.iter().enumerate() {
            h.state_mut().set_tab(t);
            h.run();
        }
    }
    h.check_accessibility();
}

#[test]
fn every_trials_and_tips_text_has_its_glyphs() {
    let data: serde_json::Value = serde_json::from_str(include_str!("../../data/self_excited_page.json")).unwrap();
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

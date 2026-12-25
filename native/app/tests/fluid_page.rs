//! Fluid–structure, ported: run headless, as `tests/test_fluid_page.py` runs the Python page. Its controls are found
//! through AccessKit, as a screen reader finds them; a pluck, a tap and a grip are dragged with the pointer on the
//! drawn body; a pluck landing its added mass, a tap its slosh, a dwell its swing, the predictions after play,
//! Defaults and a practice setup are driven through the page.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::fluid_drawn::{FluidView, NAME};
use vib_app::fluid_page::{FluidPage, TABS};
use vib_app::look;
use vib_app::page::Page;
use vib_app::trials::Run;
use vib_models::fluid_trials::Point;
use vib_models::fluid_trials::{FluidState, TAB_DAMPER, TAB_SLOSH};
use vib_models::live_fluid::{Hold, Kind, Mode};

fn harness() -> Harness<'static, FluidPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut FluidPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        FluidPage::new(),
    );
    h.run();
    h
}

fn trial(page: &FluidPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

/// Drag on the drawn body from display-unit point `from` to `to`, in steps.
fn drag(h: &mut Harness<'static, FluidPage>, from: (f64, f64), to: (f64, f64)) {
    let rect = h.get_by_label(NAME).rect();
    let (a, b) = (FluidView::screen(rect, from), FluidView::screen(rect, to));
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
        "Density ρs",
        "Stiffness k",
        "Damping c",
        "Fluid",
        "In a pipe",
        "Pipe Ro/R",
        "Trial",
        "Speed",
        NAME,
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
    assert!(!page.running && page.live.t == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert!(
        h.query_by_label("Length L").is_none(),
        "the tank's boxes only for a tank"
    );
    h.state_mut().set_body(Kind::TankOn);
    h.run();
    for name in [
        "Length L",
        "Depth d",
        "Screens ζd",
        "Mass M",
        "Frequency fs",
        "Drive",
        "Frequency f",
    ] {
        h.get_by_label(name);
    }
    assert!(
        h.query_by_label("Density ρs").is_none(),
        "the cylinder's boxes only for the cylinder"
    );
    assert_eq!(
        h.state().state.tab,
        TAB_DAMPER,
        "the tank on its structure opens its Damper tab"
    );
    h.get_by_label("Structure's displacement x against Time");
}

#[test]
fn a_pluck_rings_and_lands_its_added_mass() {
    let mut page = FluidPage::new();
    let i = trial(&page, "A cylinder in water");
    page.load_trial(i);
    assert!(page.running, "a trial's pluck starts it");
    page.run_for(3.0);
    let added = &page.lander.landed.added;
    assert_eq!(added.len(), 1, "its point lands once it has rung four times");
    assert!(
        (added[0].coefficient - 1.0).abs() < 0.01,
        "C_a = 1 in open water: {}",
        added[0].coefficient
    );
    assert!(matches!(page.lander.fresh(&page.live), Some(Point::Added(_))));
    assert!(page.readout().contains("It rang at 1.91 Hz"), "{}", page.readout());
    page.run_for(3.0);
    assert_eq!(page.lander.landed.added.len(), 1, "a ring lands once a change");
}

#[test]
fn a_tap_sloshes_and_lands_its_frequency() {
    let mut page = FluidPage::new();
    let i = trial(&page, "Sloshing in a tank");
    page.load_trial(i);
    assert_eq!(page.state.tab, TAB_SLOSH);
    page.run_for(12.0);
    let slosh = &page.lander.landed.slosh;
    assert_eq!(slosh.len(), 1);
    assert!((slosh[0].natural_hz - 0.466).abs() < 0.001, "{}", slosh[0].natural_hz);
}

#[test]
fn a_held_drive_lands_its_swing_on_the_damper_tab() {
    let mut page = FluidPage::new();
    let i = trial(&page, "A tuned liquid damper");
    page.load_trial(i);
    page.speed = 7;
    page.run_for(240.0);
    let dwell = &page.lander.landed.dwell;
    assert_eq!(dwell.len(), 1, "one frequency held: one point, kept up to date");
    assert!(
        (dwell[0].ratio - 4.88).abs() < 0.01,
        "the trial's 4.88: {}",
        dwell[0].ratio
    );
    page.set_field("freq_hz", 0.45);
    page.run_for(240.0);
    assert_eq!(page.lander.landed.dwell.len(), 2);
}

#[test]
fn the_cylinder_is_plucked_by_hand() {
    let mut h = harness();
    let from = h.state().body.press_point("body");
    drag(&mut h, from, (from.0 + 0.2, from.1));
    let page = h.state_mut();
    assert!(page.live.held.is_none() && page.running, "a pluck sets it going");
    page.set_running(false);
    assert!(page.live.x().abs() > 0.0, "let go away from rest");
}

#[test]
fn the_surface_is_tapped_by_hand() {
    let mut h = harness();
    h.state_mut().set_body(Kind::TankHeld);
    h.run();
    let at = h.state().body.press_point("surface");
    let rect = h.get_by_label(NAME).rect();
    let (a, b) = (FluidView::screen(rect, at), FluidView::screen(rect, (at.0, at.1 + 0.1)));
    h.hover_at(a);
    h.run();
    h.drag_at(a);
    h.run();
    for k in 1..=4 {
        h.hover_at(a + (b - a) * (k as f32 / 4.0));
        h.run();
    }
    let (what, eta) = h.state().live.held.expect("held under the hand");
    assert!(what == Hold::Surface && eta > 0.0, "pulled up: {eta}");
    h.drop_at(b);
    h.run();
    assert!(h.state().live.held.is_none() && h.state().running);
}

#[test]
fn the_density_grip_makes_it_heavier_as_it_rings() {
    let mut h = harness();
    let i = trial(h.state(), "A cylinder in water");
    h.state_mut().load_trial(i);
    h.state_mut().run_for(0.5);
    h.run();
    let before = h.state().state.density;
    let spot = h.state().body.press_point("density");
    drag(&mut h, spot, (spot.0 + 0.1, spot.1 + 0.1));
    let page = h.state();
    assert!(
        page.state.density > before,
        "up and right: heavier ({} kg/m³)",
        page.state.density
    );
    assert_eq!(
        page.live.params.density, page.state.density,
        "the live cylinder follows"
    );
}

#[test]
fn the_structure_grip_changes_its_mass_in_tonnes() {
    let mut h = harness();
    h.state_mut().set_body(Kind::TankOn);
    h.run();
    let spot = h.state().body.press_point("structure_mass");
    drag(&mut h, spot, (spot.0 + 0.1, spot.1 + 0.1));
    let page = h.state();
    assert!(page.state.structure_mass > 20.0, "{} t", page.state.structure_mass);
    assert_eq!(page.live.params.structure_mass, 1000.0 * page.state.structure_mass);
}

#[test]
fn predictions_come_after_play() {
    let mut page = FluidPage::new();
    let i = page
        .trial_box
        .asks
        .iter()
        .position(|a| a.is_some())
        .expect("a trial with a prediction");
    assert!(!page.trial_box.asks(i), "not before the reader has handled it");
    assert_eq!(page.trial_box.pick(i), Some(Run::Trial(i)));
    page.apply_trial(&page.trials[i].clone());
    page.set_field("stiffness", 2e4);
    page.set_running(true);
    page.step(2.5);
    assert!(page.trial_box.played);
    assert!(page.trial_box.asks(i));
}

#[test]
fn defaults_put_it_back_as_it_opened() {
    let mut page = FluidPage::new();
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
    let mut page = FluidPage::new();
    let setup = FluidState {
        body: Kind::TankOn,
        screens: 0.5,
        mode: Mode::Drive,
        tab: TAB_DAMPER,
        ..FluidState::default()
    };
    page.load_setup(&setup);
    let state = page.practice_state().unwrap().downcast_ref::<FluidState>().unwrap();
    assert_eq!(state, &setup);
    assert_eq!(page.live.params.screens, 0.005);
}

#[test]
fn every_glyph_has_a_font_on_every_tab() {
    let mut h = harness();
    h.state_mut().load_trial(0);
    h.state_mut().run_for(4.0);
    h.state_mut().state.theory = true;
    for (i, _) in TABS.iter().enumerate() {
        h.state_mut().set_tab(i);
        h.run();
    }
    for body in [Kind::TankHeld, Kind::TankOn] {
        h.state_mut().set_body(body);
        h.state_mut().state.theory = true;
        h.run();
    }
    h.check_accessibility();
}

#[test]
fn every_trials_and_tips_text_has_its_glyphs() {
    let data: serde_json::Value = serde_json::from_str(include_str!("../../data/fluid_page.json")).unwrap();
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

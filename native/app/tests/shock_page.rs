//! Shock and earthquakes, ported: run headless, as `tests/test_shock_page.py` runs the Python page. Its controls are
//! found through AccessKit, as a screen reader finds them; a reed is clicked and a floor's handle dragged with the
//! pointer on the drawn table; a shot fired and its peaks reached, Start firing it, the mount and the bearings, the
//! tabs, the trials and predictions after play, Reset, Defaults, a practice setup and following the course's chain are
//! driven through the page.

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_app::shock_page::{FORCES_NAME, ShockPage, TABS};
use vib_app::table_drawn::{NAME, TableView};
use vib_models::chain::ChainSystem;
use vib_models::seismic::Rule;
use vib_models::shock::Shape;
use vib_models::shock_trials::{ShockState, TAB_BUILDING, TAB_DESIGN, TAB_SPECTRUM};
use vib_models::shock_views::Spot;

fn harness() -> Harness<'static, ShockPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut ShockPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        ShockPage::new(),
    );
    h.run();
    h
}

fn trial(page: &ShockPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

fn shown(h: &Harness<'static, ShockPage>, text: &str) -> bool {
    h.query_all_by_label_contains(text).count() > 0
}

/// A place on the drawn table, on the screen.
fn on_table(h: &Harness<'static, ShockPage>, at: (f64, f64)) -> egui::Pos2 {
    let rect = h.get_by_label(NAME).rect();
    let picture = h.state().table_view.picture.clone().expect("drawn");
    let (to, _) = TableView::mapping(rect, &picture);
    to(at)
}

/// A press and a release in place: a click.
fn click(h: &mut Harness<'static, ShockPage>, at: egui::Pos2) {
    h.hover_at(at);
    h.run();
    h.drag_at(at);
    h.run();
    h.drop_at(at);
    h.run();
}

/// A press at `from`, the pointer carried to `to` in steps, and a release there.
fn drag(h: &mut Harness<'static, ShockPage>, from: egui::Pos2, to: egui::Pos2) {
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

fn state(page: &ShockPage) -> ShockState {
    page.practice_state()
        .unwrap()
        .downcast_ref::<ShockState>()
        .unwrap()
        .clone()
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let mut h = harness();
    for name in [
        "Input",
        "Peak",
        "Duration",
        "Fire",
        "Q",
        "Mounted on",
        "Floors",
        "On bearings",
        "Simulation page",
        "Trial",
        "Playback speed",
        "Primary and residual",
        "Four-way paper",
        NAME,
        FORCES_NAME,
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    for plot in [
        "Acceleration against Time since the shot",
        "Peak acceleration against Frequency",
    ] {
        assert!(h.get_all_by_label_contains(plot).count() > 0, "a plot of {plot}");
    }
    let page = h.state();
    assert!(
        !page.running && page.live.t == 0.0 && page.live.rec.is_none(),
        "it waits for a shot"
    );
    assert!(page.live.s.iter().all(|z| *z == 0.0), "at rest");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    let s = state(page);
    assert_eq!(
        (s.shape, s.quake, s.duration, s.picked),
        (Shape::HalfSine, false, Some(100.0), 4)
    );
    assert_eq!(s.masses.len(), 4, "the building, for Defaults and a spec");
    assert!(shown(&h, "Waiting for a shot"), "the readout before it runs");
    assert!(shown(&h, "Fire a shot to see its whole spectrum."));
    h.state_mut().set_tab(TAB_BUILDING);
    h.run();
    h.get_by_label("Rule");
    assert!(shown(&h, "Fire a shot to see the building's peaks."));
    h.state_mut().set_tab(TAB_DESIGN);
    h.run();
    for name in ["ag", "Ground", "ζ", "Record"] {
        h.get_by_label(name);
    }
    assert!(shown(&h, "By CQC the base shear is"), "the Design tab's note");
}

#[test]
fn a_shot_builds_the_spectrum_and_its_peaks_are_reached() {
    let mut h = harness();
    h.state_mut().set_running(true); // Start fires the shot
    h.run();
    assert!(h.state().live.rec.is_some(), "Start with nothing fired fires the shot");
    h.state_mut().step(1.5);
    h.run();
    let page = h.state();
    assert!(
        page.live.peaks.reached.iter().all(|r| *r),
        "every peak reached after 1.5 s"
    );
    assert!(
        shown(
            &h,
            "Every peak reached. The hardest hit, at 8.11 Hz, took 16.5 g, 1.65 × the table's peak."
        ),
        "the trial's note's numbers in the readout"
    );
    assert!(shown(&h, "The spectrum at Q = 10 peaks at"), "the Spectrum tab's note");
    h.get_by_label("Primary and residual").click();
    h.run();
    assert!(h.state().split);
    h.get_by_label("Four-way paper").click();
    h.run();
    assert!(h.get_all_by_label_contains("Pseudo-velocity against Frequency").count() > 0);
    h.state_mut().set_tab(TAB_BUILDING);
    h.run();
    h.get_by_label("The modes from the spectrum");
    assert!(
        shown(&h, "From the spectrum by SRSS: base shear 154 N. The run's: 135 N"),
        "the trial's numbers"
    );
    // Fire again: the peaks start over, and it runs
    h.state_mut().set_running(false);
    h.get_by_label("Fire").click();
    h.run();
    let page = h.state();
    assert!(page.running && page.handled_yet());
    assert!(
        page.live.peaks.reached.iter().all(|r| !*r),
        "a new shot's peaks start over"
    );
}

#[test]
fn a_click_picks_a_reed_and_a_floor_drag_changes_its_story() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(0.3);
    h.state_mut().set_running(false);
    h.run();
    let tip = h.state().table_view.spot(Spot::Reed, 9).unwrap();
    let at = on_table(&h, tip);
    click(&mut h, at);
    assert_eq!(h.state().state.picked, 9, "the reed clicked is picked");
    let k0 = h.state().chain.stiffness()[1];
    let handle = h.state().table_view.spot(Spot::Floor, 1).unwrap();
    let from = on_table(&h, handle);
    let to = on_table(&h, (handle.0 + 0.35, handle.1));
    drag(&mut h, from, to);
    let page = h.state();
    let k1 = page.chain.stiffness()[1];
    assert!(k1 > 1.5 * k0, "dragged right, story 2 stiffer: {k0} → {k1}");
    assert_eq!(
        page.chain().unwrap().stiffness()[1],
        k1,
        "the course takes the chain back"
    );
    assert!(
        page.live.building.stiffness()[1] == k1,
        "the run's building changed as it runs"
    );
    assert!(page.handled_yet());
}

#[test]
fn the_row_on_a_floor_and_the_building_on_bearings() {
    let mut h = harness();
    let s = ShockState {
        mount: 4,
        ..state(h.state())
    };
    h.state_mut().field("mount", s);
    h.run();
    assert_eq!(h.state().live.mount, Some(3), "on the last floor");
    let s = ShockState {
        bearings: true,
        ..state(h.state())
    };
    h.state_mut().field("bearings", s);
    h.run();
    let page = h.state();
    assert_eq!(page.live.n(), 5, "a slab on bearings under the four floors");
    assert_eq!(
        page.chain.n(),
        4,
        "the course's chain stays the building off its bearings"
    );
    // a pulse picked takes its duration from the building again
    let s = ShockState {
        quake: true,
        ..state(h.state())
    };
    h.state_mut().field("input", s);
    let s = ShockState {
        quake: false,
        shape: Shape::Square,
        duration: Some(3.0),
        ..state(h.state())
    };
    h.state_mut().field("input", s);
    assert_eq!(
        state(h.state()).duration,
        Some(100.0),
        "the chain's duration again, not 3 ms"
    );
}

#[test]
fn the_trials_fire_and_predictions_wait_for_play() {
    let mut h = harness();
    let i = trial(h.state(), "Modes combined");
    h.state_mut().load_trial(i);
    h.run();
    let page = h.state();
    assert!(page.running && page.live.rec.is_some(), "a trial fires");
    assert_eq!(page.state.tab, TAB_BUILDING);
    let i = trial(h.state(), "Soft soil");
    h.state_mut().load_trial(i);
    h.run();
    let page = h.state();
    assert!(page.live.shot.is_some_and(|s| s.quake), "an earthquake");
    assert_eq!(
        page.chain.n(),
        5,
        "the five-story building, taken as the course's chain"
    );
    assert_eq!(page.state.tab, TAB_DESIGN);
    assert!(!page.trial_box.played, "no prediction before the reader has played");
    let s = state(h.state());
    h.state_mut().field("q", ShockState { q: 12.0, ..s });
    h.state_mut().step(1.5);
    assert!(h.state().trial_box.played, "played once handled and run on");
}

#[test]
fn reset_defaults_a_setup_and_the_chain() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(0.2);
    h.state_mut().reset();
    let page = h.state();
    assert!(
        !page.running && page.live.t == 0.0 && page.live.rec.is_none(),
        "Reset: at rest, nothing fired"
    );
    let tall = ChainSystem::uniform(6, 1.0, 400.0, 2.0).unwrap();
    h.state_mut().follow_chain(&tall);
    h.run();
    assert_eq!(h.state().live.n(), 6, "the course's chain followed");
    let setup = ShockState {
        quake: true,
        ground: 3,
        tab: TAB_DESIGN,
        rule: Rule::Cqc,
        ..ShockState::default()
    }
    .with_system(&ChainSystem::uniform(3, 1e4, 5e6, 1e4).unwrap());
    h.state_mut().load_setup(&setup);
    h.run();
    let s = state(h.state());
    assert_eq!(
        (s.quake, s.ground, s.tab, s.rule, s.masses.len()),
        (true, 3, TAB_DESIGN, Rule::Cqc, 3)
    );
    assert!(!h.state().running, "a setup waits at rest");
    h.state_mut().set_tab(TAB_SPECTRUM);
    h.state_mut().defaults();
    let s = state(h.state());
    assert_eq!(
        (s.quake, s.masses.len(), s.tab),
        (false, 4, TAB_SPECTRUM),
        "Defaults keeps the tab"
    );
}

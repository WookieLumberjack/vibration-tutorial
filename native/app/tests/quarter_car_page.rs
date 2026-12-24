//! The Quarter-car, ported: run headless, as `tests/test_quarter_car_page.py` runs the Python page. Its controls are
//! found through AccessKit, as a screen reader finds them; the grips are dragged with the pointer on the drawn car;
//! a drive, a bump, the switch to the half car, the tabs, the trials and predictions after play, Reset, Defaults and a
//! practice setup are driven through the page.

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::car_drawn::{CarView, NAME};
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_app::quarter_car_page::{FORCES_NAME, QuarterCarPage, TABS};
use vib_models::quarter_car_trials::{CarState, TAB_HALF, TAB_PSD, TAB_TRADE, TYRE};

fn harness() -> Harness<'static, QuarterCarPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut QuarterCarPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        QuarterCarPage::new(),
    );
    h.run();
    h
}

fn trial(page: &QuarterCarPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

fn shown(h: &Harness<'static, QuarterCarPage>, text: &str) -> bool {
    h.query_all_by_label_contains(text).count() > 0
}

/// A grip on the drawn car, on the screen.
fn grip_at(h: &Harness<'static, QuarterCarPage>, name: &str) -> egui::Pos2 {
    let rect = h.get_by_label(NAME).rect();
    let page = h.state();
    let picture = page.car_view.picture.clone().expect("drawn");
    let (to, _) = CarView::mapping(rect, &picture);
    to(page.car_view.spot(name).expect("a grip"))
}

/// A press at `from`, the pointer carried to `to` in steps, and a release there.
fn drag(h: &mut Harness<'static, QuarterCarPage>, from: egui::Pos2, to: egui::Pos2) {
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

fn state(page: &QuarterCarPage) -> CarState {
    page.practice_state()
        .unwrap()
        .downcast_ref::<CarState>()
        .unwrap()
        .clone()
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let mut h = harness();
    for name in [
        "Class",
        "Speed",
        "Lay a bump",
        "Body",
        "Wheel",
        "Spring",
        "Damper",
        "Tire",
        "Trial",
        "Playback speed",
        "Output",
        "Exact PSD",
        NAME,
        FORCES_NAME,
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        assert!(h.get_all_by_label(tab).count() >= 1, "the {tab} tab");
    }
    assert_eq!(
        h.get_all_by_label("Half car").count(),
        2,
        "the switch and the tab, as in the Python"
    );
    h.get_by_label("Height against Time");
    h.get_by_label("Body acceleration's PSD against Frequency");
    let page = h.state();
    assert!(!page.running && page.live.t == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert!(
        shown(&h, "Counting from the last change"),
        "the readout before it drives"
    );
    assert!(
        shown(&h, "Building: the first estimate lands after 10 s"),
        "the PSD tab's note"
    );
    h.state_mut().set_tab(TAB_TRADE);
    h.run();
    h.get_by_label("Body's RMS acceleration against Tire load's RMS");
    assert!(shown(&h, "On this spring, comfort is best at"), "the Trade-off's note");
    h.state_mut().set_tab(TAB_HALF);
    h.run();
    for name in ["Dynamic index", "Rear spring", "Share of the road against Frequency"] {
        h.get_by_label(name);
    }
    assert!(shown(&h, "Switch on Half car to drive it."), "the Half car tab's note");
}

#[test]
fn it_drives_and_counts_the_notes_minute() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(60.0);
    h.run();
    assert!(
        shown(
            &h,
            "Over the last 60 s: the body 1.46 m/s² RMS, the suspension 10.2 mm of travel RMS, the tire's load ±24.5 % of \
             its static 3.33 kN."
        ),
        "the notes' minute, on the road both apps lay"
    );
    assert!(
        shown(&h, "10 blocks averaged, 60 s of driving: RMS 1.46 m/s²"),
        "the PSD tab's note"
    );
    h.get_by_label("Exact PSD").click();
    h.run();
    assert!(h.state().state.theory, "the exact PSD drawn");
    assert!(shown(&h, "The exact PSD's area: 1.48 m/s²."));
    h.state_mut().set_tab(TAB_TRADE);
    h.run();
    assert!(
        shown(&h, "The ring is the drive's so far."),
        "the drive's point on the Trade-off"
    );
}

#[test]
fn the_grips_change_the_car_as_it_drives() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(0.5);
    h.state_mut().set_running(false);
    h.run();
    let k0 = h.state().live.car.spring;
    let from = grip_at(&h, "spring");
    drag(&mut h, from, from - egui::vec2(0.0, 40.0));
    let page = h.state();
    assert!(
        page.live.car.spring > 1.3 * k0,
        "dragged up, stiffer: {k0} → {}",
        page.live.car.spring
    );
    assert_eq!(page.state.spring * 1e3, page.live.car.spring, "through the box");
    assert!(page.handled_yet());
    let m0 = h.state().live.car.sprung;
    let from = grip_at(&h, "sprung");
    drag(&mut h, from, from + egui::vec2(40.0, 0.0));
    assert!(h.state().live.car.sprung > m0, "dragged right, heavier");
    assert!(!h.state().live.jumps.is_empty(), "each change books its energy");
}

#[test]
fn a_bump_and_the_half_car() {
    let mut h = harness();
    h.get_by_label("Lay a bump").click();
    h.run();
    assert!(h.state().running, "a bump starts the drive");
    assert_eq!(h.state().live.edits.len(), 1, "marked");
    h.state_mut().step(2.0);
    let s = CarState {
        half: true,
        ..state(h.state())
    };
    h.state_mut().field("half", s);
    h.run();
    assert!(h.state().live.half.is_some(), "switched as it drives");
    h.state_mut().step(3.0);
    h.state_mut().set_tab(TAB_HALF);
    h.run();
    assert!(
        shown(&h, "Driving: the body pitches"),
        "the Half car tab counts the drive"
    );
    assert_eq!(h.state().live.n(), 4, "the half car's four coordinates");
}

#[test]
fn the_trials_drive_and_predictions_wait_for_play() {
    let mut h = harness();
    let i = trial(h.state(), "A heavier wheel");
    h.state_mut().load_trial(i);
    h.run();
    let page = h.state();
    assert!(page.running, "a trial drives");
    assert_eq!((page.state.unsprung, page.state.channel), (60.0, TYRE));
    assert!(!page.trial_box.played, "no prediction before the reader has played");
    let i = trial(h.state(), "A bump");
    h.state_mut().load_trial(i);
    h.run();
    assert_eq!(h.state().live.grade, "A", "a smooth road");
    let s = CarState {
        damper: 1200.0,
        ..state(h.state())
    };
    h.state_mut().field("damper", s);
    h.state_mut().step(3.5);
    assert!(h.state().trial_box.played, "played once handled and driven on");
    let i = trial(h.state(), "Half a car");
    h.state_mut().load_trial(i);
    assert!(h.state().live.half.is_some() && h.state().state.tab == TAB_HALF);
}

#[test]
fn reset_defaults_and_a_setup() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(1.0);
    h.state_mut().reset();
    let page = h.state();
    assert!(!page.running && page.live.t == 0.0, "Reset: at rest at the start");
    let setup = CarState {
        grade: "D".into(),
        kmh: 90.0,
        damper: 300.0,
        tab: TAB_TRADE,
        ..CarState::default()
    };
    h.state_mut().load_setup(&setup);
    h.run();
    let s = state(h.state());
    assert_eq!(
        (s.grade.as_str(), s.kmh, s.damper, s.tab),
        ("D", 90.0, 300.0, TAB_TRADE)
    );
    assert!(!h.state().running, "a setup waits at rest");
    h.state_mut().set_tab(TAB_PSD);
    h.state_mut().defaults();
    let s = state(h.state());
    assert_eq!(s, CarState::default(), "Defaults: the page as it opened");
}

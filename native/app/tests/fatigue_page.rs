//! Fatigue, ported: run headless, as `tests/test_fatigue_page.py` runs the Python page. Its controls are found
//! through AccessKit, as a screen reader finds them; a grip is dragged with the pointer on the drawn bracket; the
//! notes' minute, the tabs, the trials and predictions after play, the scrub, Reset, Defaults and a practice setup
//! are driven through the page.

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::fatigue_page::{CHAIN_NAME, FORCES_NAME, FatiguePage, TABS};
use vib_app::look;
use vib_app::page::Page;
use vib_models::fatigue_trials::{FatigueState, TAB_DAMAGE, TAB_RAINFLOW, TAB_RANGES};

fn harness() -> Harness<'static, FatiguePage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut FatiguePage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        FatiguePage::new(),
    );
    h.run();
    h
}

fn trial(page: &FatiguePage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

fn shown(h: &Harness<'static, FatiguePage>, text: &str) -> bool {
    h.query_all_by_label_contains(text).count() > 0
}

fn on_chain(h: &Harness<'static, FatiguePage>, at: (f64, f64)) -> egui::Pos2 {
    let rect = h.get_by_label(CHAIN_NAME).rect();
    let (to, _) = h.state().chain_view.mapping(rect);
    to(at)
}

/// A press at `from`, the pointer carried to `to` in steps, and a release there.
fn drag(h: &mut Harness<'static, FatiguePage>, from: egui::Pos2, to: egui::Pos2) {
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

fn state(page: &FatiguePage) -> FatigueState {
    page.practice_state()
        .unwrap()
        .downcast_ref::<FatigueState>()
        .unwrap()
        .clone()
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let mut h = harness();
    for name in [
        "Level",
        "Bracket",
        "Payload",
        "Root",
        "Mount",
        "Damping",
        "Trial",
        "Playback speed",
        CHAIN_NAME,
        FORCES_NAME,
        "Root stress against Time",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        assert!(h.get_all_by_label(tab).count() >= 1, "the {tab} tab");
    }
    let page = h.state();
    assert!(!page.running && page.live.t() == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert!(
        shown(
            &h,
            "Counting from the last change: the damage comes in as it runs. From the PSD: Dirlik's 6.01 hours, the \
             narrow band's 5.36 hours."
        ),
        "the readout before it runs"
    );
    for name in [
        "Slope b",
        "Range at 2 million",
        "Stress range against Cycles",
        "Miner's sum against Time counted",
    ] {
        h.get_by_label(name);
    }
    h.state_mut().set_tab(TAB_RAINFLOW);
    h.run();
    h.get_by_label("Stress against Reversal");
    assert!(shown(&h, "Start the run: the reversals come in as it goes."));
    h.state_mut().set_tab(TAB_RANGES);
    h.run();
    h.get_by_label("Density (per MPa) against Stress range");
    h.get_by_label("Share of the damage (per MPa) against Stress range");
    assert!(shown(
        &h,
        "0 cycles counted since the last change, in 40 bins of 5.32 MPa."
    ));
}

#[test]
fn it_runs_and_counts_the_notes_minute() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(60.0);
    h.run();
    assert!(
        shown(
            &h,
            "Over the last 60 s: 4620 cycles counted, a damage of 0.00307; at this rate a life of 5.43 hours."
        ),
        "the notes' minute, on the shaking both apps draw"
    );
    assert!(
        shown(
            &h,
            "Miner's sum over what's counted grows by 0.184 an hour; Dirlik's estimate is 0.166"
        ),
        "the Damage tab's note"
    );
    h.state_mut().set_tab(TAB_RAINFLOW);
    h.run();
    assert!(
        shown(&h, "9240 reversals read; 10 still open on the stack."),
        "the Rainflow tab's note"
    );
    h.state_mut().set_tab(TAB_RANGES);
    h.run();
    assert!(
        shown(&h, "4620 cycles counted since the last change"),
        "the Ranges tab's note"
    );
}

#[test]
fn a_grip_changes_the_bracket_as_it_runs() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(1.0);
    h.state_mut().set_running(false);
    h.run();
    let before = h.state().state.payload;
    let spot = h.state().chain_view.spot("mass", 1).expect("a handle on the payload");
    let (from, to) = (on_chain(&h, spot), on_chain(&h, (spot.0 + 0.1, spot.1 + 0.2)));
    drag(&mut h, from, to);
    let page = h.state();
    assert_ne!(page.state.payload, before, "the payload changed by its grip");
    assert_eq!(
        page.live.random.system.masses()[1],
        page.state.payload,
        "through the box"
    );
    assert!(page.handled_yet());
    assert!(!page.live.edits.is_empty(), "the change marked on the trace");
}

#[test]
fn the_trials_run_and_predictions_wait_for_play() {
    let mut h = harness();
    let i = trial(h.state(), "A heavier payload");
    h.state_mut().load_trial(i);
    h.run();
    let page = h.state();
    assert!(page.running, "a trial runs");
    assert_eq!(
        (page.state.payload, page.state.tab, page.state.speed),
        (2.0, TAB_DAMAGE, 5.0)
    );
    assert!(!page.trial_box.played, "no prediction before the reader has played");
    let s = FatigueState {
        zeta: 4.0,
        ..state(h.state())
    };
    h.state_mut().field("zeta", s);
    h.state_mut().step(3.5);
    assert!(h.state().trial_box.played, "played once handled and run on");
    let i = trial(h.state(), "Rainflow, a cycle at a time");
    h.state_mut().load_trial(i);
    assert_eq!((h.state().state.tab, h.state().state.speed), (TAB_RAINFLOW, 0.02));
}

#[test]
fn paused_it_scrubs_and_reset_defaults_and_a_setup_put_it_back() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(2.0);
    h.state_mut().set_running(false);
    h.run();
    assert_eq!(
        h.state().scrub,
        Some(h.state().live.t()),
        "paused: the scrub at the end"
    );
    let plot = h.get_by_label("Root stress against Time").rect();
    h.hover_at(plot.left_center() + egui::vec2(0.3 * plot.width(), 0.0));
    h.run();
    h.drag_at(plot.left_center() + egui::vec2(0.3 * plot.width(), 0.0));
    h.run();
    h.drop_at(plot.left_center() + egui::vec2(0.3 * plot.width(), 0.0));
    h.run();
    let at = h.state().scrub.expect("scrubbed");
    assert!(at < h.state().live.t() - 0.01, "scrubbed back: {at}");
    assert!(shown(&h, "(paused at 2 s)"), "the clock says so");
    h.state_mut().reset();
    let page = h.state();
    assert!(!page.running && page.live.t() == 0.0, "Reset: at rest at the start");
    let setup = FatigueState {
        level: 0.05,
        k_mount: 400.0,
        tab: TAB_RANGES,
        ..FatigueState::default()
    };
    h.state_mut().load_setup(&setup);
    h.run();
    let s = state(h.state());
    assert_eq!((s.level, s.k_mount, s.tab), (0.05, 400.0, TAB_RANGES));
    assert!(!h.state().running, "a setup waits at rest");
    h.state_mut().set_tab(TAB_DAMAGE);
    h.state_mut().defaults();
    assert_eq!(
        state(h.state()),
        FatigueState::default(),
        "Defaults: the page as it opened"
    );
}

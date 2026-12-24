//! Vibro-acoustics, ported: run headless, as `tests/test_acoustics_page.py` runs the Python page. Its controls are
//! found through AccessKit, as a screen reader finds them; the shaker is dragged with the pointer on the drawn
//! panel; a point landing and its sound, a sweep, the tabs, the trials and predictions after play, Reset, Defaults
//! and a practice setup are driven through the page.

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use vib_app::acoustics_page::{AcousticsPage, EDGE, FORCES_NAME, PANEL_NAME, SLICE_NAME, TABS};
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_models::acoustics_trials::{self as trials, AcousticsState, TAB_SEA, TAB_TRANSMISSION, sweep};
use vib_models::live_acoustics::Kind;

const LANDS: f64 = 160.0; // s of the page's clock: enough for a point to land at 500 Hz

fn harness() -> Harness<'static, AcousticsPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut AcousticsPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        AcousticsPage::new(),
    );
    h.run();
    h
}

fn trial(page: &AcousticsPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

fn shown(h: &Harness<'static, AcousticsPage>, text: &str) -> bool {
    h.query_all_by_label_contains(text).count() > 0
}

fn state(page: &AcousticsPage) -> AcousticsState {
    page.practice_state()
        .unwrap()
        .downcast_ref::<AcousticsState>()
        .unwrap()
        .clone()
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let mut h = harness();
    for name in [
        "Drive",
        "Frequency",
        "Sound's angle",
        "Shaker at x",
        "Shaker at y",
        "Sweep",
        "Clear points",
        "Thickness",
        "Material",
        "Loss factor η",
        "Trial",
        "Playback speed",
        PANEL_NAME,
        SLICE_NAME,
        FORCES_NAME,
        "Velocity against Time",
        "Radiation efficiency σ against Frequency",
        "Wavenumber against Frequency",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        assert!(h.get_all_by_label(tab).count() >= 1, "the {tab} tab");
    }
    let page = h.state();
    assert!(!page.running && page.live.t == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert!(
        shown(
            &h,
            "Settling at 500 Hz: a point lands once the start-up has died away and two windows of 4 periods agree"
        ),
        "the readout before it runs"
    );
    assert!(shown(&h, "where the bending waves travel at the speed of sound."));
    h.state_mut().set_tab(TAB_TRANSMISSION);
    h.run();
    h.get_by_label("Transmission loss against Frequency");
    assert!(shown(&h, "Drive the panel with sound for its transmission loss"));
    h.state_mut().set_tab(TAB_SEA);
    h.run();
    h.get_by_label("Loss factor against Frequency");
    h.get_by_label("Power against Frequency");
}

#[test]
fn a_point_lands_and_its_sound_follows() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(LANDS);
    h.run();
    let page = h.state();
    assert!(page.live.landed && page.live.recorder.points.len() == 1);
    assert_eq!(page.field.as_ref().map(|f| f.1), Some(500.0), "its sound, worked out");
    assert!(
        shown(&h, "Landed at 500 Hz: the panel's RMS velocity 1.36 mm/s"),
        "the fixture's"
    );
    assert!(shown(&h, "At 500 Hz σ = 0.0288, Maidanik's band average 0.0358"));
    h.state_mut().set_tab(TAB_SEA);
    h.run();
    assert!(shown(&h, "the sound is a small leak"));
    let s = AcousticsState {
        freq: 800.0,
        ..state(h.state())
    };
    h.state_mut().field("freq", s); // a new frequency: measured again, the last point's sound kept meanwhile
    let page = h.state();
    assert!(!page.live.landed && !page.live.edits.is_empty());
    assert!(page.field.is_some(), "the last point's sound kept");
    h.state_mut().step(LANDS);
    assert_eq!(h.state().live.recorder.points.len(), 2);
}

#[test]
fn the_shaker_dragged_and_the_panel_changed_as_it_runs() {
    let mut h = harness();
    let i = trial(h.state(), "A shaker on a steel panel");
    h.state_mut().load_trial(i);
    let s = AcousticsState {
        sweep: false,
        ..state(h.state())
    };
    h.state_mut().field("sweep", s); // the sweep stopped: the reader drives
    assert!(h.state().sweep.is_none());
    h.state_mut().step(1.0);
    h.state_mut().set_running(false);
    h.run();
    // the dot dragged from where it pushes to the panel's middle, with the pointer
    let rect = h.get_by_label(PANEL_NAME).rect();
    let (a, b) = (h.state().live.plate.a, h.state().live.plate.b);
    let transform = h.state().panel_at.expect("the panel drawn");
    let to_screen = |x: f64, y: f64| transform.position_from_point(&egui_plot::PlotPoint::new(x, y));
    assert!(rect.contains(to_screen(0.5 * a, 0.5 * b)));
    let from = to_screen(0.35 * a, 0.33 * b);
    let to = to_screen(0.5 * a, 0.5 * b);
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
    assert!(
        (page.state.at_x - 0.5).abs() < 0.02 && (page.state.at_y - 0.5).abs() < 0.02,
        "dragged to the middle: {} {}",
        page.state.at_x,
        page.state.at_y
    );
    assert_eq!(
        page.live.drive.at,
        (page.state.at_x, page.state.at_y),
        "through the boxes"
    );
    assert!(!page.live.edits.is_empty() && page.handled_yet());
    h.state_mut().shaker_moved(-1.0, 9.0); // off the panel: held in from the edges
    assert_eq!((h.state().state.at_x, h.state().state.at_y), (EDGE, 1.0 - EDGE));
    let t = h.state().live.t;
    let s = AcousticsState {
        thickness: 4.0,
        ..state(h.state())
    };
    h.state_mut().field("thickness", s); // thicker, as it runs: the run carries on
    assert!((h.state().live.panel.thickness - 0.004).abs() < 1e-12 && h.state().live.t == t);
    let s = AcousticsState {
        kind: Kind::Sound,
        ..state(h.state())
    };
    h.state_mut().field("kind", s);
    assert_eq!(h.state().live.drive.kind, Kind::Sound);
    h.run();
    assert!(
        h.get_by_label("Shaker at x").accesskit_node().is_disabled()
            && !h.get_by_label("Sound's angle").accesskit_node().is_disabled(),
        "under sound: the angle on, the shaker's point off"
    );
    h.state_mut().set_tab(TAB_TRANSMISSION);
    h.state_mut().step(LANDS);
    h.run();
    assert!(shown(&h, "TL ="), "a transmission loss landed");
}

#[test]
fn a_sweep_steps_through_the_bands() {
    let mut h = harness();
    let i = trial(h.state(), "A shaker on a steel panel");
    h.state_mut().load_trial(i);
    let bands = sweep();
    assert!(h.state().sweep.is_some() && (h.state().state.freq - bands[0]).abs() < 0.05);
    h.state_mut().step(3.0 * LANDS);
    let page = h.state();
    let landed: Vec<f64> = page.live.recorder.points.iter().map(|p| p.freq_hz).collect();
    assert!(landed.len() >= 2 && page.state.freq > bands[1] - 0.05, "{landed:?}");
    for (f, band) in landed.iter().zip(&bands) {
        assert!((f - (band * 10.0).round() / 10.0).abs() < 1e-9, "{landed:?}");
    }
    let s = AcousticsState {
        freq: 2000.0,
        ..state(h.state())
    };
    h.state_mut().field("freq", s); // the reader took the frequency over: the sweep stops
    assert!(h.state().sweep.is_none() && !h.state().state.sweep);
    h.state_mut().clear_points();
    assert!(h.state().live.recorder.points.is_empty());
}

#[test]
fn the_trials_run_and_predictions_wait_for_play() {
    let mut h = harness();
    for i in 0..h.state().trials.len() {
        let t = h.state().trials[i].clone();
        h.state_mut().load_trial(i);
        let page = h.state();
        assert!(page.running && page.state.tab == t.tab, "{}", t.name);
        assert_eq!(page.live.panel, trials::panel(&state(page)), "{}", t.name);
    }
    let i = trial(h.state(), "A corner mode");
    h.state_mut().load_trial(i);
    assert!(
        !h.state().trial_box.played,
        "no prediction before the reader has played"
    );
    let s = AcousticsState {
        loss: 0.02,
        ..state(h.state())
    };
    h.state_mut().field("loss", s);
    h.state_mut().step(3.5);
    assert!(h.state().trial_box.played, "played once handled and run on");
}

#[test]
fn reset_defaults_and_a_setup_put_it_back() {
    let mut h = harness();
    let i = trial(h.state(), "A corner mode");
    h.state_mut().load_trial(i);
    h.state_mut().step(LANDS);
    assert!(!h.state().live.recorder.points.is_empty());
    h.state_mut().reset();
    let page = h.state();
    assert!(page.live.t == 0.0 && !page.running && page.field.is_none());
    assert!(!page.live.recorder.points.is_empty(), "the points kept");
    let setup = AcousticsState {
        kind: Kind::Sound,
        angle: 30.0,
        material: "Glass".into(),
        tab: TAB_TRANSMISSION,
        ..AcousticsState::default()
    };
    h.state_mut().load_setup(&setup);
    h.run();
    let s = state(h.state());
    assert_eq!(
        (s.kind, s.angle, s.material.as_str(), s.tab),
        (Kind::Sound, 30.0, "Glass", TAB_TRANSMISSION)
    );
    assert!(!h.state().running, "a setup waits at rest");
    h.state_mut().set_tab(TAB_SEA);
    h.state_mut().defaults();
    assert_eq!(
        state(h.state()),
        AcousticsState {
            tab: TAB_SEA,
            ..AcousticsState::default()
        },
        "Defaults: the page as it opened, on its tab"
    );
}

//! Signals & spectra, ported: run headless, as `tests/test_signals_page.py` runs the Python page. Its controls are
//! found through AccessKit, as a screen reader finds them; a strike and a grip are pressed with the pointer on the
//! drawn body; blocks joining the average, aliasing and the filter, the spectrogram, predictions after play, Defaults
//! and a practice setup are driven through the page.

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::drawn::{BodyView, REST_X};
use vib_app::look;
use vib_app::page::Page;
use vib_app::signals_page::{Changed, SignalsPage, TABS};
use vib_models::practice::Draw;
use vib_models::signals_views::{self as view, SignalsState, TAB_SENSORS, TAB_SPECTROGRAM};

const BODY: &str = "The body on its spring and damper, an accelerometer on it";

fn harness() -> Harness<'static, SignalsPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut SignalsPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        SignalsPage::new(),
    );
    h.run();
    h
}

fn trial(page: &SignalsPage, name: &str) -> usize {
    page.names
        .iter()
        .position(|t| t == name)
        .unwrap_or_else(|| panic!("no trial {name}"))
}

/// The drawn body's point `at` (view units) on the screen.
fn on_body(h: &Harness<'static, SignalsPage>, at: (f64, f64)) -> egui::Pos2 {
    BodyView::screen(h.get_by_label(BODY).rect(), at)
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
    let mut h = harness();
    for name in [
        "Mass m",
        "Stiffness k",
        "Damping c",
        "Shaker",
        "f₁",
        "Force F₁",
        "f₂",
        "Force F₂",
        "Hammer",
        "Tip T",
        "Hit",
        "At each block's start",
        "Sample rate fₛ",
        "Anti-alias filter",
        "Block N",
        "Window",
        "Overlap",
        "Averages",
        "Noise RMS",
        "Channel",
        "Trial",
        "Playback speed",
        BODY,
        "The forces on the body",
        "Close up: the last 64 samples",
        "Spectrum as",
        "Acceleration against Time",
        "Amplitude against Frequency",
        "Level against Offset from the tone",
        "w against Sample / N",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    assert!(h.query_by_label("Sweep time").is_none(), "only a chirp has one");
    assert!(h.query_by_label("RMS").is_none(), "only a random force has one");
    let page = h.state();
    assert!(!page.running && page.live.t == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    h.state_mut().set_tab(TAB_SENSORS);
    h.run();
    for name in [
        "Its mass mₛ",
        "Its fₙ",
        "Its damping ζ",
        "Reading / truth against f / fₙ",
    ] {
        h.get_by_label(name);
    }
    h.check_accessibility();
}

#[test]
fn each_shaker_shows_its_own_boxes() {
    let mut h = harness();
    h.state_mut().state.drive = vib_models::live_signals::Drive::Chirp;
    h.run();
    h.get_by_label("From f₁");
    h.get_by_label("To f₂");
    h.get_by_label("Sweep time");
    assert!(h.query_by_label("Force F₂").is_none());
    h.state_mut().state.drive = vib_models::live_signals::Drive::Noise;
    h.run();
    h.get_by_label("RMS");
    assert!(h.query_by_label("Force F₁").is_none());
}

#[test]
fn blocks_join_the_average_and_the_spectrum_reads_the_tones() {
    let mut h = harness();
    let i = trial(h.state(), "A tone between lines");
    h.state_mut().load_trial(i);
    assert!(h.state().running, "the trial starts it");
    h.state_mut().step(2.5);
    h.run();
    let page = h.state();
    assert!(page.live.blocks >= 2, "{} blocks", page.live.blocks);
    let sv = view::spectrum_view(&page.live, &page.state);
    assert!(!sv.spectrum.x.is_empty(), "the average drawn");
    assert_eq!(sv.tones.x.len(), 2, "both tones' truths marked");
    h.get_by_label("the analyzer's average");
    h.get_by_label("the true tones");
}

#[test]
fn a_press_on_the_mass_strikes_it_and_sets_it_going() {
    let mut h = harness();
    let at = on_body(&h, (REST_X, 0.0));
    h.hover_at(at);
    h.run();
    h.drag_at(at); // pressed and let go where it was: a click
    h.run();
    h.drop_at(at);
    h.run();
    let page = h.state();
    assert_eq!(page.live.blows.len(), 1, "one blow");
    assert!(page.running, "a blow sets it going");
    assert!(page.handled_yet());
    h.get_by_label("Hit").click();
    h.run();
    assert_eq!(h.state().live.blows.len(), 2, "Hit strikes it too");
}

#[test]
fn a_grip_changes_the_body_as_it_runs() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().step(0.5);
    h.run();
    let before = h.state().state.stiffness;
    let spot = h.state().body.grip_spot("stiffness");
    let (from, to) = (on_body(&h, spot), on_body(&h, (spot.0, spot.1 + 0.2)));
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
    assert!(page.state.stiffness > 1.5 * before, "stiffer: {}", page.state.stiffness);
    assert_eq!(page.live.body.stiffness, page.state.stiffness, "the run has it");
    assert!(page.live.blows.is_empty(), "a grip doesn't strike it");
    assert!(page.live.t > 0.0, "the run carries on");
}

#[test]
fn a_box_changes_the_run_and_predictions_come_after_play() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().state.mass = 2.0;
    h.state_mut().changed(Changed::Body);
    assert!(h.state().handled_yet());
    assert_eq!(h.state().live.body.mass, 2.0);
    assert!(!h.state().trial_box.played);
    h.state_mut().step(2.5);
    assert!(h.state().trial_box.played, "played once it's run 2 s past the change");
}

#[test]
fn without_the_filter_a_tone_past_nyquist_aliases() {
    let mut h = harness();
    let i = trial(h.state(), "Aliasing");
    h.state_mut().load_trial(i);
    let t = h.state().trials[i];
    assert!(t.f1 > t.fs / 2.0 || t.f2 > t.fs / 2.0, "a tone past Nyquist");
    h.state_mut().step(2.5);
    h.run();
    let page = h.state();
    let sv = view::spectrum_view(&page.live, &page.state);
    assert!(sv.band.is_none() == !page.state.filtered);
    assert!(h.get_all_by_label_contains("Nyquist").count() > 0);
}

#[test]
fn the_spectrogram_fills_as_blocks_land() {
    let mut h = harness();
    let i = trial(h.state(), "A chirp's spectrogram");
    h.state_mut().load_trial(i);
    h.state_mut().set_tab(TAB_SPECTROGRAM);
    h.run();
    h.get_by_label_contains("Each block lands here");
    h.state_mut().step(3.0);
    h.run();
    h.get_by_label("Frequency against Time");
    assert!(h.get_all_by_label_contains("blocks of").count() > 0);
}

#[test]
fn defaults_put_it_back_at_rest() {
    let mut h = harness();
    let i = trial(h.state(), "A heavy accelerometer");
    h.state_mut().load_trial(i);
    h.state_mut().step(1.0);
    h.state_mut().set_tab(TAB_SENSORS);
    h.state_mut().defaults();
    h.run();
    let page = h.state();
    assert_eq!(
        page.state,
        SignalsState {
            tab: TAB_SENSORS,
            ..SignalsState::default()
        },
        "as it opened, the tab kept"
    );
    assert_eq!(page.live.t, 0.0);
    assert!(!page.running, "at rest, waiting for Start");
}

#[test]
fn a_practice_design_meets_its_goal_on_the_page() {
    let mut h = harness();
    let problem = vib_models::signals_problems::PROBLEMS
        .iter()
        .find(|p| p.key == "acquisition-spec")
        .unwrap();
    let q = (problem.make)(&mut Fixed(1));
    let (goal, design, setup) = (q.goal.unwrap(), q.design.unwrap(), q.setup.unwrap());
    let state = |h: &Harness<'static, SignalsPage>| {
        *h.state()
            .practice_state()
            .unwrap()
            .downcast_ref::<SignalsState>()
            .unwrap()
    };
    h.state_mut().load_setup(&setup);
    h.run_steps(2);
    assert!(!goal(&state(&h)).iter().all(|r| r.met), "its setup doesn't meet it");
    h.state_mut().load_setup(&design);
    h.run_steps(2);
    assert!(goal(&state(&h)).iter().all(|r| r.met), "its design does");
}

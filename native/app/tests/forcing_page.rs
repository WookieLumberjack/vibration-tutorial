//! Forcing an oscillator, ported: run headless, as `tests/test_forcing_page.py` runs the Python page. Its controls
//! are found through AccessKit, as a screen reader finds them; a pluck and a grip are dragged with the pointer on the
//! drawn mass; a hit, a push let go, a pulse landing on the spectrum, a wave's harmonics, the convolution, the
//! predictions after play, Defaults and a practice setup are driven through the page.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::forcing_page::{ForcingPage, TABS};
use vib_app::look;
use vib_app::page::Page;
use vib_app::trials::Run;
use vib_models::forcing_trials::{ForcingTrial, TAB_HARM, TAB_PULSE};
use vib_models::periodic::Wave;
use vib_models::transient::PulseKind;

fn harness() -> Harness<'static, ForcingPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut ForcingPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        ForcingPage::new(),
    );
    h.run();
    h
}

fn trial(page: &ForcingPage, name: &str) -> usize {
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
        "Damping c",
        "Kind",
        "Force F",
        "Apply",
        "Let go",
        "Wave",
        "Height F",
        "Frequency f₀",
        "f₀ = fₙ /",
        "Switch the wave on",
        "Trial",
        "Speed",
        "The mass on its spring and damper, moving",
        "The forces on the mass",
        "Displacement x against Time",
        "Force f against Time",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    let page = h.state();
    assert!(!page.running && page.live.t == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert!(h.query_by_label("Length T").is_none(), "a step has no length");
    assert!(h.query_by_label("Duty d").is_none(), "only pulses have a duty");
    h.state_mut().state.kind = PulseKind::Ramp;
    h.state_mut().state.wave = Wave::Pulses;
    h.run();
    h.get_by_label("Rise time T");
    h.get_by_label("Duty d");
    h.state_mut().state.kind = PulseKind::Impulse;
    h.state_mut().state.wave = Wave::Impulses;
    h.run();
    h.get_by_label("Impulse I");
    h.get_by_label("Each blow I");
    for (tab, names) in [
        (
            TAB_PULSE,
            &["Clear points", "Show the theory", "Peak / static against T / Tₙ"][..],
        ),
        (
            TAB_HARM,
            &[
                "Harmonics shown",
                "Force's harmonics against Frequency",
                "Response's harmonics against Frequency",
            ][..],
        ),
    ] {
        h.state_mut().set_tab(tab);
        h.run();
        for name in names {
            h.get_by_label(name);
        }
    }
}

#[test]
fn apply_fires_the_force_and_sets_it_going() {
    let mut h = harness();
    h.get_by_label("Apply").click();
    h.run();
    let page = h.state_mut();
    assert!(page.running, "Apply starts the run");
    assert!(page.live.holding(), "a step is held");
    page.run_for(0.157);
    // the step's overshoot: 85 % past the static 2.5 mm at t_p = π/ω_d
    assert!((page.live.x() - 4.64e-3).abs() < 0.05e-3, "{}", page.live.x());
    page.let_go_force();
    assert!(!page.live.holding());
    page.run_for(4.0);
    assert!(page.live.x().abs() < 1e-3, "rung down about zero");
}

#[test]
fn a_hit_shows_on_the_force_plot_and_rings() {
    let mut page = ForcingPage::new();
    let i = trial(&page, "A blow");
    page.load_trial(i);
    assert!(page.running);
    assert_eq!(page.live.hits.len(), 1, "the blow's mark");
    page.run_for(0.08);
    assert!(page.live.x() > 0.0, "it moves off");
    assert!(page.peaks.is_empty(), "a hit is no pulse for the spectrum");
}

#[test]
fn a_pulse_from_rest_lands_on_the_spectrum_and_reset_keeps_it() {
    let mut page = ForcingPage::new();
    let i = trial(&page, "A pulse half a period long");
    page.load_trial(i);
    page.run_for(2.0);
    assert_eq!(page.peaks.len(), 1, "landed a period after its end");
    let p = &page.peaks[0];
    assert_eq!(p.kind, PulseKind::Rectangle);
    assert!(p.ratio > 0.4 && p.ratio < 0.6, "T/Tₙ {}", p.ratio);
    page.reset();
    assert_eq!(page.peaks.len(), 1, "Reset keeps the points");
    page.apply_force();
    page.run_for(2.0);
    assert_eq!(page.peaks.len(), 2);
    let i = trial(&page, "A slow ramp");
    page.load_trial(i);
    assert!(page.peaks.is_empty(), "a trial starts the spectrum afresh");
}

#[test]
fn the_wave_builds_its_harmonics_from_the_steady_run() {
    let mut page = ForcingPage::new();
    let i = trial(&page, "A square wave at a third");
    page.load_trial(i);
    assert!(
        page.wave_on && page.live.wave.is_some(),
        "the trial switches the wave on"
    );
    let fn_hz = page.state.oscillator().natural_hz();
    assert!(
        (page.state.freq_hz - (fn_hz / 3.0 * 1e4).round() / 1e4).abs() < 1e-9,
        "tuned: f₀ = fₙ/3 shown"
    );
    page.run_for(12.0);
    let h = page.harmonics.as_ref().expect("measured once steady");
    assert!(h.steady, "steady by now");
    // a square wave's third harmonic sits on fₙ: the response's line there is the largest
    let biggest = (1..h.response.len())
        .max_by(|a, b| h.response[*a].norm().total_cmp(&h.response[*b].norm()))
        .unwrap();
    assert_eq!(biggest, 3);
    page.set_wave(false);
    assert!(page.live.wave.is_none() && page.harmonics.is_none());
}

#[test]
fn a_pluck_holds_the_mass_and_letting_go_sets_it_ringing() {
    let mut h = harness();
    let rect = h.get_by_label("The mass on its spring and damper, moving").rect();
    let (cx, cy) = (vib_app::drawn::REST_X, 0.0);
    let at = |p: (f64, f64)| vib_app::drawn::BodyView::screen(rect, p);
    let (from, to) = (at((cx, cy)), at((cx + 0.15, cy)));
    h.hover_at(from);
    h.run();
    h.drag_at(from);
    h.run();
    for k in 1..=4 {
        h.hover_at(from + (to - from) * (k as f32 / 4.0));
        h.run();
    }
    let held = h.state().live.held_at.expect("held under the hand");
    assert!(held > 0.0, "pulled right: {held}");
    h.drop_at(to);
    h.run();
    let page = h.state_mut();
    assert!(page.live.held_at.is_none() && page.running, "a pluck sets it going");
    page.run_for(0.05);
    assert!(page.live.x() < held, "it springs back");
}

#[test]
fn the_spring_grip_stiffens_it_as_it_runs() {
    let mut h = harness();
    h.state_mut().load_trial(1); // a step, held
    h.state_mut().run_for(0.5);
    h.run();
    let before = h.state().state.stiffness;
    let spot = h.state().body.grip_spot("stiffness");
    let rect = h.get_by_label("The mass on its spring and damper, moving").rect();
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
    assert_eq!(page.live.osc.stiffness(), page.state.stiffness, "the live mass follows");
    assert!(!page.live.edits.is_empty(), "the change is marked");
}

#[test]
fn predictions_come_after_play() {
    let mut page = ForcingPage::new();
    let step = trial(&page, "A step");
    assert!(!page.trial_box.asks(step), "not before the reader has handled it");
    assert_eq!(page.trial_box.pick(step), Some(Run::Trial(step)));
    page.apply_trial(&page.trials[step].clone());
    page.state.damping = 4.0;
    page.step(0.0);
    page.apply_force();
    page.step(2.5);
    assert!(page.trial_box.played);
    match page.trial_box.pick(step) {
        Some(Run::StartPlacing(start, span)) => assert!(span.0 < start && start < span.1),
        other => panic!("a placement asked on the displacement's plot: {other:?}"),
    }
}

#[test]
fn the_convolution_tab_draws_the_integral_paused_at_the_scrub() {
    let mut h = harness();
    let i = trial(h.state(), "Watch the convolution build");
    h.state_mut().load_trial(i);
    h.state_mut().run_for(0.3);
    h.state_mut().set_running(false);
    h.state_mut().scrub = Some(0.2);
    h.run();
    h.get_by_label("f(τ), and h(t − τ) scaled against τ");
    h.get_by_label("f(τ) h(t − τ) against τ");
}

#[test]
fn defaults_put_it_back_as_it_opened() {
    let mut page = ForcingPage::new();
    let opened = page.state.clone();
    page.load_trial(6);
    page.run_for(1.0);
    page.defaults();
    let mut want = opened;
    want.tab = page.state.tab;
    assert_eq!(page.state, want);
    assert!(!page.running && page.live.t == 0.0 && !page.wave_on);
}

#[test]
fn a_practice_setup_loads_as_its_state() {
    let mut page = ForcingPage::new();
    let setup = ForcingTrial {
        kind: PulseKind::HalfSine,
        duration: 0.05,
        stiffness: 900.0,
        ..ForcingTrial::default()
    };
    page.load_setup(&setup);
    let state = page.practice_state().unwrap().downcast_ref::<ForcingTrial>().unwrap();
    assert_eq!(state, &setup);
    assert_eq!(page.live.osc.stiffness(), 900.0);
}

#[test]
fn every_glyph_has_a_font_on_every_tab() {
    let mut h = harness();
    h.state_mut().load_trial(6);
    h.state_mut().run_for(6.0);
    h.state_mut().apply_force();
    h.state_mut().run_for(1.0);
    for (i, _) in TABS.iter().enumerate() {
        h.state_mut().set_tab(i);
        h.state_mut().state.theory = true;
        h.run();
    }
    h.check_accessibility();
}

#[test]
fn every_trials_and_tips_text_has_its_glyphs() {
    let data: serde_json::Value = serde_json::from_str(include_str!("../../data/forcing_page.json")).unwrap();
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
    assert!(texts.len() > 50);
    let mut h = Harness::builder().with_size([400.0, 20000.0]).build_ui(move |ui| {
        look::install_fonts(ui.ctx());
        for t in &texts {
            vib_app::rich::label(ui, t, false);
        }
    });
    h.run();
}

//! Vibration isolation, ported: run headless, as `tests/test_isolation_page.py` runs the Python page. Its controls
//! are found through AccessKit, as a screen reader finds them; a pull and a grip are dragged with the pointer on the
//! drawn machine; a dwell landing T both ways, a run up, a challenge met, Defaults and a practice setup are driven
//! through the page.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::isolation_page::{IsolationPage, TABS};
use vib_app::look;
use vib_app::page::Page;
use vib_models::isolation::Mount;
use vib_models::isolation_trials::{IsolationTrial, Start, TAB_CHART};
use vib_models::live_isolation::Shaking;

fn harness() -> Harness<'static, IsolationPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut IsolationPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        IsolationPage::new(),
    );
    h.run();
    h
}

fn trial(page: &IsolationPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name == name)
        .unwrap_or_else(|| panic!("no trial {name}"))
}

/// Drag on the drawn machine from `a` to `b` (view units), in steps, and let go.
fn drag(h: &mut Harness<'static, IsolationPage>, a: (f64, f64), b: (f64, f64)) {
    let rect = h.get_by_label("The machine on its mounts, moving").rect();
    let view = &h.state().view;
    let at = |p: (f64, f64)| view.screen(rect, p);
    let (from, to) = (at(a), at(b));
    let steps: Vec<_> = (1..=6)
        .map(|k| at((a.0 + k as f64 / 6.0 * (b.0 - a.0), a.1 + k as f64 / 6.0 * (b.1 - a.1))))
        .collect();
    h.hover_at(from);
    h.run();
    h.drag_at(from);
    h.run();
    for p in steps {
        h.hover_at(p);
        h.run();
    }
    h.drop_at(to);
    h.run();
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let h = harness();
    for name in [
        "Mass M",
        "Speed",
        "Unbalance mₑe",
        "Inertia block",
        "Run up/down in",
        "Run up",
        "Run down",
        "What shakes",
        "Static sag δ",
        "Damping ζ",
        "Trial",
        "Playback speed",
        "The machine on its mounts, moving",
        "The forces on the machine",
        "Displacement against Time",
        "Force against Time",
        "Sweep",
        "Clear points",
        "Show the theory",
        "Transmissibility T against Frequency / fₙ",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    assert_eq!(
        h.get_all_by_label("Challenge").count(),
        2,
        "its heading and its combo, as the Python's group box"
    );
    let page = h.state();
    assert!(!page.running && page.live.t == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert_eq!(page.challenge.problems.len(), 3, "its three specs");
    assert!(
        h.query_by_label("Damper's spring N").is_none(),
        "only a relaxation mount has one"
    );
    assert!(page.readout().starts_with("Stopped."));
}

#[test]
fn each_mount_shows_its_own_boxes() {
    let mut h = harness();
    for (mount, ratio, stage) in [
        (Mount::Relaxation, true, false),
        (Mount::TwoStage, false, true),
        (Mount::Viscous, false, false),
    ] {
        h.state_mut().state.mount = mount;
        h.run();
        assert_eq!(h.query_by_label("Damper's spring N").is_some(), ratio, "{mount:?}");
        assert_eq!(h.query_by_label("Intermediate mass").is_some(), stage, "{mount:?}");
    }
    h.state_mut().set_tab(TAB_CHART);
    h.run();
    h.get_by_label("Isolation wanted");
    h.get_by_label("Use that sag");
    h.get_by_label("Static deflection against Speed");
}

#[test]
fn a_dwell_lands_the_transmissibility_both_ways() {
    for shaking in [Shaking::Machine, Shaking::Floor] {
        let mut page = IsolationPage::new();
        page.apply_trial(&IsolationTrial {
            shaking,
            start: Some(Start::Run),
            ..IsolationTrial::default()
        });
        assert!(page.running, "a trial sets it going");
        page.run_for(10.0);
        let iso = page.state.isolator();
        let points = &page.recorder.points;
        assert_eq!(points.len(), 1, "{shaking:?}: one steady speed, one point");
        let measured = points[0].response.norm();
        let theory = iso.transmissibility(&[iso.speed_hz()])[0];
        assert!(
            (measured / theory - 1.0).abs() < 0.01,
            "{shaking:?}: {measured} against {theory}"
        );
        assert_eq!(points[0].key.1, shaking);
        assert!(page.readout().contains("%"), "a steady note: {}", page.readout());
    }
}

#[test]
fn a_run_up_lights_its_button_until_it_reaches_the_speed() {
    let mut page = IsolationPage::new();
    let i = trial(&page, "Running up through resonance");
    page.load_trial(i);
    assert!(page.run_up && page.live.ramping());
    page.run_for(0.5 * page.state.ramp);
    assert!(page.clock(None).ends_with('▲'), "{}", page.clock(None));
    assert!(page.readout().starts_with("Running up"));
    page.run_for(page.state.ramp);
    assert!(
        !page.run_up && !page.live.ramping(),
        "the ramp has ended: its button goes out"
    );
    assert!((60.0 * page.live.speed_hz() - page.state.rpm).abs() < 1e-6);
    // Run down from there: to a stop, the sweep and Run up off
    page.ramp(false, true);
    assert!(page.run_down && !page.run_up);
    page.run_for(page.state.ramp + 0.5);
    assert_eq!(page.live.speed_hz(), 0.0);
}

#[test]
fn a_pull_holds_the_machine_and_letting_go_sets_it_ringing() {
    let mut h = harness();
    let (cx, cy) = h.state().view.machine_centre();
    let rect = h.get_by_label("The machine on its mounts, moving").rect();
    let at = |p: (f64, f64), h: &Harness<'static, IsolationPage>| h.state().view.screen(rect, p);
    let (from, to) = (at((cx, cy), &h), at((cx, cy - 0.15), &h));
    h.hover_at(from);
    h.run();
    h.drag_at(from);
    h.run();
    for k in 1..=4 {
        h.hover_at(from + (to - from) * (k as f32 / 4.0));
        h.run();
    }
    let held = h.state().live.held_at.expect("held under the hand");
    assert!(held < 0.0, "pulled down: {held}");
    assert!(
        h.state().readout().starts_with("Held at x = -"),
        "{}",
        h.state().readout()
    );
    h.drop_at(to);
    h.run();
    let page = h.state_mut();
    assert!(page.live.held_at.is_none() && page.running, "a pluck sets it going");
    page.run_for(0.05);
    assert!(page.live.x() > held, "it springs back up");
}

#[test]
fn the_spring_grip_softens_the_mounts_as_it_runs() {
    let mut h = harness();
    h.state_mut().load_trial(0); // soft mounts, running
    h.state_mut().run_for(1.0);
    h.run();
    let before = h.state().state.deflection_mm;
    let spot = h.state().view.grip_spot("deflection_mm");
    drag(&mut h, spot, (spot.0, spot.1 - 0.2));
    let page = h.state();
    assert!(
        page.state.deflection_mm > before,
        "down: it sags more ({} mm)",
        page.state.deflection_mm
    );
    assert_eq!(
        page.live.iso.deflection,
        1e-3 * page.state.deflection_mm,
        "the live machine follows"
    );
    assert!(page.running, "the run carries on through it");
    assert!(!page.live.edits.is_empty(), "the change is marked");
}

#[test]
fn a_challenge_met_on_the_page_counts_as_solved() {
    let mut h = harness();
    let setup = h
        .state_mut()
        .challenge
        .pick("isolate-spec", Some(3))
        .expect("a spec's setup");
    h.state_mut().apply_trial(&setup);
    h.run();
    h.get_by_label_contains("Not yet");
    assert!(h.state_mut().take_solved().is_none());
    let design = h.state().challenge.question.as_ref().unwrap().design.clone().unwrap();
    h.state_mut().apply_trial(&design);
    h.run();
    h.get_by_label_contains("It meets the spec");
    assert_eq!(h.state_mut().take_solved().as_deref(), Some("isolate-spec"));
    assert!(h.state_mut().take_solved().is_none(), "counted once");
    h.state_mut().defaults();
    h.run();
    assert!(h.state().challenge.picked.is_none(), "Defaults clears it");
}

#[test]
fn use_that_sag_meets_the_target() {
    let mut page = IsolationPage::new();
    page.state.target = 95.0;
    page.use_design();
    let iso = page.state.isolator();
    let t = iso.transmissibility(&[iso.speed_hz()])[0];
    // undamped mounts would meet it exactly; these have ζ = 0.05, and the sag is rounded to 0.01 mm
    assert!((1.0 - t - 0.95).abs() < 0.01, "isolation {}", 1.0 - t);
}

#[test]
fn defaults_put_it_back_as_it_opened() {
    let mut page = IsolationPage::new();
    let opened = page.state.clone();
    page.load_trial(5);
    page.run_for(1.0);
    page.defaults();
    assert_eq!(page.state, opened);
    assert!(!page.running && page.live.t == 0.0);
}

#[test]
fn a_practice_setup_loads_as_its_state() {
    let mut page = IsolationPage::new();
    let setup = IsolationTrial {
        mount: Mount::TwoStage,
        deflection_mm: 2.0,
        ..IsolationTrial::default()
    };
    page.load_setup(&setup);
    let state = page.practice_state().unwrap().downcast_ref::<IsolationTrial>().unwrap();
    assert_eq!(state, &setup);
    assert_eq!(page.live.iso.mount, Mount::TwoStage);
}

#[test]
fn every_glyph_has_a_font_on_every_tab() {
    let mut h = harness();
    h.state_mut().load_trial(0);
    h.state_mut().run_for(6.0);
    for (i, _) in TABS.iter().enumerate() {
        h.state_mut().set_tab(i);
        h.state_mut().state.theory = true;
        h.run();
    }
    h.check_accessibility();
}

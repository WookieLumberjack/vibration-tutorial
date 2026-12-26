//! Rotor measurements, ported: run headless, as `tests/test_rotor_measurements_page.py` runs the Python page. Its
//! controls are found through AccessKit, as a screen reader finds them; a run through and its fits, every tab and
//! method drawn, the sensors, a pole picked, kept fits and MACs, the swept fit's thread, an incompatible rotor, the
//! rotor handed over, Defaults and a practice setup are driven through the page.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::look;
use vib_app::measurements_page::{END_NAME, MeasurementsPage, TABS};
use vib_app::page::Page;
use vib_models::live_measurement::Stage;
use vib_models::rotor_builder_trials as builder_trials;
use vib_models::rotor_fits::Method;
use vib_models::rotor_measurements_trials::{MeasureState, System, TAB_FIT, TAB_MAC};

fn harness() -> Harness<'static, MeasurementsPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut MeasurementsPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        MeasurementsPage::new(),
    );
    h.run();
    h
}

fn trial(page: &MeasurementsPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name == name)
        .unwrap_or_else(|| panic!("no trial {name}"))
}

/// Trial `name` loaded and run through to its end, the swept fit's thread waited for.
fn run_trial(h: &mut Harness<'static, MeasurementsPage>, name: &str) {
    let i = trial(h.state(), name);
    h.state_mut().load_trial(i);
    assert!(h.state().running, "a trial starts its run");
    h.state_mut().run_through();
    h.state_mut().settle();
    h.run();
}

#[test]
fn every_control_is_named_and_it_opens_on_a_single_mode_at_rest() {
    let mut h = harness();
    assert_eq!(h.state().state.system, System::Single);
    assert!(!h.state().running, "it waits for Start");
    for name in [
        "Measure",
        "Natural freq.",
        "Damping",
        "Drive",
        "Run-up",
        "Coast-down",
        "Noise",
        "Playback speed",
        "Tracker",
        "Legs",
        END_NAME,
        "The whirl shape along the shaft",
        "Polar plot of the checked sensors' 1X vectors",
    ] {
        h.get_by_label(name);
    }
    h.get_by_label("Reset");
    // a single mode has no probes' layout, shaft or MAC tab
    assert!(h.query_by_label("Probes").is_none());
    assert!(h.query_by_label("Bow").is_none());
    assert!(h.query_by_label(TABS[TAB_MAC]).is_none());
    h.state_mut().state.system = System::Rotor;
    h.state_mut().reset_run();
    h.run();
    for name in [
        "Probes",
        "From bearing",
        "Top speed",
        "Bow",
        "Bow at",
        "Runout",
        "Scratch",
        TABS[TAB_MAC],
    ] {
        h.get_by_label(name);
    }
}

#[test]
fn a_run_goes_up_and_down_and_its_fits_find_the_critical() {
    let mut h = harness();
    run_trial(&mut h, "One mode, run up quickly");
    let page = h.state();
    let run = page.live.as_ref().expect("a run");
    assert!(run.finished());
    let stages: Vec<_> = run.legs.iter().map(|g| g.stage).collect();
    assert!(
        stages.contains(&Stage::Up) && stages.contains(&Stage::Down),
        "up and down: {stages:?}"
    );
    assert!(!page.running, "done, it rests");
    for method in [
        Method::HalfPower,
        Method::PhaseSlope,
        Method::Circle,
        Method::Lsrf,
        Method::Lscf,
    ] {
        h.state_mut().state.method = method;
        h.state_mut().state.tab = TAB_FIT;
        h.run();
        let fv = h.state_mut().current_fit().expect("a fit");
        // the legs' mean: a fast run-up peaks late, its coast-down early
        let found = fv.rows.iter().find(|r| r.leg == "Mean" && r.rpm.is_finite());
        let r = found.unwrap_or_else(|| panic!("{method:?} finds the critical"));
        // LSCF and LSRF scatter on a run this fast, the Python's as much: in the run's range is all they promise
        let reach = if matches!(method, Method::Lscf | Method::Lsrf) {
            1000.0
        } else {
            300.0
        };
        assert!((r.rpm - 3000.0).abs() < reach, "{method:?}: {} rpm", r.rpm);
    }
    // the method's own plot: phase slope's lag, the circle fit's polar
    h.state_mut().state.method = Method::Circle;
    h.run();
    h.get_by_label("The circle fit's polar plot");
}

#[test]
fn the_swept_fit_runs_off_the_frame_and_reports_its_steps() {
    let mut h = harness();
    run_trial(&mut h, "A fast run-up");
    h.state_mut().state.method = Method::Swept;
    h.state_mut().state.tab = TAB_FIT;
    h.run_steps(2); // asked of its thread, which repaints as it reports
    h.state_mut().settle();
    h.run();
    let fv = h.state_mut().current_fit().expect("the swept fit");
    assert!(fv.note.contains("The model misses the vectors by"), "{}", fv.note);
    assert!(h.state().step_text.is_empty(), "done: no step shown");
}

#[test]
fn sensors_check_and_a_probe_clicked_is_shown() {
    let mut h = harness();
    run_trial(&mut h, "Vertical and horizontal probes");
    let checked = h.state().state.checked.clone();
    assert!(!checked.is_empty());
    // never none: the last one stays
    for k in checked.clone() {
        h.state_mut().toggle_sensor(k);
    }
    assert_eq!(h.state().state.checked.len(), 1);
    // a probe not checked, clicked on the end view: checked and shown
    let run = h.state().live.as_ref().unwrap();
    let b = vib_models::rotor_measurements_views::shown_bearing(run, &h.state().state);
    let probes: Vec<usize> = vib_models::rotor_measurements_views::bearing_sensors(run, b)
        .into_iter()
        .filter(|k| run.sensors[*k].kind == vib_models::rotor_measurements::Kind::Probe)
        .collect();
    let other = (0..probes.len())
        .find(|i| !h.state().state.checked.contains(&probes[*i]))
        .unwrap();
    h.state_mut().click_probe(other);
    assert!(h.state().state.checked.contains(&probes[other]));
    assert_eq!(h.state().state.sensor, probes[other]);
}

#[test]
fn a_pole_picked_changes_the_fit_and_clear_picks_drops_it() {
    let mut h = harness();
    run_trial(&mut h, "One mode, run up quickly");
    h.state_mut().state.method = Method::Lscf;
    let fv = h.state_mut().current_fit().unwrap();
    let pole = fv.stabilization.iter().find(|p| !p.used).expect("a pole the fit left");
    h.state_mut().toggle_pick(pole.key());
    let picked = h.state_mut().current_fit().unwrap();
    assert!(
        picked.stabilization.iter().any(|p| p.key() == pole.key() && p.used),
        "a pick is used"
    );
    h.state_mut().toggle_pick(pole.key());
    assert!(h.state().picks.is_empty());
    // a field the fit is chosen by drops them
    h.state_mut().toggle_pick(pole.key());
    h.state_mut().state.tab = TAB_FIT;
    h.run();
    h.get_by_label("Clear picks").click();
    h.run();
    assert!(h.state().picks.is_empty());
}

#[test]
fn fits_and_macs_are_kept_through_new_runs() {
    let mut h = harness();
    run_trial(&mut h, "A fast run-up");
    h.state_mut().current_fit();
    h.state_mut().keep_fit();
    assert_eq!(h.state().kept.len(), 1);
    assert!(h.state().kept[0].label.contains('1'), "{}", h.state().kept[0].label);
    run_trial(&mut h, "Vertical and horizontal probes");
    assert_eq!(h.state().kept.len(), 1, "kept through a new run");
    h.state_mut().state.tab = TAB_MAC;
    h.run();
    h.state_mut().keep_mac();
    assert_eq!(h.state().kept_mac.len(), 1);
    h.state_mut().keep_mac(); // the same layout replaced
    assert_eq!(h.state().kept_mac.len(), 1);
    h.get_by_label("Keep this MAC");
    h.get_by_label("MAC against Speed");
}

#[test]
fn a_rotor_that_cant_be_measured_offers_one_that_can() {
    let mut h = harness();
    h.state_mut().state.system = System::Rotor;
    h.state_mut().follow_rotor(&builder_trials::free(), 3600.0);
    h.run();
    assert!(h.state().live.is_none(), "no bearings: no run");
    h.get_by_label("Load a rotor that can be measured").click();
    h.run();
    assert!(h.state().live.is_some());
    let (r, t) = h.state().rotor().map(|(r, t)| (r.clone(), t)).unwrap();
    assert_eq!(
        (r, t),
        (builder_trials::opening_rotor(), 3600.0),
        "handed to the builder"
    );
}

#[test]
fn the_rotor_follows_the_builder_and_a_trial_hands_its_own_back() {
    let mut h = harness();
    let mut r = builder_trials::opening_rotor();
    r.discs[0].unbalance *= 2.0;
    h.state_mut().follow_rotor(&r, 4000.0);
    assert_eq!(h.state().top, 4000.0);
    assert_eq!(h.state().state.top_rpm, Some(4000.0));
    let i = trial(h.state(), "The pedestal moves too");
    h.state_mut().load_trial(i);
    let (back, top) = h.state().rotor().map(|(r, t)| (r.clone(), t)).unwrap();
    assert_eq!(
        Some(back),
        h.state().trials[i].rotor,
        "the trial's rotor, for the builder"
    );
    assert_eq!(top, 6000.0);
}

#[test]
fn the_builder_link_shows_the_builder() {
    let mut h = harness();
    h.state_mut().state.system = System::Rotor;
    h.state_mut().reset_run();
    h.run();
    h.get_by_label("Rotor builder").click();
    h.run();
    assert_eq!(h.state_mut().take_link(), Some("rotor_builder_page"));
}

#[test]
fn defaults_and_a_practice_setup_put_the_page_as_they_say() {
    let mut h = harness();
    let opening = h.state().state.clone();
    run_trial(&mut h, "A fast run-up");
    h.state_mut().defaults();
    assert_eq!(h.state().state.system, System::Single);
    assert_eq!(h.state().state.accel, opening.accel);
    assert!(!h.state().running);
    let setup = MeasureState {
        system: System::Single,
        fn_: 4000.0,
        zeta: 5.0,
        ..MeasureState::opening()
    };
    h.state_mut().load_setup(&setup);
    let s = h
        .state()
        .practice_state()
        .unwrap()
        .downcast_ref::<MeasureState>()
        .unwrap();
    assert_eq!((s.fn_, s.zeta), (4000.0, 5.0));
    assert!(!h.state().running, "a setup waits");
}

#[test]
fn a_live_change_starts_the_run_again_held_and_paused_it_scrubs() {
    let mut h = harness();
    let i = trial(h.state(), "One mode, run up quickly");
    h.state_mut().load_trial(i);
    h.state_mut().run_for(2.0);
    h.state_mut().set_running(false);
    assert!(h.state().scrub.is_some(), "paused: the scrub");
    h.run();
    // the run's top speed changed, as its box: the run back at slow roll, held
    let top = h.state().top;
    h.state_mut().set_top(top + 500.0);
    assert!(h.state().live.as_ref().unwrap().live.t() < 1e-9);
    assert!(!h.state().running);
    // done, Start runs it again
    h.state_mut().set_running(true);
    h.state_mut().run_through();
    h.state_mut().set_running(true);
    assert!(
        h.state().live.as_ref().unwrap().live.t() < 1e-9,
        "a finished run starts over"
    );
}

/// A frame works nothing out again (#911): the criticals' Campbell sweep and the steady curve are once a run, the
/// controls' check once a change. Each took a few hundred ms of every frame; a frame now takes a few.
#[test]
fn a_frame_solves_nothing_again() {
    use vib_models::rotor_measurements_trials::TAB_BODE;
    let mut h = harness();
    let i = trial(h.state(), "A fast run-up");
    h.state_mut().load_trial(i);
    h.state_mut().state.tab = TAB_BODE;
    for _ in 0..5 {
        h.state_mut().run_for(1.0 / 60.0);
        h.run();
    }
    let mut each = Vec::new();
    for tab in [TAB_BODE, TAB_FIT] {
        h.state_mut().state.tab = tab;
        h.run();
        for _ in 0..5 {
            let t = std::time::Instant::now();
            h.state_mut().run_for(1.0 / 60.0);
            h.run();
            each.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    each.sort_by(f64::total_cmp);
    eprintln!("frames (ms): {each:?}");
    let median = each[each.len() / 2];
    assert!(
        median < 60.0,
        "a frame takes {median:.0} ms: something is solved every frame"
    );
}

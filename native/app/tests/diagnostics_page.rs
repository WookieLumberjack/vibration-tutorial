//! Machinery diagnostics: run headless. Its
//! controls are found through AccessKit, as a screen reader finds them; a trial, a live fault, a knock, the band, a
//! run-up, a trip and a practice setup are driven through the page itself.

use crate::helpers::page_harness;
use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::diagnostics_page::{DiagnosticsPage, TABS};
use vib_app::page::Page;
use vib_models::diagnostics::BearingFault;
use vib_models::diagnostics_trials::{DiagnosticsTrial, TAB_GEAR, TAB_RUNUP, TAB_SHAFT, TRIP, VIEW_CEPSTRUM};
use vib_models::diagnostics_views as view;
use vib_models::live_machine::ShaftFault;

fn harness() -> Harness<'static, DiagnosticsPage> {
    page_harness(DiagnosticsPage::new())
}

fn trial(page: &DiagnosticsPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name == name)
        .unwrap_or_else(|| panic!("no trial {name}"))
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let h = harness();
    for name in [
        "Pinion teeth",
        "Gear fault:",
        "Bearing defect:",
        "Shaft fault:",
        "Noise",
        "To",
        "Over",
        "Run up",
        "Knock",
        "Trial",
        "The machine, turning: press the casing to knock it",
        "Accelerometer against Time",
        "Spectrum view",
        "Envelope band from",
        "Envelope band to",
        "Amplitude against Frequency",
        "Envelope against Frequency",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        assert!(h.get_all_by_label(tab).count() >= 1, "{tab}"); // Run-up: the tab and the form's header
    }
    assert_eq!(
        h.get_all_by_label("Speed").count(),
        2,
        "the machine's and the playback's"
    );
    let page = h.state();
    assert!(!page.running && page.live.t() == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert_eq!(page.state.tab, TAB_GEAR, "it opens on Gear & bearing");
    assert_eq!(page.live.live.trip, Some(TRIP));
}

#[test]
fn an_outer_race_defect_shows_in_the_envelope() {
    let mut h = harness();
    let i = trial(h.state(), "Outer race defect");
    h.state_mut().load_trial(i);
    assert!(h.state().running, "a trial starts it");
    h.state_mut().step(3.0);
    h.run();
    let page = h.state();
    let gv = view::gear_bearing(&page.live, page.state.band(), page.state.view);
    assert!(gv.ready && gv.note.contains("BPFO = 107.4 Hz"), "{}", gv.note);
    assert_eq!(gv.defect_lines.len(), 4);
    assert!(!page.live.impacts().is_empty(), "the balls strike the spall");
}

#[test]
fn the_gear_tab_is_worked_out_off_the_frame_and_lands() {
    // its spectra take about 8 ms over a full record: a view the reader's change made stale is waited for, shown
    // on that frame; the refresh as it runs goes to the worker, the last view shown until the new one comes
    let mut h = harness();
    let i = trial(h.state(), "Outer race defect");
    h.state_mut().load_trial(i);
    h.state_mut().step(3.0);
    h.step();
    h.get_by_label_contains("BPFO = 107.4 Hz");
    assert!(!h.state().gear_working(), "the stale view was waited for");
    std::thread::sleep(std::time::Duration::from_millis(300)); // past the tab's refresh
    h.step();
    assert!(h.state().gear_working(), "the refresh as it runs is off the frame");
    h.get_by_label_contains("BPFO = 107.4 Hz"); // the last view, shown meanwhile
    for _ in 0..200 {
        if !h.state().gear_working() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
        h.step();
    }
    assert!(!h.state().gear_working(), "the worker's view reached the tab");
    h.get_by_label_contains("BPFO = 107.4 Hz");
}

#[test]
fn a_refresh_out_asks_for_no_frame_and_paused_is_waited_for() {
    // #1073 TST2: the page asked for a frame 16 ms on while its thread worked, so how many steps a headless run
    // took hung on the thread's timing (the nightly's cepstrum and 60 fps failures); running, the shell's own
    // frames show it, and paused it's waited for
    let mut h = harness();
    let i = trial(h.state(), "Outer race defect");
    h.state_mut().load_trial(i);
    h.state_mut().step(3.0);
    h.step();
    std::thread::sleep(std::time::Duration::from_millis(300)); // past the tab's refresh
    h.step();
    assert!(h.state().gear_working(), "a refresh out");
    let causes: Vec<String> = h.ctx.repaint_causes().iter().map(|c| c.to_string()).collect();
    assert!(!causes.iter().any(|c| c.contains("diagnostics_page.rs")), "{causes:?}");
    h.state_mut().set_running(false);
    h.step();
    assert!(!h.state().gear_working(), "paused, it's waited for");
    h.get_by_label_contains("BPFO = 107.4 Hz");
}

#[test]
fn a_fault_changed_as_it_runs_carries_on_and_is_marked() {
    let mut h = harness();
    h.state_mut().load_trial(0);
    h.state_mut().step(2.5);
    let before = h.state().live.live.edits.len();
    h.state_mut().state.bearing = BearingFault::Inner;
    h.state_mut().set_casing();
    assert_eq!(h.state().live.casing.bearing_fault, BearingFault::Inner);
    assert_eq!(h.state().live.live.edits.len(), before + 1, "the change marked");
    let t = h.state().live.t();
    h.state_mut().set_shaft(ShaftFault::Crack);
    assert_eq!(h.state().live.t(), t, "the motion carries on");
    assert!(h.state().live.trend("x").0.is_empty(), "the 1X trend starts again");
    h.state_mut().step(1.0);
    assert!(!h.state().live.trend("x").0.is_empty());
    h.state_mut().set_tab(TAB_SHAFT);
    h.run();
    for name in [
        "y against x",
        "1X, imaginary against 1X, real",
        "Amplitude against Shaft speed",
    ] {
        h.get_by_label(name);
    }
}

#[test]
fn a_knock_rings_the_casing() {
    let mut h = harness();
    h.state_mut().load_trial(0);
    h.state_mut().step(1.0);
    h.run();
    h.get_by_label("Knock").click();
    h.run();
    assert_eq!(h.state().live.knocks.len(), 1);
    // and a press on the casing, at its top left corner's inside
    let view = h
        .get_by_label("The machine, turning: press the casing to knock it")
        .rect();
    let (w, hh) = (10.5_f32, 3.4_f32); // the drawing's span: x from -3.6, y from -1.55
    let per = (view.width() / w).min(view.height() / hh);
    let at = |x: f32, y: f32| egui::pos2(view.center().x + (x - 1.65) * per, view.center().y - (y - 0.15) * per);
    let press = at(-3.3, 1.1);
    h.hover_at(press);
    h.run();
    h.drag_at(press);
    h.run();
    h.drop_at(press);
    h.run();
    assert_eq!(h.state().live.knocks.len(), 2, "the casing pressed");
    h.state_mut().step(0.05);
    let b = view::body(&h.state().live, None);
    assert!(b.knock > 0.0, "the casing still rings");
}

#[test]
fn a_run_up_builds_its_maps() {
    let mut h = harness();
    let i = trial(h.state(), "A run-up through a resonance");
    h.state_mut().load_trial(i);
    assert_eq!(h.state().state.tab, TAB_RUNUP);
    h.state_mut().step(4.0);
    h.run();
    for name in [
        "Frequency against Shaft speed",
        "Order against Shaft speed",
        "Amplitude against Shaft speed",
    ] {
        h.get_by_label(name);
    }
    let page = h.state();
    assert_eq!(page.state.rpm, 4200.0, "the run-up began: the box heads there too");
    let rv = view::run_up(&page.live);
    assert!(rv.frequency.is_some() && rv.order.is_some(), "{}", rv.note);
    h.get_by_label("Run up").click();
    h.run();
    assert!(h.state().live.run_from() > 0.0);
}

#[test]
fn the_cepstrum_view_and_the_band() {
    let mut h = harness();
    let i = trial(h.state(), "A cracked tooth");
    h.state_mut().load_trial(i);
    assert_eq!(h.state().state.view, VIEW_CEPSTRUM);
    h.state_mut().step(2.5);
    h.run();
    h.get_by_label("Cepstrum against Quefrency");
    let page = h.state_mut();
    page.state.low = 2000.0;
    page.state.high = 4000.0;
    assert_eq!(page.state.band(), (2000.0, 4000.0));
}

#[test]
fn a_trip_stops_it_and_start_runs_it_again_from_rest() {
    let mut h = harness();
    let i = trial(h.state(), "Newkirk, then Morton");
    h.state_mut().load_trial(i);
    h.state_mut().live.live.trip = Some(5e-6); // tripped soon, not 20 s in
    h.state_mut().step(3.0);
    let page = h.state_mut();
    assert!(page.live.live.tripped && !page.running, "the protection stopped it");
    assert!(view::readout(&page.live).starts_with("Tripped at"));
    page.set_running(true);
    assert!(page.running && !page.live.live.tripped && page.live.t() == 0.0);
}

#[test]
fn a_spec_problem_sets_the_page_up() {
    let mut h = harness();
    let problem = vib_models::diagnostics_problems::PROBLEMS
        .iter()
        .find(|p| p.key == "band-spec")
        .unwrap();
    let q = problem.ask(&mut vib_models::practice::Rng::new(0));
    let setup: &DiagnosticsTrial = q.setup.as_ref().unwrap();
    h.state_mut().load_setup(setup);
    assert!(h.state().running);
    let goal = q.goal.as_ref().unwrap();
    assert!(!goal(&h.state().state).iter().all(|r| r.met));
    h.state_mut().load_setup(q.design.as_ref().unwrap());
    assert!(goal(&h.state().state).iter().all(|r| r.met));
    h.state_mut().step(0.5);
    assert!(h.state().live.live.last().iter().all(|v| v.is_finite()));
}

#[test]
fn defaults_puts_the_page_back() {
    let mut h = harness();
    let i = trial(h.state(), "A cracked shaft run up");
    h.state_mut().load_trial(i);
    h.state_mut().step(0.5);
    h.state_mut().defaults();
    h.run();
    let page = h.state();
    assert!(!page.running && page.live.t() == 0.0);
    let first = DiagnosticsTrial {
        name: String::new(),
        note: String::new(),
        ..page.trials[0].clone()
    };
    assert_eq!(page.state, first);
    assert_eq!(page.live.fault, ShaftFault::None);
}

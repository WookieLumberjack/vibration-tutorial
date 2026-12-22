//! The Single oscillator, ported: run headless, as `tests/test_sdof_page.py` runs the Python page. Its controls
//! are found through AccessKit, as a screen reader finds them; its run, its pluck and grips, its trials (and their
//! predictions after play), the sweep and a pole dragged are driven through the page itself.

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_app::sdof_page::{SdofPage, TABS};
use vib_app::trials::Run;
use vib_models::damping_models::Model;
use vib_models::live_mass::DriveKind;
use vib_models::sdof::TAB_FRF;
use vib_models::stepping::Stepper;

fn harness() -> Harness<'static, SdofPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1050.0, 780.0]).build_ui_state(
        move |ui, page: &mut SdofPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        SdofPage::new(),
    );
    h.run();
    h
}

fn trial(page: &SdofPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let h = harness();
    for name in [
        "Mass m:",
        "Stiffness k:",
        "Damping c:",
        "Damper:",
        "Input:",
        "Force F:",
        "Frequency:",
        "Trial",
        "Speed",
    ] {
        h.get_by_label(name);
    }
    for name in ["Tune to fₙ", "Apply force"] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    h.get_by_label("Displacement x against Time");
    let page = h.state();
    assert!(!page.running && page.session.live.t() == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 16, "all of the Python's trials");
}

#[test]
fn the_drive_button_and_the_tabs_set_the_state() {
    let mut h = harness();
    h.get_by_label("Apply force").click();
    h.run();
    assert!(h.state().state.drive && h.state().session.live.drive.on);
    assert!(!h.state().running, "a control neither starts nor stops it");
    h.get_by_label("Frequency response").click();
    h.run();
    assert_eq!(h.state().state.tab, TAB_FRF);
    h.get_by_label("Amplification |X|k/F against Frequency");
}

#[test]
fn a_pluck_rings_down_and_the_readout_measures_zeta() {
    let mut page = SdofPage::new();
    let x = page.session.grab();
    assert_eq!(x, 0.0);
    page.session.pull(0.01);
    page.session.let_go();
    page.set_running(true);
    for _ in 0..180 {
        page.frame(1.0 / 60.0);
    }
    let (text, peaks) = page.readout();
    assert!(peaks.x.len() >= 5, "{text}");
    assert!(text.contains("ζ = 0.05"), "{text}");
}

#[test]
fn a_grip_changes_k_as_it_runs_and_the_motion_carries_on() {
    let mut page = SdofPage::new();
    page.apply_trial(&page.trials[0].clone()); // plucked from 10 mm
    page.step(0.3);
    let (x, edits) = (page.session.live.x(), page.session.live.edits().len());
    page.state.stiffness = 800.0;
    page.changed();
    assert_eq!(
        page.session.live.x(),
        x,
        "the change carries the motion on from where it is"
    );
    assert_eq!(page.session.live.edits().len(), edits + 1, "and is marked");
    assert_eq!(page.session.live.params.stiffness, 800.0);
}

#[test]
fn predictions_come_after_play() {
    let mut page = SdofPage::new();
    let first = trial(&page, "Ringing down");
    assert!(!page.trial_box.asks(first), "not before the reader has handled it");
    assert_eq!(
        page.trial_box.pick(first),
        Some(Run::Trial(first)),
        "picked before play, it runs at once"
    );
    page.apply_trial(&page.trials[first].clone());
    assert!(page.trial_box.early.contains(&first), "and is asked later");
    page.state.damping = 4.0;
    page.changed();
    page.step(2.5);
    assert!(page.trial_box.played);
    assert!(page.trial_box.asks(first), "run before play: asked now");
    assert_eq!(page.trial_box.pick(first), None, "asked first");
    assert_eq!(
        page.trial_box.answer(0),
        Some(Run::Trial(first)),
        "a wrong choice, then the trial"
    );
    assert!(!page.trial_box.asks(first));

    let resonance = trial(&page, "Resonance");
    match page.trial_box.pick(resonance) {
        Some(Run::StartPlacing(start, span)) => assert!(span.0 < start && start < span.1),
        other => panic!("a placement is asked on the plot: {other:?}"),
    }
    page.trial_box.placing = Some(0.025);
    assert_eq!(page.trial_box.place(), vec![Run::StopPlacing, Run::Trial(resonance)]);
    assert_eq!(page.trial_box.guessed, Some(0.025), "the guess stays on the plot");
}

#[test]
fn a_sweep_lands_its_points_and_stops() {
    let mut page = SdofPage::new();
    let sweep = trial(&page, "Building the frequency response");
    page.apply_trial(&page.trials[sweep].clone());
    assert!(page.running && page.session.sweep.is_some() && page.state.drive);
    let n = page.session.sweep.as_ref().unwrap().freqs.len();
    for _ in 0..40 {
        page.step(5.0);
        if page.session.sweep.is_none() {
            break;
        }
    }
    assert!(page.session.sweep.is_none(), "the sweep ended");
    assert_eq!(
        page.session.recorder.current(&page.state.key()).len(),
        n,
        "a point at each frequency"
    );
}

#[test]
fn a_trial_sets_the_law_and_the_unbalance() {
    let mut page = SdofPage::new();
    let t = trial(&page, "A rotating unbalance");
    page.apply_trial(&page.trials[t].clone());
    assert_eq!(page.state.kind, DriveKind::Unbalance);
    assert!(page.running, "a driven trial starts it");
    let t = trial(&page, "A viscoelastic loss peak");
    page.apply_trial(&page.trials[t].clone());
    assert_eq!(page.state.model, Model::Zener);
    assert!(page.session.live.params.has_arm());
}

#[test]
fn reset_goes_back_to_rest_and_keeps_the_points() {
    let mut page = SdofPage::new();
    let t = trial(&page, "Resonance");
    page.apply_trial(&page.trials[t].clone());
    page.step(20.0);
    let points = page.session.recorder.points.len();
    assert!(points > 0);
    page.reset();
    assert!(!page.running && page.session.live.t() == 0.0);
    assert_eq!(page.session.recorder.points.len(), points);
}

#[test]
fn moving_the_poles_sets_k_and_c() {
    let mut page = SdofPage::new();
    page.set_k_c(100.0, 4.0);
    let o = page.state.oscillator().unwrap();
    assert!((o.omega_n() - 10.0).abs() < 1e-12 && (o.zeta() - 0.2).abs() < 1e-12);
    assert!(
        page.session.handled_at.is_some(),
        "handling the poles is handling the system"
    );
}

#[test]
fn every_trials_and_tips_text_has_its_glyphs() {
    // kittest fails on a glyph no font has: every trial's note, question, choices and whys, and every tip, drawn.
    let data: serde_json::Value = serde_json::from_str(include_str!("../../data/sdof_page.json")).unwrap();
    let mut texts: Vec<String> = Vec::new();
    let mut gather = |v: &serde_json::Value| {
        fn walk(v: &serde_json::Value, out: &mut Vec<String>) {
            match v {
                serde_json::Value::String(s) => out.push(s.clone()),
                serde_json::Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
                serde_json::Value::Object(o) => o.values().for_each(|x| walk(x, out)),
                _ => {}
            }
        }
        walk(v, &mut texts)
    };
    gather(&data["trials"]);
    gather(&data["tips"]);
    assert!(texts.len() > 100);
    let mut h = Harness::builder().with_size([400.0, 20000.0]).build_ui(move |ui| {
        look::install_fonts(ui.ctx());
        for t in &texts {
            vib_app::rich::label(ui, t, false);
        }
    });
    h.run();
}

#[test]
fn defaults_put_the_page_back_as_it_opened() {
    let mut h = harness();
    let opening = h.state().state.clone();
    let page = h.state_mut();
    // Handled and changed every way: a trial run, a law and the mass changed, a tab picked, the run on.
    let unbalance = trial(page, "A rotating unbalance");
    if let Some(Run::Trial(i)) = page.trial_box.pick(unbalance) {
        page.apply_trial(&page.trials[i].clone());
    }
    page.state.model = Model::Hysteretic;
    page.state.mass = 2.5;
    page.state.tab = TAB_FRF;
    page.changed();
    page.set_running(true);
    page.frame(0.5);
    assert_ne!(page.state, opening);
    page.defaults();
    h.run();
    let page = h.state();
    let mut expected = opening;
    expected.tab = TAB_FRF;
    assert_eq!(page.state, expected, "the controls back, the tab kept");
    assert!(!page.running(), "at rest, waiting for Start");
    assert_eq!(page.session.live.t(), 0.0);
    assert_eq!(page.trial_box.picked, None, "Things to try back at the prompt");
}

#[test]
fn the_parity_check_loads_a_trial_picks_a_tab_and_reads_the_painted_texts() {
    let mut h = harness();
    let names = h.state().trial_names();
    let ringing = names.iter().position(|n| n.starts_with("Ringing down")).unwrap();
    h.state_mut().load_trial(ringing);
    h.state_mut().set_tab(TABS.len() + 3); // past the last: the last
    assert_eq!(h.state().tab_names(), TABS.map(String::from).to_vec());
    vib_app::shown::start();
    h.run_steps(1);
    let painted = vib_app::shown::take();
    assert!(painted.contains(&"axis: Time (s)".to_string()), "{painted:?}");
    assert!(
        painted.iter().any(|t| t.starts_with("label: = ")),
        "the scale bar: {painted:?}"
    );
    h.get_by_label(TABS[TABS.len() - 1]);
    vib_app::shown::record("axis", "off");
    assert!(vib_app::shown::take().is_empty(), "nothing kept once taken");
}

#[test]
fn the_trial_buttons_step_through_the_things_to_try_in_order() {
    let mut h = harness();
    assert!(
        h.get_by_label("Previous thing to try").accesskit_node().is_disabled(),
        "at the prompt"
    );
    h.get_by_label("Next thing to try").click();
    h.run_steps(2);
    assert_eq!(h.state().trial_box.picked, Some(0));
    h.get_by_label("Next thing to try").click();
    h.run_steps(2);
    assert_eq!(h.state().trial_box.picked, Some(1));
    h.get_by_label("Previous thing to try").click();
    h.run_steps(2);
    assert_eq!(h.state().trial_box.picked, Some(0));
}

#[test]
fn the_boxes_read_as_the_pythons_and_hold_what_they_show() {
    let mut h = harness();
    assert_eq!(
        h.get_by_label("Mass m:").accesskit_node().value().as_deref(),
        Some("1 kg")
    );
    h.state_mut().tune();
    h.run();
    // a Qt box rounds what's set into it: Tune runs 3.183 Hz, not fₙ = 3.18310 Hz
    assert_eq!(h.state().state.freq_hz, 3.183);
    assert_eq!(
        h.get_by_label("Frequency:").accesskit_node().value().as_deref(),
        Some("3.183 Hz")
    );
}

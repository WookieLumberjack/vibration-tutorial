//! Bearings, ported: run headless, as `tests/test_bearings_page.py` runs the Python page. Its controls are found
//! through AccessKit, as a screen reader finds them; a held speed's locus point, a box changed as it runs, a push by
//! hand, the shaker's point, a landing, another rotor and a practice setup are driven through the page itself.

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::bearings_page::{BearingsPage, TABS};
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_models::bearings;
use vib_models::bearings_trials::{BearingsTrial, TAB_FILM, TAB_MAGNET, TRIP};
use vib_models::rotor_modes::MAGNETIC;

fn harness() -> Harness<'static, BearingsPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut BearingsPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        BearingsPage::new(),
    );
    h.run();
    h
}

fn trial(page: &BearingsPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name == name)
        .unwrap_or_else(|| panic!("no trial {name}"))
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let h = harness();
    for name in [
        "Bearings:",
        "Picked:",
        "Mass m",
        "Unbalance U",
        "Trial",
        "Show the theory",
        "Clear points",
        "Journal A in its bearing",
        "The forces on journal A",
        "Journal A against Time",
        "Up against Sideways",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    assert_eq!(h.get_all_by_label("Speed").count(), 2, "the rotor's and the playback's");
    let page = h.state();
    assert!(!page.running && page.live.t() == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 7, "all of the Python's trials");
    assert_eq!(page.live.live.trip, Some(TRIP));
}

#[test]
fn a_held_speed_lands_a_locus_point_on_the_theorys_curve() {
    let mut h = harness();
    let i = trial(h.state(), "Off center, sideways");
    h.state_mut().load_trial(i);
    assert!(h.state().running, "a trial starts it");
    h.state_mut().step(4.0); // up to 1000 rpm at 500 rpm/s, then held
    h.run();
    let fv = bearings::fluid_film(&h.state().live, false);
    assert_eq!(fv.x.len(), 1);
    let (tx, ty) = bearings::theory_locus(400);
    let off = tx
        .iter()
        .zip(&ty)
        .map(|(x, y)| (x - fv.x[0]).hypot(y - fv.y[0]))
        .fold(f64::INFINITY, f64::min);
    assert!(off < 0.01, "on the short bearing's locus: {off}");
    assert!(fv.note.contains("ε = 0.478"), "{}", fv.note);
    assert!(bearings::coefficients(&fv).contains("kN/m"));
    assert!(fv.theory_x.is_empty(), "the theory waits to be asked for");
    h.get_by_label("Show the theory").click();
    h.run();
    assert!(h.state().state.theory);
    let fv = bearings::fluid_film(&h.state().live, true);
    assert_eq!(fv.theory_x.len(), bearings::LOCUS_POINTS);
    h.get_by_label("Clear points").click();
    h.run();
    assert!(h.state().live.watch.loci.is_empty());
}

#[test]
fn a_box_changes_the_bearings_as_it_runs_and_old_points_go_pale() {
    let mut h = harness();
    let i = trial(h.state(), "Off center, sideways");
    h.state_mut().load_trial(i);
    h.state_mut().step(4.0);
    h.state_mut().state.element = 1; // the bearings
    h.run();
    h.get_by_label("Clearance c");
    let page = h.state_mut();
    let s = bearings::edited(&page.system, 1, 3, 10.0); // thinner oil
    page.set_system(s);
    let film = page.system.bearing_a.film.unwrap();
    assert!((film.viscosity - 0.01).abs() < 1e-12 && !page.live.live.edits.is_empty());
    assert!(page.live.watch.loci[0].stale);
    page.step(2.0);
    let fv = bearings::fluid_film(&page.live, false);
    assert_eq!(fv.stale, vec![true, false]);
    assert!(
        fv.x[1].hypot(fv.y[1]) > fv.x[0].hypot(fv.y[0]),
        "thinner oil: further off"
    );
    assert_eq!(
        page.practice().system(),
        page.system,
        "Defaults would put these bearings back"
    );
}

#[test]
fn the_journal_pushed_by_hand() {
    let mut h = harness();
    let i = trial(h.state(), "Off center, sideways");
    h.state_mut().load_trial(i);
    h.state_mut().step(3.0);
    h.run();
    let view = h.get_by_label("Journal A in its bearing").rect();
    // the journal's center, a clearance a unit, the view's center the bore's
    let page = h.state();
    let b = bearings::body(&page.live, None);
    let per = view.width().min(view.height()) / (2.0 * 4.45);
    let at = |x: f64, y: f64| egui::pos2(view.center().x + x as f32 * per, view.center().y - y as f32 * per);
    let here = at(b.x, b.y);
    h.hover_at(here);
    h.run();
    h.drag_at(here);
    h.run();
    h.hover_at(at(b.x + 0.6, b.y));
    h.run();
    h.hover_at(at(b.x + 0.9, b.y));
    h.run();
    assert!(h.state().held(), "the journal is held");
    assert!(h.state().live.live.held(), "the hand's push is on");
    let names: Vec<String> = bearings::free_body(&h.state().live, None, None)
        .arrows
        .iter()
        .map(|a| a.name.clone())
        .collect();
    assert!(names.iter().any(|n| n == "hand"), "{names:?}");
    h.drop_at(at(b.x + 0.9, b.y));
    h.run();
    h.run();
    assert!(!h.state().held() && !h.state().live.live.held(), "let go");
}

#[test]
fn magnets_hold_the_journal_and_the_shaker_lands_a_point() {
    let mut h = harness();
    let i = trial(h.state(), "A slow amplifier");
    h.state_mut().load_trial(i);
    assert!(h.state().state.tab == TAB_MAGNET && h.state().state.shaking);
    assert!(h.state().live.shaking());
    h.state_mut().step(1.0);
    h.run();
    h.get_by_label("Shake journal A");
    h.get_by_label("Shaking frequency");
    h.get_by_label("Spring k against Frequency");
    h.get_by_label("Damper c against Frequency");
    let mv = bearings::magnetic(&h.state().live, false);
    assert_eq!(mv.hz.len(), 1);
    assert!((mv.hz[0] - 100.0).abs() < 1e-9);
    assert!((mv.k[0] / 58_815.0 - 1.0).abs() < 5e-3, "{}", mv.k[0]);
    assert!(
        mv.band.1.is_finite(),
        "the band's top: where the amplifier's lag eats the damping"
    );
    let page = h.state_mut();
    page.state.shake_hz = 300.0;
    let hz = page.state.shake_hz;
    page.live
        .shake(faer::c64::new(vib_models::bearings_trials::SHAKE, 0.0), hz);
    page.step(1.0);
    assert_eq!(page.live.watch.stiffness.len(), 2);
    assert!(page.practice().shaking && page.practice().shake_hz == 300.0);
}

#[test]
fn too_little_gain_lands_it_and_start_runs_it_again_from_rest() {
    let mut h = harness();
    let i = trial(h.state(), "Too little gain");
    h.state_mut().load_trial(i);
    h.state_mut().step(3.0); // stops at the landing
    h.run();
    let page = h.state_mut();
    assert!(page.live.watch.landed && !page.running, "landed, and stopped");
    assert!(bearings::readout(&page.live).starts_with("Landed"));
    page.set_running(true); // Start: from rest
    assert!(page.running && !page.live.live.tripped && page.live.t() == 0.0);
}

#[test]
fn another_rotor_switches_the_bearings_boxes_and_tab() {
    let mut h = harness();
    h.state_mut().state.element = 1; // the bearings
    h.run();
    h.get_by_label("Length L");
    assert_eq!(h.state().state.tab, TAB_FILM);
    h.get_by_label("Bearings:").click();
    h.run();
    h.get_by_label(MAGNETIC).click();
    h.run();
    h.run();
    let page = h.state();
    assert!(page.system.bearing_a.magnet.is_some());
    assert_eq!(page.state.tab, TAB_MAGNET, "the tab turns to the magnets'");
    assert_eq!(page.state.element, 1, "the part picked kept");
    h.get_by_label("Gain kₚ");
    h.get_by_label("Amplifier");
}

#[test]
fn a_spec_problem_sets_the_page_up() {
    let mut h = harness();
    let problem = vib_models::bearings_problems::PROBLEMS
        .iter()
        .find(|p| p.key == "below-whip")
        .unwrap();
    let q = problem.ask(&mut vib_models::practice::Rng::new(0));
    let setup: &BearingsTrial = q.setup.as_ref().unwrap();
    h.state_mut().load_setup(setup);
    assert!(h.state().running);
    let goal = q.goal.as_ref().unwrap();
    assert!(!goal(&h.state().practice()).iter().all(|r| r.met));
    h.state_mut().load_setup(q.design.as_ref().unwrap());
    assert!(goal(&h.state().practice()).iter().all(|r| r.met));
    h.state_mut().step(0.5);
    assert!(h.state().live.live.last().iter().all(|v| v.is_finite()));
}

#[test]
fn defaults_puts_the_page_back() {
    let mut h = harness();
    let i = trial(h.state(), "A slow amplifier");
    h.state_mut().load_trial(i);
    h.state_mut().step(0.5);
    h.state_mut().defaults();
    h.run();
    let page = h.state();
    assert!(!page.running && page.live.t() == 0.0);
    assert_eq!(page.state.preset, page.trials[0].preset);
    assert_eq!(page.practice().system(), page.trials[0].system());
}

#[test]
fn a_run_shorter_than_the_rotors_step_comes_back() {
    // the rotor steps on its own grid: a slice under one of its steps used to loop for ever (found by P's test)
    use vib_app::page::Page;
    let mut p = vib_app::bearings_page::BearingsPage::new();
    p.set_running(true);
    p.step(0.02);
    let before = p.sim_clock().unwrap().0;
    p.run_for(0.002);
    p.push(0.02, 0.0);
    p.run_for(0.002);
    assert!(p.sim_clock().unwrap().0 > before, "it ran on");
}

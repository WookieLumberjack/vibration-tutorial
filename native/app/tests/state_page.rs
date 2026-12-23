//! State-space modes, ported: run headless, as `tests/test_state_space_page.py` runs the Python page. Its controls
//! are found through AccessKit, as a screen reader finds them; plucks, grips and the masses' plane are dragged with
//! the pointer; the pairs' planes, your own shapes, Defaults and a practice setup are driven through the page.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_app::state_page::{StatePage, TABS};
use vib_models::state_modes::ratio;
use vib_models::state_space_trials::{OWN, STATE, STATE_ONE, StateTrial, TAB_MATRICES, TAB_SIZES};
use vib_models::state_space_views::{modes, pairs, start_state};

fn harness() -> Harness<'static, StatePage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut StatePage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        StatePage::new(),
    );
    h.run();
    h
}

fn trial(page: &StatePage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

const CHAIN: &str = "The two masses between their walls, moving";
const SHAPES: &str = "The plane of the two masses' displacements, with the state-space modes' shapes";

/// Drag on the masses' drawing from what `from` names (a grip, or "m1-body") by (dx, dy) display units, and let go.
fn drag(h: &mut Harness<'static, StatePage>, from: &str, by: (f64, f64)) {
    let rect = h.get_by_label(CHAIN).rect();
    let a = h.state().chain.press_point(from);
    let to = move |page: &StatePage, p: (f64, f64)| (page.chain.mapping(rect).0)(p);
    let start = to(h.state(), a);
    h.hover_at(start);
    h.run();
    h.drag_at(start);
    h.run();
    for k in 1..=6 {
        let f = k as f64 / 6.0;
        h.hover_at(to(h.state(), (a.0 + f * by.0, a.1 + f * by.1)));
        h.run();
    }
    h.drop_at(to(h.state(), (a.0 + by.0, a.1 + by.1)));
    h.run();
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let mut h = harness();
    for name in [
        "Mass m₁",
        "Mass m₂",
        "Spring k₁",
        "Coupling k₂",
        "Spring k₃",
        "Each damper c",
        "Mode 1 of M and K",
        "Mode 2 of M and K",
        "State-space mode 1",
        "State-space mode 2",
        "Trial",
        "Speed",
        CHAIN,
        SHAPES,
        "The state's coordinate pair 1",
        "The state's coordinate pair 2",
        "Pair 1's shape: m₂'s phasor beside m₁'s",
    ] {
        h.get_by_label(name);
    }
    for heading_and_combo in ["The planes' coordinates", "The basis written"] {
        assert_eq!(
            h.query_all_by_label(heading_and_combo).count(),
            2,
            "{heading_and_combo}"
        );
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    let page = h.state();
    assert!(!page.running && page.t() == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    h.check_accessibility();
    for tab in 1..3 {
        h.state_mut().set_tab(tab);
        h.run();
        h.check_accessibility();
    }
}

#[test]
fn the_matrices_tab_shows_the_coupling_go_in_the_state_space_modes() {
    let mut h = harness();
    h.state_mut().set_tab(TAB_MATRICES);
    h.run();
    h.get_by_label("M (kg) = [1, 0; 0, 2]");
    h.get_by_label("K (N/m) = [500, -100; -100, 500]");
    assert!(h.query_all_by_label_contains("T⁻¹AT = [").count() == 1, "T⁻¹AT's table");
    let state = trial(h.state(), "The same start, in the state-space modes");
    h.state_mut().load_trial(state);
    h.state_mut().set_tab(TAB_MATRICES);
    h.run();
    assert_eq!(h.state().state.basis, STATE);
    // complex, Y⁻¹AY is diagonal: λ and λ̄
    h.state_mut().state.written = vib_models::state_space_trials::COMPLEX;
    h.run();
    assert!(h.query_all_by_label_contains("Y⁻¹AY = [").count() == 1, "Y⁻¹AY's table");
}

#[test]
fn a_start_button_lets_the_masses_go_from_the_mode() {
    let mut h = harness();
    h.get_by_label("State-space mode 1").click();
    h.run();
    let page = h.state();
    assert!(page.running, "a start sets it going");
    let (x, _) = start_state(&page.live.system, STATE_ONE);
    let now = page.live.x();
    assert!(
        (now[0] - x[0]).abs() < 1e-3 && (now[1] - x[1]).abs() < 1e-3,
        "{now:?} against {x:?}"
    );
    h.get_by_label_contains("State-space mode 1: x =");
}

#[test]
fn a_pair_set_on_its_plane_keeps_the_other() {
    let mut page = StatePage::new();
    page.start(STATE_ONE);
    page.run_for(0.5);
    page.pair_grabbed();
    let before = pairs(&page.basis(), &[page.live.x()], &[page.live.v()])[0];
    page.pair_pulled(1, 10.0, -5.0);
    let after = pairs(&page.basis(), &[page.live.x()], &[page.live.v()])[0];
    assert!(
        (after[2] - 10.0).abs() < 1e-9 && (after[3] + 5.0).abs() < 1e-9,
        "{after:?}"
    );
    assert!(
        (after[0] - before[0]).abs() < 1e-9 && (after[1] - before[1]).abs() < 1e-9,
        "the other pair kept: {before:?} → {after:?}"
    );
}

#[test]
fn a_drag_on_the_masses_plane_takes_them_there_and_lets_them_go() {
    let mut h = harness();
    let rect = h.get_by_label(SHAPES).rect();
    let c = rect.center();
    h.hover_at(c);
    h.run();
    h.drag_at(c);
    h.run();
    for k in 1..=5 {
        h.hover_at(eframe::egui::pos2(c.x + 8.0 * k as f32, c.y));
        h.run();
    }
    assert!(h.state().live.held.is_some(), "held as it's dragged");
    h.drop_at(eframe::egui::pos2(c.x + 40.0, c.y));
    h.run();
    let page = h.state();
    assert!(page.running && page.live.held.is_none(), "let go, and running");
    assert!(page.live.x()[0] > 0.002, "pulled toward +x₁: {:?}", page.live.x());
}

#[test]
fn your_own_shape_snaps_onto_as_own_and_lights_its_columns() {
    let mut page = StatePage::new();
    page.state.basis = OWN;
    let s = page.live.system;
    let truth = ratio(&modes(&s)[0]);
    page.own_dragged(0, truth.re * 1.01, truth.im + 0.001);
    let own = page.state.own().expect("your own shapes set");
    assert_eq!(own[0], truth, "snapped onto A's own");
    assert_eq!(page.lit, Some(0));
}

#[test]
fn the_coupling_springs_grip_stiffens_it_as_it_runs() {
    let mut h = harness();
    let start = trial(h.state(), "The dampers couple");
    h.state_mut().load_trial(start);
    h.state_mut().run_for(1.0);
    h.state_mut().set_running(false);
    let before = h.state().live.system.k2;
    drag(&mut h, "k2", (0.0, 0.3));
    let page = h.state();
    assert!(page.state.k2 > 1.5 * before, "stiffer: {} N/m", page.state.k2);
    assert_eq!(page.live.system.k2, page.state.k2, "the live run follows");
    assert!(!page.live.edits.is_empty(), "the change marked");
}

#[test]
fn the_sizes_tab_draws_both_bases() {
    let mut h = harness();
    let start = trial(h.state(), "The dampers couple");
    h.state_mut().load_trial(start);
    h.state_mut().run_for(2.0);
    h.state_mut().set_tab(TAB_SIZES);
    h.run();
    h.get_by_label("Size against Time");
}

#[test]
fn defaults_put_it_back_as_it_opened() {
    let mut page = StatePage::new();
    let mine = trial(&page, "Find A's modes by hand");
    page.load_trial(mine);
    page.own_dragged(1, 0.1, 0.05);
    page.run_for(1.0);
    page.defaults();
    assert_eq!(page.state, StateTrial::default());
    assert!(!page.running && page.t() == 0.0);
    let setup = StateTrial {
        c: 3.0,
        start: Some(STATE_ONE),
        basis: OWN,
        own1: Some([1.0, 0.2]),
        own2: Some([-0.4, 0.0]),
        ..StateTrial::default()
    };
    page.load_setup(&setup);
    assert_eq!(
        page.practice_state().unwrap().downcast_ref::<StateTrial>(),
        Some(&setup)
    );
    assert!(page.running, "a setup with a start lets it go");
}

#[test]
fn scrubbing_back_shows_the_masses_then() {
    let mut h = harness();
    let start = trial(h.state(), "The dampers couple");
    h.state_mut().load_trial(start);
    h.state_mut().run_for(3.0);
    h.state_mut().set_running(false);
    h.state_mut().scrub = Some(0.5);
    h.run();
    h.get_by_label_contains("paused at 3 s");
    let x = h.state().chain.x;
    let then = h.state().live.record.interp(0, 0.5).unwrap();
    assert!(
        (x[0] - then).abs() < 1e-9,
        "the masses drawn as they were: {x:?} against {then}"
    );
}

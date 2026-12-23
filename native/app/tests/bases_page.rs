//! Coordinates & bases, ported: run headless, as `tests/test_bases_page.py` runs the Python page. Its controls are
//! found through AccessKit, as a screen reader finds them; plucks and grips are dragged with the pointer on the drawn
//! masses; the arrows, the rail, Defaults and a practice setup are driven through the page.

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::bases_page::{BasesPage, TABS};
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_models::bases::{TwoMass, rayleigh_hz};
use vib_models::bases_trials::{BasesTrial, TAB_MATRICES};

fn harness() -> Harness<'static, BasesPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut BasesPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        BasesPage::new(),
    );
    h.run();
    h
}

fn trial(page: &BasesPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

const CHAIN: &str = "The two masses between their walls, moving";
const PLANE: &str = "The plane of the two masses' displacements, with the basis's arrows";

/// Drag on the masses' drawing from what `from` names (a grip, or "m1-body") by (dx, dy) display units, and let go.
fn drag(h: &mut Harness<'static, BasesPage>, from: &str, by: (f64, f64)) {
    let rect = h.get_by_label(CHAIN).rect();
    let a = h.state().chain.press_point(from);
    let to = move |page: &BasesPage, p: (f64, f64)| (page.chain.mapping(rect).0)(p);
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
        "One arrow: v₁ alone, a reduced basis",
        "Draw the modes",
        "Mass-weighted plane: √(m/m̄)·x",
        "Trial",
        "Speed",
        CHAIN,
        PLANE,
        "Coordinate q against Time",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    let page = h.state();
    assert!(!page.running && page.t() == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    h.check_accessibility();
    for tab in 1..4 {
        h.state_mut().set_tab(tab);
        h.run();
        h.check_accessibility();
    }
}

#[test]
fn the_matrices_tab_carries_the_basis_through_to_the_frequencies() {
    let mut h = harness();
    h.state_mut().set_tab(TAB_MATRICES);
    h.run();
    h.get_by_label("M (kg) = [1, 0; 0, 1]");
    h.get_by_label("K (N/m) = [500, -100; -100, 500]");
    h.get_by_label_contains("VᵀKV (N/m) = [500, -100;");
    // along the modes the coupling goes: VᵀKV diagonal
    let modes = trial(h.state(), "The arrows along the modes");
    h.state_mut().load_trial(modes);
    h.state_mut().set_tab(TAB_MATRICES);
    h.run();
    h.get_by_label_contains("VᵀKV (N/m) = [400, 0; 0, 600]");
}

#[test]
fn a_pluck_of_the_first_mass_lets_it_go_from_where_it_was_dragged() {
    let mut h = harness();
    drag(&mut h, "m1-body", (0.18, 0.0)); // 0.18 display units: 30 mm
    let page = h.state();
    assert!(page.running, "a pluck sets it going");
    let x = page.live.x();
    assert!(page.live.held.is_none(), "let go");
    assert!((x[0] - 0.03).abs() < 2e-3, "let go from 30 mm: {}", x[0]);
    assert!(x[1].abs() < 1e-9, "the other held where it was");
}

#[test]
fn the_coupling_springs_grip_stiffens_it_as_it_runs() {
    let mut h = harness();
    let pluck = trial(h.state(), "Pluck one mass");
    h.state_mut().load_trial(pluck);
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
fn an_arrow_snaps_onto_a_mode_and_cant_lie_on_the_other() {
    let mut page = BasesPage::new();
    page.arrow_moved(0, 0.021, 0.0205); // near the in-phase mode
    let v1 = page.state.v1;
    assert!(v1[0] == v1[1] && v1[0] > 0.0, "snapped onto the mode's line: {v1:?}");
    page.arrow_moved(1, 0.03, 0.03); // onto v₁'s line: no basis, refused
    assert_eq!(page.state.v2, [0.0, 1.0]);
}

#[test]
fn the_rail_lands_each_angle_tried_at_its_measured_frequency() {
    let mut page = BasesPage::new();
    let rail = trial(&page, "One arrow along x₁");
    page.load_trial(rail);
    page.run_for(3.0);
    let s = TwoMass::default();
    let (m, _, k) = s.matrices();
    let points = page.recorder.points.clone();
    assert_eq!(points.len(), 1, "one angle tried");
    let along_x1 = rayleigh_hz(&[1.0, 0.0], &m, &k);
    assert!(
        (points[0].hz - along_x1).abs() < 0.01 * along_x1,
        "{} Hz against {along_x1}",
        points[0].hz
    );
    assert!(page.readout().contains("Hz"), "the readout says it: {}", page.readout());
    let d = vib_models::bases::direction(30.0);
    page.arrow_moved(0, 0.03 * d[0], 0.03 * d[1]);
    page.run_for(3.0);
    assert_eq!(page.recorder.points.len(), 2, "a second angle landed");
    page.reset();
    assert_eq!(page.recorder.points.len(), 2, "Reset keeps the angles measured");
}

#[test]
fn defaults_put_it_back_as_it_opened() {
    let mut page = BasesPage::new();
    let weighted = trial(&page, "Unequal masses, mass-weighted");
    page.load_trial(weighted);
    page.run_for(1.0);
    page.defaults();
    assert_eq!(page.state, BasesTrial::default());
    assert!(!page.running && page.t() == 0.0);
    let setup = BasesTrial {
        k2: 250.0,
        pluck: [0.02, 0.0],
        ..BasesTrial::default()
    };
    page.load_setup(&setup);
    assert_eq!(
        page.practice_state().unwrap().downcast_ref::<BasesTrial>(),
        Some(&setup)
    );
    assert!(page.running, "a setup with a pluck lets it go");
}

#[test]
fn scrubbing_back_shows_the_masses_then() {
    let mut h = harness();
    let pluck = trial(h.state(), "Pluck one mass");
    h.state_mut().load_trial(pluck);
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

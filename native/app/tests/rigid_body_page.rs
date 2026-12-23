//! 3D rigid body, ported: run headless, as `tests/test_rigid_body_page.py` runs the Python page. Its controls are
//! found through AccessKit, as a screen reader finds them; the grips, the point mass, a kick and the frame are
//! dragged with the pointer; the trials, the tabs, Defaults and a practice setup are driven through the page.

use eframe::egui::accesskit::Role;
use eframe::egui::{Pos2, pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;
use vib_app::rigid_body_page::{RigidBodyPage, TABS};
use vib_models::rigid_body_trials::{RigidTrial, TAB_AXES, TAB_COMPONENTS, TAB_ORIENTATION};
use vib_models::rotation::norm;

const BODY: &str = "The body in 3D";
const FRAME: &str = "The body and a frame to turn";

fn harness() -> Harness<'static, RigidBodyPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut RigidBodyPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        RigidBodyPage::new(),
    );
    h.run();
    h
}

fn trial(page: &RigidBodyPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

/// Press at `start`, move by `by` px in a few steps, and let go.
fn drag_px(h: &mut Harness<'static, RigidBodyPage>, start: Pos2, by: (f32, f32)) {
    h.hover_at(start);
    h.run();
    h.drag_at(start);
    h.run();
    for k in 1..=6 {
        let f = k as f32 / 6.0;
        h.hover_at(pos2(start.x + f * by.0, start.y + f * by.1));
        h.run();
    }
    h.drop_at(pos2(start.x + by.0, start.y + by.1));
    h.run();
}

fn press_point(h: &Harness<'static, RigidBodyPage>, name: &str) -> Pos2 {
    let rect = h.get_by_label(BODY).rect();
    h.state().view.press_point(rect, name)
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let mut h = harness();
    for name in [
        "Shape",
        "Side a (x)",
        "Side b (y)",
        "Side c (z)",
        "At x",
        "At y",
        "At z",
        "Spun about",
        "Rate",
        "Nudge",
        "About",
        "Size",
        "Vectors L, ω, τ",
        "Principal axes",
        "ω's path",
        "Trial",
        "Speed",
        BODY,
    ] {
        assert!(h.query_all_by_label(name).count() >= 1, "{name}");
    }
    assert_eq!(
        h.query_all_by_label("Mass").count(),
        2,
        "the body's and the point mass's"
    );
    assert!(!h.state().running(), "it waits for Start");
    assert_eq!(h.state().t(), 0.0);
    assert_eq!(h.state().tab_names(), TABS.map(String::from).to_vec());
    h.state_mut().set_tab(TAB_AXES);
    h.run();
    h.get_by_label(FRAME);
    h.get_by_label("Back to the body's axes");
    for i in 0..TABS.len() {
        h.state_mut().set_tab(i);
        h.run();
    }
}

#[test]
fn a_face_dragged_out_grows_the_body_and_keeps_l() {
    let mut h = harness();
    h.state_mut().set_running(true);
    h.state_mut().run_for(0.5);
    h.run();
    let l0 = norm(&h.state().live.l());
    let a0 = h.state().state.a;
    let at = press_point(&h, "a");
    let rect = h.get_by_label(BODY).rect();
    let g = h.state().view.press_point(rect, "body");
    let out = ((at.x - g.x) * 0.4, (at.y - g.y) * 0.4); // outward, along the face's normal on screen
    drag_px(&mut h, at, out);
    let a1 = h.state().state.a;
    assert!(a1 > a0 + 0.01, "side a {a0} → {a1}");
    assert!((norm(&h.state().live.l()) - l0).abs() < 1e-9 * l0, "L is kept");
}

#[test]
fn the_point_mass_dragged_moves_it_and_g() {
    let mut h = harness();
    let i = trial(h.state(), "An off-center mass");
    h.state_mut().load_trial(i);
    h.state_mut().set_running(false);
    h.run();
    let before = (h.state().state.point_x, h.state().state.point_y);
    let at = press_point(&h, "point");
    drag_px(&mut h, at, (-40.0, 20.0));
    let after = (h.state().state.point_x, h.state().state.point_y);
    assert_ne!(before, after, "the point mass moved");
    let g = h.state().live.body.centre();
    assert!(g.iter().any(|v| v.abs() > 1e-6), "G is off the shape's center");
}

#[test]
fn a_drag_across_the_body_kicks_it() {
    let mut h = harness();
    let i = trial(h.state(), "A kick from rest");
    h.state_mut().load_trial(i);
    h.state_mut().reset();
    h.state_mut().state.rate = 0.0;
    h.state_mut().reset();
    h.run();
    assert!(norm(&h.state().live.l()) < 1e-12, "at rest");
    let at = press_point(&h, "body");
    let start = pos2(at.x + 15.0, at.y - 10.0); // on the body, off its grips
    drag_px(&mut h, start, (40.0, 0.0));
    assert!(h.state().running(), "a kick sets it going");
    h.state_mut().run_for(0.2);
    assert!(norm(&h.state().live.l()) > 1e-6, "L after the kick");
}

#[test]
fn the_kick_button_kicks_by_its_size() {
    let mut h = harness();
    h.state_mut().state.rate = 0.0;
    h.state_mut().reset();
    h.run();
    h.get_by_role_and_label(Role::Button, "Kick").click();
    h.run();
    h.state_mut().run_for(0.2);
    let l = h.state().live.l();
    assert!((norm(&l) - 0.01).abs() < 1e-6, "|L| = the kick's 0.01 N·m·s: {l:?}");
}

#[test]
fn the_frame_turned_onto_the_principal_axes_snaps() {
    let mut h = harness();
    let i = trial(h.state(), "An off-center mass");
    h.state_mut().load_trial(i);
    h.state_mut().set_tab(TAB_AXES);
    h.run();
    let body = h.state().live.body;
    let (_, p) = body.principal();
    let rect = h.get_by_label(FRAME).rect();
    let r = h.state().r;
    let from = h.state().frame_view.tip_point(rect, &body, &r, 0);
    // the x′ arrow's tip toward principal axis 1's end on the viewer's side (a tip is dragged on the near side)
    let (_, _, toward) = h.state().frame_view.orbit.axes();
    let c = [p[0][0], p[1][0], p[2][0]];
    let sign = if (0..3).map(|i| c[i] * toward[i]).sum::<f64>() < 0.0 {
        -1.0
    } else {
        1.0
    };
    let target = h
        .state()
        .frame_view
        .tip_point(rect, &body, &col_matrix(c.map(|v| sign * v)), 0);
    drag_px(&mut h, from, (target.x - from.x, target.y - from.y));
    let r = h.state().r;
    let along: f64 = (0..3).map(|i| r[i][0] * p[i][0]).sum();
    assert!(along.abs() > 0.99, "x′ near principal axis 1: cos = {along}");
}

fn col_matrix(c: [f64; 3]) -> [[f64; 3]; 3] {
    [[c[0], 0.0, 0.0], [c[1], 0.0, 0.0], [c[2], 0.0, 0.0]]
}

#[test]
fn every_trial_runs_and_every_tab_draws() {
    let mut h = harness();
    for i in 0..h.state().trials.len() {
        h.state_mut().load_trial(i);
        h.state_mut().step(1.0);
        for tab in 0..TABS.len() {
            h.state_mut().set_tab(tab);
            h.run();
        }
    }
    let i = trial(h.state(), "Step it three ways");
    h.state_mut().load_trial(i);
    assert!(h.state().drift.is_some(), "the trial steps the three ways");
    h.state_mut().set_tab(TAB_ORIENTATION);
    h.run();
    h.get_by_label_contains("the body's orientation four ways");
    h.state_mut().step(0.5);
    h.state_mut().set_tab(TAB_COMPONENTS);
    h.run();
    h.get_by_label_contains("Where the body is");
}

#[test]
fn defaults_put_it_back_waiting_for_start() {
    let mut h = harness();
    let i = trial(h.state(), "Pull the point mass in");
    h.state_mut().load_trial(i);
    h.state_mut().step(1.0);
    let tab = h.state().state.tab;
    h.state_mut().defaults();
    h.run();
    let want = RigidTrial {
        tab,
        ..RigidTrial::default()
    };
    let page = h.state();
    let got = page.practice_state().unwrap().downcast_ref::<RigidTrial>().unwrap();
    assert_eq!(*got, want);
    assert!(!page.running());
    assert_eq!(page.t(), 0.0);
}

#[test]
fn a_practice_setup_loads() {
    let mut h = harness();
    let setup = RigidTrial {
        shape: vib_models::rigid_body::Shape::Cylinder,
        a: 0.05,
        c: 0.087,
        rate: 0.0,
        nudge: 0.0,
        tab: TAB_AXES,
        ..RigidTrial::default()
    };
    h.state_mut().load_setup(&setup);
    h.run();
    assert_eq!(h.state().live.body.shape, vib_models::rigid_body::Shape::Cylinder);
    h.get_by_label("Radius a");
    h.get_by_label("Length c (z)");
    assert_eq!(
        h.query_all_by_label("Side b (y)").count(),
        0,
        "a cylinder has no side b"
    );
}

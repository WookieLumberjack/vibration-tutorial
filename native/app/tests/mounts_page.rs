//! Rigid body on mounts, ported: run headless, as `tests/test_mounts_page.py` runs the Python page. Its controls are
//! found through AccessKit, as a screen reader finds them; a pull and a grip are dragged with the pointer on the drawn
//! box; a mode let go, a run up, points landing, Defaults and a practice setup are driven through the page.

use eframe::egui::Pos2;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::data;
use vib_app::look;
use vib_app::mounts_page::{MountsPage, TABS};
use vib_app::page::Page;
use vib_models::mounts_trials::{Against, MountsTrial, Start, TAB_FORCE};
use vib_models::rigid_mounts::Excitation;

fn harness() -> Harness<'static, MountsPage> {
    let theme = data::themes().remove(0);
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut MountsPage| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        MountsPage::new(),
    );
    h.run();
    h
}

fn trial(page: &MountsPage, name: &str) -> usize {
    page.trials
        .iter()
        .position(|t| t.name == name)
        .unwrap_or_else(|| panic!("no trial {name}"))
}

/// Drag on the drawn box from the grip (or the box) `name` by `by` px, in steps; let go if `drop`.
fn drag(h: &mut Harness<'static, MountsPage>, name: &str, by: (f32, f32), drop: bool) -> Pos2 {
    let rect = h.get_by_label("The box on its mounts").rect();
    let from = h.state().press_point(rect, name);
    let to = from + eframe::egui::vec2(by.0, by.1);
    h.hover_at(from);
    h.run();
    h.drag_at(from);
    h.run();
    for k in 1..=4 {
        h.hover_at(from + (to - from) * (k as f32 / 4.0));
        h.run();
    }
    if drop {
        h.drop_at(to);
        h.run();
    }
    to
}

#[test]
fn every_control_is_named_and_it_opens_at_rest() {
    let h = harness();
    for name in [
        "Mass m",
        "Length l",
        "Width w",
        "Height h",
        "Center of mass ahead",
        "Fore and aft, half sx",
        "Either side, half sy",
        "Below the center of mass d",
        "Tilt toward the middle β",
        "Stiffness along, ka",
        "Across over along, ρs",
        "Damping ζ",
        "Load",
        "Speed",
        "Unbalance mₑe",
        "Axis tilt γ",
        "Its inertia Jp",
        "Run up/down in",
        "Run up",
        "Run down",
        "Trial",
        "Playback speed",
        "The box on its mounts",
        "The forces on the box",
        "The six modes",
        "Let the box go in mode 1",
        "Let the box go in mode 6",
        "Against",
        "Show the curves",
        "Clear points",
    ] {
        h.get_by_label(name);
    }
    for tab in TABS {
        h.get_by_label(tab);
    }
    let page = h.state();
    assert!(!page.running && page.live.t == 0.0, "it waits for Start");
    assert_eq!(page.trials.len(), 8, "all of the Python's trials");
    assert!(h.query_by_label("Torque τ").is_none(), "only a torque has one");
    assert_eq!(page.points.len(), 1, "the system as it opened, landed");
}

#[test]
fn the_load_shows_its_own_box() {
    let mut h = harness();
    h.state_mut().state.excitation = Excitation::Torque;
    h.run();
    h.get_by_label("Torque τ");
    assert!(h.query_by_label("Unbalance mₑe").is_none());
}

#[test]
fn a_row_of_the_table_lets_the_box_go_in_its_mode() {
    let mut h = harness();
    h.get_by_label("Let the box go in mode 5").click();
    h.run();
    let page = h.state_mut();
    assert!(page.running, "letting it go sets it going");
    // mode 5 of the level box is its bounce: z alone
    let q = page.live.q().to_vec();
    assert!(q[2].abs() > 1e-4, "{q:?}");
    assert!(q[0].abs() + q[1].abs() < 1e-9 * q[2].abs(), "a pure bounce: {q:?}");
    page.run_for(0.2);
    assert!(page.live.q()[0].abs() < 1e-9, "and it stays one");
}

#[test]
fn a_pull_holds_the_box_and_letting_go_sets_it_swinging() {
    let mut h = harness();
    drag(&mut h, "box", (0.0, -30.0), false);
    let page = h.state();
    assert!(page.live.held, "held under the hand");
    assert!(page.live.q()[2] > 0.0, "pulled up: {:?}", page.live.q());
    let shown = vib_models::mounts_views::readout(&page.live);
    assert!(shown.starts_with("Held"), "{shown}");
    let rect = h.get_by_label("The box on its mounts").rect();
    let at = h.state().press_point(rect, "box");
    h.drop_at(at);
    h.run();
    let page = h.state_mut();
    assert!(!page.live.held && page.running, "a pluck sets it going");
    let z = page.live.q()[2];
    page.run_for(0.05);
    assert!(page.live.q()[2] < z, "it falls back: {} from {z}", page.live.q()[2]);
}

#[test]
fn the_grips_set_the_box_as_it_runs() {
    let mut h = harness();
    let i = trial(h.state(), "Run up through the modes");
    h.state_mut().load_trial(i);
    h.state_mut().run_for(1.0);
    h.run();
    let before = h.state().state.clone();
    drag(&mut h, "com", (25.0, 0.0), true);
    let after = h.state().state.clone();
    assert_ne!(after.offset, before.offset, "the center of mass moved");
    assert_eq!(h.state().live.layout.offset, after.offset, "the live box follows");
    let marks = h.state().live.edits.len();
    drag(&mut h, "mass", (0.0, -25.0), true);
    let page = h.state();
    assert!(page.state.mass > before.mass, "up: heavier ({} kg)", page.state.mass);
    assert_eq!(page.live.layout.body.mass, page.state.mass);
    assert!(page.running, "the run carries on through it");
    assert!(page.live.edits.len() >= marks, "the change is marked");
    let mounts = page.points.len();
    drag(&mut h, "mount", (0.0, 25.0), true);
    let page = h.state();
    assert!(page.state.drop > before.drop, "down: deeper ({} m)", page.state.drop);
    assert!(page.points.len() > mounts, "a point lands for the new depth");
}

#[test]
fn a_run_up_builds_the_floor_force_and_lights_its_button_until_it_gets_there() {
    let mut page = MountsPage::new();
    page.load_trial(trial(&page, "Run up through the modes"));
    assert!(page.run_up && page.live.ramping());
    assert_eq!(page.state.tab, TAB_FORCE);
    page.run_for(0.5 * page.state.ramp);
    assert!(page.clock(None).ends_with('▲'), "{}", page.clock(None));
    page.run_for(page.state.ramp);
    assert!(
        !page.run_up && !page.live.ramping(),
        "the ramp has ended: its button goes out"
    );
    assert!((page.live.rpm() - page.state.rpm).abs() < 1e-6);
    // the Python's numbers (`test_a_run_up_builds_the_floor_force_by_speed`), after 8.6 s
    page.run_for(8.6 - 1.5 * page.state.ramp);
    let (rpm, peaks) = page.force_turns();
    let total: Vec<f64> = peaks.iter().map(|p| p[4]).collect();
    let top = total.iter().fold(0.0f64, |a, b| a.max(*b));
    assert!((rpm[rpm.len() - 1] / 3000.0 - 1.0).abs() < 0.01);
    assert!(
        100.0 < top && top < 201.0,
        "run through in 6 s: lower than the steady 201 N ({top})"
    );
    let last = total[total.len() - 1];
    assert!(
        (last / 23.3 - 1.0).abs() < 0.15,
        "isolated: as the steady theory says ({last})"
    );
    page.ramp(false, true);
    assert!(page.run_down && !page.run_up);
    page.run_for(page.state.ramp + 0.5);
    assert_eq!(page.live.rpm(), 0.0);
}

#[test]
fn against_the_speed_a_spinning_disc_lands_points_as_it_runs_up() {
    let mut page = MountsPage::new();
    page.apply_trial(&MountsTrial {
        against: Against::Speed,
        start: Some(Start::RunUp),
        ..MountsTrial::default()
    });
    let landed = page.points.len();
    page.run_for(3.0);
    assert!(page.points.len() > landed + 5, "{} points", page.points.len());
    page.clear_points();
    assert_eq!(page.points.len(), 1, "the system now, landed again");
}

#[test]
fn defaults_put_it_back_as_it_opened() {
    let mut page = MountsPage::new();
    let opened = page.state.clone();
    page.load_trial(5);
    page.run_for(1.0);
    page.defaults();
    assert_eq!(
        page.state,
        MountsTrial {
            tab: page.state.tab,
            ..opened
        }
    );
    assert!(!page.running && page.live.t == 0.0);
}

#[test]
fn a_practice_setup_loads_as_its_state() {
    let mut page = MountsPage::new();
    let setup = MountsTrial {
        tilt: 12.0,
        drop: 0.05,
        ..MountsTrial::default()
    };
    page.load_setup(&setup);
    let state = page.practice_state().unwrap().downcast_ref::<MountsTrial>().unwrap();
    assert_eq!(state, &setup);
    assert_eq!(page.live.layout.tilt, 12f64.to_radians());
}

#[test]
fn every_glyph_has_a_font_on_every_tab() {
    let mut h = harness();
    h.state_mut().load_trial(6); // the tilted crank: a torque, its roll axis drawn
    h.state_mut().run_for(2.0);
    for (i, _) in TABS.iter().enumerate() {
        h.state_mut().set_tab(i);
        h.state_mut().state.theory = true;
        h.state_mut().state.curves = true;
        h.run();
    }
    h.check_accessibility();
}

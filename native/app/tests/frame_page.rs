//! Frame builder: run headless. Its controls
//! are found through AccessKit, as a screen reader finds them; the trials, building with the tools, Undo and Redo, a
//! pluck with the pointer, a tap, a mode started from either table, the shaker's frequency moved, Defaults and a
//! practice design are driven through the page.

use crate::helpers::page_harness_stepped;
use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::frame_page::{FramePage, Sel, TABS, Tool};
use vib_app::page::Page;
use vib_models::frame::{Kind, Support};
use vib_models::frame_views::{FrameState, Start, TAB_FORMULATIONS};
use vib_models::practice::Draw;

fn harness() -> Harness<'static, FramePage> {
    page_harness_stepped(FramePage::new())
}

/// Draws that always pick the same: a problem's `k`th choices.
struct Fixed(usize);

impl Draw for Fixed {
    fn below(&mut self, n: usize) -> usize {
        self.0 % n
    }
    fn permutation(&mut self, n: usize) -> Vec<usize> {
        (0..n).collect()
    }
    fn choose(&mut self, n: usize, k: usize) -> Vec<usize> {
        (0..n).take(k).collect()
    }
}

fn trial(page: &FramePage, name: &str) -> usize {
    page.trial_box
        .names
        .iter()
        .position(|t| t.starts_with(name))
        .unwrap_or_else(|| panic!("no trial {name}"))
}

#[test]
fn every_control_is_named_and_it_opens_on_the_cantilever_at_rest() {
    let mut h = harness();
    h.get_by_role_and_label(egui::accesskit::Role::ComboBox, "Mass");
    for name in [
        "Beams",
        "Damping ζ",
        "Grid",
        "Shake the frame",
        "Shaker node",
        "Shaker DOF",
        "Force F",
        "Frequency f",
        "Plotted node",
        "Plotted DOF",
        "Matrix",
        "Free DOFs only",
        "Shade by",
        "Trial",
        "The frame on its grid",
        "Speed",
        "Undo",
        "Redo",
        "Clear",
        "Delete",
    ] {
        h.get_by_label(name);
    }
    for tool in vib_app::frame_page::TOOLS {
        h.get_by_role_and_label(egui::accesskit::Role::Button, tool.name());
    }
    let page = h.state();
    assert!(!page.running, "it opens at rest, waiting for a pluck");
    assert_eq!(page.built().nodes.len(), 5, "the cantilever in four beams");
    for tab in 0..TABS.len() {
        h.state_mut().set_tab(tab);
        h.run_steps(3);
        h.check_accessibility();
    }
}

#[test]
fn every_trial_loads_and_every_tab_draws() {
    let mut h = harness();
    for i in 0..h.state().trial_box.names.len() {
        h.state_mut().load_trial(i);
        h.state_mut().run_for(0.2);
        for tab in 0..TABS.len() {
            h.state_mut().set_tab(tab);
            h.run_steps(2);
        }
        let page = h.state();
        let moves = page.state.start != Start::Rest || page.state.shake;
        assert_eq!(
            page.running, moves,
            "{}: a trial starts it unless at rest",
            page.trial_box.names[i]
        );
    }
}

#[test]
fn the_tools_build_a_frame_and_undo_takes_it_back() {
    let mut h = harness();
    h.state_mut().clear();
    h.run_steps(2);
    assert!(h.state().built().nodes.is_empty());
    let page = h.state_mut();
    page.set_tool(Tool::Node);
    page.click([0.0, 0.0]);
    page.click([1.0, 0.0]);
    assert_eq!(page.built().nodes.len(), 2);
    page.set_tool(Tool::Beam);
    page.click([0.0, 0.0]);
    page.click([1.0, 0.0]);
    page.click([1.0, 1.0]); // goes on from the last, making a node
    page.cancel();
    assert_eq!(page.built().nodes.len(), 3);
    assert_eq!(page.built().elements.iter().filter(|e| e.kind == Kind::Beam).count(), 2);
    page.set_tool(Tool::Support);
    page.click([0.0, 0.0]);
    assert_eq!(page.built().nodes[0].support, Support::Pinned);
    page.set_tool(Tool::Spring);
    page.click([1.0, 1.0]);
    page.click([2.0, 1.0]); // to the ground there
    assert!(
        page.built()
            .elements
            .iter()
            .any(|e| e.kind == Kind::Spring && e.j.is_none())
    );
    page.set_tool(Tool::Mass);
    page.click([1.0, 0.0]);
    assert!(page.built().elements.iter().any(|e| e.kind == Kind::Mass && e.i == 1));
    h.run_steps(2);
    let page = h.state_mut();
    let built = page.built().clone();
    assert!(page.worked.result.is_some(), "it solves");
    page.undo();
    page.undo();
    assert_ne!(page.built(), &built);
    page.redo();
    page.redo();
    assert_eq!(page.built(), &built);
    page.set_tool(Tool::Select);
    page.click([1.0, 1.0]);
    assert_eq!(page.selection, Some(Sel::Node(2)));
    page.delete_selected();
    assert_eq!(page.built().nodes.len(), 2, "a node goes, its elements with it");
    h.run_steps(2);
}

#[test]
fn a_pluck_with_the_pointer_holds_the_tip_and_letting_go_runs_it() {
    let mut h = harness();
    let rect = h.get_by_label("The frame on its grid").rect();
    // where the tip, node 5 at (1, 0), is on screen: found by the page's own transform
    let page = h.state();
    let tip = page.built().point(4);
    let at = |p: [f64; 2]| {
        // the canvas keeps aspect 1 about the fitted box's center
        let [x0, x1, y0, y1] = page.view_box;
        let scale = (rect.width() as f64 / (x1 - x0)).min(rect.height() as f64 / (y1 - y0));
        let c = rect.center();
        egui::pos2(
            c.x + ((p[0] - 0.5 * (x0 + x1)) * scale) as f32,
            c.y - ((p[1] - 0.5 * (y0 + y1)) * scale) as f32,
        )
    };
    let from = at(tip);
    let to = from + egui::vec2(0.0, -40.0);
    h.hover_at(from);
    h.run();
    h.drag_at(from);
    h.run();
    for k in 1..=4 {
        h.hover_at(from + (to - from) * (k as f32 / 4.0));
        h.run();
    }
    assert!(h.state().live.held.is_some(), "held under the hand");
    h.drop_at(to);
    h.run();
    let page = h.state();
    assert!(page.live.held.is_none() && page.running, "a pluck sets it going");
    assert!(page.handled(), "the reader has handled it");
}

#[test]
fn a_tap_and_a_pluck_set_it_going() {
    let mut h = harness();
    h.state_mut().tap(4);
    assert!(h.state().running);
    h.state_mut().run_for(0.05);
    assert!(h.state().live.t > 0.0);
    h.state_mut().reset();
    h.state_mut().pluck(4, 0.0, 0.05);
    assert!(h.state().running);
}

#[test]
fn a_mode_clicked_in_either_table_starts_it() {
    let mut h = harness();
    h.state_mut().start_mode(1, Start::Mode);
    assert!(h.state().running && h.state().state.mode == 1);
    h.state_mut().set_tab(TAB_FORMULATIONS);
    h.run_steps(2);
    h.state_mut().start_mode(0, Start::Damped);
    assert_eq!(h.state().state.start, Start::Damped);
    h.state_mut().run_for(0.1);
}

#[test]
fn the_shaker_switched_on_sets_it_going_and_its_frequency_moves() {
    let mut h = harness();
    let s = FrameState {
        shake: true,
        ..h.state().state.clone()
    };
    h.state_mut().changed(s);
    assert!(h.state().running, "switched on, it shakes the frame");
    h.state_mut().drag_freq(25.0);
    assert_eq!(h.state().state.freq_hz, 25.0);
    assert_eq!(h.state().live.drive.hz, 25.0, "the run follows");
    h.state_mut().set_tab(1);
    h.run_steps(2);
    h.state_mut().run_for(0.2);
}

#[test]
fn a_layout_change_stops_the_run_and_a_value_change_carries_it() {
    let mut h = harness();
    h.state_mut().pluck(4, 0.0, 0.05);
    h.state_mut().run_for(0.05);
    let f = h.state().built().clone();
    let z = f.zeta;
    h.state_mut().set_model(f.lumped, f.theory, z + 0.01);
    assert!(h.state().running, "a value change carries the motion on");
    h.state_mut().set_tool(Tool::Node);
    h.state_mut().click([0.5, 0.75]);
    assert!(!h.state().running, "a node added stops it at rest");
}

#[test]
fn defaults_put_it_back_and_keep_the_tab() {
    let mut h = harness();
    let first = h.state().state.clone();
    let i = trial(h.state(), "A portal frame");
    h.state_mut().load_trial(i);
    h.state_mut().run_for(0.2);
    h.state_mut().set_tab(TAB_FORMULATIONS);
    h.state_mut().defaults();
    h.run_steps(2);
    let page = h.state();
    assert_eq!(
        page.state,
        FrameState {
            tab: TAB_FORMULATIONS,
            ..first
        }
    );
    assert_eq!(page.live.t, 0.0);
    assert!(!page.running, "at rest, as it opened");
}

#[test]
fn a_practice_design_meets_its_goal_on_the_page() {
    for key in ["brace-spec", "damper-spec"] {
        let mut h = harness();
        let problem = vib_models::frame_problems::PROBLEMS
            .iter()
            .find(|p| p.key == key)
            .unwrap();
        let q = (problem.make)(&mut Fixed(1));
        let (goal, design, setup) = (q.goal.unwrap(), q.design.unwrap(), q.setup.unwrap());
        let state = |h: &Harness<'static, FramePage>| {
            h.state()
                .practice_state()
                .unwrap()
                .downcast_ref::<FrameState>()
                .unwrap()
                .clone()
        };
        h.state_mut().load_setup(&setup);
        h.run_steps(2);
        assert!(
            !goal(&state(&h)).iter().all(|r| r.met),
            "{key}: its setup doesn't meet it"
        );
        h.state_mut().load_setup(&design);
        h.run_steps(2);
        assert!(goal(&state(&h)).iter().all(|r| r.met), "{key}: its design does");
    }
}

#[test]
fn paused_the_trace_scrubs_the_frame_back() {
    let mut h = harness();
    h.state_mut().pluck(4, 0.0, 0.05);
    h.state_mut().run_for(0.3);
    let now = h.state().live.t;
    let shape_now = h.state_mut().canvas_view().q;
    h.state_mut().set_running(false);
    assert_eq!(h.state().scrub, Some(now), "paused: the scrub at now");
    assert_eq!(h.state().scrubbed(), None, "which is now");
    let then = h.state().live.records.t[h.state().live.records.len() / 3];
    h.state_mut().scrub = Some(then);
    let shape_then = h.state_mut().canvas_view().q;
    assert_ne!(shape_then, shape_now, "the frame as it was then");
    assert!(h.state().clock().contains("paused at"), "{}", h.state().clock());
    let text = h.state_mut().canvas_view().text;
    assert!(!text.contains(" now "), "{text}");
    assert!(
        h.state_mut().canvas_view().reactions.is_empty(),
        "no reactions: the record keeps no accelerations"
    );
    h.state_mut().set_running(true);
    assert_eq!(h.state().scrub, None, "running: back to now");
    assert_eq!(h.state_mut().canvas_view().q.len(), shape_now.len());
}

#[test]
fn ctrl_z_undoes_and_ctrl_shift_z_redoes() {
    // #950 U3-2: Ctrl+Z's shortcut matched Ctrl+Shift+Z too, so redo undid again.
    let mut h = harness();
    let page = h.state_mut();
    page.set_tool(Tool::Mass);
    page.click([1.0, 0.0]);
    let built = page.built().clone();
    h.run();
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Z);
    h.run();
    assert_ne!(h.state().built(), &built, "undone");
    assert!(h.state().can_redo());
    h.key_press_modifiers(egui::Modifiers::COMMAND | egui::Modifiers::SHIFT, egui::Key::Z);
    h.run();
    assert_eq!(h.state().built(), &built, "redone");
}

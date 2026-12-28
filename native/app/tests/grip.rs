//! The grips' hand cursor and halo (#950 B7): `grip::ring` under the pointer, off it, and held.

use eframe::egui::{self, CursorIcon, pos2};
use egui_kittest::Harness;
use vib_app::grip;

const AT: egui::Pos2 = egui::Pos2 { x: 100.0, y: 100.0 };

fn harness() -> Harness<'static, bool> {
    Harness::builder().with_size([200.0, 200.0]).build_ui_state(
        |ui, hot: &mut bool| {
            let (rect, _) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
            let painter = ui.painter_at(rect);
            let c = ui.visuals().text_color();
            *hot = grip::ring(&painter, AT, 6.0, ui.visuals().panel_fill, c);
        },
        false,
    )
}

fn cursor(h: &Harness<'_, bool>) -> CursorIcon {
    h.output().platform_output.cursor_icon
}

#[test]
fn the_open_hand_over_a_grip_and_none_off_it() {
    let mut h = harness();
    h.hover_at(pos2(160.0, 160.0));
    h.run();
    assert!(!*h.state(), "off the grip, it isn't hot");
    assert_eq!(cursor(&h), CursorIcon::Default);
    h.hover_at(pos2(AT.x + 5.0, AT.y));
    h.run();
    assert!(*h.state(), "on the grip, it's hot (its halo drawn)");
    assert_eq!(cursor(&h), CursorIcon::Grab);
}

#[test]
fn the_closed_hand_while_a_grip_is_held_and_not_after() {
    let mut h = harness();
    h.hover_at(AT);
    h.run();
    h.drag_at(AT);
    h.run();
    h.hover_at(pos2(AT.x + 3.0, AT.y + 3.0));
    h.run();
    assert_eq!(cursor(&h), CursorIcon::Grabbing, "held");
    h.drop_at(pos2(AT.x + 3.0, AT.y + 3.0));
    h.run();
    h.hover_at(pos2(AT.x + 2.0, AT.y + 2.0)); // the pointer moves on (kittest drops its hover at the release)
    h.run();
    assert_eq!(
        cursor(&h),
        CursorIcon::Grab,
        "let go, over it still: the open hand again"
    );
}

#[test]
fn a_press_elsewhere_dragged_over_a_grip_does_not_take_it() {
    let mut h = harness();
    let off = pos2(160.0, 160.0);
    h.hover_at(off);
    h.run();
    h.drag_at(off);
    h.run();
    h.hover_at(AT);
    h.run();
    assert!(!*h.state(), "a drag from elsewhere passing over it doesn't light it");
    assert_ne!(cursor(&h), CursorIcon::Grabbing);
}

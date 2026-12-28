//! `controls::number`, the number box every page draws: a drag on its label changes it, a drag on the field only
//! with Ctrl (Cmd) held, a click types a value, and its tooltip is read out as its description.

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};

use vib_app::controls;

fn harness(value: f64) -> Harness<'static, f64> {
    Harness::builder().with_size(egui::vec2(320.0, 120.0)).build_ui_state(
        |ui, v: &mut f64| {
            egui::Grid::new("form").num_columns(2).show(ui, |ui| {
                controls::number(ui, "Mass m:", v, (0.01, 100.0), 3, " kg", "The mass m.");
            });
        },
        value,
    )
}

/// A drag of `by` points to the right, from `from`.
fn drag(h: &mut Harness<'static, f64>, from: egui::Pos2, by: f32) {
    h.hover_at(from);
    h.run();
    h.drag_at(from);
    h.run();
    for k in 1..=4 {
        h.hover_at(from + egui::vec2(by * k as f32 / 4.0, 0.0));
        h.run();
    }
    h.drop_at(from + egui::vec2(by, 0.0));
    h.run();
}

#[test]
fn the_box_is_named_valued_and_described() {
    let h = harness(1.0);
    let node = h.get_by_label("Mass m");
    let n = node.accesskit_node();
    assert_eq!(n.value().as_deref(), Some("1 kg"));
    assert_eq!(n.description().as_deref(), Some("The mass m."), "the tooltip, read out");
}

#[test]
fn a_drag_on_the_label_changes_it() {
    let mut h = harness(1.0);
    let field = h.get_by_label("Mass m").rect();
    let label = egui::pos2(field.left() - 20.0, field.center().y); // the label, left of its box
    drag(&mut h, label, 40.0);
    assert!(*h.state() > 1.05, "dragged up: {}", h.state());
}

#[test]
fn a_drag_on_the_field_changes_it_only_with_ctrl() {
    let mut h = harness(1.0);
    let field = h.get_by_label("Mass m").rect().center();
    drag(&mut h, field, 40.0);
    assert_eq!(*h.state(), 1.0, "the field is for typing");
    h.event(egui::Event::ModifiersChanged(egui::Modifiers::COMMAND));
    drag(&mut h, field, 40.0);
    assert!(*h.state() > 1.05, "with Ctrl held: {}", h.state());
}

#[test]
fn a_click_types_a_value() {
    let mut h = harness(1.0);
    h.get_by_label("Mass m").click();
    h.run();
    h.get_by_label("Mass m").type_text("2.5");
    h.key_press(egui::Key::Enter);
    h.run();
    assert_eq!(*h.state(), 2.5);
}

#[test]
fn a_scaled_box_shows_and_keeps_its_units() {
    let mut h = Harness::builder().build_ui_state(
        |ui, v: &mut f64| {
            controls::Number::new("", v, (0.0, 100.0))
                .name("Gap")
                .scale(1e3)
                .suffix(" mm")
                .alone()
                .show(ui);
        },
        0.002,
    );
    h.run();
    assert_eq!(h.get_by_label("Gap").accesskit_node().value().as_deref(), Some("2 mm"));
}

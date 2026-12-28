//! F6's pointer and F7's ink over the page (#950 B7, decision 1): drawn, kept, cleared.

use eframe::egui::{self, Key, pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use vib_app::drawn::{BodyView, REST_X};
use vib_app::ink::Mode;
use vib_app::look;
use vib_app::shell::Shell;

fn harness() -> Harness<'static, Shell> {
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {}))
    });
    h.run();
    h.state_mut().hide_first_visits();
    h.state_mut().set_list(false);
    h.run();
    h
}

fn draw(h: &mut Harness<'_, Shell>, from: egui::Pos2, to: egui::Pos2) {
    h.hover_at(from);
    h.run();
    h.drag_at(from);
    h.run();
    for k in 1..=4 {
        h.hover_at(from + (to - from) * (k as f32 / 4.0));
        h.run();
    }
    h.drop_at(to);
    h.run();
}

#[test]
fn f7_draws_on_the_page_f7_again_keeps_it_and_esc_clears_it() {
    let mut h = harness();
    h.key_press(Key::F7);
    h.run();
    assert_eq!(h.state().ink().mode, Mode::Ink);
    h.get_by_label("Ink: drag to draw on the page");
    draw(&mut h, pos2(600.0, 400.0), pos2(800.0, 450.0));
    let strokes = &h.state().ink().strokes;
    assert_eq!(strokes.len(), 1, "one stroke");
    assert!(strokes[0].len() >= 3, "along the drag: {:?}", strokes[0]);

    h.key_press(Key::F7);
    h.run();
    assert_eq!(h.state().ink().mode, Mode::Off, "the mouse back to the page");
    assert_eq!(h.state().ink().strokes.len(), 1, "the ink kept");
    assert!(
        h.query_by_label("Ink: drag to draw on the page").is_none(),
        "the layer gone"
    );

    h.key_press(Key::Escape);
    h.run();
    assert!(!h.state().ink().active(), "Esc: the ink gone");
}

#[test]
fn ink_takes_the_drag_the_page_would_have_had() {
    // the Single oscillator's mass, plucked: a drag on it lets go running
    let pluck = |inked: bool| {
        let mut h = harness();
        if inked {
            h.key_press(Key::F7);
            h.run();
        }
        let body = h.get_by_label_contains("The mass on its spring and damper").rect();
        let mass = BodyView::screen(body, (REST_X, 0.0));
        draw(&mut h, mass, mass + egui::vec2(40.0, 0.0));
        (h.state_mut().page_mut().started(), h.state().ink().strokes.len())
    };
    assert!(pluck(false).0, "without ink the drag plucks the mass, and it runs");
    assert_eq!(pluck(true), (false, 1), "with ink it draws, and the page is left alone");
}

#[test]
fn f6_points_and_another_page_clears_the_ink() {
    let mut h = harness();
    h.key_press(Key::F7);
    h.run();
    draw(&mut h, pos2(600.0, 400.0), pos2(700.0, 420.0));
    h.key_press(Key::F6);
    h.run();
    assert_eq!(h.state().ink().mode, Mode::Pointer, "F6 from ink: the pointer");
    assert_eq!(h.state().ink().strokes.len(), 1, "the ink still there");
    let next = h.state().order()[1].attr.clone();
    h.state_mut().show(&next);
    h.run();
    assert!(h.state().ink().strokes.is_empty(), "drawn on the page left");
    assert_eq!(h.state().ink().mode, Mode::Pointer, "the pointer stays on");
    h.key_press(Key::F6);
    h.run();
    assert!(!h.state().ink().active());
}

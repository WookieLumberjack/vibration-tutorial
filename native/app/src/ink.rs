//! A pointer and ink over the page, for presenting (decision 1 of #950; the Python app's `gui/ink.py`): point at a
//! curve, or draw on the page.
//!
//! - **F6**, the pointer: a large dot in the theme's force color follows the mouse; every click goes through to
//!   the page under it.
//! - **F7**, ink: a layer over the page takes the mouse, and dragging draws (each stroke `INK_WIDTH` px, the force
//!   color). F7 again gives the mouse back to the page, the ink staying on the screen.
//! - **Esc** clears the ink and turns both off (taken only while there's a pointer or ink: otherwise Esc is a
//!   menu's or a box's). A page change clears the ink too: it was drawn on the old page.
//!
//! *Working on it:* the shell owns an `Ink`, turns it with `toggle` and `clear` from its keys, `page_changed` on a
//! page change, and calls `ui` after the page with the page's rect, so the layer lies over the page and not the
//! course list or the run bar. The ink is in screen points over that rect, so it stays put while the page runs
//! under it. Tested in `tests/ink.rs`.

use eframe::egui::{self, Color32, CursorIcon, Id, LayerId, Order, Pos2, Rect, Sense, Shape, Stroke};

/// px: an ink stroke's width.
pub const INK_WIDTH: f32 = 4.0;
/// px: the pointer's dot (its halo twice as wide).
pub const POINTER_RADIUS: f32 = 9.0;

/// What the layer over the page does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Off,
    Pointer,
    Ink,
}

/// The pointer's and the ink's state: the mode and the strokes drawn.
#[derive(Default)]
pub struct Ink {
    pub mode: Mode,
    pub strokes: Vec<Vec<Pos2>>,
    drawing: bool,
}

impl Ink {
    /// F6 / F7: that mode, or off if it's on. The ink stays either way.
    pub fn toggle(&mut self, mode: Mode) {
        self.mode = if self.mode == mode { Mode::Off } else { mode };
        self.drawing = false;
    }

    /// Esc: the ink gone, the pointer and ink off.
    pub fn clear(&mut self) {
        self.strokes.clear();
        self.mode = Mode::Off;
        self.drawing = false;
    }

    /// Another page shown: its ink was drawn on the page before.
    pub fn page_changed(&mut self) {
        self.strokes.clear();
        self.drawing = false;
    }

    /// Whether there's anything to show or for Esc to clear.
    pub fn active(&self) -> bool {
        self.mode != Mode::Off || !self.strokes.is_empty()
    }

    /// The layer over `page`: in ink mode it takes the mouse and draws; the strokes and the pointer painted on top.
    pub fn ui(&mut self, ctx: &egui::Context, page: Rect, color: Color32) {
        if !self.active() {
            return;
        }
        if self.mode == Mode::Ink {
            // an area over the page, in front of it, that takes the presses and drags the page would have had
            egui::Area::new(Id::unique("ink layer"))
                .order(Order::Foreground)
                .fixed_pos(page.min)
                .show(ctx, |ui| {
                    let (rect, response) = ui.allocate_exact_size(page.size(), Sense::drag());
                    let response = response.on_hover_cursor(CursorIcon::Crosshair);
                    response.widget_info(|| {
                        egui::WidgetInfo::labeled(egui::Role::Canvas, true, "Ink: drag to draw on the page")
                    });
                    if response.drag_started()
                        && let Some(p) = ctx.input(|i| i.pointer.press_origin())
                    {
                        self.strokes.push(vec![p]);
                        self.drawing = true;
                    }
                    if self.drawing
                        && response.dragged()
                        && let (Some(p), Some(stroke)) = (response.interact_pointer_pos(), self.strokes.last_mut())
                        && stroke.last() != Some(&p)
                    {
                        stroke.push(p.clamp(rect.min, rect.max));
                    }
                    if response.drag_stopped() {
                        self.drawing = false;
                    }
                    if response.clicked()
                        && let Some(p) = response.interact_pointer_pos()
                    {
                        self.strokes.push(vec![p]); // a click is a dot
                    }
                });
        }
        let painter = ctx
            .layer_painter(LayerId::new(Order::Tooltip, Id::unique("ink paint")))
            .with_clip_rect(page);
        let stroke = Stroke::new(INK_WIDTH, color);
        for s in &self.strokes {
            match s.as_slice() {
                [p] => {
                    painter.circle_filled(*p, 0.5 * INK_WIDTH, color);
                }
                pts => {
                    painter.add(Shape::line(pts.to_vec(), stroke));
                    // round ends and joins, as the Python's pen had
                    for p in [pts[0], pts[pts.len() - 1]] {
                        painter.circle_filled(p, 0.5 * INK_WIDTH, color);
                    }
                }
            }
        }
        if self.mode == Mode::Pointer
            && let Some(p) = ctx.pointer_hover_pos().filter(|p| page.contains(*p))
        {
            painter.circle_filled(p, 2.0 * POINTER_RADIUS, color.gamma_multiply(70.0 / 255.0));
            painter.circle_filled(p, POINTER_RADIUS, color);
        }
    }
}

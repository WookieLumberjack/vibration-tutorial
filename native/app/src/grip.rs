//! A grip under the pointer, the same in every drawing (#950 B7): the open hand over one, the closed hand while one
//! is held, and a halo round the grip the pointer is on, in the grip's own color, so the reader sees what a press
//! would take before pressing.
//!
//! *Working on it:* a drawing draws each grip with `ring` (in place of its circle): it reads the pointer from the
//! painter's context, so it needs no response and works where a drawing paints apart from its input. Which grip is
//! held is kept in egui's memory under the drawing's painter (its layer and clip rect), set where the press began,
//! so a drawing keeps no state for it. A body dragged whole calls `body` with whether the pointer is on it. Colors
//! are the caller's, from the theme. Tested in `tests/grip.rs`.

use eframe::egui::{self, CursorIcon, Painter, Pos2, Response, Stroke};

use crate::look;

/// px: how far past a grip's edge the pointer still counts as on it (the drawings' hit tests take 1.5 radii).
fn reach(r: f32) -> f32 {
    1.5 * r + 2.0
}

/// The key the held grip is kept under: the drawing's, by where it's painted (its clip rect, the same each frame).
fn key(painter: &Painter) -> egui::Id {
    let c = painter.clip_rect();
    egui::Id::unique((
        "grip held",
        painter.layer_id(),
        c.min.x as i32,
        c.min.y as i32,
        c.max.x as i32,
        c.max.y as i32,
    ))
}

/// Draw a grip at `at`, radius `r`: filled `fill`, ringed `edge`; with a halo when the pointer is on it or holds it,
/// and the hand cursor to match. Returns whether it's hot (under the pointer, or held).
pub fn ring(painter: &Painter, at: Pos2, r: f32, fill: egui::Color32, edge: egui::Color32) -> bool {
    let ctx = painter.ctx();
    let key = key(painter);
    let (down, origin, pressed) = ctx.input(|i| {
        (
            i.pointer.primary_down(),
            i.pointer.press_origin(),
            i.pointer.primary_pressed(),
        )
    });
    let mine = |p: Pos2| painter.clip_rect().contains(p) && ctx.layer_id_at(p) == Some(painter.layer_id());
    // a press on this grip marks it held (the grip then moves with the pointer, so the mark, not the distance, says
    // which it is); letting go clears it
    if pressed && origin.is_some_and(|o| mine(o) && o.distance(at) <= reach(r)) {
        ctx.data_mut(|d| d.insert_temp(key, at));
    }
    if !down {
        ctx.data_mut(|d| d.remove::<Pos2>(key));
    }
    let holding = down && ctx.data(|d| d.get_temp::<Pos2>(key)).is_some();
    let over = ctx
        .pointer_hover_pos()
        .is_some_and(|p| mine(p) && p.distance(at) <= reach(r));
    let hot = if holding { over } else { over && !down };
    if hot {
        painter.circle_stroke(at, r + 3.5, Stroke::new(3.0, edge.gamma_multiply(0.45)));
    }
    painter.circle(at, r, fill, look::stroke(if hot { 2.5 } else { 2.0 }, edge));
    if holding {
        ctx.set_cursor_icon(CursorIcon::Grabbing);
    } else if hot {
        ctx.set_cursor_icon(CursorIcon::Grab);
    }
    hot
}

/// The hand cursor for a body dragged whole: open while the pointer is `on` it, closed while it's dragged.
pub fn body(response: &Response, on: bool) {
    if response.dragged() {
        response.ctx.set_cursor_icon(CursorIcon::Grabbing);
    } else if on && response.hovered() {
        response.ctx.set_cursor_icon(CursorIcon::Grab);
    }
}

//! Shock and earthquakes' shaking table drawn (`gui/table_view.py`): the table, the building swaying on it, and the row
//! of oscillators as reeds, on the table or on a floor's shelf.
//!
//! `TableView` draws `vib_models::shock_views::TablePicture`: the table, each story's columns and each floor's slab,
//! the reeds (each bent by its spring's force, its tip solid once its peak is reached), the picked reed's tip ringed,
//! and a handle on each floor. It only draws and reports what the hand does (`TableDid`): a drag on a floor's handle
//! takes it, then moves it (display units sideways since it was taken, + to the right), then lets it go; a click on a
//! reed's tip picks it. What a drag means is the page's (`shock_page::STORY`).

use crate::look;
use eframe::egui::{self, Color32, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use vib_models::plot::Curve;
use vib_models::shock_views::{Spot, TablePicture};

const GRIP_R: f64 = 0.08; // a handle's radius, and how near a press must be (display units)
const PICK_R: f64 = 0.15; // how near a reed's tip a click picks it

pub const NAME: &str = "The shaking table, the building and the row of oscillators on it";

/// The colors it's drawn in, the theme's.
pub struct TablePaint {
    pub structure: Color32,
    pub slab: Color32,
    pub reed: Color32,
    pub strong: Color32,
    pub background: Color32,
}

/// What the hand did this frame.
#[derive(Clone, Debug, PartialEq)]
pub enum TableDid {
    Picked(usize),
    GripTaken(usize),
    /// The floor and the distance dragged sideways since it was taken (display units, + to the right).
    GripMoved(usize, f64),
    GripReleased(usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Hand {
    Floor(usize, f64),
    Pick(usize),
}

#[derive(Default)]
pub struct TableView {
    pub picture: Option<TablePicture>,
    hand: Option<Hand>,
}

/// The view's extent in display units: the table, the floors and the reeds' tips, with a margin (`show_picture`).
fn extent(p: &TablePicture) -> (f64, f64, f64, f64) {
    let (x0, y0, x1, _) = p.table;
    let high = |c: &Curve| {
        c.y.iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let floors = if p.floors.y.is_empty() { 1.0 } else { high(&p.floors) };
    let top = floors.max(high(&p.tips));
    (x0 - 0.1, y0 - 0.1, x1 + 0.1, top + 0.3)
}

impl TableView {
    pub fn held(&self) -> bool {
        self.hand.is_some()
    }

    /// The display-units-to-screen map for a view drawn in `rect`: the picture fitted in, its aspect kept, centered.
    #[allow(clippy::type_complexity)] // two closures, each way between display units and pixels
    pub fn mapping(
        rect: Rect,
        p: &TablePicture,
    ) -> (impl Fn((f64, f64)) -> Pos2 + use<>, impl Fn(Pos2) -> (f64, f64) + use<>) {
        let (x0, y0, x1, y1) = extent(p);
        let scale = (f64::from(rect.width()) / (x1 - x0)).min(f64::from(rect.height()) / (y1 - y0));
        let mid = rect.center();
        let (cx, cy) = (0.5 * (x0 + x1), 0.5 * (y0 + y1));
        (
            move |(x, y): (f64, f64)| pos2(mid.x + ((x - cx) * scale) as f32, mid.y - ((y - cy) * scale) as f32),
            move |q: Pos2| (cx + f64::from(q.x - mid.x) / scale, cy - f64::from(q.y - mid.y) / scale),
        )
    }

    /// Where a floor's handle or a reed's tip is, in display units (tests drag and click them).
    pub fn spot(&self, kind: Spot, j: usize) -> Option<(f64, f64)> {
        let p = self.picture.as_ref()?;
        let (_, _, x, y) = p.spots.iter().find(|(k, i, _, _)| *k == kind && *i == j)?;
        let x = if kind == Spot::Floor {
            x + p.slab_width / 2.0
        } else {
            *x
        };
        Some((x, *y))
    }

    fn grab_at(&self, at: (f64, f64)) -> Option<Hand> {
        let p = self.picture.as_ref()?;
        let half = p.slab_width / 2.0;
        for (kind, j, x, y) in &p.spots {
            if *kind == Spot::Floor && (at.0 - x - half).powi(2) + (at.1 - y).powi(2) <= (1.6 * GRIP_R).powi(2) {
                return Some(Hand::Floor(*j, at.0));
            }
        }
        let (mut best, mut near) = (None, PICK_R * PICK_R);
        for (j, (x, y)) in p.tips.x.iter().zip(&p.tips.y).enumerate() {
            let d = (x - at.0).powi(2) + (y - at.1).powi(2);
            if d <= near {
                best = Some(j);
                near = d;
            }
        }
        best.map(Hand::Pick)
    }

    /// Draw `picture` in `height` px; what the hand did.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        height: f32,
        picture: TablePicture,
        paint: &TablePaint,
        tip: &str,
    ) -> Vec<TableDid> {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, NAME));
        let response = crate::rich::tip(response, tip);
        let (_, from) = Self::mapping(rect, &picture);
        self.picture = Some(picture);
        crate::grip::body(
            &response,
            response.hover_pos().is_some_and(|q| self.grab_at(from(q)).is_some()),
        );
        let mut did = Vec::new();
        // what's under the press, as Qt takes it there (egui starts a drag a few pixels on)
        let pressed_at = ui
            .input(|i| i.pointer.press_origin())
            .or(response.interact_pointer_pos());
        if (response.drag_started() || response.clicked())
            && self.hand.is_none()
            && let Some(q) = pressed_at
        {
            self.hand = self.grab_at(from(q));
            if let Some(Hand::Floor(j, _)) = self.hand {
                did.push(TableDid::GripTaken(j));
            }
        }
        if let (Some(Hand::Floor(j, start)), Some(q)) = (self.hand, response.interact_pointer_pos())
            && response.dragged()
        {
            did.push(TableDid::GripMoved(j, from(q).0 - start));
        }
        if response.drag_stopped() || response.clicked() {
            match self.hand.take() {
                Some(Hand::Pick(j)) => did.push(TableDid::Picked(j)),
                Some(Hand::Floor(j, _)) => did.push(TableDid::GripReleased(j)),
                None => {}
            }
        }
        self.paint(ui, rect, paint);
        did
    }

    fn paint(&self, ui: &egui::Ui, rect: Rect, paint: &TablePaint) {
        let Some(p) = &self.picture else {
            return;
        };
        let (to, _) = Self::mapping(rect, p);
        let painter = ui.painter_at(rect);
        let scale = to((1.0, 0.0)).x - to((0.0, 0.0)).x; // px a display unit
        let s = paint.structure;
        let (x0, y0, x1, y1) = p.table;
        let fill = Color32::from_rgba_unmultiplied(s.r(), s.g(), s.b(), 70);
        painter.rect(
            Rect::from_two_pos(to((x0, y0)), to((x1, y1))),
            0.0,
            fill,
            look::stroke(1.5, s),
            egui::StrokeKind::Middle,
        );
        let line = |c: &Curve, stroke: Stroke| {
            for run in runs(c) {
                painter.add(Shape::line(run.iter().map(|q| to(*q)).collect(), stroke));
            }
        };
        line(&p.columns, look::stroke(1.5, s));
        let half = p.slab_width / 2.0;
        for (x, y) in p.floors.x.iter().zip(&p.floors.y) {
            painter.line_segment([to((x - half, *y)), to((x + half, *y))], look::stroke(6.0, paint.slab));
        }
        line(&p.shelf, look::stroke(3.0, s));
        line(&p.reeds, look::stroke(2.0, paint.reed));
        for (j, (x, y)) in p.tips.x.iter().zip(&p.tips.y).enumerate() {
            let solid = p.reached.get(j).copied().unwrap_or(false);
            painter.circle(
                to((*x, *y)),
                4.5,
                if solid { paint.reed } else { paint.background },
                look::stroke(1.5, paint.reed),
            );
        }
        if let (Some(x), Some(y)) = (p.picked.x.first(), p.picked.y.first()) {
            painter.circle_stroke(to((*x, *y)), 10.0, look::stroke(2.0, paint.strong));
        }
        for (kind, _, x, y) in &p.spots {
            if *kind == Spot::Floor {
                painter.circle(
                    to((x + half, *y)),
                    GRIP_R as f32 * scale,
                    paint.background,
                    look::stroke(2.0, paint.strong),
                );
            }
        }
    }
}

/// A curve's runs between its gaps (NaN), as points.
fn runs(c: &Curve) -> Vec<Vec<(f64, f64)>> {
    let mut out = Vec::new();
    let mut run = Vec::new();
    for (x, y) in c.x.iter().zip(&c.y) {
        if x.is_finite() && y.is_finite() {
            run.push((*x, *y));
        } else if !run.is_empty() {
            out.push(std::mem::take(&mut run));
        }
    }
    if !run.is_empty() {
        out.push(run);
    }
    out
}

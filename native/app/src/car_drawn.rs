//! The Quarter-car's car drawn driving (`gui/car_view.py`): the road going by, the tires, the wheels, the suspension
//! and the body, and grips that change the car as it drives.
//!
//! `CarView` draws `vib_models::quarter_car_views::CarPicture`: bottom to top, the road's profile, each tire (a
//! spring) up to its wheel, the suspension (a spring and a damper) up to the body, the body's rest level dashed, and
//! the body (the half car's as a beam over both wheels, pitching). The car stays put and the road goes by. The axes
//! aren't locked to one aspect (the view is wide and short), so the grips are sized in pixels.
//!
//! Grips: the body's top corner and the wheel's corner (drag up or right: heavier), the front spring and the front
//! damper (drag up: stiffer). It only draws and reports what the hand does (`CarDid`); what a drag means is the
//! page's (`quarter_car_page::GRIPS`).

use crate::look;
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use vib_models::plot::Curve;
use vib_models::quarter_car_views::{BODY_H, CarPicture, SUSP_H, SWING, TYRE_H, WHEEL_H};

const GRIP_PX: f32 = 6.0; // a grip's radius (pixels)
const Y_RANGE: (f64, f64) = (-SWING - 0.1, TYRE_H + WHEEL_H + SUSP_H + BODY_H + SWING + 0.25);

pub const NAME: &str = "The car driving over the road";

/// The colors it's drawn in, the theme's.
pub struct CarPaint {
    pub structure: Color32,
    pub body: Color32,
    pub wheel: Color32,
    pub grey: Color32,
    pub strong: Color32,
    pub muted: Color32,
    pub background: Color32,
}

/// What the hand did this frame.
#[derive(Clone, Debug, PartialEq)]
pub enum CarDid {
    GripTaken(String),
    /// The grip and how far it's been dragged since it was taken (display units, + to grow).
    GripMoved(String, f64),
    GripReleased(String),
}

#[derive(Default)]
pub struct CarView {
    pub picture: Option<CarPicture>,
    hand: Option<(String, (f64, f64))>,
}

impl CarView {
    pub fn held(&self) -> bool {
        self.hand.is_some()
    }

    /// The display-units-to-screen map for a view drawn in `rect`: the picture's x range across, `Y_RANGE` up.
    #[allow(clippy::type_complexity)] // two closures, each way between display units and pixels
    pub fn mapping(
        rect: Rect,
        p: &CarPicture,
    ) -> (impl Fn((f64, f64)) -> Pos2 + use<>, impl Fn(Pos2) -> (f64, f64) + use<>) {
        let (x0, x1) = p.x_range;
        let (y0, y1) = Y_RANGE;
        let sx = f64::from(rect.width()) / (x1 - x0);
        let sy = f64::from(rect.height()) / (y1 - y0);
        let (left, bottom) = (rect.left(), rect.bottom());
        (
            move |(x, y): (f64, f64)| pos2(left + ((x - x0) * sx) as f32, bottom - ((y - y0) * sy) as f32),
            move |q: Pos2| (x0 + f64::from(q.x - left) / sx, y0 + f64::from(bottom - q.y) / sy),
        )
    }

    /// Where a grip is, in display units (tests drag them).
    pub fn spot(&self, name: &str) -> Option<(f64, f64)> {
        let p = self.picture.as_ref()?;
        p.spots.iter().find(|(n, _, _)| n == name).map(|(_, x, y)| (*x, *y))
    }

    fn grab_at(&self, rect: Rect, q: Pos2) -> Option<String> {
        let p = self.picture.as_ref()?;
        let (to, _) = Self::mapping(rect, p);
        p.spots
            .iter()
            .find(|(_, x, y)| to((*x, *y)).distance(q) <= 1.6 * GRIP_PX)
            .map(|(n, _, _)| n.clone())
    }

    /// Draw `picture` in `height` px; what the hand did.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        height: f32,
        picture: CarPicture,
        paint: &CarPaint,
        tip: &str,
    ) -> Vec<CarDid> {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, NAME));
        let response = crate::rich::tip(response, tip);
        let (_, from) = Self::mapping(rect, &picture);
        self.picture = Some(picture);
        let mut did = Vec::new();
        // what's under the press, as Qt takes it there (egui starts a drag a few pixels on)
        let pressed_at = ui
            .input(|i| i.pointer.press_origin())
            .or(response.interact_pointer_pos());
        if response.drag_started()
            && self.hand.is_none()
            && let Some(q) = pressed_at
            && let Some(name) = self.grab_at(rect, q)
        {
            did.push(CarDid::GripTaken(name.clone()));
            self.hand = Some((name, from(q)));
        }
        if let (Some((name, start)), Some(q)) = (&self.hand, response.interact_pointer_pos())
            && response.dragged()
        {
            let (x, y) = from(q);
            let (dx, dy) = (x - start.0, y - start.1);
            let distance = if name == "sprung" || name == "unsprung" {
                dx + dy
            } else {
                dy
            };
            did.push(CarDid::GripMoved(name.clone(), distance));
        }
        if response.drag_stopped()
            && let Some((name, _)) = self.hand.take()
        {
            did.push(CarDid::GripReleased(name));
        }
        self.paint(ui, rect, paint);
        did
    }

    fn paint(&self, ui: &egui::Ui, rect: Rect, paint: &CarPaint) {
        let Some(p) = &self.picture else {
            return;
        };
        let (to, _) = Self::mapping(rect, p);
        let painter = ui.painter_at(rect);
        let line = |c: &Curve, stroke: Stroke| {
            for run in runs(c) {
                painter.add(Shape::line(run.iter().map(|q| to(*q)).collect(), stroke));
            }
        };
        line(&p.road, look::stroke(3.0, paint.structure));
        if let (Some(&x0), Some(&x1), Some(&y)) = (p.rest.x.first(), p.rest.x.last(), p.rest.y.first()) {
            painter.add(Shape::dashed_line(
                &[to((x0, y)), to((x1, y))],
                look::stroke(1.0, paint.grey),
                6.0,
                4.0,
            ));
        }
        for c in [&p.tyres, &p.springs, &p.dampers] {
            line(c, look::stroke(2.0, paint.structure));
        }
        for [x0, y0, x1, y1] in &p.wheels {
            painter.rect(
                Rect::from_two_pos(to((*x0, *y0)), to((*x1, *y1))),
                0.0,
                paint.wheel,
                look::stroke(1.5, paint.structure),
                egui::StrokeKind::Middle,
            );
        }
        // the outline closed on its first point; egui fills a convex polygon wound clockwise on the screen
        let mut outline: Vec<Pos2> = p.body.x.iter().zip(&p.body.y).map(|(x, y)| to((*x, *y))).collect();
        outline.pop();
        outline.reverse();
        painter.add(Shape::convex_polygon(
            outline,
            paint.body,
            look::stroke(1.5, paint.structure),
        ));
        let font = FontId::proportional(12.0);
        for (name, x, y) in &p.spots {
            let at = to((*x, *y));
            crate::grip::ring(&painter, at, GRIP_PX, paint.background, paint.strong);
            let said = p.values.iter().find(|(n, _)| n == name).map_or("", |(_, v)| v.as_str());
            // each label beside its grip, away from the others: the body's above its corner to the left, the
            // spring's to its left, the damper's and the wheel's to their right
            let (anchor, off) = match name.as_str() {
                "sprung" => (Align2::RIGHT_BOTTOM, vec2(-1.5 * GRIP_PX, -1.5 * GRIP_PX)),
                "spring" => (Align2::RIGHT_CENTER, vec2(-1.5 * GRIP_PX, 0.0)),
                "damper" => (Align2::LEFT_CENTER, vec2(1.5 * GRIP_PX, 0.0)),
                _ => (Align2::LEFT_TOP, vec2(1.5 * GRIP_PX, 0.0)),
            };
            // kept inside the drawing: in the half car the rear damper's ran off the right edge (#950 A11)
            let galley = painter.layout_no_wrap(said.to_string(), font.clone(), paint.muted);
            let mut rect = anchor.anchor_size(at + off, galley.size());
            let clip = painter.clip_rect();
            // past an edge: under its grip instead, on a backdrop (beside it, pushed back in, it sat on the grip)
            if rect.right() > clip.right() - 2.0 || rect.left() < clip.left() + 2.0 {
                rect = Align2::CENTER_TOP.anchor_size(at + vec2(0.0, 1.5 * GRIP_PX), galley.size());
                rect = rect.translate(vec2((clip.right() - 2.0 - rect.right()).min(0.0), 0.0));
                rect = rect.translate(vec2((clip.left() + 2.0 - rect.left()).max(0.0), 0.0));
                painter.rect_filled(rect.expand(1.0), 2.0, paint.background.gamma_multiply(0.85));
            }
            painter.galley(rect.min, galley, paint.muted);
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

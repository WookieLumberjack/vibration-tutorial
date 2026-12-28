//! Variability's bladed disk drawn (`gui/ring_view.py`): the ring running under its engine-order force, each blade
//! shaded by its share of the largest response, with handles that change a blade's stiffness and the coupling.
//!
//! `RingView` draws `vib_models::variability_views::RingPicture`: the disk, each blade's spring to it and its mass,
//! the coupling springs, the forces' arrows, the picked blade ringed, and a handle on each blade's spring and on one
//! coupling spring. It only draws and reports what the hand does (`RingDid`): a drag on a handle takes it, then moves
//! it (display units outward since it was taken, + to grow), then lets it go; a click on a blade picks it. What a drag
//! means is the page's (`variability_page::grip`).

use crate::look;
use eframe::egui::{self, Color32, Pos2, Rect, Sense, Shape, pos2, vec2};
use vib_models::plot::Curve;
use vib_models::variability_views::{BLADE_R, DISK_R, RingPicture};

const GRIP_R: f64 = 0.06; // a handle's radius, and how near a press must be (display units)
const PICK_R: f64 = 0.12; // how near a blade's mass a click picks it
const SPAN: f64 = BLADE_R + 0.35; // the view's half-width

pub const NAME: &str = "The bladed disk, running under its engine-order force";

/// The colors it's drawn in, the theme's.
pub struct RingPaint {
    pub structure: Color32,
    pub grey: Color32,
    pub force: Color32,
    pub strong: Color32,
    pub background: Color32,
}

/// What the hand did this frame.
#[derive(Clone, Debug, PartialEq)]
pub enum RingDid {
    Picked(usize),
    GripTaken(&'static str, usize),
    /// The handle, its blade and the distance dragged outward since it was taken (display units).
    GripMoved(&'static str, usize, f64),
    GripReleased(&'static str, usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Hand {
    Grip(&'static str, usize, (f64, f64)),
    Pick(usize),
}

#[derive(Default)]
pub struct RingView {
    pub picture: Option<RingPicture>,
    hand: Option<Hand>,
}

/// A color `share` of the way from a to b.
pub fn mix(a: Color32, b: Color32, share: f64) -> Color32 {
    let s = share.clamp(0.0, 1.0) as f32;
    let m = |x: u8, y: u8| (f32::from(x) + s * (f32::from(y) - f32::from(x))) as u8;
    Color32::from_rgb(m(a.r(), b.r()), m(a.g(), b.g()), m(a.b(), b.b()))
}

impl RingView {
    pub fn held(&self) -> bool {
        self.hand.is_some()
    }

    /// The display-units-to-screen map for a view drawn in `rect`: the ring fitted in, its aspect kept, centered.
    #[allow(clippy::type_complexity)] // two closures, each way between display units and pixels
    pub fn mapping(rect: Rect) -> (impl Fn((f64, f64)) -> Pos2 + use<>, impl Fn(Pos2) -> (f64, f64) + use<>) {
        let scale = f64::from(rect.width().min(rect.height())) / (2.0 * SPAN);
        let mid = rect.center();
        (
            move |(x, y): (f64, f64)| pos2(mid.x + (x * scale) as f32, mid.y - (y * scale) as f32),
            move |p: Pos2| (f64::from(p.x - mid.x) / scale, -f64::from(p.y - mid.y) / scale),
        )
    }

    /// Where a handle is (tests drag them).
    pub fn spot(&self, name: &str, j: usize) -> Option<(f64, f64)> {
        let p = self.picture.as_ref()?;
        p.spots
            .iter()
            .find(|(n, k, _, _)| n == name && *k == j)
            .map(|(_, _, x, y)| (*x, *y))
    }

    /// Where blade j's mass is drawn (tests click it).
    pub fn blade_point(&self, j: usize) -> Option<(f64, f64)> {
        let p = self.picture.as_ref()?;
        Some((*p.masses.x.get(j)?, *p.masses.y.get(j)?))
    }

    fn grab_at(&self, at: (f64, f64)) -> Option<Hand> {
        let p = self.picture.as_ref()?;
        for (name, j, x, y) in &p.spots {
            if (at.0 - x).powi(2) + (at.1 - y).powi(2) <= (1.6 * GRIP_R).powi(2) {
                let name: &'static str = if name == "blade" { "blade" } else { "coupling" };
                return Some(Hand::Grip(name, *j, at));
            }
        }
        let (mut best, mut near) = (None, PICK_R * PICK_R);
        for (j, (x, y)) in p.masses.x.iter().zip(&p.masses.y).enumerate() {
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
        picture: RingPicture,
        paint: &RingPaint,
        tip: &str,
    ) -> Vec<RingDid> {
        self.picture = Some(picture);
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, NAME));
        let response = crate::rich::tip(response, tip);
        let (_, from) = Self::mapping(rect);
        crate::grip::body(
            &response,
            response.hover_pos().is_some_and(|p| self.grab_at(from(p)).is_some()),
        );
        let mut did = Vec::new();
        // what's under the press, as Qt takes it there (egui starts a drag a few pixels on)
        let pressed_at = ui
            .input(|i| i.pointer.press_origin())
            .or(response.interact_pointer_pos());
        if (response.drag_started() || response.clicked())
            && self.hand.is_none()
            && let Some(p) = pressed_at
        {
            self.hand = self.grab_at(from(p));
            if let Some(Hand::Grip(name, j, _)) = self.hand {
                if name == "blade" {
                    did.push(RingDid::Picked(j));
                }
                did.push(RingDid::GripTaken(name, j));
            }
        }
        if let (Some(Hand::Grip(name, j, start)), Some(p)) = (self.hand, response.interact_pointer_pos())
            && response.dragged()
        {
            let at = from(p);
            let r = start.0.hypot(start.1).max(1e-9);
            let out = (start.0 / r, start.1 / r); // outward, where it was taken
            did.push(RingDid::GripMoved(
                name,
                j,
                (at.0 - start.0) * out.0 + (at.1 - start.1) * out.1,
            ));
        }
        if response.drag_stopped() || response.clicked() {
            match self.hand.take() {
                Some(Hand::Pick(j)) => did.push(RingDid::Picked(j)),
                Some(Hand::Grip(name, j, _)) => did.push(RingDid::GripReleased(name, j)),
                None => {}
            }
        }
        self.paint(ui, rect, paint);
        did
    }

    fn paint(&self, ui: &egui::Ui, rect: Rect, paint: &RingPaint) {
        let Some(p) = &self.picture else {
            return;
        };
        let (to, _) = Self::mapping(rect);
        let painter = ui.painter_at(rect);
        let scale = to((1.0, 0.0)).x - to((0.0, 0.0)).x; // px a display unit
        let s = paint.structure;
        let fill = Color32::from_rgba_unmultiplied(s.r(), s.g(), s.b(), 40);
        painter.circle(to((0.0, 0.0)), DISK_R as f32 * scale, fill, look::stroke(2.0, s));
        let strokes = [
            (&p.springs, look::stroke(1.5, s)),
            (&p.couplings, look::stroke(1.2, paint.grey)),
            (&p.forces, look::stroke(2.0, paint.force)),
        ];
        for (curve, stroke) in strokes {
            for run in runs(curve) {
                painter.add(Shape::line(run.iter().map(|q| to(*q)).collect(), stroke));
            }
        }
        if let (Some(x), Some(y)) = (p.picked.x.first(), p.picked.y.first()) {
            painter.circle_stroke(to((*x, *y)), 14.0, look::stroke(2.0, paint.strong));
        }
        for (j, (x, y)) in p.masses.x.iter().zip(&p.masses.y).enumerate() {
            let heat = p.heat.get(j).copied().unwrap_or(0.0);
            let square = Rect::from_center_size(to((*x, *y)), vec2(16.0, 16.0));
            painter.rect(
                square,
                0.0,
                mix(paint.background, paint.force, heat),
                look::stroke(1.5, paint.strong),
                egui::StrokeKind::Middle,
            );
        }
        for (_, _, x, y) in &p.spots {
            painter.circle(
                to((*x, *y)),
                GRIP_R as f32 * scale,
                paint.background,
                look::stroke(2.0, paint.strong),
            );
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

//! The live pendulum drawn (`gui/pendulum_view.py`): Pendulums' body, plucked and changed by its grips as it
//! swings. Each kind is drawn to scale in meters: a bob on a string, a rod on its pivot, a disk on a wire seen from
//! above (θ its twist), or a mass upright on an arm with a torsion spring at its foot. A dashed line marks rest, and a
//! faint ghost the linearized swing at the same moment.
//!
//! It only draws and reports what the hand does (`Did`); what a drag means is the page's (`pendulum_views::grip`,
//! `pivot_dragged`; `LivePendulum::hold`, `let_go`). A pluck takes the bob (the rod's far end, the disk's mark, the
//! upright mass) and turns it about the pivot. The grips (rings): on the string, rod or arm, slid along it for its
//! length (the disk's on its rim, its radius); on the bob's edge (up or out: heavier); on the spring (up: stiffer);
//! on the rod's pivot, slid along the rod. The view fits the pendulum's reach, only the half of the plane it swings
//! in while it swings within about 80° (`frame`), and holds still while a grip is dragged.

use crate::look;
use eframe::egui::{self, Color32, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use vib_models::grips::body_size;
use vib_models::pendulum::{Kind, Pendulum};

type Point = (f64, f64); // m
type Segment = [Point; 2];

const SPAN: f64 = 1.18; // the view's half-width, in reaches
const GRAB: f64 = 0.3; // how near the handle a press grabs it, in reaches
const GRIP_R: f64 = 0.045; // a grip's radius, in reaches
const GRIP_AT: f64 = 0.6; // the length grip's place along the string, rod or arm
const LIMIT: f64 = 179.0 * std::f64::consts::PI / 180.0; // the farthest it can be turned
const FULL_ABOVE: f64 = 80.0 * std::f64::consts::PI / 180.0; // the whole plane past this swing
const HALF_BELOW: f64 = 60.0 * std::f64::consts::PI / 180.0; // half of it under this
const BOB: f64 = 0.09; // the 1 kg bob's radius, in reaches

pub const TIP: &str = "<p>The pendulum, swinging (drawn to scale). The faint ghost is the linearized swing, sin θ ≈ \
θ, at the same moment: watch it drift ahead on a large swing.</p><p><b>Pluck it:</b> drag the bob (the rod's end, the \
disk's mark) round its pivot and let go. <b>Change it as it swings:</b> slide the ring on the string (rod, arm; the \
disk's rim) to change its length, drag the ring on the bob up for a heavier one, the ring on the spring up for a \
stiffer one, or slide the rod's pivot along it. The swing carries on: a shorter string swings faster at once, its \
angular momentum kept.</p>";

/// The colors it's drawn in, the theme's.
pub struct PendulumPaint {
    pub structure: Color32,
    pub mass: Color32,
    pub grey: Color32,
    pub faint: Color32,
    pub strong: Color32,
    pub background: Color32,
}

/// What the hand did this frame.
#[derive(Clone, Debug, PartialEq)]
pub enum Did {
    Grabbed,
    Turned(f64), // θ (rad), signed
    LetGo,
    GripTaken(&'static str),
    /// The grip, what its drag says: the length grip's, the pointer's distance from the pivot over where the grip
    /// was; the pivot's, meters slid toward the rod's far end; the others', reaches dragged, + to grow.
    GripMoved(&'static str, f64),
    GripReleased,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Hand {
    Pluck,
    Grip(&'static str, (f64, f64)),
}

pub struct PendulumView {
    pub pendulum: Pendulum,
    pub reach: f64, // m: the pivot to the body's farthest point
    pub theta: f64,
    pub full: bool,  // the whole plane shown, not the half it swings in
    range: [f64; 4], // x0, y0 (the bottom), width, height: meters
    hand: Option<Hand>,
}

impl Default for PendulumView {
    fn default() -> Self {
        let mut v = Self {
            pendulum: Pendulum::default(),
            reach: 1.0,
            theta: 0.0,
            full: false,
            range: [-1.0, -1.0, 2.0, 2.0],
            hand: None,
        };
        v.set_pendulum(Pendulum::default());
        v
    }
}

/// A support: a line from x0 to x1 at y with hatching on its far side (above it, or below if `down`).
fn hatch(x0: f64, x1: f64, y: f64, down: bool) -> Vec<[(f64, f64); 2]> {
    let step = (x1 - x0) / 6.0;
    let sign = if down { -1.0 } else { 1.0 };
    let mut out = vec![[(x0, y), (x1, y)]];
    for k in 0..7 {
        let x = x0 + k as f64 * step;
        out.push([(x, y), (x - step, y + sign * step.abs())]);
    }
    out
}

impl PendulumView {
    pub fn held(&self) -> bool {
        self.hand.is_some()
    }

    fn gripping(&self) -> bool {
        matches!(self.hand, Some(Hand::Grip(..)))
    }

    /// The pendulum drawn; the view fitted to it unless a grip is held.
    pub fn set_pendulum(&mut self, p: Pendulum) {
        self.pendulum = p;
        self.reach = if p.kind == Kind::Rod {
            p.pivot + p.length / 2.0
        } else {
            p.length
        };
        self.fit();
    }

    /// The swing's recent largest angle (rad): the whole plane past about 80°, half of it under about 60°.
    pub fn frame(&mut self, amplitude: f64) {
        if !self.full && amplitude > FULL_ABOVE {
            self.full = true;
        } else if self.full && amplitude < HALF_BELOW {
            self.full = false;
        }
        self.fit();
    }

    fn fit(&mut self) {
        if self.gripping() {
            return; // held still under the hand
        }
        let (p, r) = (self.pendulum, self.reach);
        let s = SPAN * r;
        let whole = p.kind == Kind::Torsion || !p.stable() || self.full;
        self.range = if whole {
            [-s, -s, 2.0 * s, 2.0 * s]
        } else if p.kind == Kind::Inverted {
            [-s, -0.2 * r, 2.0 * s, s + 0.2 * r]
        } else {
            [-s, -s, 2.0 * s, s + 0.2 * r]
        };
    }

    /// Where a point r reaches out along the body is, at angle θ (meters).
    fn point(&self, theta: f64, r: f64) -> (f64, f64) {
        let r = r * self.reach;
        match self.pendulum.kind {
            Kind::Simple | Kind::Rod => (r * theta.sin(), -r * theta.cos()),
            _ => (r * theta.sin(), r * theta.cos()), // up, or the disk's mark from its rest direction
        }
    }

    fn angle_at(&self, x: f64, y: f64) -> f64 {
        match self.pendulum.kind {
            Kind::Simple | Kind::Rod => x.atan2(-y),
            _ => x.atan2(y),
        }
    }

    fn bob_r(&self) -> f64 {
        BOB * self.reach * body_size(self.pendulum.mass, 1.0)
    }

    /// The body's line at θ, and its bob's center if it has one.
    fn shape(&self, theta: f64) -> (Segment, Option<Point>) {
        let p = self.pendulum;
        match p.kind {
            Kind::Rod => {
                let near = (p.pivot - p.length / 2.0) / self.reach;
                ([self.point(theta, near), self.point(theta, 1.0)], None)
            }
            Kind::Torsion => ([(0.0, 0.0), self.point(theta, 1.0)], None),
            _ => {
                let b = self.point(theta, 1.0);
                ([(0.0, 0.0), b], Some(b))
            }
        }
    }

    /// Where each grip the kind has is now (meters).
    pub fn grip_spots(&self) -> Vec<(&'static str, (f64, f64))> {
        let (p, th) = (self.pendulum, self.theta);
        let half = 0.5 * std::f64::consts::PI;
        match p.kind {
            Kind::Torsion => vec![
                ("length", self.point(th + half, 1.0)), // on the rim, a quarter turn round from the mark
                ("mass", self.point(th - half, 1.0)),
                ("spring", (0.0, -0.25 * self.reach)), // by the wire, at the center
            ],
            Kind::Rod => vec![
                ("length", self.point(th, 0.85)),
                ("mass", self.point(th, p.pivot / self.reach)), // at G, the rod's middle
                ("pivot", (0.0, 0.0)),
            ],
            _ => {
                let (bx, by) = self.point(th, 1.0);
                let r = self.bob_r();
                let mut spots = vec![
                    ("length", self.point(th, GRIP_AT)),
                    ("mass", (bx + 0.7 * r, by + 0.7 * r)), // on the bob's upper right
                ];
                if p.kind == Kind::Inverted {
                    spots.push(("spring", (0.14 * self.reach, -0.02 * self.reach)));
                }
                spots
            }
        }
    }

    /// Where a grip is (meters; tests press there).
    pub fn grip_spot(&self, name: &str) -> (f64, f64) {
        self.grip_spots()
            .into_iter()
            .find(|(n, _)| *n == name)
            .expect("a grip")
            .1
    }

    /// The pluck's handle: the bob, the rod's end, the disk's mark (meters; tests take it).
    pub fn handle(&self) -> (f64, f64) {
        self.point(self.theta, 1.0)
    }

    /// The meters-to-screen map for a view drawn in `rect`: the range fitted in, its aspect kept, centered.
    #[allow(clippy::type_complexity)] // two closures, each way between meters and pixels
    pub fn mapping(&self, rect: Rect) -> (impl Fn((f64, f64)) -> Pos2 + use<>, impl Fn(Pos2) -> (f64, f64) + use<>) {
        let [x0, y0, w, h] = self.range;
        let scale = (rect.width() as f64 / w).min(rect.height() as f64 / h);
        let (cx, cy) = (x0 + w / 2.0, y0 + h / 2.0);
        let mid = rect.center();
        (
            move |(x, y): (f64, f64)| pos2(mid.x + ((x - cx) * scale) as f32, mid.y - ((y - cy) * scale) as f32),
            move |p: Pos2| (cx + (p.x - mid.x) as f64 / scale, cy - (p.y - mid.y) as f64 / scale),
        )
    }

    fn grip_value(&self, name: &str, start: (f64, f64), at: (f64, f64)) -> f64 {
        if name == "length" {
            // L follows the hand: the pointer's distance from the pivot over the grip's
            return at.0.hypot(at.1) / start.0.hypot(start.1).max(1e-9);
        }
        let (dx, dy) = (at.0 - start.0, at.1 - start.1);
        if name == "pivot" {
            // meters along the rod toward its far end
            let (ux, uy) = self.point(self.theta, 1.0 / self.reach);
            return dx * ux + dy * uy;
        }
        (if name == "mass" { dx + dy } else { dy }) / self.reach
    }

    /// Draw it at θ (rad), the linearized ghost at `ghost` (None: hidden), in `height` px; what the hand did.
    pub fn ui(&mut self, ui: &mut egui::Ui, height: f32, ghost: Option<f64>, paint: &PendulumPaint) -> Vec<Did> {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        let response = response.on_hover_ui(|ui| {
            ui.set_max_width(320.0);
            crate::rich::label(ui, TIP, false);
        });
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, "The pendulum, swinging"));
        let mut did = Vec::new();
        let (_, from) = self.mapping(rect);
        let r = self.reach;
        // what's under the press, as Qt takes it there (egui starts a drag a few pixels on)
        let pressed_at = ui
            .input(|i| i.pointer.press_origin())
            .or(response.interact_pointer_pos());
        if response.drag_started()
            && let Some(p) = pressed_at
        {
            let at = from(p);
            let near = (1.5 * GRIP_R * r).powi(2);
            let grip = self
                .grip_spots()
                .into_iter()
                .find(|(_, (gx, gy))| (at.0 - gx).powi(2) + (at.1 - gy).powi(2) <= near);
            if let Some((name, _)) = grip {
                self.hand = Some(Hand::Grip(name, at));
                did.push(Did::GripTaken(name));
            } else {
                let (hx, hy) = self.handle();
                if (at.0 - hx).hypot(at.1 - hy) <= GRAB * r {
                    self.hand = Some(Hand::Pluck);
                    did.push(Did::Grabbed);
                }
            }
        }
        if let (Some(hand), Some(p)) = (self.hand, response.interact_pointer_pos())
            && (response.dragged() || response.drag_started())
        {
            let at = from(p);
            match hand {
                Hand::Grip(name, start) => did.push(Did::GripMoved(name, self.grip_value(name, start, at))),
                Hand::Pluck => {
                    let theta = self.angle_at(at.0, at.1).clamp(-LIMIT, LIMIT);
                    self.theta = theta;
                    did.push(Did::Turned(theta));
                }
            }
        }
        if response.drag_stopped() {
            match self.hand.take() {
                Some(Hand::Pluck) => did.push(Did::LetGo),
                Some(Hand::Grip(..)) => {
                    self.fit(); // now the hand is off it
                    did.push(Did::GripReleased);
                }
                None => {}
            }
        }
        self.paint(ui, rect, ghost, paint);
        did
    }

    fn paint(&self, ui: &egui::Ui, rect: Rect, ghost: Option<f64>, paint: &PendulumPaint) {
        let (to, _) = self.mapping(rect);
        let painter = ui.painter_at(rect);
        let (p, r) = (self.pendulum, self.reach);
        let scale = f64::from(to((1.0, 0.0)).x - to((0.0, 0.0)).x); // px a meter
        let segment = |a: (f64, f64), b: (f64, f64), stroke: Stroke| painter.line_segment([to(a), to(b)], stroke);
        let structure = look::stroke(1.5, paint.structure);
        // the disk, the support, the rest line, the spring
        match p.kind {
            Kind::Torsion => {
                let fill = Color32::from_rgba_unmultiplied(paint.mass.r(), paint.mass.g(), paint.mass.b(), 70);
                painter.circle(to((0.0, 0.0)), (r * scale) as f32, fill, look::stroke(2.0, paint.mass));
            }
            Kind::Inverted => {
                for [a, b] in hatch(-0.25 * r, 0.25 * r, -0.06 * r, true) {
                    segment(a, b, structure);
                }
            }
            _ => {
                for [a, b] in hatch(-0.25 * r, 0.25 * r, 0.0, false) {
                    segment(a, b, structure);
                }
            }
        }
        let rest_to = match p.kind {
            Kind::Torsion => 1.08 * r,
            Kind::Inverted => 1.1 * r,
            _ => -1.1 * r,
        };
        painter.extend(Shape::dashed_line(
            &[to((0.0, 0.0)), to((0.0, rest_to))],
            look::stroke(1.0, paint.grey),
            5.0,
            4.0,
        ));
        if p.kind == Kind::Inverted {
            let spiral: Vec<Pos2> = (0..120)
                .map(|i| {
                    let turn = 4.5 * std::f64::consts::PI * i as f64 / 119.0;
                    let rr = (0.04 + 0.022 * turn / std::f64::consts::PI) * r;
                    to((rr * turn.cos(), rr * turn.sin()))
                })
                .collect();
            painter.add(Shape::line(spiral, structure));
        }
        // the ghost, then the body
        let bob_px = (self.bob_r() * scale) as f32;
        if let Some(g) = ghost.filter(|g| g.is_finite())
            && self.hand.is_none()
        {
            let ([a, b], bob) = self.shape(g);
            segment(a, b, look::stroke(3.0, paint.faint));
            if let Some(c) = bob {
                painter.circle_stroke(to(c), bob_px, look::stroke(1.5, paint.faint));
            }
        }
        let ([a, b], bob) = self.shape(self.theta);
        let body = match p.kind {
            Kind::Rod => look::stroke(9.0, paint.mass),
            Kind::Torsion => look::stroke(3.0, paint.structure),
            _ => look::stroke(2.0, paint.structure),
        };
        segment(a, b, body);
        if let Some(c) = bob {
            painter.circle(to(c), bob_px, paint.mass, look::stroke(1.5, paint.structure));
        }
        painter.circle(
            to((0.0, 0.0)),
            (0.035 * r * scale) as f32,
            paint.background,
            look::stroke(1.0, paint.structure),
        );
        let g = (GRIP_R * r * scale) as f32;
        for (_, spot) in self.grip_spots() {
            painter.circle(to(spot), g, paint.background, look::stroke(2.0, paint.strong));
        }
    }
}

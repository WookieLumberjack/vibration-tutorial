//! Deriving the equations' bodies drawn (`gui/deriving_view.py`): the disc rolling on its sliding block, and the
//! double pendulum, each plucked and changed by its grips as it moves. Both are drawn to scale in meters.
//!
//! They only draw and report what the hand does (`Did`); what a drag means is the page's
//! (`deriving_views::grip`; the live models' `hold`, `let_go` and changes):
//!
//! - `DiscBlockView`: the wall and the floor, the block on its spring k₁ and damper c₁, the post on it and the disc on
//!   its spring k₂ and damper c₂, a spoke turning θ = s/r as it rolls; while the floor holds the block, a bar under
//!   it. A pluck takes the block or the disc and slides it (`Pulled(x, s)`, the other kept). The grips (rings): the
//!   block's corner and the disc's axle (up: heavier), the disc's rim (out: wider), each spring and damper (up:
//!   stiffer).
//! - `DoublePendulumView`: the pivot, the rods and bobs, the linear ghost (gray) and the twin (faint rings). A pluck
//!   takes a bob and turns it (`Turned(θ₁, θ₂)`: the upper about the pivot, the lower rod's angle kept, or the lower
//!   about the upper bob). The grips: on each rod (slid along it: its length) and on each bob's edge (up: heavier).
//!
//! Each fits its bodies, and holds still while a grip is dragged so the change is seen.

use crate::look;
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use vib_models::disc_block::{DiscBlock, Shape as Rolling};
use vib_models::double_pendulum::DoublePendulum;
use vib_models::grips::body_size;
use vib_models::text::{fmt, number};

type Point = (f64, f64); // m

pub const DISC_TIP: &str = "<p>The block on the floor, tied to the wall, and the disc rolling on it, tied to the post \
(drawn to scale). The spoke shows the disc turning, θ = s/r. A bar under the block shows the floor holding it \
still.</p><p><b>Pluck it:</b> drag the block or the disc along and let go. <b>Change it as it runs:</b> drag the ring \
on the block's corner or on the disc's axle up for more mass, the ring on the disc's rim out for a wider disc, or the \
rings on the springs and dampers up for stiffer ones. The motion carries on.</p>";
pub const PENDULUM_TIP: &str = "<p>The double pendulum (drawn to scale). The gray ghost is the linear model's swing \
from the same release; the faint rings are its twin, let go a millionth of a radian further over.</p><p><b>Pluck \
it:</b> drag either bob round and let go. <b>Change it as it swings:</b> slide the ring on a rod to change its \
length, or drag the ring on a bob up for a heavier one.</p>";

const GRIP_R: f64 = 0.012; // m: a grip's radius on the disc's drawing
const WALL: f64 = -0.32; // m: the wall's face, the block's rest left edge at 0
const BLOCK_W: f64 = 0.5; // m: the 2 kg block's size
const BLOCK_H: f64 = 0.12;
const REST_ON_BLOCK: f64 = 0.33; // m: the disc's axle at rest from the block's left edge
const POST_AT: f64 = 0.03; // m: the post from the block's left edge
pub const PULL_LIMIT: f64 = 0.08; // m: the farthest a hand slides the block or the disc
const SPAN_PAD: f64 = 0.04; // m
const HATCH: f64 = 0.03; // m: the floor's and the wall's hatching

/// The colors they're drawn in, the theme's.
pub struct DerivingPaint {
    pub structure: Color32,
    pub mass: [Color32; 2],
    pub grey: Color32,
    pub faint: Color32,
    pub strong: Color32,
    pub muted: Color32,
    pub background: Color32,
    pub friction: Color32,
}

/// What the hand did this frame.
#[derive(Clone, Debug, PartialEq)]
pub enum Did {
    Grabbed,
    Pulled(f64, f64), // the disc's: x, s (m)
    Turned(f64, f64), // the pendulum's: θ₁, θ₂ (rad)
    LetGo,
    GripTaken(&'static str),
    /// The grip, what its drag says: a radius's or a rod's, the pointer's distance from its center over where the
    /// grip was; the others', meters dragged up (the pendulum's bobs': reaches).
    GripMoved(&'static str, f64),
    GripReleased,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Hand {
    Body(&'static str, Point, Point), // what, where the press was, (x, s) or (θ₁, θ₂) then
    Grip(&'static str, Point),
}

/// px: the room the views' two-line values take at the top.
const VALUES_PX: f32 = 2.7 * crate::look::TEXT_PX;

/// The meters-to-screen map for a range [x0, y0, w, h] drawn in `rect` under its values: fitted in, its aspect
/// kept, centered.
#[allow(clippy::type_complexity)] // two closures, each way between meters and pixels
fn mapping(range: [f64; 4], rect: Rect) -> (impl Fn(Point) -> Pos2 + Copy, impl Fn(Pos2) -> Point + Copy) {
    // under the values' two lines at the top (`values`; #950 A11: drawn in meters, they ran into the body)
    let rect = Rect::from_min_max(rect.min + vec2(0.0, VALUES_PX.min(0.4 * rect.height())), rect.max);
    let [x0, y0, w, h] = range;
    let scale = (rect.width() as f64 / w).min(rect.height() as f64 / h);
    let (cx, cy) = (x0 + w / 2.0, y0 + h / 2.0);
    let mid = rect.center();
    (
        move |(x, y): Point| pos2(mid.x + ((x - cx) * scale) as f32, mid.y - ((y - cy) * scale) as f32),
        move |p: Pos2| (cx + (p.x - mid.x) as f64 / scale, cy - (p.y - mid.y) as f64 / scale),
    )
}

/// A spring from x0 to x1 at height y: straight leads, a zigzag between.
fn zigzag(x0: f64, x1: f64, y: f64, turns: usize, amp: f64) -> Vec<Point> {
    let lead = 0.12 * (x1 - x0);
    let (a, b) = (x0 + lead, x1 - lead);
    let mut out = vec![(x0, y), (a, y)];
    for i in 0..2 * turns {
        let sign = if i % 2 == 0 { amp } else { -amp };
        out.push((a + (i as f64 + 0.5) * (b - a) / (2 * turns) as f64, y + sign));
    }
    out.extend([(b, y), (x1, y)]);
    out
}

/// A damper from x0 to x1 at height y: a cylinder open to the right and a piston in it, as polylines.
fn dashpot(x0: f64, x1: f64, y: f64, half: f64) -> Vec<Vec<Point>> {
    let mid = 0.5 * (x0 + x1);
    let (left, right) = (mid - 0.03, mid + 0.025);
    vec![
        vec![(x0, y), (left, y)],
        vec![(left, y + half), (right, y + half)],
        vec![(left, y - half), (right, y - half)],
        vec![(left, y - half), (left, y + half)],
        vec![(mid + 0.005, y), (x1, y)],
        vec![(mid + 0.005, y - 0.7 * half), (mid + 0.005, y + 0.7 * half)],
    ]
}

/// A surface from x0 to x1 at y, hatched below it (or above it).
fn hatch(x0: f64, x1: f64, y: f64, below: bool) -> Vec<Vec<Point>> {
    let sign = if below { -1.0 } else { 1.0 };
    let mut out = vec![vec![(x0, y), (x1, y)]];
    let mut x = x0;
    while x <= x1 + 1e-9 {
        out.push(vec![(x, y), (x - HATCH, y + sign * HATCH)]);
        x += HATCH;
    }
    out
}

/// The wall's face at x from y0 to y1, hatched behind it.
fn wall(x: f64, y0: f64, y1: f64) -> Vec<Vec<Point>> {
    let mut out = vec![vec![(x, y0), (x, y1)]];
    let mut y = y0;
    while y <= y1 + 1e-9 {
        out.push(vec![(x, y), (x - HATCH, y - HATCH)]);
        y += HATCH;
    }
    out
}

fn lines(painter: &egui::Painter, to: impl Fn(Point) -> Pos2, pieces: &[Vec<Point>], stroke: Stroke) {
    for piece in pieces {
        painter.add(Shape::line(piece.iter().map(|p| to(*p)).collect(), stroke));
    }
}

/// The view's two-line values at its top left.
fn values(painter: &egui::Painter, at: Pos2, text: &str, color: Color32) {
    crate::shown::record("label", text);
    painter.text(
        at,
        Align2::LEFT_TOP,
        text,
        FontId::proportional(crate::look::TEXT_PX),
        color,
    );
}

/// The press, the drag and the release on `response`, mapped to meters by `from`: (the press's start, where the
/// pointer is now, whether it was let go).
fn pointer(ui: &egui::Ui, response: &egui::Response, from: impl Fn(Pos2) -> Point) -> (Option<Point>, Option<Point>) {
    // what's under the press, as Qt takes it there (egui starts a drag a few pixels on)
    let pressed = ui
        .input(|i| i.pointer.press_origin())
        .or(response.interact_pointer_pos());
    let started = response.drag_started().then(|| pressed.map(&from)).flatten();
    let now = (response.dragged() || response.drag_started())
        .then(|| response.interact_pointer_pos().map(&from))
        .flatten();
    (started, now)
}

// ------------------------------------------------------------------ the disc on the block

pub struct DiscBlockView {
    pub system: DiscBlock,
    pub x: f64,
    pub s: f64,
    pub stuck: bool,
    range: [f64; 4],
    hand: Option<Hand>,
}

impl Default for DiscBlockView {
    fn default() -> Self {
        let mut v = Self {
            system: DiscBlock::default(),
            x: 0.0,
            s: 0.0,
            stuck: false,
            range: [0.0, 0.0, 1.0, 1.0],
            hand: None,
        };
        v.fit();
        v
    }
}

impl DiscBlockView {
    pub fn held(&self) -> bool {
        self.hand.is_some()
    }

    fn gripping(&self) -> bool {
        matches!(self.hand, Some(Hand::Grip(..)))
    }

    fn block_size(&self) -> (f64, f64) {
        let k = body_size(self.system.block, 2.0);
        (BLOCK_W * k, BLOCK_H * k)
    }

    pub fn set_system(&mut self, p: DiscBlock) {
        self.system = p;
        self.fit();
    }

    fn top(&self) -> f64 {
        self.block_size().1 + 2.0 * self.system.radius + 0.1
    }

    fn fit(&mut self) {
        if self.gripping() {
            return; // held still under the hand
        }
        let (w, _) = self.block_size();
        let r = self.system.radius;
        let right = w.max(REST_ON_BLOCK + r) + PULL_LIMIT + SPAN_PAD;
        let top = self.top();
        self.range = [WALL - 0.06, -0.06, right - WALL + 0.06, top + 0.06];
    }

    pub fn values_text(&self) -> String {
        let p = &self.system;
        format!(
            "m₁ = {} kg, m₂ = {} kg, r = {}\nk₁ = {} N/m, k₂ = {} N/m, μ = {}",
            number(p.block, 3),
            number(p.disc, 3),
            fmt(p.radius, "m"),
            number(p.k1, 3),
            number(p.k2, 3),
            number(p.friction, 3)
        )
    }

    fn center(&self, x: f64, s: f64) -> Point {
        let (_, h) = self.block_size();
        (x + REST_ON_BLOCK + s, h + self.system.radius)
    }

    /// Where each grip is now (meters).
    pub fn grip_spots(&self) -> Vec<(&'static str, Point)> {
        let p = &self.system;
        let (w, h) = self.block_size();
        let (x, s) = (self.x, self.s);
        let (cx, cy) = self.center(x, s);
        let post = x + POST_AT;
        let a = 40f64.to_radians();
        vec![
            ("block", (x + w, h)),
            ("disc", (cx, cy + 0.35 * p.radius)),
            ("radius", (cx + p.radius * a.cos(), cy + p.radius * a.sin())),
            ("k1", (0.5 * (WALL + x), 0.68 * h)),
            ("c1", (0.5 * (WALL + x) - 0.03, 0.3 * h + 0.016)),
            ("k2", (post + 0.35 * (cx - p.radius - post), cy + 0.016)),
            ("c2", (post + 0.3 * (cx - post), cy - 0.035 - 0.016)),
        ]
    }

    /// Where a grip is, or the block's or the disc's middle ("block-body", "disc-body"), in meters (tests press there).
    pub fn press_point(&self, name: &str) -> Point {
        let (w, h) = self.block_size();
        match name {
            "block-body" => (self.x + 0.6 * w, 0.4 * h),
            "disc-body" => {
                let (cx, cy) = self.center(self.x, self.s);
                (cx - 0.4 * self.system.radius, cy)
            }
            _ => {
                self.grip_spots()
                    .into_iter()
                    .find(|(n, _)| *n == name)
                    .expect("a grip")
                    .1
            }
        }
    }

    fn grab_at(&self, at: Point) -> Option<&'static str> {
        let near = (1.5 * GRIP_R).powi(2);
        if let Some((name, _)) = self
            .grip_spots()
            .into_iter()
            .find(|(_, (gx, gy))| (at.0 - gx).powi(2) + (at.1 - gy).powi(2) <= near)
        {
            return Some(name);
        }
        let (w, h) = self.block_size();
        let (cx, cy) = self.center(self.x, self.s);
        if (at.0 - cx).hypot(at.1 - cy) <= self.system.radius {
            return Some("disc-body");
        }
        if self.x <= at.0 && at.0 <= self.x + w && (0.0..=h).contains(&at.1) {
            return Some("block-body");
        }
        None
    }

    /// The meters-to-screen map in `rect` (tests press through it).
    #[allow(clippy::type_complexity)]
    pub fn mapping(&self, rect: Rect) -> (impl Fn(Point) -> Pos2 + Copy, impl Fn(Pos2) -> Point + Copy) {
        mapping(self.range, rect)
    }

    /// Draw it in `height` px; what the hand did.
    pub fn ui(&mut self, ui: &mut egui::Ui, height: f32, paint: &DerivingPaint) -> Vec<Did> {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        let response = response.on_hover_ui(|ui| {
            ui.set_max_width(320.0);
            crate::rich::label(ui, DISC_TIP, false);
        });
        response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::Role::Image, true, "The disc rolling on the sliding block")
        });
        let mut did = Vec::new();
        let (_, from) = self.mapping(rect);
        let (started, now) = pointer(ui, &response, from);
        if let Some(at) = started
            && let Some(what) = self.grab_at(at)
        {
            if what.ends_with("-body") {
                self.hand = Some(Hand::Body(what, at, (self.x, self.s)));
                did.push(Did::Grabbed);
            } else {
                self.hand = Some(Hand::Grip(what, at));
                did.push(Did::GripTaken(what));
            }
        }
        if let (Some(hand), Some(at)) = (self.hand, now) {
            match hand {
                Hand::Body(what, start, (x0, s0)) => {
                    let dx = at.0 - start.0;
                    let pulled = if what == "block-body" {
                        ((x0 + dx).clamp(-PULL_LIMIT, PULL_LIMIT), s0)
                    } else {
                        (x0, (s0 + dx).clamp(-PULL_LIMIT, PULL_LIMIT))
                    };
                    (self.x, self.s) = pulled;
                    did.push(Did::Pulled(pulled.0, pulled.1));
                }
                Hand::Grip(name, start) => {
                    let value = if name == "radius" {
                        let (cx, cy) = self.center(self.x, self.s);
                        (at.0 - cx).hypot(at.1 - cy) / (start.0 - cx).hypot(start.1 - cy).max(1e-9)
                    } else {
                        at.1 - start.1
                    };
                    did.push(Did::GripMoved(name, value));
                }
            }
        }
        if response.drag_stopped() {
            match self.hand.take() {
                Some(Hand::Body(..)) => did.push(Did::LetGo),
                Some(Hand::Grip(..)) => {
                    self.fit(); // now the hand is off it
                    did.push(Did::GripReleased);
                }
                None => {}
            }
        }
        self.paint(ui, rect, paint);
        did
    }

    fn paint(&self, ui: &egui::Ui, rect: Rect, paint: &DerivingPaint) {
        let (to, _) = self.mapping(rect);
        let painter = ui.painter_at(rect);
        let px = f64::from(to((1.0, 0.0)).x - to((0.0, 0.0)).x); // px a meter
        let p = &self.system;
        let (w, h) = self.block_size();
        let (x, s, r) = (self.x, self.s, p.radius);
        let (cx, cy) = self.center(x, s);
        let post = x + POST_AT;
        let structure = look::stroke(1.5, paint.structure);
        let mut ground = hatch(WALL, WALL + 1.3, 0.0, true);
        ground.extend(wall(WALL, 0.0, h + 0.05));
        lines(&painter, to, &ground, structure);
        lines(
            &painter,
            to,
            &[zigzag(WALL, x, 0.68 * h, 6, 0.012), zigzag(post, cx, cy, 5, 0.01)],
            structure,
        );
        let mut dampers = dashpot(WALL, x, 0.3 * h, 0.012);
        dampers.extend(dashpot(post, cx - 0.4 * r, cy - 0.035, 0.009));
        lines(&painter, to, &dampers, structure);
        let fill = Color32::from_rgba_unmultiplied(paint.mass[0].r(), paint.mass[0].g(), paint.mass[0].b(), 70);
        painter.rect(
            Rect::from_two_pos(to((x, 0.0)), to((x + w, h))),
            0.0,
            fill,
            look::stroke(2.0, paint.mass[0]),
            egui::StrokeKind::Middle,
        );
        painter.line_segment(
            [to((post, h)), to((post, cy + 0.01))],
            look::stroke(4.0, paint.structure),
        );
        let (c, rp) = (to((cx, cy)), (r * px) as f32);
        if p.shape == Rolling::Ring {
            painter.circle_stroke(c, rp, look::stroke(6.0, paint.mass[1]));
        } else {
            painter.circle(c, rp, paint.mass[1], structure);
        }
        let theta = if p.spin() > 0.0 { s / r } else { 0.0 }; // rolling forward turns it clockwise
        painter.line_segment(
            [c, to((cx + 0.85 * r * theta.sin(), cy + 0.85 * r * theta.cos()))],
            look::stroke(2.5, paint.background),
        );
        painter.circle(
            c,
            (0.008 * px) as f32,
            paint.background,
            look::stroke(1.0, paint.structure),
        );
        if self.stuck {
            painter.line_segment(
                [to((x + 0.1 * w, -0.008)), to((x + 0.9 * w, -0.008))],
                look::stroke(6.0, paint.friction),
            );
        }
        let g = (GRIP_R * px) as f32;
        for (_, spot) in self.grip_spots() {
            painter.circle(to(spot), g, paint.background, look::stroke(2.0, paint.strong));
        }
        values(
            &painter,
            painter.clip_rect().left_top() + vec2(4.0, 2.0),
            &self.values_text(),
            paint.muted,
        );
    }
}

// ------------------------------------------------------------------ the double pendulum

pub struct DoublePendulumView {
    pub pendulum: DoublePendulum,
    pub angles: Point,
    pub ghost: Option<Point>,
    pub twin: Option<Point>,
    span: f64,
    hand: Option<Hand>,
}

impl Default for DoublePendulumView {
    fn default() -> Self {
        let mut v = Self {
            pendulum: DoublePendulum::default(),
            angles: (0.0, 0.0),
            ghost: None,
            twin: None,
            span: 1.0,
            hand: None,
        };
        v.fit();
        v
    }
}

impl DoublePendulumView {
    pub fn held(&self) -> bool {
        self.hand.is_some()
    }

    fn gripping(&self) -> bool {
        matches!(self.hand, Some(Hand::Grip(..)))
    }

    pub fn reach(&self) -> f64 {
        self.pendulum.upper_length + self.pendulum.lower_length
    }

    pub fn set_pendulum(&mut self, p: DoublePendulum) {
        self.pendulum = p;
        self.fit();
    }

    fn fit(&mut self) {
        if !self.gripping() {
            self.span = 1.12 * self.reach();
        }
    }

    pub fn values_text(&self) -> String {
        let p = &self.pendulum;
        format!(
            "m₁ = {} kg, m₂ = {} kg\nL₁ = {}, L₂ = {}",
            number(p.upper, 3),
            number(p.lower, 3),
            fmt(p.upper_length, "m"),
            fmt(p.lower_length, "m")
        )
    }

    fn points(&self, (th1, th2): Point) -> [f64; 4] {
        let p = &self.pendulum;
        let (x1, y1) = (p.upper_length * th1.sin(), -p.upper_length * th1.cos());
        [x1, y1, x1 + p.lower_length * th2.sin(), y1 - p.lower_length * th2.cos()]
    }

    fn radii(&self) -> (f64, f64) {
        let base = 0.07 * self.reach();
        (
            base * body_size(self.pendulum.upper, 1.0),
            base * body_size(self.pendulum.lower, 1.0),
        )
    }

    /// Where each grip is now (meters).
    pub fn grip_spots(&self) -> Vec<(&'static str, Point)> {
        let [x1, y1, x2, y2] = self.points(self.angles);
        let (r1, r2) = self.radii();
        vec![
            ("upper_length", (0.55 * x1, 0.55 * y1)),
            ("lower_length", (x1 + 0.55 * (x2 - x1), y1 + 0.55 * (y2 - y1))),
            ("upper", (x1 + 0.7 * r1, y1 + 0.7 * r1)),
            ("lower", (x2 + 0.7 * r2, y2 + 0.7 * r2)),
        ]
    }

    /// Where a grip is, or a bob ("upper-bob", "lower-bob"), in meters (tests press there).
    pub fn press_point(&self, name: &str) -> Point {
        let [x1, y1, x2, y2] = self.points(self.angles);
        match name {
            "upper-bob" => (x1, y1),
            "lower-bob" => (x2, y2),
            _ => {
                self.grip_spots()
                    .into_iter()
                    .find(|(n, _)| *n == name)
                    .expect("a grip")
                    .1
            }
        }
    }

    fn grab_at(&self, at: Point) -> Option<&'static str> {
        let near = (0.045 * self.reach()).powi(2);
        if let Some((name, _)) = self
            .grip_spots()
            .into_iter()
            .find(|(_, (gx, gy))| (at.0 - gx).powi(2) + (at.1 - gy).powi(2) <= near)
        {
            return Some(name);
        }
        let [x1, y1, x2, y2] = self.points(self.angles);
        let reach = 0.12 * self.reach();
        if (at.0 - x2).hypot(at.1 - y2) <= reach {
            return Some("lower-bob");
        }
        if (at.0 - x1).hypot(at.1 - y1) <= reach {
            return Some("upper-bob");
        }
        None
    }

    /// The meters-to-screen map in `rect` (tests press through it).
    #[allow(clippy::type_complexity)]
    pub fn mapping(&self, rect: Rect) -> (impl Fn(Point) -> Pos2 + Copy, impl Fn(Pos2) -> Point + Copy) {
        let s = self.span;
        mapping([-s, -s, 2.0 * s, 2.0 * s], rect)
    }

    fn turned(&self, what: &str, at: Point) -> Point {
        let (th1, th2) = self.angles;
        if what == "upper-bob" {
            (at.0.atan2(-at.1), th2)
        } else {
            let [x1, y1, _, _] = self.points(self.angles);
            (th1, (at.0 - x1).atan2(-(at.1 - y1)))
        }
    }

    /// Draw it in `height` px; what the hand did.
    pub fn ui(&mut self, ui: &mut egui::Ui, height: f32, paint: &DerivingPaint) -> Vec<Did> {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        let response = response.on_hover_ui(|ui| {
            ui.set_max_width(320.0);
            crate::rich::label(ui, PENDULUM_TIP, false);
        });
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, "The double pendulum, swinging"));
        let mut did = Vec::new();
        let (_, from) = self.mapping(rect);
        let (started, now) = pointer(ui, &response, from);
        if let Some(at) = started
            && let Some(what) = self.grab_at(at)
        {
            if what.ends_with("-bob") {
                self.hand = Some(Hand::Body(what, at, self.angles));
                did.push(Did::Grabbed);
            } else {
                self.hand = Some(Hand::Grip(what, at));
                did.push(Did::GripTaken(what));
            }
        }
        if let (Some(hand), Some(at)) = (self.hand, now) {
            match hand {
                Hand::Body(what, ..) => {
                    let angles = self.turned(what, at);
                    self.angles = angles;
                    did.push(Did::Turned(angles.0, angles.1));
                }
                Hand::Grip(name, start) => {
                    let value = match name {
                        "upper_length" => at.0.hypot(at.1) / start.0.hypot(start.1).max(1e-9),
                        "lower_length" => {
                            let [x1, y1, _, _] = self.points(self.angles);
                            (at.0 - x1).hypot(at.1 - y1) / (start.0 - x1).hypot(start.1 - y1).max(1e-9)
                        }
                        _ => (at.1 - start.1) / self.reach(),
                    };
                    did.push(Did::GripMoved(name, value));
                }
            }
        }
        if response.drag_stopped() {
            match self.hand.take() {
                Some(Hand::Body(..)) => did.push(Did::LetGo),
                Some(Hand::Grip(..)) => {
                    self.fit();
                    did.push(Did::GripReleased);
                }
                None => {}
            }
        }
        self.paint(ui, rect, paint);
        did
    }

    fn paint(&self, ui: &egui::Ui, rect: Rect, paint: &DerivingPaint) {
        let (to, _) = self.mapping(rect);
        let painter = ui.painter_at(rect);
        let px = f64::from(to((1.0, 0.0)).x - to((0.0, 0.0)).x);
        let reach = self.reach();
        lines(
            &painter,
            to,
            &hatch(-0.2 * reach, 0.2 * reach, 0.0, false),
            look::stroke(1.5, paint.structure),
        );
        let (r1, r2) = self.radii();
        let rods = |a: Point| {
            let [x1, y1, x2, y2] = self.points(a);
            vec![to((0.0, 0.0)), to((x1, y1)), to((x2, y2))]
        };
        let holding = self.hand.is_some();
        if let Some(g) = self.ghost.filter(|g| !holding && g.0.is_finite() && g.1.is_finite()) {
            painter.add(Shape::line(rods(g), look::stroke(2.0, paint.grey)));
        }
        if let Some(tw) = self.twin.filter(|_| !holding) {
            let pts = rods(tw);
            painter.add(Shape::line(pts.clone(), look::stroke(1.0, paint.faint)));
            painter.circle_stroke(pts[1], (r1 * px) as f32, look::stroke(1.5, paint.faint));
            painter.circle_stroke(pts[2], (r2 * px) as f32, look::stroke(1.5, paint.faint));
        }
        let pts = rods(self.angles);
        painter.add(Shape::line(pts.clone(), look::stroke(2.5, paint.structure)));
        let bob = look::stroke(1.5, paint.structure);
        painter.circle(pts[1], (r1 * px) as f32, paint.mass[0], bob);
        painter.circle(pts[2], (r2 * px) as f32, paint.mass[1], bob);
        painter.circle(
            pts[0],
            (0.025 * reach * px) as f32,
            paint.background,
            look::stroke(1.0, paint.structure),
        );
        let g = (0.03 * reach * px) as f32;
        for (_, spot) in self.grip_spots() {
            painter.circle(to(spot), g, paint.background, look::stroke(2.0, paint.strong));
        }
        values(
            &painter,
            painter.clip_rect().left_top() + vec2(4.0, 2.0),
            &self.values_text(),
            paint.muted,
        );
    }
}

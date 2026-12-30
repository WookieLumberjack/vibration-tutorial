//! 3D rigid body's views, as `gui/rigid_body_view.py` draws and handles them: the body tumbling, handled as it turns
//! (`BodyView`), and the body held still with a frame to turn by hand (`FrameView`, the Principal axes tab).
//!
//! Both are orthographic about the center of mass G, z up (`rotation::project_z_up`); drag off the body to turn the
//! view, double-click to put it back. `BodyView` draws the faces toward the viewer, lit and a little see-through,
//! the lines on its visible side, its own axes x, y, z from the shape's center (d: from G to it), its principal axes
//! dashed on request (or the one it was nudged off), L, ω and a kick's τ, ω's trail in space and its path on the
//! body, the point mass and G. What the hand does it reports (`RigidDid`); what each means is the view model's: a
//! face's ring dragged out or in (m outward), the corner's dragged up (m), the point mass dragged (m, in the body's
//! axes, from where it was taken), or a drag across the body let go (the kick's impulse, in space).

use crate::look;
use std::f64::consts::PI;

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use vib_models::rigid_body::{Body, Shape as BodyShape};
use vib_models::rigid_body_trials::{PATH_BODY, PATH_BOTH, PATH_SPACE, drag_kick};
use vib_models::rotation::{M3, V3, matrix, mul, norm, project_z_up, transpose};

const STRIPS: usize = 24; // a cylinder's side, in flat faces
const RIM: usize = 48;
const GRIP_PX: f32 = 7.0; // a grip's radius on screen
const NEAR_PX: f32 = 12.0; // how near a press must be to a grip, the point mass or an arrow's tip
const TURN: f64 = 0.01; // rad a pixel of drag
const YAW: f64 = 30.0 * PI / 180.0;
const PITCH: f64 = 20.0 * PI / 180.0;

pub const VIEW_TIP: &str = "<p>The body in 3D, about its center of mass G (the gray dot): drag off the body to turn \
the view, double-click to reset it. The colored lines are its own axes x, y, z from the shape's center (d: from G to \
it, when the point mass moves G); dashed, its principal axes 1, 2, 3, or the one it was spun about when the nudge \
tipped ω off it. With <i>Vectors</i> ticked: L, ω and a kick's τ, each scaled to fit, and the thin line where ω has \
pointed.</p><p><b>Handle it as it turns:</b> drag the rings on its faces out or in to change its size, the ring on its \
corner up for more mass, or the point mass's dot to move it; L is kept, so ω follows. <b>Kick it:</b> drag across the \
body and let go.</p>";
pub const FRAME_TIP: &str = "<p>The body held still in its own axes, and a frame x′, y′, z′ to turn by hand: drag an \
arrow's tip and the frame turns with it (drag elsewhere to turn the view). The tensor beside is the body's as this \
frame sees it: turn it until the products of inertia vanish, and it lies on the principal axes (within a few degrees \
it clicks on).</p>";

/// The colors they draw in, the theme's.
pub struct RigidPaint {
    pub body: Color32,       // mass.0
    pub body_axes: Color32,  // mass.6
    pub frame: [Color32; 3], // mass.1, mass.2, mass.3
    pub strong: Color32,
    pub grey: Color32,
    pub force: Color32,
    pub background: Color32,
}

/// What the reader did on the body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RigidDid {
    GripTaken(&'static str),
    GripMoved(&'static str, f64),
    PointTaken,
    PointMoved(V3),
    Kicked(V3),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Hold {
    Grip(&'static str),
    Point,
    Body,
    Turning,
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: V3, k: f64) -> V3 {
    a.map(|v| v * k)
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn column(m: &M3, k: usize) -> V3 {
    [m[0][k], m[1][k], m[2][k]]
}

/// The view's turn and its screen axes in space.
#[derive(Clone, Copy, Debug)]
pub struct Orbit {
    pub yaw: f64,
    pub pitch: f64,
}

impl Default for Orbit {
    fn default() -> Self {
        Self { yaw: YAW, pitch: PITCH }
    }
}

impl Orbit {
    /// The screen's x and y directions and the direction toward the viewer, in space.
    pub fn axes(&self) -> (V3, V3, V3) {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        ([cy, -sy, 0.0], [sy * sp, cy * sp, cp], [-sy * cp, -cy * cp, sp])
    }

    /// Where the light comes from: toward the viewer, from the upper left of the screen.
    fn light(&self) -> V3 {
        let (ex, ey, toward) = self.axes();
        let v = add(add(toward, scale(ey, 0.6)), scale(ex, -0.4));
        scale(v, 1.0 / norm(&v))
    }

    fn turn(&mut self, d: egui::Vec2) {
        self.yaw = (self.yaw + TURN * f64::from(d.x)).rem_euclid(2.0 * PI);
        self.pitch = (self.pitch + TURN * f64::from(d.y)).clamp(-PI / 2.0, PI / 2.0);
    }
}

/// View units (m) to the screen: G at the middle, `span` m either way in the shorter side.
#[derive(Clone, Copy)]
struct Screen {
    rect: Rect,
    per: f64, // px a meter
    orbit: Orbit,
}

impl Screen {
    fn new(rect: Rect, span: f64, orbit: Orbit) -> Self {
        Self {
            rect,
            per: f64::from(rect.width().min(rect.height())) / (2.0 * span),
            orbit,
        }
    }

    fn view(&self, p: &V3) -> (f64, f64) {
        project_z_up(p, self.orbit.yaw, self.orbit.pitch)
    }

    fn at(&self, p: &V3) -> Pos2 {
        let (x, y) = self.view(p);
        self.place(x, y)
    }

    fn place(self, x: f64, y: f64) -> Pos2 {
        pos2(
            self.rect.center().x + (x * self.per) as f32,
            self.rect.center().y - (y * self.per) as f32,
        )
    }

    fn unplace(self, p: Pos2) -> (f64, f64) {
        (
            f64::from(p.x - self.rect.center().x) / self.per,
            -f64::from(p.y - self.rect.center().y) / self.per,
        )
    }
}

/// `base` lit from a side `lit` (the cosine of its angle to the light): toward white in the light and black in the
/// shade, a little see-through so the axes inside still show.
fn shade(base: Color32, lit: f64) -> Color32 {
    let k = lit.clamp(0.0, 1.0);
    let (mix, toward) = if k > 0.6 {
        ((k - 0.6) / 0.4 * 0.5, 255.0)
    } else {
        ((0.6 - k) / 0.6 * 0.6, 0.0)
    };
    let c = |v: u8| (f64::from(v) + (toward - f64::from(v)) * mix).round() as u8;
    Color32::from_rgba_unmultiplied(c(base.r()), c(base.g()), c(base.b()), (0.82f64 * 255.0).round() as u8)
}

fn ring(n: usize) -> impl Iterator<Item = f64> {
    (0..=n).map(move |i| 2.0 * PI * i as f64 / n as f64)
}

/// The body's flat faces in its own axes from G, each (corners, outward normal): a box's six, a cylinder's strips
/// round its side and its two ends; none for a sphere.
fn faces(body: &Body) -> Vec<(Vec<V3>, V3)> {
    match body.shape {
        BodyShape::Cuboid => {
            let c = body.corners();
            let sides: [([usize; 4], V3); 6] = [
                ([4, 5, 7, 6], [1.0, 0.0, 0.0]),
                ([0, 2, 3, 1], [-1.0, 0.0, 0.0]),
                ([2, 6, 7, 3], [0.0, 1.0, 0.0]),
                ([0, 1, 5, 4], [0.0, -1.0, 0.0]),
                ([1, 3, 7, 5], [0.0, 0.0, 1.0]),
                ([0, 4, 6, 2], [0.0, 0.0, -1.0]),
            ];
            sides
                .iter()
                .map(|(k, n)| (k.iter().map(|&i| c[i]).collect(), *n))
                .collect()
        }
        BodyShape::Cylinder => {
            let (a, h, g) = (body.a, 0.5 * body.c, body.centre());
            let less = |p: V3| [p[0] - g[0], p[1] - g[1], p[2] - g[2]];
            let mut out = Vec::new();
            let edges: Vec<f64> = ring(STRIPS).collect();
            for w in edges.windows(2) {
                let (t0, t1) = (w[0], w[1]);
                let (p0, p1) = ((a * t0.cos(), a * t0.sin()), (a * t1.cos(), a * t1.sin()));
                let quad = [[p0.0, p0.1, -h], [p1.0, p1.1, -h], [p1.0, p1.1, h], [p0.0, p0.1, h]].map(less);
                let mid = 0.5 * (t0 + t1);
                out.push((quad.to_vec(), [mid.cos(), mid.sin(), 0.0]));
            }
            for z in [h, -h] {
                let cap = (0..RIM)
                    .map(|i| {
                        let t = 2.0 * PI * i as f64 / RIM as f64;
                        less([a * t.cos(), a * t.sin(), z])
                    })
                    .collect();
                out.push((cap, [0.0, 0.0, z.signum()]));
            }
            out
        }
        BodyShape::Sphere => Vec::new(),
    }
}

/// Lines fixed on the body, so its turning shows, in its own axes from G, each with its points' outward normals
/// (drawn only where they face the viewer): a cylinder's rims, four lines along its side and a mark on its end, a
/// sphere's three great circles. A box's edges are its faces'.
fn shape_lines(body: &Body) -> Vec<Vec<(V3, V3)>> {
    let g = body.centre();
    let less = |p: V3| [p[0] - g[0], p[1] - g[1], p[2] - g[2]];
    let mut out = Vec::new();
    match body.shape {
        BodyShape::Cuboid => {}
        BodyShape::Cylinder => {
            let (a, h) = (body.a, 0.5 * body.c);
            for z in [-h, h] {
                out.push(
                    ring(RIM)
                        .map(|t| (less([a * t.cos(), a * t.sin(), z]), [t.cos(), t.sin(), z.signum()]))
                        .collect(),
                );
            }
            for k in 0..4 {
                let (s, c) = (k as f64 * PI / 2.0).sin_cos();
                let n = [c, s, 0.0];
                out.push(vec![(less([a * c, a * s, -h]), n), (less([a * c, a * s, h]), n)]);
            }
            out.push(vec![
                (less([0.0, 0.0, h]), [0.0, 0.0, 1.0]),
                (less([a, 0.0, h]), [0.0, 0.0, 1.0]),
            ]);
        }
        BodyShape::Sphere => {
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                out.push(
                    ring(RIM)
                        .map(|t| {
                            let mut p = [0.0; 3];
                            (p[i], p[j]) = (t.cos(), t.sin());
                            (less(scale(p, body.a)), p)
                        })
                        .collect(),
                );
            }
        }
    }
    out
}

/// The body's edges for the frame view (a box's twelve, a cylinder's rims and four sides, a sphere's circles), G.
fn outline(body: &Body) -> Vec<Vec<V3>> {
    match body.shape {
        BodyShape::Cuboid => {
            let c = body.corners();
            let mut out = Vec::new();
            for i in 0..8usize {
                for j in i + 1..8 {
                    if (i ^ j).count_ones() == 1 {
                        out.push(vec![c[i], c[j]]);
                    }
                }
            }
            out
        }
        _ => shape_lines(body)
            .into_iter()
            .take(if body.shape == BodyShape::Cylinder { 6 } else { 3 })
            .map(|l| l.into_iter().map(|(p, _)| p).collect())
            .collect(),
    }
}

thread_local! {
    /// The labels drawn so far this drawing, so the next steps clear of them (`label`).
    static PLACED: std::cell::RefCell<Vec<Rect>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A label centered at `at`, moved right past any drawn before it in this drawing: L, ω, a principal axis and
/// space's Z all end at one tip when the body spins about that axis, and their names piled up (#950 A11).
fn label(painter: &egui::Painter, at: Pos2, text: &str, color: Color32) {
    let galley = painter.layout_no_wrap(text.to_string(), FontId::proportional(14.0), color);
    let mut rect = Align2::CENTER_CENTER.anchor_size(at, galley.size());
    PLACED.with(|placed| {
        let mut placed = placed.borrow_mut();
        for _ in 0..8 {
            match placed.iter().find(|r| r.intersects(rect)) {
                Some(r) => rect = rect.translate(egui::vec2(r.right() + 2.0 - rect.left(), 0.0)),
                None => break,
            }
        }
        placed.push(rect);
    });
    painter.galley(rect.min, galley, color);
    crate::shown::record("label", text);
}

/// The body tumbling, handled as it turns (see the module).
pub struct BodyView {
    pub orbit: Orbit,
    pub body: Body,
    pub show_vectors: bool,
    pub show_principal: bool,
    pub nudged: Option<usize>, // the principal axis ω was nudged off at the start: drawn dashed even with them off
    pub path_mode: usize,
    hold: Option<(Hold, (f64, f64))>, // what the hand holds, and where it took it (view units)
    kick_to: Option<(f64, f64)>,
    b: M3, // the body's turn as last drawn
}

impl Default for BodyView {
    fn default() -> Self {
        Self {
            orbit: Orbit::default(),
            body: Body::default(),
            show_vectors: true,
            show_principal: false,
            nudged: None,
            path_mode: PATH_SPACE,
            hold: None,
            kick_to: None,
            b: vib_models::rotation::EYE,
        }
    }
}

impl BodyView {
    /// How far the body reaches from G, a quarter over: the view's scale.
    pub fn reach(&self) -> f64 {
        let body = &self.body;
        let mut size = match body.shape {
            BodyShape::Cuboid => norm(&[0.5 * body.a, 0.5 * body.b, 0.5 * body.c]),
            BodyShape::Cylinder => body.a.hypot(0.5 * body.c),
            BodyShape::Sphere => body.a,
        };
        if body.point > 0.0 {
            let g = body.centre();
            size = size.max(norm(&std::array::from_fn(|i| body.offset[i] - g[i])));
        }
        1.25 * size
    }

    /// Where each grip is, from G in the body's axes: the +x, +y and +z faces (as the shape has them) and a corner.
    pub fn grip_spots(&self) -> Vec<(&'static str, V3)> {
        let body = &self.body;
        let g = body.centre();
        let spots: Vec<(&'static str, V3)> = match body.shape {
            BodyShape::Cuboid => {
                let (a, b, c) = (0.5 * body.a, 0.5 * body.b, 0.5 * body.c);
                vec![
                    ("a", [a, 0.0, 0.0]),
                    ("b", [0.0, b, 0.0]),
                    ("c", [0.0, 0.0, c]),
                    ("mass", [a, b, c]),
                ]
            }
            BodyShape::Cylinder => vec![
                ("a", [body.a, 0.0, 0.0]),
                ("c", [0.0, 0.0, 0.5 * body.c]),
                ("mass", [0.0, body.a, 0.5 * body.c]),
            ],
            BodyShape::Sphere => {
                let r = body.a / 3f64.sqrt();
                vec![("a", [body.a, 0.0, 0.0]), ("mass", [r, r, r])]
            }
        };
        spots
            .into_iter()
            .map(|(k, p)| (k, [p[0] - g[0], p[1] - g[1], p[2] - g[2]]))
            .collect()
    }

    /// Where a grip ("a", "b", "c", "mass"), the point mass ("point") or the body's middle ("body") is on the
    /// screen, in a view of `rect` (tests take them).
    pub fn press_point(&self, rect: Rect, name: &str) -> Pos2 {
        let screen = Screen::new(rect, 1.5 * self.reach(), self.orbit);
        let g = self.body.centre();
        let p: V3 = match name {
            "point" => std::array::from_fn(|i| self.body.offset[i] - g[i]),
            "body" => g.map(|v| -v),
            _ => {
                self.grip_spots()
                    .into_iter()
                    .find(|(k, _)| *k == name)
                    .expect("a grip")
                    .1
            }
        };
        screen.at(&mul(&self.b, &p))
    }

    fn hit(&self, rect: Rect, at: Pos2, screen: &Screen) -> Option<Hold> {
        let near = |p: Pos2| p.distance(at) <= NEAR_PX;
        if self.body.point > 0.0 && near(self.press_point(rect, "point")) {
            return Some(Hold::Point);
        }
        for (name, _) in self.grip_spots() {
            if near(self.press_point(rect, name)) {
                return Some(Hold::Grip(name));
            }
        }
        let (u, v) = screen.unplace(at);
        if u.hypot(v) <= 0.8 * self.reach() / 1.25 {
            return Some(Hold::Body);
        }
        None
    }

    /// The body turned by the quaternion q, with L and τ (space); `trail` where ω has pointed in space and
    /// `on_body` where it has pointed in the body's axes, drawn turning with it. What the reader did.
    #[allow(clippy::too_many_arguments)]
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        height: f32,
        paint: &RigidPaint,
        q: &[f64; 4],
        momentum: &V3,
        torque: &V3,
        omega: &V3,
        trail: &[V3],
        on_body: &[V3],
    ) -> Vec<RigidDid> {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, "The body in 3D"));
        let response = crate::rich::tip(response, VIEW_TIP);
        let did = self.hand(ui, rect, &response);
        let b = matrix(q);
        self.b = b;
        let reach = self.reach();
        let screen = Screen::new(rect, 1.5 * reach, self.orbit);
        let painter = ui.painter_at(rect);
        PLACED.with(|p| p.borrow_mut().clear());
        let (_, _, toward) = self.orbit.axes();
        let light = self.orbit.light();
        let body = self.body;
        let g = body.centre();
        let c_shape = mul(&b, &g.map(|v| -v)); // the shape's center, from G

        // space's axes, dotted, behind it
        for (k, name) in ["X", "Y", "Z"].iter().enumerate() {
            let mut e = [0.0; 3];
            e[k] = 1.2 * reach;
            painter.extend(Shape::dotted_line(
                &[screen.at(&[0.0; 3]), screen.at(&e)],
                paint.grey,
                4.0,
                0.7,
            ));
            label(&painter, screen.at(&scale(e, 1.1)), name, paint.grey);
        }
        // the faces toward the viewer, filled and lit (a convex body hides the rest)
        let edge = if body.shape == BodyShape::Cuboid {
            look::stroke(1.5, paint.body)
        } else {
            Stroke::NONE
        };
        for (corners, normal) in faces(&body) {
            let n = mul(&b, &normal);
            if dot(n, toward) <= 0.0 {
                continue;
            }
            let pts: Vec<Pos2> = corners.iter().map(|p| screen.at(&mul(&b, p))).collect();
            // the edges as separate segments: a face seen nearly edge-on would throw a joined outline's miters far
            // past the body
            painter.add(Shape::convex_polygon(
                pts.clone(),
                shade(paint.body, dot(n, light)),
                Stroke::NONE,
            ));
            if edge != Stroke::NONE {
                for k in 0..pts.len() {
                    painter.line_segment([pts[k], pts[(k + 1) % pts.len()]], edge);
                }
            }
        }
        if body.shape == BodyShape::Sphere {
            let centre = screen.at(&c_shape);
            let r = (body.a * screen.per) as f32;
            let (lx, ly) = screen.view(&light);
            let spot = vec2((0.45 * lx) as f32, -(0.45 * ly) as f32) * r;
            for i in 0..16 {
                // the gradient as rings shrinking toward the bright spot
                let k = i as f32 / 16.0;
                painter.circle_filled(centre + spot * k, r * (1.0 - k), shade(paint.body, f64::from(k)));
            }
            painter.circle_stroke(centre, r, look::stroke(1.0, paint.body));
        }
        for line in shape_lines(&body) {
            let mut run: Vec<Pos2> = Vec::new();
            for (p, n) in line {
                if dot(mul(&b, &n), toward) > 0.0 {
                    run.push(screen.at(&mul(&b, &p)));
                } else if run.len() > 1 {
                    painter.add(Shape::line(std::mem::take(&mut run), look::stroke(2.0, paint.body)));
                } else {
                    run.clear();
                }
            }
            if run.len() > 1 {
                painter.add(Shape::line(run, look::stroke(2.0, paint.body)));
            }
        }
        // ω's paths
        if [PATH_SPACE, PATH_BOTH].contains(&self.path_mode) && trail.len() > 1 {
            let pts = trail.iter().map(|d| screen.at(&scale(*d, 1.05 * reach))).collect();
            painter.add(Shape::line(pts, look::stroke(1.0, paint.frame[1])));
        }
        if [PATH_BODY, PATH_BOTH].contains(&self.path_mode) && on_body.len() > 1 {
            let pts = on_body
                .iter()
                .map(|d| screen.at(&mul(&b, &scale(*d, 1.05 * reach))))
                .collect();
            painter.add(Shape::line(pts, look::stroke(1.5, paint.frame[0])));
        }
        // its own axes from the shape's center, its principal axes dashed, and the vectors
        let (_, p_axes) = body.principal();
        for k in 0..3 {
            let e = column(&b, k);
            let end = add(c_shape, scale(e, 0.8 * reach));
            painter.line_segment(
                [screen.at(&c_shape), screen.at(&end)],
                look::stroke(2.0, paint.body_axes),
            );
            label(
                &painter,
                screen.at(&add(c_shape, scale(e, 1.12 * 0.8 * reach))),
                ["x", "y", "z"][k],
                paint.body_axes,
            );
            if self.show_principal || self.nudged == Some(k) {
                let d = mul(&b, &column(&p_axes, k));
                let end = scale(d, 0.95 * reach);
                painter.extend(Shape::dashed_line(
                    &[screen.at(&[0.0; 3]), screen.at(&end)],
                    look::stroke(2.0, paint.strong),
                    6.0,
                    4.0,
                ));
                label(
                    &painter,
                    screen.at(&scale(d, 1.12 * 0.95 * reach)),
                    ["1", "2", "3"][k],
                    paint.strong,
                );
            }
        }
        if self.show_vectors {
            for (v, length, name, color) in [
                (momentum, 1.2, "L", paint.force),
                (omega, 1.05, "ω", paint.frame[1]),
                (torque, 0.7, "τ", paint.frame[2]),
            ] {
                let n = norm(v);
                if n < 1e-12 {
                    continue;
                }
                let d = scale(*v, 1.0 / n);
                painter.line_segment(
                    [screen.at(&[0.0; 3]), screen.at(&scale(d, length * reach))],
                    look::stroke(2.5, color),
                );
                label(&painter, screen.at(&scale(d, 1.12 * length * reach)), name, color);
            }
        }
        if body.point > 0.0 && norm(&c_shape) > 1e-9 {
            let (a, z) = (screen.at(&[0.0; 3]), screen.at(&c_shape));
            painter.extend(Shape::dashed_line(&[a, z], look::stroke(1.5, paint.grey), 5.0, 3.0));
            label(&painter, a + 0.5 * (z - a), "d", paint.grey);
        }
        if let (Some((Hold::Body, from)), Some(to)) = (self.hold, self.kick_to) {
            painter.line_segment(
                [screen.place(from.0, from.1), screen.place(to.0, to.1)],
                look::stroke(2.5, paint.force),
            );
        }
        for (name, _) in self.grip_spots() {
            let at = self.press_point(rect, name);
            crate::grip::ring(&painter, at, GRIP_PX, paint.background, paint.strong);
        }
        painter.circle_filled(screen.at(&[0.0; 3]), 2.5, paint.grey);
        if body.point > 0.0 {
            painter.circle_filled(self.press_point(rect, "point"), 5.0, paint.strong);
        }
        did
    }

    fn hand(&mut self, ui: &egui::Ui, rect: Rect, response: &egui::Response) -> Vec<RigidDid> {
        let screen = Screen::new(rect, 1.5 * self.reach(), self.orbit);
        let mut did = Vec::new();
        if response.double_clicked() {
            self.orbit = Orbit::default();
        }
        if response.drag_started()
            && let Some(at) = ui
                .input(|i| i.pointer.press_origin())
                .or(response.interact_pointer_pos())
        {
            let what = self.hit(rect, at, &screen).unwrap_or(Hold::Turning);
            self.hold = Some((what, screen.unplace(at)));
            self.kick_to = None;
            match what {
                Hold::Point => did.push(RigidDid::PointTaken),
                Hold::Grip(name) => did.push(RigidDid::GripTaken(name)),
                _ => {}
            }
        }
        if response.dragged()
            && let (Some((what, start)), Some(at)) = (self.hold, response.interact_pointer_pos())
        {
            let pos = screen.unplace(at);
            let (ex, ey, _) = self.orbit.axes();
            let moved = add(scale(ex, pos.0 - start.0), scale(ey, pos.1 - start.1));
            match what {
                Hold::Turning => self.orbit.turn(response.drag_delta()),
                Hold::Point => did.push(RigidDid::PointMoved(mul(&transpose(&self.b), &moved))),
                Hold::Body => self.kick_to = Some(pos),
                Hold::Grip("mass") => did.push(RigidDid::GripMoved("mass", pos.1 - start.1)),
                Hold::Grip(name) => {
                    let k = ["a", "b", "c"].iter().position(|n| *n == name).unwrap_or(0);
                    let normal = column(&self.b, k);
                    let seen = (dot(normal, ex), dot(normal, ey)); // the face's outward direction on screen
                    let span = seen.0 * seen.0 + seen.1 * seen.1;
                    let out = if span < 0.04 {
                        0.0
                    } else {
                        ((pos.0 - start.0) * seen.0 + (pos.1 - start.1) * seen.1) / span
                    };
                    did.push(RigidDid::GripMoved(name, out));
                }
            }
        }
        if response.drag_stopped()
            && let Some((what, start)) = self.hold.take()
        {
            if what == Hold::Body
                && let Some(pos) = self
                    .kick_to
                    .take()
                    .or(response.interact_pointer_pos().map(|p| screen.unplace(p)))
            {
                let (ex, ey, toward) = self.orbit.axes();
                let reach = self.reach();
                let (u, v) = start;
                let depth = (reach * reach - u * u - v * v).max(0.0).sqrt();
                let at = add(add(scale(ex, u), scale(ey, v)), scale(toward, depth)); // where it was pushed, from G
                let dragged = add(scale(ex, pos.0 - u), scale(ey, pos.1 - v));
                let j = drag_kick(self.body.total(), &at, &dragged);
                if norm(&j) > 0.0 {
                    did.push(RigidDid::Kicked(j));
                }
            }
            self.kick_to = None;
        }
        did
    }
}

/// The body held still in its own axes, with a frame to turn by hand (the Principal axes tab).
#[derive(Default)]
pub struct FrameView {
    pub orbit: Orbit,
    hold: Option<usize>, // the arrow held
    turning: bool,
}

impl FrameView {
    fn reach(body: &Body) -> f64 {
        let g = body.centre();
        let size = match body.shape {
            BodyShape::Cuboid => norm(&[0.5 * body.a, 0.5 * body.b, 0.5 * body.c]),
            BodyShape::Cylinder => body.a.hypot(0.5 * body.c),
            BodyShape::Sphere => body.a,
        };
        1.25 * (size + norm(&g)).max(0.05)
    }

    /// Arrow k's tip on the screen, in a view of `rect` (tests take it).
    pub fn tip_point(&self, rect: Rect, body: &Body, r: &M3, k: usize) -> Pos2 {
        let reach = Self::reach(body);
        Screen::new(rect, 1.35 * reach, self.orbit).at(&scale(column(r, k), reach))
    }

    /// The direction (body axes) a tip dragged to `at` points: onto the arrows' sphere, on its near side (its rim
    /// if the pointer is outside it).
    fn direction(&self, screen: &Screen, reach: f64, at: Pos2) -> V3 {
        let (ex, ey, toward) = self.orbit.axes();
        let (x, y) = screen.unplace(at);
        let (mut u, mut v) = (x / reach, y / reach);
        let r = u.hypot(v);
        if r > 1.0 {
            (u, v) = (u / r, v / r);
        }
        let depth = (1.0 - u * u - v * v).max(0.0).sqrt();
        add(add(scale(ex, u), scale(ey, v)), scale(toward, depth))
    }

    /// Draw the body and the frame R (its axes as columns, in the body's); an arrow dragged: (from, to).
    pub fn ui(&mut self, ui: &mut egui::Ui, height: f32, paint: &RigidPaint, body: &Body, r: &M3) -> Option<(V3, V3)> {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, "The body and a frame to turn"));
        let response = crate::rich::tip(response, FRAME_TIP);
        let reach = Self::reach(body);
        let mut dragged = None;
        if response.double_clicked() {
            self.orbit = Orbit::default();
        }
        if response.drag_started()
            && let Some(at) = ui
                .input(|i| i.pointer.press_origin())
                .or(response.interact_pointer_pos())
        {
            self.hold = (0..3).find(|&k| self.tip_point(rect, body, r, k).distance(at) <= NEAR_PX);
            self.turning = self.hold.is_none();
        }
        if response.dragged()
            && let Some(at) = response.interact_pointer_pos()
        {
            let screen = Screen::new(rect, 1.35 * reach, self.orbit);
            if let Some(k) = self.hold {
                dragged = Some((column(r, k), self.direction(&screen, reach, at)));
            } else if self.turning {
                self.orbit.turn(response.drag_delta());
            }
        }
        if response.drag_stopped() {
            (self.hold, self.turning) = (None, false);
        }
        let screen = Screen::new(rect, 1.35 * reach, self.orbit);
        let painter = ui.painter_at(rect);
        PLACED.with(|p| p.borrow_mut().clear());
        for line in outline(body) {
            painter.add(Shape::line(
                line.iter().map(|p| screen.at(p)).collect(),
                look::stroke(1.5, paint.body),
            ));
        }
        let c = body.centre().map(|v| -v);
        for k in 0..3 {
            let mut e = [0.0; 3];
            e[k] = 1.0;
            let end = add(c, scale(e, 0.7 * reach));
            painter.extend(Shape::dotted_line(
                &[screen.at(&c), screen.at(&end)],
                paint.grey,
                4.0,
                0.7,
            ));
            label(
                &painter,
                screen.at(&add(c, scale(e, 0.8 * reach))),
                ["x", "y", "z"][k],
                paint.grey,
            );
        }
        for k in 0..3 {
            let tip = scale(column(r, k), reach);
            let at = screen.at(&tip);
            painter.line_segment([screen.at(&[0.0; 3]), at], look::stroke(3.0, paint.frame[k]));
            painter.circle(at, 5.5, paint.frame[k], look::stroke(1.5, paint.background));
            label(
                &painter,
                screen.at(&scale(tip, 1.12)),
                ["x′", "y′", "z′"][k],
                paint.frame[k],
            );
        }
        if body.point > 0.0 {
            let g = body.centre();
            let p: V3 = std::array::from_fn(|i| body.offset[i] - g[i]);
            painter.circle_filled(screen.at(&p), 4.5, paint.strong);
        }
        dragged
    }
}

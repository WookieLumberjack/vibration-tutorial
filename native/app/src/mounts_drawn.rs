//! Rigid body on mounts' views, as `gui/mounts_view.py` draws and handles them: the box on its mounts in 3D, handled
//! as it runs (`MountView`), and the forces on it beside it (`forces_ui`).
//!
//! Both are orthographic about the center of mass, z up (`rotation::project_z_up`), at the same turn: drag off the
//! box to turn the view, double-click to put it back. `MountView` draws the floor, where the box rests (dotted), the
//! box moved by its motion magnified (`magnification`, written under it), its four mounts as springs from their feet,
//! the disc (its unbalance's dot turning with it) and its axis (dashed), the torque roll axis for a torque, the elastic
//! center (a cross) and the grips (rings). What the hand does it reports (`MountDid`); what each means is the page's:
//! the box pressed and dragged (meters in space from where it was taken) and let go, or a grip dragged (the center of
//! mass "com", the foot of the mount nearest the eye "mount", its top "tilt", the disc "disc", the end of its axis
//! "axis", a top corner "mass").

use crate::look;
use std::f64::consts::PI;

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use vib_models::mounts_views::FreeBody3;
use vib_models::rigid_mounts::{Drive, Excitation, Layout, torque_roll_axis};
use vib_models::rotation::{V3, project_z_up};
use vib_models::text::number;

pub const SPRING: f64 = 0.12; // m, a mount's drawn length
const COILS: usize = 6;
const DISC: f64 = 0.07; // m, the disc's drawn radius
pub const AXIS: f64 = 0.18; // m, its axis's drawn half-length
const GRIP_PX: f32 = 7.0;
const NEAR_PX: f32 = 12.0;
const TURN: f64 = 0.01; // rad a pixel of drag
pub const YAW: f64 = 35.0 * PI / 180.0;
pub const PITCH: f64 = 22.0 * PI / 180.0;
pub const GRIPS: [&str; 6] = ["com", "mount", "tilt", "disc", "axis", "mass"];

/// The colors they draw in, the theme's.
pub struct MountsPaint {
    pub body: Color32,      // mass.0
    pub strong: Color32,    // the springs, the pads, the dots and the rings
    pub grey: Color32,      // the floor, the rest, the disc's axis
    pub fit: Color32,       // the elastic center
    pub force: Color32,     // the disc
    pub roll_axis: Color32, // mass.2
    pub muted: Color32,     // the magnification
}

/// What the reader did to the box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MountDid {
    Grabbed,
    Pulled(V3),
    LetGo,
    GripTaken(&'static str),
    GripMoved(&'static str, V3),
}

/// What a press took hold of.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Hold {
    Turning,
    Box,
    Grip(&'static str),
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: V3, k: f64) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

/// p turned by the rotation vector θ (Rodrigues) (`rotate`).
fn rotate(p: V3, theta: V3) -> V3 {
    let angle = norm(theta);
    if angle < 1e-15 {
        return p;
    }
    let k = scale(theta, 1.0 / angle);
    let (s, c) = angle.sin_cos();
    add(add(scale(p, c), scale(cross(k, p), s)), scale(k, dot(p, k) * (1.0 - c)))
}

/// The box's eight corners at rest, x slowest (`corners`).
fn corners(layout: &Layout) -> Vec<V3> {
    let b = layout.body;
    let mut out = Vec::with_capacity(8);
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                out.push([0.5 * sx * b.length, 0.5 * sy * b.width, 0.5 * sz * b.height]);
            }
        }
    }
    out
}

/// A box's 12 edges, each a pair of corners differing in one coordinate (`edges`).
fn edges(points: &[V3]) -> Vec<(V3, V3)> {
    let mut out = Vec::new();
    for i in 0..8usize {
        for j in i + 1..8 {
            if (i ^ j).count_ones() == 1 {
                out.push((points[i], points[j]));
            }
        }
    }
    out
}

/// A zigzag spring from `bottom` to `top` across `rest`, the mount's axis at rest (`coil`).
fn coil(bottom: V3, top: V3, rest: V3) -> Vec<V3> {
    let axis = sub(top, bottom);
    let length = norm(axis);
    if length == 0.0 {
        return vec![bottom, top];
    }
    let a = scale(axis, 1.0 / length);
    let up = if rest[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let mut side = cross(rest, up);
    side = sub(side, scale(a, dot(side, a)));
    side = scale(side, 1.0 / norm(side));
    let n = 2 * COILS;
    let mut out = vec![bottom];
    for i in 0..=n {
        let s = 0.15 + 0.7 * i as f64 / n as f64;
        let wiggle = if i == 0 || i == n {
            0.0
        } else if i % 2 == 0 {
            0.025
        } else {
            -0.025
        };
        out.push(add(add(bottom, scale(axis, s)), scale(side, wiggle)));
    }
    out.push(top);
    out
}

/// The disc's rim round its axis at its center, and its unbalance's spot at the angle `phase` (`disc_rim`).
fn disc_rim(drive: &Drive, phase: f64) -> (Vec<V3>, V3) {
    let n = drive.axis();
    let u = [0.0, 1.0, 0.0];
    let v = cross(n, u);
    let centre = drive.at;
    let rim = (0..33)
        .map(|i| {
            let a = 2.0 * PI * i as f64 / 32.0;
            add(centre, scale(add(scale(u, a.cos()), scale(v, a.sin())), DISC))
        })
        .collect();
    let spot = add(
        centre,
        scale(add(scale(u, phase.cos()), scale(v, phase.sin())), 0.75 * DISC),
    );
    (rim, spot)
}

/// Where the mounts stand on the floor (`mount_feet`).
pub fn mount_feet(layout: &Layout) -> Vec<V3> {
    layout
        .mounts()
        .iter()
        .map(|m| sub(m.position, scale(m.axis, SPRING)))
        .collect()
}

/// The view's turn.
#[derive(Clone, Copy, Debug, PartialEq)]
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
    /// The screen's x and y directions, in space (`_axes`).
    pub fn axes(&self) -> (V3, V3) {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        ([cy, -sy, 0.0], [sy * sp, cy * sp, cp])
    }

    fn view(&self, p: &V3) -> (f64, f64) {
        project_z_up(p, self.yaw, self.pitch)
    }

    fn turn(&mut self, d: egui::Vec2) {
        self.yaw = (self.yaw + TURN * f64::from(d.x)).rem_euclid(2.0 * PI);
        self.pitch = (self.pitch + TURN * f64::from(d.y)).clamp(-PI / 2.0, PI / 2.0);
    }
}

/// View units (m) to the screen: the range (cx ± w/2, cy ± h/2) fitted in the rect, its aspect kept.
#[derive(Clone, Copy)]
struct Screen {
    rect: Rect,
    centre: (f64, f64),
    per: f64, // px a meter
    orbit: Orbit,
}

impl Screen {
    fn new(rect: Rect, centre: (f64, f64), half: (f64, f64), orbit: Orbit) -> Self {
        let per = (f64::from(rect.width()) / (2.0 * half.0)).min(f64::from(rect.height()) / (2.0 * half.1));
        Self {
            rect,
            centre,
            per,
            orbit,
        }
    }

    fn place(&self, x: f64, y: f64) -> Pos2 {
        pos2(
            self.rect.center().x + ((x - self.centre.0) * self.per) as f32,
            self.rect.center().y - ((y - self.centre.1) * self.per) as f32,
        )
    }

    fn at(&self, p: &V3) -> Pos2 {
        let (x, y) = self.orbit.view(p);
        self.place(x, y)
    }

    fn unplace(&self, p: Pos2) -> (f64, f64) {
        (
            f64::from(p.x - self.rect.center().x) / self.per + self.centre.0,
            -f64::from(p.y - self.rect.center().y) / self.per + self.centre.1,
        )
    }
}

/// What the box shows now: its layout and disc, the elastic center, its motion and how much it's magnified, the
/// disc's angle.
pub struct Shown<'a> {
    pub layout: &'a Layout,
    pub drive: &'a Drive,
    pub centre: V3,
    pub q: [f64; 6],
    pub magnification: f64,
    pub phase: f64,
}

impl Shown<'_> {
    /// A point on the box (at rest) where it's drawn now (`moved`).
    fn moved(&self, p: V3) -> V3 {
        let q = self.q.map(|v| v * self.magnification);
        add(rotate(p, [q[3], q[4], q[5]]), [q[0], q[1], q[2]])
    }
}

/// The box on its mounts in 3D (see the module).
#[derive(Default)]
pub struct MountView {
    pub orbit: Orbit,
    hold: Option<(Hold, (f64, f64))>,
}

impl MountView {
    /// The view's range: its center and half-extents (m), from what doesn't move (`_place_static`).
    fn range(&self, layout: &Layout) -> ((f64, f64), (f64, f64)) {
        let b = layout.body;
        let z0 = mount_feet(layout).iter().map(|f| f[2]).fold(f64::INFINITY, f64::min);
        let reach = 0.75 * b.length.max(b.width) + 0.1;
        let lowest = z0.min(-0.5 * b.height);
        let top = 0.5 * b.height + 0.12;
        let span = (reach * 1.2).max(0.5 * (top - lowest) + 0.15);
        let mid = 0.5 * (top + lowest) * self.orbit.pitch.cos();
        ((0.0, mid), (span, 0.75 * span))
    }

    fn screen(&self, rect: Rect, layout: &Layout) -> Screen {
        let (centre, half) = self.range(layout);
        Screen::new(rect, centre, half, self.orbit)
    }

    /// The mount nearest the eye: the one whose grips are drawn (`front`).
    pub fn front(&self, layout: &Layout) -> usize {
        let (ex, ey) = self.orbit.axes();
        let toward = cross(ex, ey);
        let mounts = layout.mounts();
        (0..4)
            .max_by(|a, b| dot(mounts[*a].position, toward).total_cmp(&dot(mounts[*b].position, toward)))
            .unwrap_or(0)
    }

    /// Where each grip is in space, as drawn now (`grip_spots`).
    fn grip_spots(&self, s: &Shown) -> [(&'static str, V3); 6] {
        let front = self.front(s.layout);
        let m = s.layout.mounts()[front];
        let (n, at) = (s.drive.axis(), s.drive.at);
        let b = s.layout.body;
        [
            ("com", s.moved([0.0; 3])),
            ("mount", mount_feet(s.layout)[front]),
            ("tilt", s.moved(m.position)),
            ("disc", s.moved(at)),
            ("axis", s.moved(add(at, scale(n, AXIS)))),
            ("mass", s.moved([0.5 * b.length, -0.5 * b.width, 0.5 * b.height])),
        ]
    }

    /// Where a grip or the box ("box", its top face's middle) is on the screen (tests press there).
    pub fn press_point(&self, rect: Rect, s: &Shown, name: &str) -> Pos2 {
        let screen = self.screen(rect, s.layout);
        if name == "box" {
            let b = s.layout.body;
            return screen.at(&s.moved([-0.25 * b.length, 0.0, 0.5 * b.height]));
        }
        let spot = self
            .grip_spots(s)
            .into_iter()
            .find(|(n, _)| *n == name)
            .map(|(_, p)| p)
            .unwrap_or([0.0; 3]);
        screen.at(&spot)
    }

    fn hit(&self, rect: Rect, s: &Shown, at: Pos2) -> Hold {
        for name in GRIPS {
            if self.press_point(rect, s, name).distance(at) <= NEAR_PX {
                return Hold::Grip(name);
            }
        }
        let screen = self.screen(rect, s.layout);
        let pts: Vec<Pos2> = corners(s.layout).iter().map(|c| screen.at(&s.moved(*c))).collect();
        let bounds = Rect::from_points(&pts);
        if bounds.contains(at) { Hold::Box } else { Hold::Turning }
    }

    /// The box as `s` shows it, in a rect `height` px tall: what the reader did.
    pub fn ui(&mut self, ui: &mut egui::Ui, height: f32, paint: &MountsPaint, s: &Shown, tip: &str) -> Vec<MountDid> {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, "The box on its mounts"));
        let response = crate::rich::tip(response, tip);
        let did = self.hand(ui, rect, &response, s);
        let screen = self.screen(rect, s.layout);
        let painter = ui.painter_at(rect);
        let layout = s.layout;
        let b = layout.body;

        // what doesn't move: the floor, where the box rests, the pads, the elastic center, the roll axis
        let feet = mount_feet(layout);
        let z0 = feet.iter().map(|f| f[2]).fold(f64::INFINITY, f64::min);
        let reach = 0.75 * b.length.max(b.width) + 0.1;
        let floor: Vec<Pos2> = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .iter()
            .map(|(sx, sy)| screen.at(&[sx * reach, sy * reach, z0]))
            .collect();
        painter.add(Shape::convex_polygon(
            floor.clone(),
            paint.grey.gamma_multiply(40.0 / 255.0),
            Stroke::NONE,
        ));
        painter.add(Shape::closed_line(floor, look::stroke(1.0, paint.grey)));
        for (a, c) in edges(&corners(layout)) {
            painter.extend(Shape::dotted_line(
                &[screen.at(&a), screen.at(&c)],
                paint.grey,
                4.0,
                0.6,
            ));
        }
        let pad = look::stroke(3.0, paint.strong);
        for g in &feet {
            for d in [[0.03, 0.0, 0.0], [0.0, 0.03, 0.0]] {
                painter.line_segment([screen.at(&add(*g, d)), screen.at(&sub(*g, d))], pad);
            }
        }
        let cross_stroke = look::stroke(2.5, paint.fit);
        for k in 0..3 {
            let mut d = [0.0; 3];
            d[k] = 0.03;
            painter.line_segment(
                [screen.at(&sub(s.centre, d)), screen.at(&add(s.centre, d))],
                cross_stroke,
            );
        }
        let long = 0.6 * b.length.max(b.height);
        if s.drive.kind == Excitation::Torque {
            let a = torque_roll_axis(&b, s.drive.axis());
            painter.line_segment(
                [screen.at(&scale(a, -long)), screen.at(&scale(a, long))],
                look::stroke(2.0, paint.roll_axis),
            );
        }

        // what moves: the springs, the box, the disc and its axis, the center of mass
        let spring = look::stroke(1.5, paint.strong);
        for (m, foot) in layout.mounts().iter().zip(&feet) {
            let pts: Vec<Pos2> = coil(*foot, s.moved(m.position), m.axis)
                .iter()
                .map(|p| screen.at(p))
                .collect();
            painter.add(Shape::line(pts, spring));
        }
        let edge = look::stroke(2.5, paint.body);
        let moved: Vec<V3> = corners(layout).iter().map(|c| s.moved(*c)).collect();
        for (a, c) in edges(&moved) {
            painter.line_segment([screen.at(&a), screen.at(&c)], edge);
        }
        let (n, at) = (s.drive.axis(), s.drive.at);
        painter.extend(Shape::dashed_line(
            &[
                screen.at(&s.moved(sub(at, scale(n, AXIS)))),
                screen.at(&s.moved(add(at, scale(n, AXIS)))),
            ],
            look::stroke(2.0, paint.grey),
            6.0,
            4.0,
        ));
        let (rim, spot) = disc_rim(s.drive, s.phase);
        let rim: Vec<Pos2> = rim.iter().map(|p| screen.at(&s.moved(*p))).collect();
        painter.add(Shape::line(rim, look::stroke(2.0, paint.force)));
        painter.circle_filled(screen.at(&s.moved(spot)), 3.5, paint.force);
        painter.circle_filled(screen.at(&s.moved([0.0; 3])), 4.5, paint.strong);
        let factor = if s.magnification > 1.0 {
            format!("motion × {}", number(s.magnification, 3))
        } else {
            String::new()
        };
        crate::shown::record("label", &factor);
        // in the drawing's corner: under the box it sat on the floor (#950 A11)
        painter.text(
            painter.clip_rect().left_bottom() + egui::vec2(6.0, -6.0),
            Align2::LEFT_BOTTOM,
            factor,
            FontId::proportional(crate::look::TEXT_PX),
            paint.muted,
        );
        for name in GRIPS {
            painter.circle_stroke(
                self.press_point(rect, s, name),
                GRIP_PX,
                look::stroke(1.5, paint.strong),
            );
        }
        did
    }

    fn hand(&mut self, ui: &egui::Ui, rect: Rect, response: &egui::Response, s: &Shown) -> Vec<MountDid> {
        let mut did = Vec::new();
        if response.double_clicked() {
            self.orbit = Orbit::default();
        }
        let screen = self.screen(rect, s.layout);
        let on = response
            .hover_pos()
            .is_some_and(|p| !matches!(self.hit(rect, s, p), Hold::Turning));
        crate::grip::body(response, on);
        if response.drag_started()
            && let Some(at) = ui
                .input(|i| i.pointer.press_origin())
                .or(response.interact_pointer_pos())
        {
            let what = self.hit(rect, s, at);
            self.hold = Some((what, screen.unplace(at)));
            match what {
                Hold::Box => did.push(MountDid::Grabbed),
                Hold::Grip(name) => did.push(MountDid::GripTaken(name)),
                Hold::Turning => {}
            }
        }
        if response.dragged()
            && let (Some((what, start)), Some(at)) = (self.hold, response.interact_pointer_pos())
        {
            let pos = screen.unplace(at);
            let (ex, ey) = self.orbit.axes();
            let moved = add(scale(ex, pos.0 - start.0), scale(ey, pos.1 - start.1));
            match what {
                Hold::Turning => self.orbit.turn(response.drag_delta()),
                Hold::Box => did.push(MountDid::Pulled(moved)),
                Hold::Grip(name) => did.push(MountDid::GripMoved(name, moved)),
            }
        }
        if response.drag_stopped()
            && let Some((what, _)) = self.hold.take()
            && what == Hold::Box
        {
            did.push(MountDid::LetGo);
        }
        did
    }
}

/// The forces on the box (`ForcesView`): their sizes in a column on the left where they never move, each colored as
/// its arrow, and the moment under them; beside them the box held still (its outline) with each force's arrow from
/// where it acts, in the box's view's turn.
pub fn forces_ui(
    ui: &mut egui::Ui,
    height: f32,
    fb: &FreeBody3,
    layout: &Layout,
    orbit: Orbit,
    tip: &str,
    paint: &dyn Fn(&str) -> Color32,
) {
    ui.horizontal_top(|ui| {
        ui.vertical(|ui| {
            for f in fb.forces.iter().chain([&fb.net]) {
                ui.colored_label(paint(&f.role), &f.label);
            }
            ui.label(&fb.moment);
        });
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, "The forces on the box"));
        crate::rich::tip(response, tip);
        let b = layout.body;
        let reach = 0.75 * b.length.max(b.width).max(b.height) + 0.15;
        let screen = Screen::new(rect, (0.0, 0.0), (reach, reach), orbit);
        let painter = ui.painter_at(rect);
        let outline = look::stroke(1.0, paint("grey"));
        for (a, c) in edges(&corners(layout)) {
            painter.line_segment([screen.at(&a), screen.at(&c)], outline);
        }
        let room = 0.8 * b.length.max(b.width).max(b.height);
        let head = 0.06 * room;
        for f in fb.forces.iter().chain([&fb.net]) {
            let tip = add(f.at, scale(f.vector, room * fb.scale));
            let (x0, y0) = orbit.view(&f.at);
            let (x1, y1) = orbit.view(&tip);
            let (dx, dy) = (x1 - x0, y1 - y0);
            let length = dx.hypot(dy);
            let stroke = look::stroke(2.5, paint(&f.role));
            if length > 0.0 {
                painter.line_segment([screen.place(x0, y0), screen.place(x1, y1)], stroke);
            }
            if length > 2.0 * head {
                // a head where the arrow is long enough to carry one
                let (ux, uy) = (dx / length, dy / length);
                for side in [1.0, -1.0] {
                    let hx = x1 - head * (ux * 0.87 - side * uy * 0.5);
                    let hy = y1 - head * (uy * 0.87 + side * ux * 0.5);
                    painter.line_segment([screen.place(x1, y1), screen.place(hx, hy)], stroke);
                }
            }
        }
    });
}

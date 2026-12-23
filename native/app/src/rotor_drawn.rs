//! The rotor drawn: the shaft whirling in 3D, as `gui/rotor_view.py`'s `RotorView` and `gui/jeffcott_view.py`'s
//! `JeffcottView` draw and handle it, and the disk cut free in the plane, as `gui/free_body_view.py` draws a body
//! with an outline.
//!
//! The 3D view is orthographic (`project`, `core/rotation.py`'s `project_y_up`): the base plate, the side walls and
//! the undeflected axis faint, the bearings' springs and dampers (or an oil film's housing), the shaft's center
//! line, the disk square to its own axis with its heavy spot, its keyphasor mark and an asymmetric shaft's stiff
//! axis, the stations and their orbits, the whirl magnified (`motion ×` in the corner, shrinking at once and
//! growing slowly). Press the disk and drag to push it; press a bearing or the shaft to pick it; drag elsewhere to
//! turn the view, double-click to put it back.

use std::f64::consts::PI;

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use vib_models::free_body::FreeBody;
use vib_models::jeffcott::{Body, SWING, in_plane};
use vib_models::rotor_system::RotorSystem;

const AXIAL: f64 = 4.0; // display length of the shaft
const MIN_PEAK: f64 = 1e-9; // m: never magnify motion smaller than this
const GROUND: f64 = 1.1; // display units from the shaft's axis to the supports
const HOUSING: f64 = 0.16; // an oil-film bearing's housing round the bearing's axis
const YAW: f64 = 62.0 * PI / 180.0;
const PITCH: f64 = 18.0 * PI / 180.0;
const TURN: f64 = 0.01; // rad a pixel of drag
const GRAB: f64 = 1.1; // a press within this many disk radii of its center grabs it
const NEAR: f64 = 0.25; // display units: a press this near a bearing, or the shaft, picks it
pub const DISK: usize = 0;
pub const SHAFT: usize = 1;
pub const BEARING_A: usize = 2;
pub const BEARING_B: usize = 3;

pub const VIEW_TIP: &str = "<p>The shaft's center line, the disk and the bearings, the whirl magnified (the scale is \
in the top corner). <b>Press the disk and drag</b> to push it, and let go: it rings. Press a bearing or the shaft to \
pick it for its boxes. Drag anywhere else to turn the view; double-click to reset it.</p><p>The red dot on the disk \
is the heavy spot, where its unbalance is, turning with the shaft; the tick across the rim is the keyphasor mark \
angles are measured from. The thin lines are the orbits of the four stations (bearings, disk, midspan).</p>";

/// The colors it draws in, the theme's.
pub struct RotorPaint {
    pub faint: Color32,
    pub structure: Color32,
    pub force: Color32,
    pub strong: Color32,
    pub muted: Color32,
    pub background: Color32,
    pub mass: [Color32; 4],
}

/// What the reader did on the view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RotorDid {
    Picked(usize),
    Pushed(f64, f64), // the drag in the disk's plane, display units x + iy
    LetGo,
}

type P3 = [f64; 3];

/// Screen (x, y) of a point (lateral x, vertical y, axial z), turned by `yaw` about the vertical and tipped by
/// `pitch` toward the viewer (`project_y_up`).
pub fn project(p: P3, yaw: f64, pitch: f64) -> (f64, f64) {
    let (cy, sy) = (yaw.cos(), yaw.sin());
    let [x, y, z] = p;
    (x * cy + z * sy, y * pitch.cos() - (-x * sy + z * cy) * pitch.sin())
}

fn add(a: P3, b: P3) -> P3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn mul(a: P3, k: f64) -> P3 {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn cross(a: P3, b: P3) -> P3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: P3) -> P3 {
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    mul(a, 1.0 / n)
}

/// Polylines for a spring and a damper side by side from p0 (the journal) to p1 (ground) (`spring_and_damper`).
fn spring_and_damper(p0: P3, p1: P3) -> Vec<Vec<P3>> {
    let d = sub(p1, p0);
    let side = [0.0, 0.0, 0.12];
    let off = if d[2].abs() < 1e-9 {
        mul(cross(unit(d), [0.0, 0.0, 1.0]), 0.06)
    } else {
        [0.0; 3]
    };
    let spring = (0..15)
        .map(|i| {
            let s = i as f64 / 14.0;
            let zig = if (2..13).contains(&i) {
                if i % 2 == 0 { 1.0 } else { -1.0 }
            } else {
                0.0
            };
            add(add(sub(p0, side), mul(d, s)), mul(off, zig))
        })
        .collect();
    let at = |k: f64| add(add(p0, side), mul(d, k));
    let w = mul(off, 1.6);
    vec![
        spring,
        vec![at(0.0), at(0.55)],
        vec![add(at(0.45), w), add(at(0.7), w), sub(at(0.7), w), sub(at(0.45), w)],
        vec![add(at(0.55), mul(w, 0.8)), sub(at(0.55), mul(w, 0.8))],
        vec![at(0.7), add(p1, side)],
        vec![sub(p0, mul(side, 1.5)), add(p0, mul(side, 1.5))],
    ]
}

/// A magnification for the label, to two significant figures: 0.52, 9.7, 970, 12,000 (`_round_gain`).
fn round_gain(g: f64) -> String {
    let g: f64 = format!("{g:.1e}").parse().unwrap_or(g);
    if g >= 10.0 {
        let digits = format!("{:.0}", g);
        let mut out = String::new();
        for (i, c) in digits.chars().enumerate() {
            if i > 0 && (digits.len() - i) % 3 == 0 {
                out.push(',');
            }
            out.push(c);
        }
        out
    } else {
        vib_models::text::number(g, 2)
    }
}

/// The rotor's 3D view and what it holds between frames: its turn, its magnification and a grip on the disk.
pub struct RotorView {
    pub yaw: f64,
    pub pitch: f64,
    pub gain: f64, // display units per meter of lateral motion
    grip: Option<Pos2>,
    turning: Option<Pos2>,
}

impl Default for RotorView {
    fn default() -> Self {
        // unbounded until first drawn, so the first frame fits the motion at once (the Python's view, drawn at rest
        // first, has grown its gain far past any motion's by then)
        Self {
            yaw: YAW,
            pitch: PITCH,
            gain: f64::INFINITY,
            grip: None,
            turning: None,
        }
    }
}

impl RotorView {
    pub fn held(&self) -> bool {
        self.grip.is_some()
    }

    fn metres(s: &RotorSystem) -> f64 {
        let (z0, z1) = s.extent();
        (z1 - z0) / AXIAL
    }

    fn disc_radius(s: &RotorSystem) -> f64 {
        let r = if s.ip > 0.0 {
            (2.0 * s.ip / s.disc_mass).sqrt()
        } else {
            0.05
        };
        (r / Self::metres(s)).clamp(0.2, 0.9)
    }

    /// Draw the rotor at `body`, `system` the rotor it's of; what the reader did.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        height: f32,
        body: &Body,
        s: &RotorSystem,
        paint: &RotorPaint,
    ) -> Vec<RotorDid> {
        let mut did = Vec::new();
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, "The rotor, whirling"));
        let response = crate::rich::tip(response, VIEW_TIP);
        let painter = ui.painter_at(rect);
        let (yaw, pitch) = (self.yaw, self.pitch);
        let metres = Self::metres(s);
        let (z0, z1) = s.extent();
        let zd = |z: f64| (z - 0.5 * (z0 + z1)) / metres;
        let disc_r = Self::disc_radius(s);
        let half = AXIAL / 2.0 + 0.5;
        let (h, w) = (GROUND, 0.8);
        // the view's range: everything the rotor can reach, aspect kept
        let top = SWING + disc_r + 0.1;
        let mut lo = (f64::INFINITY, f64::INFINITY);
        let mut hi = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for sx in [-1.0, 1.0] {
            for sy in [-h - 0.15, top] {
                for sz in [-1.0, 1.0] {
                    let (x, y) = project([sx * (h + 0.2), sy, sz * half], yaw, pitch);
                    lo = (lo.0.min(x), lo.1.min(y));
                    hi = (hi.0.max(x), hi.1.max(y));
                }
            }
        }
        let pad = 0.02;
        let (dx, dy) = ((hi.0 - lo.0) * (1.0 + 2.0 * pad), (hi.1 - lo.1) * (1.0 + 2.0 * pad));
        let per = (rect.width() as f64 / dx).min(rect.height() as f64 / dy);
        let (cx, cy) = (0.5 * (lo.0 + hi.0), 0.5 * (lo.1 + hi.1));
        let to_screen = |p: P3| -> Pos2 {
            let (x, y) = project(p, yaw, pitch);
            pos2(
                rect.center().x + ((x - cx) * per) as f32,
                rect.center().y - ((y - cy) * per) as f32,
            )
        };
        let polyline = |pts: &[P3], stroke: Stroke| {
            painter.add(Shape::line(pts.iter().map(|p| to_screen(*p)).collect(), stroke));
        };

        // what doesn't move: the plate, the walls, the axis, the triad and the bearings' letters
        let thin = Stroke::new(1.0, paint.faint);
        polyline(
            &[
                [-w, -h, -half],
                [w, -h, -half],
                [w, -h, half],
                [-w, -h, half],
                [-w, -h, -half],
            ],
            thin,
        );
        let bearings = [zd(0.0), zd(s.length)];
        for zb in bearings {
            polyline(
                &[
                    [-h, -0.35, zb - 0.3],
                    [-h, 0.35, zb - 0.3],
                    [-h, 0.35, zb + 0.3],
                    [-h, -0.35, zb + 0.3],
                    [-h, -0.35, zb - 0.3],
                ],
                thin,
            );
        }
        painter.extend(Shape::dashed_line(
            &[to_screen([0.0, 0.0, -half]), to_screen([0.0, 0.0, half])],
            thin,
            5.0,
            3.0,
        ));
        let font = FontId::proportional(crate::look::TEXT_PX);
        let o = [w + 0.3, -h, half - 0.2];
        for (label, e) in [
            ("x", [0.45, 0.0, 0.0]),
            ("y", [0.0, 0.45, 0.0]),
            ("z", [0.0, 0.0, -0.45]),
        ] {
            polyline(&[o, add(o, e)], Stroke::new(1.0, paint.muted));
            crate::shown::record("label", label);
            painter.text(
                to_screen(add(o, mul(e, 1.3))),
                Align2::CENTER_CENTER,
                label,
                font.clone(),
                paint.muted,
            );
        }
        for (label, zb) in ["A", "B"].iter().zip(bearings) {
            crate::shown::record("label", label);
            painter.text(
                to_screen([0.0, -h - 0.05, zb]),
                Align2::CENTER_TOP,
                *label,
                font.clone(),
                paint.muted,
            );
        }

        // the magnification: shrink at once, grow slowly
        let q = body.q;
        let tilt = (q[2], q[6]); // the disk's own axis: the shaft's slope there
        let peak = body.peak.max(tilt.0.hypot(tilt.1) * disc_r * metres);
        let target = SWING / peak.max(MIN_PEAK);
        self.gain = if target < self.gain {
            target
        } else {
            self.gain + 0.08 * (target - self.gain)
        };
        let g = self.gain;
        let scale = format!("motion ×{}", round_gain(g * metres));
        crate::shown::record("label", &scale);
        painter.text(
            rect.right_top() + vec2(-6.0, 4.0),
            Align2::RIGHT_TOP,
            scale,
            font.clone(),
            paint.muted,
        );

        // the stations, where they are now
        let zs = [0.0, s.a(), 0.5 * s.length, s.length];
        let here: Vec<P3> = s
            .deflection(&q, &zs)
            .iter()
            .zip(zs)
            .map(|((x, y), z)| [x * g, y * g, zd(z)])
            .collect();

        // the supports: a spring and a damper below and to the side wall, or an oil film's housing on a pedestal
        let structure = Stroke::new(1.0, paint.structure);
        for (station, bearing) in [(0, &s.bearing_a), (3, &s.bearing_b)] {
            let j = here[station];
            if bearing.film.is_some() {
                let ring: Vec<P3> = (0..49)
                    .map(|i| 2.0 * PI * i as f64 / 48.0)
                    .map(|a| [HOUSING * a.cos(), HOUSING * a.sin(), j[2]])
                    .collect();
                polyline(&ring, structure);
                polyline(&[[0.0, -HOUSING, j[2]], [0.0, -GROUND, j[2]]], structure);
                continue;
            }
            for end in [[0.0, -GROUND, j[2]], [-GROUND, 0.0, j[2]]] {
                for part in spring_and_damper(j, end) {
                    polyline(&part, structure);
                }
            }
        }

        // the orbits
        let midspan_shown = (s.position - 0.5).abs() > 1e-9;
        for (i, trail) in body.trails.iter().enumerate() {
            if trail.is_empty() || (i == 2 && !midspan_shown) {
                continue;
            }
            let pts: Vec<P3> = trail.iter().map(|(x, y)| [x * g, y * g, here[i][2]]).collect();
            polyline(&pts, Stroke::new(1.0, paint.mass[i]));
        }

        // the shaft's center line
        let mut z: Vec<f64> = (0..81).map(|i| z0 + (z1 - z0) * i as f64 / 80.0).collect();
        z.extend([0.0, s.a(), s.length]);
        z.sort_by(f64::total_cmp);
        z.dedup();
        let line: Vec<P3> = s
            .deflection(&q, &z)
            .iter()
            .zip(&z)
            .map(|((x, y), z)| [x * g, y * g, zd(*z)])
            .collect();
        polyline(&line, Stroke::new(3.0, paint.structure));

        // the disk: a circle square to its own (magnified) axis
        let k = g * metres;
        let n = unit([tilt.0 * k, tilt.1 * k, 1.0]);
        let u = unit(cross([0.0, 1.0, 0.0], n));
        let v = cross(n, u);
        let c = here[1];
        let on_disc = |angle: f64, r: f64| add(c, mul(add(mul(u, angle.cos()), mul(v, angle.sin())), r * disc_r));
        let rim: Vec<Pos2> = (0..48)
            .map(|i| to_screen(on_disc(2.0 * PI * i as f64 / 48.0, 1.0)))
            .collect();
        let fill = Color32::from_rgba_unmultiplied(paint.mass[1].r(), paint.mass[1].g(), paint.mass[1].b(), 150);
        painter.add(Shape::convex_polygon(rim.clone(), fill, Stroke::NONE));
        painter.add(Shape::closed_line(rim, Stroke::new(2.0, paint.mass[1])));
        let phase = body.phase;
        let net = s.mass_unbalance();
        if net.norm() > 0.0 {
            let spot = on_disc(phase + net.im.atan2(net.re), 0.8);
            polyline(&[c, spot], Stroke::new(2.0, paint.force));
            painter.circle(to_screen(spot), 4.5, paint.force, Stroke::new(1.0, paint.background));
        }
        polyline(
            &[on_disc(phase, 0.88), on_disc(phase, 1.12)],
            Stroke::new(2.0, paint.strong),
        );
        if s.asymmetry != 0.0 {
            let angle = phase + s.asymmetry_angle;
            painter.extend(Shape::dashed_line(
                &[to_screen(on_disc(angle, 0.75)), to_screen(on_disc(angle + PI, 0.75))],
                Stroke::new(1.5, paint.strong),
                5.0,
                3.0,
            ));
        }
        for (i, p) in here.iter().enumerate() {
            if i == 2 && !midspan_shown {
                continue;
            }
            painter.circle(to_screen(*p), 4.0, paint.mass[i], Stroke::new(1.0, paint.background));
        }

        // handling: the disk pushed, a part picked, or the view turned
        let to_view = |p: Pos2| -> (f64, f64) {
            (
                cx + f64::from(p.x - rect.center().x) / per,
                cy - f64::from(p.y - rect.center().y) / per,
            )
        };
        if response.double_clicked() {
            (self.yaw, self.pitch) = (YAW, PITCH);
        }
        if response.drag_started()
            && let Some(at) = response.interact_pointer_pos()
        {
            let p = to_view(at);
            let near = |q: P3| {
                let (x, y) = project(q, yaw, pitch);
                (x - p.0).hypot(y - p.1)
            };
            let shaft_near = (0..21).any(|i| near([0.0, 0.0, zd(z0 + (z1 - z0) * i as f64 / 20.0)]) <= NEAR);
            if near(here[1]) <= GRAB * disc_r {
                did.push(RotorDid::Picked(DISK));
                self.grip = Some(at);
            } else if near(here[0]) <= NEAR {
                did.push(RotorDid::Picked(BEARING_A));
            } else if near(here[3]) <= NEAR {
                did.push(RotorDid::Picked(BEARING_B));
            } else if shaft_near {
                did.push(RotorDid::Picked(SHAFT));
            } else {
                self.turning = Some(at);
            }
        }
        if response.dragged()
            && let Some(at) = response.interact_pointer_pos()
        {
            if let Some(start) = self.grip {
                let (o, ex, ey) = (
                    project([0.0; 3], yaw, pitch),
                    project([1.0, 0.0, 0.0], yaw, pitch),
                    project([0.0, 1.0, 0.0], yaw, pitch),
                );
                let d = (f64::from(at.x - start.x) / per, -f64::from(at.y - start.y) / per);
                let push = in_plane(d, (ex.0 - o.0, ex.1 - o.1), (ey.0 - o.0, ey.1 - o.1));
                did.push(RotorDid::Pushed(push.re, push.im));
            } else if let Some(last) = self.turning {
                let d = at - last;
                self.yaw = (self.yaw + TURN * f64::from(d.x)).rem_euclid(2.0 * PI);
                self.pitch = (self.pitch + TURN * f64::from(d.y)).clamp(-PI / 2.0, PI / 2.0);
                self.turning = Some(at);
            }
        }
        if response.clicked()
            && let Some(at) = response.interact_pointer_pos()
        {
            // a click without a drag still picks what it lands on
            let p = to_view(at);
            let near = |q: P3| {
                let (x, y) = project(q, yaw, pitch);
                (x - p.0).hypot(y - p.1)
            };
            if near(here[1]) <= GRAB * disc_r {
                did.push(RotorDid::Picked(DISK));
            } else if near(here[0]) <= NEAR {
                did.push(RotorDid::Picked(BEARING_A));
            } else if near(here[3]) <= NEAR {
                did.push(RotorDid::Picked(BEARING_B));
            }
        }
        if response.drag_stopped() {
            self.turning = None;
            if self.grip.take().is_some() {
                did.push(RotorDid::LetGo);
            }
        }
        did
    }
}

const PLANAR: f32 = 1.15; // the body's room either side of 0, arrows and all
const PLANAR_ROOM: f64 = 0.65; // the largest force's arrow there
const ROW_PX: f32 = 21.0;
const WORDS_GAP_PX: f32 = 14.0;
const HEAD: f32 = 12.0;
const ROUNDING: f64 = 1e-9;

/// A row's size as printed: 0 where it's only rounding left over (`_size`).
pub fn size_text(value: f64, largest: f64) -> String {
    vib_models::text::fmt(
        if value.abs() <= ROUNDING * largest {
            0.0
        } else {
            value.abs()
        },
        "N",
    )
}

/// The body cut free in the plane: the words' column on the left (each force's symbol and size, the net under a
/// rule), the body to its right drawn as it is, each force an arrow from where it acts (`_fit_planar`,
/// `_show_planar`). `sizes` are the sizes as last written.
pub fn plane_free_body(
    ui: &mut egui::Ui,
    height: f32,
    body: &FreeBody,
    sizes: &[String],
    color: impl Fn(&str) -> Color32,
) {
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
    let response = response.on_hover_text(
        "The disk cut free, seen end on, held still: each arrow grows and turns as its force does; the dashed one \
         under the rule is their sum, m·a. The pin is where the bearings' axis is, seen from the disk's center.",
    );
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, "The forces on the disk"));
    let painter = ui.painter_at(rect);
    let font = FontId::proportional(crate::look::TEXT_PX);
    let rows: Vec<_> = body.arrows.iter().chain([&body.net]).collect();
    let measure = |t: &str| ui.fonts_mut(|f| f.layout_no_wrap(t.to_string(), font.clone(), Color32::WHITE).size().x);
    let symbols = rows.iter().map(|a| measure(&a.symbol)).fold(0.0, f32::max);
    let widest = measure("888.8 mN");
    let column = symbols + widest + 2.0 * WORDS_GAP_PX;
    let (w, h) = (rect.width().max(100.0), rect.height().max(100.0));
    let per = ((w - column) / (2.0 * PLANAR)).min(h / (2.0 * PLANAR)).max(10.0);
    let center = pos2(rect.left() + column + 0.5 * (w - column), rect.center().y);
    let to_screen = |x: f64, y: f64| pos2(center.x + x as f32 * per, center.y - y as f32 * per);
    // the words
    let left = rect.left() + WORDS_GAP_PX;
    let sizes_x = left + symbols + WORDS_GAP_PX + widest;
    let n = rows.len();
    let mut ys = Vec::new();
    let mut y = 0.0f32;
    let mut rule = None;
    for (i, a) in rows.iter().enumerate() {
        if i > 0 && a.name == "net" {
            rule = Some(y + 0.25);
            y -= 0.5;
        }
        ys.push(y);
        y -= 1.0;
    }
    let top_y = (0.5 * h).min(PLANAR * per + 0.5 * ROW_PX) - ROW_PX;
    let row_y = |r: f32| center.y - (top_y + r * ROW_PX);
    for (i, a) in rows.iter().enumerate() {
        let c = color(&a.role);
        let size = sizes.get(i).cloned().unwrap_or_default();
        crate::shown::record("label", &format!("{} {size}", a.symbol));
        painter.text(
            pos2(left, row_y(ys[i])),
            Align2::LEFT_CENTER,
            &a.symbol,
            font.clone(),
            c,
        );
        painter.text(pos2(sizes_x, row_y(ys[i])), Align2::RIGHT_CENTER, size, font.clone(), c);
    }
    if let Some(r) = rule {
        painter.line_segment(
            [pos2(left, row_y(r)), pos2(sizes_x, row_y(r))],
            Stroke::new(1.0, color("faint")),
        );
    }
    let _ = n;
    // the body
    if let Some(o) = &body.outline {
        let role = color(&o.role);
        for c in &o.circles {
            let fill = Color32::from_rgba_unmultiplied(role.r(), role.g(), role.b(), 89);
            painter.circle(to_screen(c[0], c[1]), c[2] as f32 * per, fill, Stroke::new(2.0, role));
        }
        for l in &o.lines {
            painter.line_segment(
                [to_screen(l[0], l[1]), to_screen(l[2], l[3])],
                Stroke::new(1.5, color("structure")),
            );
        }
        for (x, y) in &o.pins {
            painter.circle(
                to_screen(*x, *y),
                0.035 * per,
                color("background"),
                Stroke::new(1.5, color("structure")),
            );
        }
    }
    // the arrows, from where each acts
    let room = PLANAR_ROOM;
    for a in &rows {
        let (Some((x0, y0)), Some((dx, dy))) = (a.at, a.direction) else {
            continue;
        };
        let length = a.value * body.scale * room;
        if length <= 0.02 {
            continue;
        }
        let (start, tip) = (to_screen(x0, y0), to_screen(x0 + dx * length, y0 + dy * length));
        let c = color(&a.role);
        let stroke = Stroke::new(3.0, c);
        let way = (tip - start).normalized();
        let head = HEAD.min((tip - start).length());
        let back = tip - way * head;
        if a.name == "net" {
            painter.extend(Shape::dashed_line(&[start, back], stroke, 5.0, 3.0));
        } else {
            painter.line_segment([start, back], stroke);
        }
        let across = vec2(-way.y, way.x) * head * (20f32).to_radians().tan();
        painter.add(Shape::convex_polygon(
            vec![tip, back + across, back - across],
            c,
            Stroke::NONE,
        ));
    }
    let _: Rect = rect;
}

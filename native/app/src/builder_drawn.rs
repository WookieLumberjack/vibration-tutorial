//! The Rotor builder's views drawn, as `gui/rotor_builder_views.py` draws them: the side view's lines
//! (`RotorCanvas.draw`: the shaft's sections, the disks, the bearings below it, the pedestals' blocks, the seals' teeth,
//! the picked part lit, the bearings' pushes), what a press there picks (`part_near`, `section_near`, `node_near`),
//! and the run in 3D (`WhirlView`: the center line, each node's orbit, the disks square to the shaft, the bearings'
//! springs to the ground and the wall or to a pedestal).
//!
//! Working on it: the page (`builder_page.rs`) passes the rotor, the motion and the selection in; the side view is
//! drawn on an egui_plot (data coordinates, meters), the 3D view on a painter. `tests/builder_page.rs` presses them.

use crate::look;
use std::f64::consts::TAU;

use eframe::egui::{self, Color32, Pos2, Sense, Stroke, pos2, vec2};
use vib_models::builder_views::{Push, WhirlFrame};
use vib_models::rotor_builder::{BearingKind, Rotor, Selection, deflection};

/// px: how near a click has to be to pick a part.
pub const PICK_PX: f64 = 8.0;
/// The 3D view's display length of the shaft.
const AXIAL: f64 = 4.0;
const YAW: f64 = 62.0 * TAU / 360.0;
const PITCH: f64 = 18.0 * TAU / 360.0;
// in the 3D view: a pedestal's center at rest and its half size, the side wall's x, a pedestal's upright's x
const PEDESTAL_3D: f64 = -0.6;
const PEDESTAL_HALF: f64 = 0.12;
const WALL: f64 = -1.0;
const ARM: f64 = -0.6;
// a pedestal's block in the side view, at rest, in view heights (the floor's -0.84)
const PEDESTAL_TOP: f64 = -0.42;
const PEDESTAL_BOTTOM: f64 = -0.6;

/// A polyline in data coordinates, its pieces split by a NaN point.
pub type Pts = Vec<[f64; 2]>;
const BREAK: [f64; 2] = [f64::NAN, f64::NAN];

/// The pieces of a NaN-split polyline.
pub fn pieces(points: &[[f64; 2]]) -> Vec<Pts> {
    points
        .split(|p| p[0].is_nan() || p[1].is_nan())
        .filter(|p| p.len() > 1)
        .map(<[[f64; 2]]>::to_vec)
        .collect()
}

fn boxed(z0: f64, z1: f64, y0: f64, y1: f64) -> Pts {
    vec![[z0, y0], [z1, y0], [z1, y1], [z0, y1], [z0, y0], BREAK]
}

/// A spring drawn down from `top` to `bottom` at z.
fn zigzag(z: f64, top: f64, bottom: f64, width: f64) -> Pts {
    let turns = 4;
    let n = 2 * turns + 3;
    let mut out: Pts = (0..n)
        .map(|i| {
            let t = i as f64 / (n - 1) as f64;
            // side[1:-1:2] = 1, side[2:-1:2] = -1, side[-2] = 0
            let side = if i == 0 || i == n - 1 || i == n - 2 {
                0.0
            } else if i % 2 == 1 {
                1.0
            } else {
                -1.0
            };
            [z + width * side, top + (bottom - top) * t]
        })
        .collect();
    out.push(BREAK);
    out
}

fn ground(z: f64, y: f64, width: f64) -> Pts {
    let mut out = vec![[z - width, y], [z + width, y], BREAK];
    for k in 0..5 {
        let x = z - width + k as f64 * width / 2.0;
        out.extend([[x, y], [x - width / 3.0, y - width / 2.5], BREAK]);
    }
    out
}

/// Bearing i's pedestal's block in the side view, (z0, z1, y0, y1), raised by `rise` (its y_p, drawn).
pub fn pedestal_box(rotor: &Rotor, i: usize, height: f64, rise: f64) -> (f64, f64, f64, f64) {
    let z = rotor.bearings[i].z;
    let w = 0.05 * rotor.length().max(0.1);
    (
        z - w,
        z + w,
        PEDESTAL_BOTTOM * height + rise,
        PEDESTAL_TOP * height + rise,
    )
}

/// `np.interp(x, xs, ys)`: linear between the points, held at the ends.
fn interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    if x <= xs[0] {
        return ys[0];
    }
    let n = xs.len();
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    let j = xs.partition_point(|v| *v <= x).clamp(1, n - 1);
    let (x0, x1) = (xs[j - 1], xs[j]);
    if x1 == x0 {
        return ys[j];
    }
    ys[j - 1] + (ys[j] - ys[j - 1]) * (x - x0) / (x1 - x0)
}

/// The side view's lines, each kind its own pen.
#[derive(Default)]
pub struct Side {
    pub axis: Pts,
    pub ghost: Pts,
    pub shaft: Pts,
    pub bore: Pts,
    pub discs: Pts,
    pub supports: Pts,
    pub pedestals: Pts,
    pub seals: Pts,
    pub highlight: Pts,
    pub arrows: Pts,
    pub nodes: Pts,
}

/// The rotor from the side, bent by `q` (None: at rest), `h` the view's half height (m); its picked part lit, the
/// bearings' `pushes` drawn (none while a part is dragged).
pub fn side(r: &Rotor, q: Option<&[f64]>, h: f64, selection: Option<Selection>, pushes: &[Push]) -> Side {
    let nodes = r.nodes();
    let q = q.filter(|q| q.len() == r.n_dof());
    let (zc, yc, slope) = match q {
        Some(q) => {
            let (zc, _, yc) = deflection(r, q, 8);
            let slope: Vec<f64> = (3..r.n_shaft()).step_by(4).map(|i| q[i]).collect();
            (zc, yc, slope)
        }
        None => (nodes.clone(), vec![0.0; nodes.len()], vec![0.0; nodes.len()]),
    };
    let centre = |z: f64| interp(z, &zc, &yc);
    let tilt = |z: f64| interp(z, &nodes, &slope);
    let mut out = Side::default();
    let ends = r.ends();
    for (k, s) in r.sections.iter().enumerate() {
        let (a, b) = (ends[k], ends[k + 1]);
        let inside: Vec<usize> = (0..zc.len())
            .filter(|i| zc[*i] >= a - 1e-12 && zc[*i] <= b + 1e-12)
            .collect();
        for sign in [1.0, -1.0] {
            out.shaft
                .extend(inside.iter().map(|i| [zc[*i], yc[*i] + sign * s.outer / 2.0]));
            out.shaft.push(BREAK);
            if s.inner > 0.0 {
                out.bore
                    .extend(inside.iter().map(|i| [zc[*i], yc[*i] + sign * s.inner / 2.0]));
                out.bore.push(BREAK);
            }
        }
        for z in [a, b] {
            out.shaft
                .extend([[z, centre(z) - s.outer / 2.0], [z, centre(z) + s.outer / 2.0], BREAK]);
        }
    }
    if q.is_some() {
        out.ghost = vec![[0.0, 0.0], [r.length(), 0.0], BREAK];
    } else {
        out.axis = vec![[0.0, 0.0], [r.length(), 0.0]];
    }
    let length = r.length().max(0.1);
    for d in &r.discs {
        let (big_r, w) = (d.diameter / 2.0, d.thickness / 2.0);
        let lean = 0.04 * length / big_r; // a big disk's tilt, drawn true, would leave the view
        let (c, t) = (centre(d.z), tilt(d.z).clamp(-lean, lean));
        for (dz, dy) in [(-w, -big_r), (w, -big_r), (w, big_r), (-w, big_r), (-w, -big_r)] {
            out.discs.push([d.z + dz - t * dy, c + dy]);
        }
        out.discs.push(BREAK);
    }
    let floor = -1.35 * h / 1.6;
    for (i, b) in r.bearings.iter().enumerate() {
        let c = centre(b.z);
        let rs = r.outer_at(b.z) / 2.0;
        let w = 0.03 * length;
        let mut base = floor; // where the bearing ends: the ground, or its pedestal's top
        if let Some(p) = r.pedestal_dof(i) {
            let rise = q.map_or(0.0, |q| q[p + 1]);
            let (z0, z1, y0, y1) = pedestal_box(r, i, h, rise);
            out.pedestals.extend(boxed(z0, z1, y0, y1));
            out.supports.extend(zigzag(b.z, y0, floor, 0.4 * w));
            base = y1;
        }
        match b.kind {
            BearingKind::Springs => out.supports.extend(zigzag(b.z, c - rs, base, 0.4 * w)),
            BearingKind::Film => {
                let half = (b.film.length / 2.0).max(0.4 * w);
                out.supports
                    .extend(boxed(b.z - half, b.z + half, -rs - 0.15 * h, rs + 0.15 * h));
                out.supports.extend([[b.z, -rs - 0.15 * h], [b.z, base], BREAK]);
            }
            BearingKind::Magnet => {
                let gap = 0.12 * h;
                for sign in [1.0, -1.0] {
                    let y0 = sign * (rs + gap);
                    out.supports.extend(boxed(b.z - w, b.z + w, y0, y0 + sign * 0.25 * h));
                }
                out.supports
                    .extend([[b.z + w, -rs - gap - 0.25 * h], [b.z + w, base], BREAK]);
            }
        }
        out.supports.extend(ground(b.z, floor, w));
    }
    for seal in &r.seals {
        let rs = r.outer_at(seal.z) / 2.0;
        let w = 0.025 * length;
        for sign in [1.0, -1.0] {
            let (y0, y1) = (sign * (rs + 0.04 * h), sign * (rs + 0.22 * h));
            out.seals.extend([[seal.z - w, y1], [seal.z + w, y1], BREAK]);
            for k in 0..4 {
                let z = seal.z - w + (k as f64 + 0.5) * w / 2.0;
                out.seals.extend([[z, y1], [z, y0], BREAK]);
            }
        }
    }
    out.nodes = nodes
        .iter()
        .map(|z| {
            let k = zc.partition_point(|v| v < z).min(zc.len().saturating_sub(1));
            [*z, yc.get(k).copied().unwrap_or(0.0)]
        })
        .collect();
    out.highlight = lit(r, selection, h, &centre);
    let room = 0.5 * h;
    let w = 0.012 * length;
    for push in pushes {
        if push.size.abs() < 0.02 {
            continue;
        }
        let base = centre(push.z) - r.outer_at(push.z) / 2.0; // under the shaft: pushing up ends there
        let up = push.size > 0.0;
        let (tail, tip) = if up {
            (base - push.size * room, base)
        } else {
            (base, base + push.size * room)
        };
        let head = 0.12 * h * if up { 1.0 } else { -1.0 };
        out.arrows.extend([[push.z, tail], [push.z, tip], BREAK]);
        out.arrows
            .extend([[push.z - w, tip - head], [push.z, tip], [push.z + w, tip - head], BREAK]);
    }
    out
}

/// The picked part's outline (`_lit`).
fn lit(r: &Rotor, selection: Option<Selection>, h: f64, centre: &dyn Fn(f64) -> f64) -> Pts {
    let Some((kind, i)) = selection else {
        return vec![];
    };
    let length = r.length().max(0.1);
    match kind {
        "section" if i < r.sections.len() => {
            let ends = r.ends();
            let big_r = r.sections[i].outer / 2.0;
            boxed(ends[i], ends[i + 1], -big_r, big_r)
        }
        "disc" if i < r.discs.len() => {
            let d = &r.discs[i];
            let c = centre(d.z);
            boxed(
                d.z - d.thickness / 2.0,
                d.z + d.thickness / 2.0,
                c - d.diameter / 2.0,
                c + d.diameter / 2.0,
            )
        }
        "pedestal" if r.holds((kind, i)) => {
            let (z0, z1, y0, y1) = pedestal_box(r, i, h, 0.0);
            let pad = 0.06 * h;
            boxed(z0 - pad, z1 + pad, y0 - pad, y1 + pad)
        }
        "bearing" | "seal" if i < r.count(kind) => {
            let z = r.part_zs(kind)[i];
            let w = 0.04 * length;
            let top = r.outer_at(z) / 2.0 + 0.3 * h;
            boxed(
                z - w,
                z + w,
                if kind == "bearing" { -1.35 * h / 1.6 } else { -top },
                top,
            )
        }
        _ => vec![],
    }
}

/// The part (disk, bearing, seal or pedestal) nearest p along the shaft, within `PICK_PX` (`sx`, `sy`: meters a
/// pixel), `h` the view's half height.
pub fn part_near(r: &Rotor, p: [f64; 2], sx: f64, h: f64) -> Option<Selection> {
    let reach = PICK_PX * sx;
    for i in r.pedestals() {
        let (z0, z1, y0, y1) = pedestal_box(r, i, h, 0.0);
        if z0 - reach <= p[0] && p[0] <= z1 + reach && y0 - 0.1 * h <= p[1] && p[1] <= y1 + 0.1 * h {
            return Some(("pedestal", i));
        }
    }
    let mut best: Option<Selection> = None;
    let mut reach = reach;
    for kind in ["disc", "bearing", "seal"] {
        let zs = r.part_zs(kind);
        for (i, z) in zs.iter().enumerate() {
            let mut d = (z - p[0]).abs();
            if kind == "disc" {
                let disc = &r.discs[i];
                d = if p[1].abs() <= disc.diameter / 2.0 {
                    (d - disc.thickness / 2.0).max(0.0)
                } else {
                    f64::INFINITY
                };
            } else if kind == "bearing" && p[1] > 0.0 {
                d = f64::INFINITY;
            }
            if d <= reach {
                best = Some((kind, i));
                reach = d;
            }
        }
    }
    best
}

/// The section under p, if p is on it (within `PICK_PX` of a thin one).
pub fn section_near(r: &Rotor, p: [f64; 2], sy: f64) -> Option<usize> {
    let k = r.section_at(p[0])?;
    (p[1].abs() <= (r.sections[k].outer / 2.0).max(PICK_PX * sy)).then_some(k)
}

/// The node nearest p along the shaft, within `PICK_PX` (and on the shaft, give or take).
pub fn node_near(r: &Rotor, p: [f64; 2], sx: f64, sy: f64, h: f64) -> Option<usize> {
    let nodes = r.nodes();
    if nodes.is_empty() {
        return None;
    }
    let k = (0..nodes.len())
        .min_by(|a, b| (nodes[*a] - p[0]).abs().total_cmp(&(nodes[*b] - p[0]).abs()))
        .unwrap_or(0);
    let tall = (r.outer_at(nodes[k]) / 2.0).max(0.0) + 3.0 * PICK_PX * sy;
    ((nodes[k] - p[0]).abs() <= 2.0 * PICK_PX * sx && p[1].abs() <= tall + h).then_some(k)
}

// ------------------------------------------------------------------ the 3D view

type P3 = [f64; 3];

fn project(p: P3) -> (f64, f64) {
    crate::rotor_drawn::project(p, YAW, PITCH)
}

/// The spring alone from p0 to p1, on the line between them (`spring_and_damper(..., damper=False)`).
fn spring(p0: P3, p1: P3) -> Vec<P3> {
    let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let off = if d[2].abs() < 1e-9 && n > 0.0 {
        // 0.06 (d/|d|) × z
        [0.06 * d[1] / n, -0.06 * d[0] / n, 0.0]
    } else {
        [0.0; 3]
    };
    (0..15)
        .map(|i| {
            let s = i as f64 / 14.0;
            let zig = if (2..13).contains(&i) {
                if i % 2 == 0 { 1.0 } else { -1.0 }
            } else {
                0.0
            };
            [
                p0[0] + s * d[0] + zig * off[0],
                p0[1] + s * d[1] + zig * off[1],
                p0[2] + s * d[2] + zig * off[2],
            ]
        })
        .collect()
}

/// What the 3D view draws, in display units, by pen.
#[derive(Default)]
struct Whirl {
    axis: Vec<Vec<P3>>,
    orbits: Vec<Vec<P3>>,
    supports: Vec<Vec<P3>>,
    line: Vec<P3>,
    discs: Vec<Vec<P3>>,
    pedestals: Vec<Vec<P3>>,
    dots: Vec<P3>,
}

fn axial(r: &Rotor, z: f64) -> f64 {
    (z / r.length().max(1e-6) - 0.5) * AXIAL
}

fn radius(r: &Rotor, size: f64) -> f64 {
    let tall = r
        .sections
        .iter()
        .map(|s| s.outer / 2.0)
        .chain(r.discs.iter().map(|d| d.diameter / 2.0))
        .fold(1e-3, f64::max);
    0.7 * size / tall
}

fn pedestal_centre(r: &Rotor, q: &[f64], i: usize) -> (f64, f64) {
    let p = r.pedestal_dof(i).expect("only a bearing on a pedestal");
    (q[p], PEDESTAL_3D + q[p + 1])
}

fn whirl_lines(r: &Rotor, frame: Option<&WhirlFrame>) -> Whirl {
    let nodes = r.nodes();
    let mut w = Whirl {
        axis: vec![nodes.iter().map(|z| [0.0, 0.0, axial(r, *z)]).collect()],
        ..Whirl::default()
    };
    let zero = vec![0.0; r.n_dof()];
    let (q, zc, xc, yc) = match frame.filter(|f| f.q.len() == r.n_dof()) {
        Some(f) => {
            let (zc, xc, yc) = deflection(r, &f.q, 8);
            let along: Vec<f64> = nodes
                .iter()
                .copied()
                .chain(r.pedestals().iter().map(|i| r.bearings[*i].z))
                .map(|z| axial(r, z))
                .collect();
            for (k, o) in f.orbits.iter().enumerate() {
                if o.is_empty() {
                    continue;
                }
                let low = if k < nodes.len() { 0.0 } else { PEDESTAL_3D }; // a pedestal's rides below
                w.orbits.push(o.iter().map(|p| [p[0], p[1] + low, along[k]]).collect());
            }
            (f.q.as_slice(), zc, xc, yc)
        }
        None => (
            zero.as_slice(),
            nodes.clone(),
            vec![0.0; nodes.len()],
            vec![0.0; nodes.len()],
        ),
    };
    w.supports = supports(r, q);
    w.line = (0..zc.len()).map(|i| [xc[i], yc[i], axial(r, zc[i])]).collect();
    w.dots = nodes
        .iter()
        .enumerate()
        .map(|(j, z)| [q[4 * j], q[4 * j + 2], axial(r, *z)])
        .collect();
    let scale = AXIAL / r.length().max(1e-6);
    for d in &r.discs {
        let j = r.node_at(d.z);
        let big_r = radius(r, d.diameter / 2.0);
        let c = [q[4 * j], q[4 * j + 2], axial(r, nodes[j])];
        let (tx, ty) = (q[4 * j + 1], q[4 * j + 3]); // slopes: the disk's normal is (tx, ty, 1) in meters
        w.discs.push(
            (0..41)
                .map(|k| {
                    let t = TAU * k as f64 / 40.0;
                    let (x, y) = (big_r * t.cos(), big_r * t.sin());
                    [x + c[0], y + c[1], -(tx * x + ty * y) / scale + c[2]] // square to the shaft's tangent
                })
                .collect(),
        );
    }
    let square = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0)];
    for i in r.pedestals() {
        let along = axial(r, r.bearings[i].z);
        let (cx, cy) = pedestal_centre(r, q, i);
        w.pedestals.push(
            square
                .iter()
                .map(|(a, b)| [cx + PEDESTAL_HALF * a, cy + PEDESTAL_HALF * b, along])
                .collect(),
        );
        w.pedestals.push(vec![
            [cx - PEDESTAL_HALF, cy + PEDESTAL_HALF, along],
            [cx + ARM, cy + PEDESTAL_HALF, along],
            [cx + ARM, cy - PEDESTAL_3D, along],
        ]);
    }
    w
}

/// Each bearing's springs up and down and sideways, from the journal to the ground and the side wall, or to its
/// pedestal, whose own go to the ground and the wall; an oil film or a magnet a link down (`_supports`).
fn supports(r: &Rotor, q: &[f64]) -> Vec<Vec<P3>> {
    let mut parts = Vec::new();
    let tick = [-0.15, 0.15];
    for (i, b) in r.bearings.iter().enumerate() {
        let u = axial(r, b.z);
        let j = r.node_at(b.z);
        let journal = [q[4 * j], q[4 * j + 2], u];
        let on_pedestal = r.pedestal_dof(i).is_some();
        let (below, side) = if on_pedestal {
            let (cx, cy) = pedestal_centre(r, q, i);
            parts.push(spring([cx, cy - PEDESTAL_HALF, u], [0.0, -1.0, u]));
            parts.push(spring([cx - PEDESTAL_HALF, cy, u], [WALL, PEDESTAL_3D, u]));
            parts.push(tick.iter().map(|t| [WALL, PEDESTAL_3D + t, u]).collect());
            ([cx, cy + PEDESTAL_HALF, u], [cx + ARM, journal[1], u])
        } else {
            ([0.0, -1.0, u], [WALL, 0.0, u])
        };
        if b.kind == BearingKind::Springs {
            parts.push(spring(journal, below));
            parts.push(spring(journal, side));
            if !on_pedestal {
                parts.push(tick.iter().map(|t| [WALL, *t, u]).collect());
            }
        } else {
            parts.push(vec![journal, below]);
        }
        parts.push(tick.iter().map(|t| [*t, -1.0, u]).collect());
    }
    parts
}

/// The run in 3D (magnified), as `WhirlView.show` draws it: `frame` None draws the rotor at rest.
pub fn whirl_view(
    ui: &mut egui::Ui,
    height: f32,
    r: &Rotor,
    frame: Option<&WhirlFrame>,
    paint: &dyn Fn(&str) -> Color32,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, "The whirl shape along the shaft"));
    let painter = ui.painter_at(rect);
    // the view's range, its aspect kept: x from −0.6 to 0.6 of the axial length, y from −1.4 to 1.2
    let (x0, x1, y0, y1) = (-0.6 * AXIAL, 0.6 * AXIAL, -1.4, 1.2);
    let per = (rect.width() as f64 / (x1 - x0)).min(rect.height() as f64 / (y1 - y0));
    let c = rect.center();
    let (mx, my) = (0.5 * (x0 + x1), 0.5 * (y0 + y1));
    let at = |p: P3| -> Pos2 {
        let (x, y) = project(p);
        pos2(c.x + ((x - mx) * per) as f32, c.y - ((y - my) * per) as f32)
    };
    let draw = |lines: &[Vec<P3>], stroke: Stroke| {
        for l in lines {
            let pts: Vec<Pos2> = l.iter().map(|p| at(*p)).collect();
            if pts.len() > 1 {
                painter.add(egui::Shape::line(pts, stroke));
            }
        }
    };
    let w = whirl_lines(r, frame);
    let grey = paint("grey");
    for l in &w.axis {
        let pts: Vec<Pos2> = l.iter().map(|p| at(*p)).collect();
        if pts.len() > 1 {
            painter.extend(egui::Shape::dashed_line(&pts, look::stroke(1.0, grey), 8.0, 4.0));
        }
    }
    draw(&w.supports, look::stroke(1.5, paint("structure")));
    draw(&w.orbits, look::stroke(1.0, grey));
    draw(std::slice::from_ref(&w.line), look::stroke(3.0, paint("strong")));
    draw(&w.discs, look::stroke(2.0, paint("mass.0")));
    draw(&w.pedestals, look::stroke(2.0, paint("mass.2")));
    for d in &w.dots {
        painter.circle_filled(at(*d), 2.5, paint("strong"));
    }
    response
}

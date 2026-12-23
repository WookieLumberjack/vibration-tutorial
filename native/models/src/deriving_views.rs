//! What Deriving the equations' panels show: `view_models/deriving.py`'s panel functions, which these mirror (its
//! docstring has the rules). The numbers under the boxes (`disc_info`, `pendulum_info`); the grips; each body's
//! free-body diagram (`block_body`, `disc_body`, the bobs' `bob_bodies`, from `bob_forces`); the constraint forces
//! from the run (`contact_view`, `pulls_view`); and the derivations as rich text: the Equations tab's
//! (`disc_equations`, `pendulum_equations`) and the Two ways tab's (`disc_two_ways`, `pendulum_two_ways`).
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/deriving_views.rs` holds them to
//! `tests/golden/deriving_views.json`.

use std::f64::consts::PI;

use crate::disc_block::{Coordinates, DiscBlock, M2, accelerations, contact};
use crate::double_pendulum::{self as dp, Angles, DoublePendulum, matrices, modes, newton};
use crate::free_body::{Arrow, ArrowScale, FreeBody, Outline, ROOM, TURN, arrow, arrow_in, force, fsum, moment};
use crate::grips::Grip;
use crate::live_disc_block as ldb;
use crate::live_double_pendulum as ldp;
use crate::plot::Curve;
use crate::text::{entry, fmt, number};

const TWO_PI: f64 = 2.0 * PI;
pub const CONSTRAINT_SECONDS: f64 = 10.0; // the Two ways tab's plot of the constraint forces: the last this many s
pub const CONSTRAINT_POINTS: usize = 1500; // at most this many samples of it worked out

fn sig(x: f64) -> String {
    number(x, 3)
}

// ------------------------------------------------------------------ the numbers under the boxes

pub fn disc_info(p: &DiscBlock) -> String {
    let [f1, f2] = p.frequencies();
    let (a, b) = p.separate_frequencies();
    format!(
        "J/r² = {} kg (J = {} kg·m²); f = {} and {} Hz (the block alone {} Hz, the disc on a held block {} Hz). The \
         floor holds the block with up to μN = {} N.",
        sig(p.spin()),
        sig(p.inertia()),
        sig(f1),
        sig(f2),
        sig(a),
        sig(b),
        sig(p.sliding())
    )
}

pub fn pendulum_info(p: &DoublePendulum) -> String {
    let [slow, fast] = modes(p, Angles::Absolute);
    let (a, b) = p.separate_frequencies();
    format!(
        "Small swings: f = {} and {} Hz (each rod alone as a simple pendulum: {} and {} Hz).",
        sig(slow.frequency),
        sig(fast.frequency),
        sig(a),
        sig(b)
    )
}

// ------------------------------------------------------------------ the grips

/// How the drawn bodies' grips set M, m, r, k₁, k₂, c₁, c₂ and L₁, L₂, m₁, m₂ (`GRIPS`).
pub fn grips() -> [Grip; 11] {
    [
        Grip::new("block", 0.05, 100.0, 0.15, 0.0),
        Grip::new("disc", 0.05, 100.0, 0.15, 0.0),
        Grip::new("radius", 0.02, 0.4, 0.15, 0.0),
        Grip::new("k1", 1.0, 1e5, 0.1, 0.0),
        Grip::new("k2", 1.0, 1e5, 0.1, 0.0),
        Grip::new("c1", 0.01, 1000.0, 0.1, 0.02),
        Grip::new("c2", 0.01, 1000.0, 0.1, 0.02),
        Grip::new("upper", 0.05, 100.0, 0.4, 0.0),
        Grip::new("lower", 0.05, 100.0, 0.4, 0.0),
        Grip::new("upper_length", 0.1, 2.0, 0.5, 0.0),
        Grip::new("lower_length", 0.1, 2.0, 0.5, 0.0),
    ]
}

/// A grip by name.
pub fn grip(name: &str) -> Grip {
    grips()
        .into_iter()
        .find(|g| g.name == name)
        .unwrap_or_else(|| panic!("no grip {name}"))
}

// ------------------------------------------------------------------ the free-body diagrams

/// While a hand holds the body still, its force balances the rest.
fn hand(mut rows: Vec<Arrow>, held: bool) -> Vec<Arrow> {
    if held {
        let total = fsum(rows.iter().map(|a| a.value));
        rows.push(arrow("hand", "hand", -total, "muted", None));
    }
    rows
}

fn scaled(
    rows: Vec<Arrow>,
    net: Arrow,
    aside: Vec<Arrow>,
    scale: Option<&mut ArrowScale>,
    aside_scale: Option<&mut ArrowScale>,
    t: f64,
) -> FreeBody {
    let largest = rows.iter().chain([&net]).fold(0.0f64, |m, a| m.max(a.value.abs()));
    let s = match scale {
        Some(sc) => sc.update(t, largest),
        None if largest > 0.0 => 1.0 / largest,
        None => 0.0,
    };
    let big = aside.iter().fold(0.0f64, |m, a| m.max(a.value.abs()));
    let a = match aside_scale {
        Some(sc) => sc.update(t, big),
        None if big > 0.0 => 1.0 / big,
        None => 0.0,
    };
    FreeBody {
        arrows: rows,
        net,
        scale: s,
        aside,
        aside_scale: a,
        outline: None,
        turn: 0.0,
    }
}

pub const BLOCK_W: f64 = 1.2; // the block cut free, in the diagram's units
pub const BLOCK_H: f64 = 0.36;
pub const POST_TOP: f64 = 0.5; // its post's top, where the axle's spring and damper pull
pub const DISC_R: f64 = 0.45; // the disc cut free

/// A body whose forces all lie along x, drawn as it is: each force from where it acts, + to the right.
fn in_plane(mut body: FreeBody, places: &[(&str, (f64, f64))], outline: Outline) -> FreeBody {
    let place = |a: &mut Arrow| {
        let at = places
            .iter()
            .find(|(n, _)| *n == a.name)
            .unwrap_or_else(|| panic!("no place for {}", a.name))
            .1;
        a.direction = Some((if a.value >= 0.0 { 1.0 } else { -1.0 }, 0.0));
        a.value = a.value.abs();
        a.at = Some(at);
    };
    body.arrows.iter_mut().for_each(place);
    place(&mut body.net);
    body.outline = Some(outline);
    body
}

/// The forces on the block (N, +x): the wall's spring and damper, the floor's friction, the axle's spring and
/// damper pulling on the post, and the disc's push back along the top (−Fₜ); the net m₁ẍ.
#[allow(clippy::too_many_arguments)]
pub fn block_body(
    p: &DiscBlock,
    z: &[f64],
    floor: f64,
    stuck: bool,
    held: bool,
    scale: Option<&mut ArrowScale>,
    t: f64,
) -> FreeBody {
    let (x, s, v, w) = (z[0], z[1], z[2], z[3]);
    let s_ddot = if held { 0.0 } else { accelerations(p, z, floor, stuck).1 };
    let x_ddot = if held || stuck {
        0.0
    } else {
        accelerations(p, z, floor, false).0
    };
    let rows = vec![
        arrow("wall spring", "k₁x", -p.k1 * x, "energy.potential", None),
        arrow("wall damper", "c₁ẋ", -p.c1 * v, "energy.dissipated", None),
        arrow("floor", "F", if held { 0.0 } else { floor }, "energy.friction", None),
        arrow("axle spring", "k₂s", p.k2 * s, "energy.added", None),
        arrow("axle damper", "c₂ṡ", p.c2 * w, "energy.dissipated", None),
        arrow("contact", "−Fₜ", -contact(p, s_ddot), "force", None),
    ];
    let rows = hand(rows, held);
    let total = fsum(rows.iter().map(|a| a.value));
    let net = arrow(
        "net",
        "m₁ẍ",
        if held { total } else { p.block * x_ddot },
        "strong",
        None,
    );
    let body = scaled(rows, net, Vec::new(), scale, None, t);
    let (left, top, post) = (-0.5 * BLOCK_W, 0.5 * BLOCK_H, -0.5 * BLOCK_W + 0.06);
    let places = [
        ("wall spring", (left, 0.05)),
        ("wall damper", (left, -0.07)),
        ("floor", (0.0, -0.5 * BLOCK_H)),
        ("axle spring", (post, POST_TOP)),
        ("axle damper", (post, POST_TOP - 0.12)),
        ("contact", (0.12, top)),
        ("hand", (0.3, 0.0)),
        ("net", (0.0, 0.0)),
    ];
    let outline = Outline {
        lines: vec![[post, top, post, POST_TOP + 0.04]],
        boxes: vec![[left, -0.5 * BLOCK_H, 0.5 * BLOCK_W, 0.5 * BLOCK_H]],
        ..Outline::default()
    };
    in_plane(body, &places, outline)
}

/// The forces on the disc (N, +x): the axle's spring and damper, and the block's push along its top, the contact
/// force Fₜ rolling takes; the net m₂(ẍ + s̈). Aside: Fₜ's moment about the disc's center, Jθ̈ (N·m).
#[allow(clippy::too_many_arguments)]
pub fn disc_body(
    p: &DiscBlock,
    z: &[f64],
    floor: f64,
    stuck: bool,
    held: bool,
    scale: Option<&mut ArrowScale>,
    aside_scale: Option<&mut ArrowScale>,
    t: f64,
) -> FreeBody {
    let (s, w) = (z[1], z[3]);
    let (x_ddot, s_ddot) = if held {
        (0.0, 0.0)
    } else {
        let (a, b) = accelerations(p, z, floor, stuck);
        (if stuck { 0.0 } else { a }, b)
    };
    let fc = contact(p, s_ddot);
    let rows = vec![
        arrow("axle spring", "k₂s", -p.k2 * s, "energy.added", None),
        arrow("axle damper", "c₂ṡ", -p.c2 * w, "energy.dissipated", None),
        arrow("contact", "Fₜ", fc, "force", None),
    ];
    let rows = hand(rows, held);
    let total = fsum(rows.iter().map(|a| a.value));
    let net = arrow(
        "net",
        "m₂(ẍ + s̈)",
        if held { total } else { p.disc * (x_ddot + s_ddot) },
        "strong",
        None,
    );
    let spin = arrow_in("spin", "Jθ̈", -fc * p.radius, "structure", "N·m");
    let room = match &aside_scale {
        Some(sc) => ROOM * sc.room, // the arc's share of the spin's scale
        None => 1.0,
    };
    let body = scaled(rows, net, vec![spin], scale, aside_scale, t);
    let r = DISC_R;
    let places = [
        ("axle spring", (0.0, 0.07)),
        ("axle damper", (0.0, -0.07)),
        ("contact", (0.0, -r)),
        ("hand", (0.0, 0.2)),
        ("net", (0.0, 0.0)),
    ];
    // Fₜ at the foot turns the disc counterclockwise on the page by r·Fₜ: the spin's arc, about its center
    let arc = moment("spin", "Jθ̈", fc * p.radius, "structure", (0.0, 0.0), PI / 2.0, 0.27);
    let turn = TURN * body.aside_scale / room;
    let outline = Outline {
        circles: vec![[0.0, 0.0, r]],
        pins: vec![(0.0, 0.0)],
        role: "mass.1".into(),
        ..Outline::default()
    };
    let mut planar = in_plane(body, &places, outline);
    planar.aside = vec![arc];
    planar.turn = turn;
    planar
}

/// The forces on each bob, as vectors in the plane (N, (x, y), y up), and each rod's pull along it (N, + a pull).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BobForces {
    pub rod1: [f64; 2], // rod 1's force on bob 1
    pub rod2: [f64; 2], // rod 2's force on bob 2 (bob 1 feels the opposite)
    pub pull1: f64,
    pub pull2: f64,
}

/// Each bob's acceleration (x, y), y up: bob 1 on its circle, bob 2 on bob 1's plus its own.
#[allow(clippy::too_many_arguments)]
fn kinematics(p: &DoublePendulum, th1: f64, th2: f64, w1: f64, w2: f64, a1: f64, a2: f64) -> ([f64; 2], [f64; 2]) {
    let (l1, l2) = (p.upper_length, p.lower_length);
    let acc1 = [
        l1 * a1 * th1.cos() + l1 * w1 * w1 * -th1.sin(),
        l1 * a1 * th1.sin() + l1 * w1 * w1 * th1.cos(),
    ];
    let acc2 = [
        acc1[0] + l2 * a2 * th2.cos() + l2 * w2 * w2 * -th2.sin(),
        acc1[1] + l2 * a2 * th2.sin() + l2 * w2 * w2 * th2.cos(),
    ];
    (acc1, acc2)
}

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// What the rods do to the bobs at z = (θ₁, θ₂, θ̇₁, θ̇₂): each bob's mass times its acceleration, less its weight.
pub fn bob_forces(p: &DoublePendulum, z: &[f64], held: bool) -> BobForces {
    let (th1, th2) = (z[0], z[1]);
    let (mut w1, mut w2) = (z[2], z[3]);
    let (a1, a2) = if held {
        (0.0, 0.0)
    } else {
        dp::accelerations(p, th1, th2, w1, w2)
    };
    if held {
        w1 = 0.0;
        w2 = 0.0;
    }
    let (acc1, acc2) = kinematics(p, th1, th2, w1, w2, a1, a2);
    let g = p.gravity;
    let rod2 = [p.lower * acc2[0], p.lower * (acc2[1] + g)];
    let rod1 = [p.upper * acc1[0] + rod2[0], p.upper * (acc1[1] + g) + rod2[1]];
    let u1 = [-th1.sin(), th1.cos()]; // from bob 1 toward the pivot
    let u2 = [-th2.sin(), th2.cos()]; // from bob 2 toward bob 1
    BobForces {
        rod1,
        rod2,
        pull1: dot(rod1, u1),
        pull2: dot(rod2, u2),
    }
}

pub const STUB: f64 = 0.5; // a rod's stub on a bob cut free (the diagram's units)
pub const BOB: f64 = 0.11;

/// Bob `k` cut free, drawn at 0 with its rods' stubs (`_bob`). `rods`: each rod's (name, its force on the bob, the
/// way along it from the bob).
#[allow(clippy::too_many_arguments)]
fn bob(
    k: &str,
    mass: f64,
    gravity: f64,
    rods: &[(&str, [f64; 2], [f64; 2])],
    acc: [f64; 2],
    held: bool,
    scale: Option<&mut ArrowScale>,
    t: f64,
) -> FreeBody {
    let at = (0.0, 0.0);
    let weight = [0.0, -mass * gravity];
    let mut rows = vec![force(
        "weight",
        &format!("m{k}g"),
        (weight[0], weight[1]),
        at,
        "energy.potential",
    )];
    let mut along = [0.0, 0.0];
    for (name, push, way) in rods {
        let pull = dot(*push, *way);
        let v = [pull * way[0], pull * way[1]];
        along = [along[0] + v[0], along[1] + v[1]];
        let role = if *name == "rod 1" { "structure" } else { "force" };
        rows.push(force(name, name, (v[0], v[1]), at, role));
    }
    // across the rods: the dampers', or the hand's
    let rest = [
        mass * acc[0] - weight[0] - along[0],
        mass * acc[1] - weight[1] - along[1],
    ];
    if held {
        rows.push(force("hand", "hand", (rest[0], rest[1]), at, "muted"));
    } else if rest[0].hypot(rest[1]) > 1e-9 * mass * gravity {
        rows.push(force("dampers", "dampers", (rest[0], rest[1]), at, "energy.dissipated"));
    }
    let net = force(
        "net",
        &format!("m{k}a{k}"),
        (mass * acc[0], mass * acc[1]),
        at,
        "strong",
    );
    let largest = rows.iter().chain([&net]).fold(f64::NEG_INFINITY, |m, a| m.max(a.value));
    let s = match scale {
        Some(sc) => sc.update(t, largest),
        None if largest > 0.0 => 1.0 / largest,
        None => 0.0,
    };
    let stubs = rods
        .iter()
        .map(|(_, _, w)| [BOB * w[0], BOB * w[1], STUB * w[0], STUB * w[1]])
        .collect();
    let outline = Outline {
        lines: stubs,
        circles: vec![[0.0, 0.0, BOB]],
        role: if k == "₁" { "mass.0" } else { "mass.1" }.into(),
        room: 1.8,
        ..Outline::default()
    };
    FreeBody {
        arrows: rows,
        net,
        scale: s,
        aside: Vec::new(),
        aside_scale: 0.0,
        outline: Some(outline),
        turn: 0.0,
    }
}

/// Each bob cut free at its rods, as it is now: its weight, each rod's pull along the rod, the joints' dampers'
/// push across (or the hand's while it holds them), and the net, its mass times its acceleration.
pub fn bob_bodies(
    p: &DoublePendulum,
    z: &[f64],
    held: bool,
    scales: Option<(&mut ArrowScale, &mut ArrowScale)>,
    t: f64,
) -> (FreeBody, FreeBody) {
    let (th1, th2, w1, w2) = (z[0], z[1], z[2], z[3]);
    let f = bob_forces(p, z, held);
    let (acc1, acc2) = if held {
        ([0.0; 2], [0.0; 2])
    } else {
        let (a1, a2) = dp::accelerations(p, th1, th2, w1, w2);
        kinematics(p, th1, th2, w1, w2, a1, a2)
    };
    let u1 = [-th1.sin(), th1.cos()];
    let u2 = [-th2.sin(), th2.cos()];
    let (s1, s2) = match scales {
        Some((a, b)) => (Some(a), Some(b)),
        None => (None, None),
    };
    let rods1 = [
        ("rod 1", f.rod1, u1),
        ("rod 2", [-f.rod2[0], -f.rod2[1]], [-u2[0], -u2[1]]),
    ];
    let one = bob("₁", p.upper, p.gravity, &rods1, acc1, held, s1, t);
    let two = bob("₂", p.lower, p.gravity, &[("rod 2", f.rod2, u2)], acc2, held, s2, t);
    (one, two)
}

// ------------------------------------------------------------------ the constraint forces from the run

#[derive(Clone, Debug, PartialEq)]
pub struct ConstraintView {
    pub curves: Vec<Curve>, // each force against time (N)
    pub names: Vec<String>,
    pub note: String,
}

fn strided<const N: usize>(t: &[f64], y: &[[f64; N]]) -> (Vec<f64>, Vec<[f64; N]>) {
    let step = t.len().div_ceil(CONSTRAINT_POINTS).max(1);
    (
        t.iter().copied().step_by(step).collect(),
        y.iter().copied().step_by(step).collect(),
    )
}

/// The contact force rolling took over the record (N), and the friction coefficient it needs between the disc and
/// the block, |Fₜ|/m₂g at its largest.
pub fn contact_view(p: &DiscBlock, t: &[f64], y: &[[f64; ldb::N_COLUMNS]]) -> ConstraintView {
    if t.is_empty() {
        return ConstraintView {
            curves: vec![Curve::empty()],
            names: vec!["Fₜ".into()],
            note: "Pluck it: the contact force the disc needs shows here.".into(),
        };
    }
    let (t, y) = strided(t, y);
    let c = ldb::col;
    let fc: Vec<f64> = y
        .iter()
        .map(|r| {
            let z = [r[c("x")], r[c("s")], r[c("v")], r[c("w")]];
            let s_ddot = if r[c("stuck")] > 0.0 {
                -(p.c2 * z[3] + p.k2 * z[1]) / (p.disc + p.spin())
            } else {
                accelerations(p, &z, r[c("floor")], false).1
            };
            -p.spin() * s_ddot
        })
        .collect();
    let biggest = fc.iter().fold(0.0f64, |m, f| m.max(f.abs()));
    let note = if p.spin() == 0.0 {
        "A block that slides without turning: its top needs no grip, F<sub>t</sub> = 0.".to_string()
    } else {
        format!(
            "The most rolling took: |F<sub>t</sub>| = {}, so the top must grip with μ ≥ {} (|F<sub>t</sub>|/m<sub>2</sub>g) or the \
             disc slips. Lagrange's equations never needed it.",
            fmt(biggest, "N"),
            sig(biggest / (p.disc * p.gravity))
        )
    };
    ConstraintView {
        curves: vec![Curve::new(t, fc)],
        names: vec!["Fₜ".into()],
        note,
    }
}

/// The rods' pulls over the record (N): what holds the bobs to their circles, which Lagrange never needed.
pub fn pulls_view(p: &DoublePendulum, t: &[f64], y: &[[f64; ldp::N_COLUMNS]]) -> ConstraintView {
    let names = vec!["R₁".to_string(), "R₂".to_string()];
    if t.is_empty() {
        return ConstraintView {
            curves: vec![Curve::empty(), Curve::empty()],
            names,
            note: "Pluck it: the rods' pulls show here.".into(),
        };
    }
    let (t, y) = strided(t, y);
    let c = ldp::col;
    let (mut p1, mut p2) = (Vec::with_capacity(t.len()), Vec::with_capacity(t.len()));
    for r in &y {
        let f = bob_forces(p, &[r[c("th1")], r[c("th2")], r[c("w1")], r[c("w2")]], false);
        p1.push(f.pull1);
        p2.push(f.pull2);
    }
    let rest = ((p.upper + p.lower) * p.gravity, p.lower * p.gravity);
    let max = |v: &[f64]| v.iter().fold(f64::NEG_INFINITY, |m, x| m.max(*x));
    let note = format!(
        "Hanging still, rod 1 holds both bobs up, {}, and rod 2 the lower, {}. Swinging, they pull up to {} and {}: \
         the bobs' turning takes it. Lagrange's equations never needed them.",
        fmt(rest.0, "N"),
        fmt(rest.1, "N"),
        fmt(max(&p1), "N"),
        fmt(max(&p2), "N")
    );
    ConstraintView {
        curves: vec![Curve::new(t.clone(), p1), Curve::new(t, p2)],
        names,
        note,
    }
}

// ------------------------------------------------------------------ the derivations as text

pub fn num(value: f64) -> String {
    entry(value, 1.0, 4).replace('-', "−")
}

/// A 2 × 2 matrix as a bracketed table, its coupling (off-diagonal) entries in bold.
pub fn matrix_html(name: &str, a: M2) -> String {
    let cell = |i: usize, j: usize| {
        let text = num(a[i][j]);
        if i != j && text != "0" {
            format!("<b>{text}</b>")
        } else {
            text
        }
    };
    let bracket = |b: &str| {
        format!("<td rowspan='2' valign='middle'><span style='font-size:22pt; font-weight:200'>{b}</span></td>")
    };
    let rows: Vec<String> = (0..2)
        .map(|i| {
            format!(
                "<td align='right'>{}</td><td>&nbsp;&nbsp;</td><td align='right'>{}</td>",
                cell(i, 0),
                cell(i, 1)
            )
        })
        .collect();
    format!(
        "<table cellspacing='0' cellpadding='1'><tr><td rowspan='2' valign='middle'>{name} =&nbsp;</td>{}{}{}</tr><tr>{}</tr></table>",
        bracket("["),
        rows[0],
        bracket("]"),
        rows[1]
    )
}

/// Matrices two to a line.
pub fn matrices_html(named: &[(&str, M2)]) -> String {
    let mut out = String::from("<table>");
    for pair in named.chunks(2) {
        out += "<tr>";
        for (n, a) in pair {
            out += &format!("<td valign='middle'>{}</td><td>&nbsp;&nbsp;</td>", matrix_html(n, *a));
        }
        out += "</tr>";
    }
    out + "</table>"
}

/// M₁₁ = m₁ + m₂ = 3, M₁₂ = …: each entry in symbols and in numbers (once, where they're the same).
pub fn entries(letter: &str, symbols: [&str; 3], a: M2) -> String {
    ["₁₁", "₁₂", "₂₂"]
        .iter()
        .zip(symbols)
        .zip([a[0][0], a[0][1], a[1][1]])
        .map(|((ij, s), v)| {
            let n = num(v);
            if s == n {
                format!("{letter}{ij} = {s}")
            } else {
                format!("{letter}{ij} = {s} = {n}")
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// det(K − ω²M) = 0 as a quadratic in ω², with the page's numbers, and its roots.
pub fn frequencies_html(m: M2, k: M2) -> String {
    let a = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let b = m[0][0] * k[1][1] + m[1][1] * k[0][0] - m[0][1] * k[1][0] - m[1][0] * k[0][1];
    let c = k[0][0] * k[1][1] - k[0][1] * k[1][0];
    let root = (b * b - 4.0 * a * c).max(0.0).sqrt();
    let mut w2 = [(b - root) / (2.0 * a), (b + root) / (2.0 * a)];
    w2.sort_by(f64::total_cmp);
    let f = w2.map(|x| x.max(0.0).sqrt() / TWO_PI);
    format!(
        "<p>det(K − ω²M) = 0 is a quadratic in ω²: <b>{} ω⁴ − {} ω² + {} = 0</b>, so ω² = {} and {} (rad/s)², \
         <b>f = {} and {} Hz</b>.</p>",
        number(a, 4),
        number(b, 4),
        number(c, 4),
        number(w2[0], 4),
        number(w2[1], 4),
        sig(f[0]),
        sig(f[1])
    )
}

fn coupling(m: M2, k: M2) -> &'static str {
    let (mc, kc) = (m[0][1].abs() > 1e-12, k[0][1].abs() > 1e-12);
    match (mc, kc) {
        (true, true) => "Both M and K couple the coordinates.",
        (true, false) => "M couples the coordinates (dynamic coupling) and K doesn't.",
        (false, true) => "K couples the coordinates (static coupling) and M doesn't.",
        (false, false) => "Neither couples them: each coordinate moves on its own.",
    }
}

/// Lagrange's derivation for the disc on the block, step by step with the page's numbers.
pub fn disc_equations(p: &DiscBlock, coords: Coordinates) -> String {
    let (m, c, k) = p.matrices(coords);
    let (q1, q2) = match coords {
        Coordinates::Relative => ("x", "s"),
        Coordinates::Absolute => ("x", "X"),
    };
    let beta = p.shape.spin();
    let rel = coords == Coordinates::Relative;
    let mut html = vec!["<h3>1. The coordinates</h3>".to_string()];
    if rel {
        html.push(
            "<p>The block's x from where the wall's spring is slack, and the disc's travel s along the block from \
             where its axle's spring is slack. Rolling, the disc's foot doesn't slide on the block, so it turns \
             θ = s/r: one coordinate for its two motions. Its center moves ẋ + ṡ.</p>"
                .into(),
        );
    } else {
        html.push(
            "<p>Each body from where it rests: the block's x and the disc's center X. The disc's travel on the \
             block is s = X − x, and rolling it turns θ = (X − x)/r.</p>"
                .into(),
        );
    }
    let spin = if beta == 0.0 {
        "no spin: a block that slides (J = 0)".to_string()
    } else {
        format!(
            "J = {}m₂r² = {} kg·m², so J/r² = {} kg",
            if beta == 0.5 { "½" } else { "" },
            sig(p.inertia()),
            sig(p.spin())
        )
    };
    html.push("<h3>2. The energies</h3>".into());
    if rel {
        html.push(
            "<p align='center'><b>T = ½m₁ẋ² + ½m₂(ẋ + ṡ)² + ½Jθ̇²</b>, with θ̇ = ṡ/r: the last is ½(J/r²)ṡ²</p>\
             <p align='center'><b>V = ½k₁x² + ½k₂s²</b>, &nbsp; <b>D = ½c₁ẋ² + ½c₂ṡ²</b></p>"
                .into(),
        );
    } else {
        html.push(
            "<p align='center'><b>T = ½m₁ẋ² + ½m₂Ẋ² + ½(J/r²)(Ẋ − ẋ)²</b></p>\
             <p align='center'><b>V = ½k₁x² + ½k₂(X − x)²</b>, &nbsp; <b>D = ½c₁ẋ² + ½c₂(Ẋ − ẋ)²</b></p>"
                .into(),
        );
    }
    html.push(format!(
        "<p>For {}, {spin}: r itself never appears.</p>",
        p.shape.label().to_lowercase()
    ));
    html.push(format!(
        "<h3>3. The generalized forces</h3><p>The floor's friction F acts on the block. Moving δ{q1} with {q2} held, \
         the block moves δx and F does F δx; moving δ{q2} alone, the block stays put and it does nothing: <b>Q = \
         (F, 0)</b>. The contact force between the disc and the block does no work at all: the disc's foot doesn't \
         slide.</p>"
    ));
    let (m_sym, k_sym, c_sym) = if rel {
        (["m₁ + m₂", "m₂", "m₂ + J/r²"], ["k₁", "0", "k₂"], ["c₁", "0", "c₂"])
    } else {
        (
            ["m₁ + J/r²", "−J/r²", "m₂ + J/r²"],
            ["k₁ + k₂", "−k₂", "k₂"],
            ["c₁ + c₂", "−c₂", "c₂"],
        )
    };
    html.push("<h3>4. Lagrange's equations</h3>".into());
    html.push(format!(
        "<p>T, V and D are quadratic already, so M, C and K are their Hessians: {}; {}; {}.</p>",
        entries("M", m_sym, m),
        entries("C", c_sym, c),
        entries("K", k_sym, k)
    ));
    html.push(matrices_html(&[("M", m), ("K", k), ("C", c)]));
    html.push(format!("<p>{}</p>", coupling(m, k)));
    html.push("<h3>5. The frequencies</h3>".into());
    html.push(frequencies_html(m, k));
    let (a, b) = p.separate_frequencies();
    html.push(format!(
        "<p>With the disc held on the block the block alone would swing at {} Hz; with the block held, the disc at \
         {} Hz. Coupled, they split.</p>",
        sig(a),
        sig(b)
    ));
    html.concat()
}

/// The free-body diagrams' derivation for the disc on the block, beside Lagrange's.
pub fn disc_two_ways(p: &DiscBlock) -> String {
    format!(
        "<h3>1. Cut the bodies apart</h3>\
<p>The disc feels its axle's spring −k₂s and damper −c₂ṡ, and at its foot the block's push along the top, \
the contact force F<sub>t</sub> (unknown), with the block's push up, m₂g. The block feels the wall's spring −k₁x and \
damper −c₁ẋ, the floor's friction F and push up N, the axle's spring and damper the other way, +k₂s and \
+c₂ṡ, and the disc's push back, −F<sub>t</sub> along the top and m₂g down.</p>\
<h3>2. Newton and Euler, body by body</h3>\
<ul><li>The disc along x: <b>m₂(ẍ + s̈) = F<sub>t</sub> − k₂s − c₂ṡ</b></li>\
<li>The disc's spin about its center: <b>Jθ̈ = −F<sub>t</sub>r</b>, and rolling θ̈ = s̈/r, so <b>F<sub>t</sub> = −(J/r²)s̈</b></li>\
<li>The block along x: <b>m₁ẍ = −k₁x − c₁ẋ + F + k₂s + c₂ṡ − F<sub>t</sub></b></li></ul>\
<p>Three equations, three unknowns: ẍ, s̈ and F<sub>t</sub> (and up and down, N = (m₁ + m₂)g).</p>\
<h3>3. Eliminate the contact force</h3>\
<p>Put F<sub>t</sub> into the disc's equation: <b>m₂ẍ + (m₂ + J/r²)s̈ + c₂ṡ + k₂s = 0</b>, Lagrange's second row. Add \
the disc's equation to the block's and F<sub>t</sub> and the axle's forces cancel: <b>(m₁ + m₂)ẍ + m₂s̈ + c₁ẋ + k₁x = F\
</b>, Lagrange's first. The same equations; Lagrange's came without F<sub>t</sub> because it does no work.</p>\
<p>Here J/r² = {} kg. The plot below takes F<sub>t</sub> from the run itself: what the free-body diagrams \
had to solve for.</p>",
        sig(p.spin())
    )
}

const TH1: &str = "θ<sub>1</sub>";
const TH2: &str = "θ<sub>2</sub>";
const W1: &str = "θ̇<sub>1</sub>";
const W2: &str = "θ̇<sub>2</sub>";
const A1: &str = "θ̈<sub>1</sub>";
const A2: &str = "θ̈<sub>2</sub>";
const M1: &str = "m<sub>1</sub>";
const MM2: &str = "m<sub>2</sub>";
const L1: &str = "L<sub>1</sub>";
const L2: &str = "L<sub>2</sub>";

fn pendulum_coordinates(angles: Angles) -> String {
    let mut text = format!(
        "<p>Each rod's angle from the vertical, {TH1} and {TH2}. The bobs sit at x<sub>1</sub> = {L1} sin {TH1}, \
         y<sub>1</sub> = −{L1} cos {TH1} and x<sub>2</sub> = x<sub>1</sub> + {L2} sin {TH2}, y<sub>2</sub> = \
         y<sub>1</sub> − {L2} cos {TH2} (y up from the pivot)."
    );
    if angles == Angles::Relative {
        text += &format!(" The coordinates are {TH1} and the elbow's bend φ = {TH2} − {TH1}.");
    }
    text + "</p>"
}

/// Lagrange's derivation for the double pendulum, whole and for small swings, with the page's numbers.
pub fn pendulum_equations(p: &DoublePendulum, angles: Angles) -> String {
    let m = matrices(p, angles);
    let c = dp::damping(p, angles);
    let (q1, q2) = match angles {
        Angles::Absolute => (TH1, TH2),
        Angles::Relative => (TH1, "φ"),
    };
    let (m_sym, k_sym): ([String; 3], [String; 3]) = if angles == Angles::Absolute {
        (
            [
                format!("({M1} + {MM2}){L1}²"),
                format!("{MM2}{L1}{L2}"),
                format!("{MM2}{L2}²"),
            ],
            [format!("({M1} + {MM2})g{L1}"), "0".into(), format!("{MM2}g{L2}")],
        )
    } else {
        (
            [
                format!("({M1} + {MM2}){L1}² + 2{MM2}{L1}{L2} + {MM2}{L2}²"),
                format!("{MM2}{L1}{L2} + {MM2}{L2}²"),
                format!("{MM2}{L2}²"),
            ],
            [
                format!("({M1} + {MM2})g{L1} + {MM2}g{L2}"),
                format!("{MM2}g{L2}"),
                format!("{MM2}g{L2}"),
            ],
        )
    };
    fn refs(s: &[String; 3]) -> [&str; 3] {
        [s[0].as_str(), s[1].as_str(), s[2].as_str()]
    }
    let [slow, fast] = modes(p, Angles::Absolute);
    let mut named = vec![("M", m.m), ("K", m.k)];
    if c.iter().flatten().any(|v| *v != 0.0) {
        named.push(("C", c));
    }
    let html = [
        "<h3>1. The coordinates</h3>".to_string(),
        pendulum_coordinates(angles),
        "<h3>2. The energies</h3>".to_string(),
        format!(
            "<p>Differentiating the positions, v<sub>1</sub>² = {L1}²{W1}² and v<sub>2</sub>² = {L1}²{W1}² + \
             2{L1}{L2} cos({TH1} − {TH2}){W1}{W2} + {L2}²{W2}², so</p>\
             <p align='center'><b>T = ½({M1} + {MM2}){L1}²{W1}² + {MM2}{L1}{L2} cos({TH1} − {TH2}) {W1}{W2} + \
             ½{MM2}{L2}²{W2}²</b></p>\
             <p align='center'><b>V = −({M1} + {MM2})g{L1} cos {TH1} − {MM2}g{L2} cos {TH2}</b></p>\
             <p>Unlike the disc's, T depends on the angles too: its cross term carries the cosine of the rods' angle \
             apart. The joints' dampers make D = ½c₁{W1}² + ½c₂({W2} − {W1})².</p>"
        ),
        "<h3>3. Lagrange's equations, whole</h3>".to_string(),
        format!(
            "<ul><li><b>({M1} + {MM2}){L1}²{A1} + {MM2}{L1}{L2}(cos Δ {A2} + sin Δ {W2}²) + ({M1} + {MM2})g{L1} sin \
             {TH1} = Q<sub>1</sub></b></li>\
             <li><b>{MM2}{L2}²{A2} + {MM2}{L1}{L2}(cos Δ {A1} − sin Δ {W1}²) + {MM2}g{L2} sin {TH2} = Q<sub>2</sub></b>\
             </li></ul><p>with Δ = {TH1} − {TH2} and Q the dampers', −∂D/∂θ̇. No rod's pull appears: the coordinates \
             keep the rods' lengths, so the forces that do it do no work.</p>"
        ),
        "<h3>4. Small swings</h3>".to_string(),
        format!(
            "<p>Near the bottom cos Δ ≈ 1, sin θ ≈ θ, and the squared rates are second order: M is T's Hessian at \
             rest and K is V's. In ({q1}, {q2}): {}; {}.</p>",
            entries("M", refs(&m_sym), m.m),
            entries("K", refs(&k_sym), m.k)
        ),
        matrices_html(&named),
        format!("<p>{}</p>", coupling(m.m, m.k)),
        "<h3>5. The frequencies</h3>".to_string(),
        frequencies_html(m.m, m.k),
        format!(
            "<p>The slower mode swings the rods together, {TH2} = {} {TH1}; the faster against each other, {TH2} = \
             {} {TH1}.</p>",
            sig(slow.ratio),
            sig(fast.ratio)
        )
        .replace('-', "−"),
    ];
    html.concat()
}

/// The free-body diagram's derivation for the double pendulum, the rods' pulls found and eliminated.
pub fn pendulum_two_ways(p: &DoublePendulum) -> String {
    let rows = newton(p, Angles::Absolute);
    format!(
        "<h3>1. Cut each bob free</h3>\
<p>Bob 2 feels its weight {MM2}g and rod 2's pull R<sub>2</sub>, toward bob 1. Bob 1 feels its weight, \
rod 1's pull R<sub>1</sub> toward the pivot, and rod 2's pull R<sub>2</sub> toward bob 2. Four unknowns: \
{A1}, {A2}, R<sub>1</sub> and R<sub>2</sub>.</p>\
<h3>2. The accelerations</h3>\
<p>Bob 1 moves on a circle: {L1}{A1} across rod 1 and {L1}{W1}² toward the pivot. Bob 2's acceleration is \
bob 1's plus its own circle about bob 1: {L2}{A2} across rod 2 and {L2}{W2}² along it.</p>\
<h3>3. Newton, across the rods</h3>\
<p>Bob 2 across its rod, where R<sub>2</sub> has no part: <b>{MM2}({L2}{A2} + {L1}{A1} cos Δ − \
{L1}{W1}² sin Δ) = −{MM2}g sin {TH2}</b>. Bob 1 across rod 1, where R<sub>2</sub> does pull: \
<b>{M1}{L1}{A1} = −{M1}g sin {TH1} − R<sub>2</sub> sin Δ</b>, and R<sub>2</sub> comes from bob 2 along \
its rod. R<sub>1</sub> is left in bob 1's equation along rod 1: it never enters the motion.</p>\
<h3>4. Small swings, and Lagrange's</h3>\
<p>Linearized, the two rows are {M1}{L1}{A1} + ({M1} + {MM2})g{TH1} − {MM2}g{TH2} = 0 and \
{MM2}{L1}{A1} + {MM2}{L2}{A2} + {MM2}g{TH2} = 0: right, but not symmetric (here M's rows \
{}, {} and {}, {}). {L1} times their \
sum (both bobs' moments about the pivot) and {L2} times the second (bob 2's about the elbow) are \
Lagrange's, symmetric. The plot below takes the rods' pulls from the run: what the free-body diagrams \
had to find.</p>",
        num(rows.m[0][0]),
        num(rows.m[0][1]),
        num(rows.m[1][0]),
        num(rows.m[1][1])
    )
}

//! 3D rigid body's views: what each panel shows, as `view_models/rigid_body.py`, which this mirrors (its docstring
//! has the rules). `info` under the boxes; `axes_view`, `turned` and `frame_after_drag` for the Principal axes tab
//! built by hand; `components_note` and `components` for the Components tab; `orientation_view` and `drift_note`
//! for the Orientation tab; `readout` and `nudge_note` under the body; and the spin from the record.

use crate::components::{InAxes, SHOW_I, SHOW_L, SHOW_W};
use crate::equations_snapshot::Part;
use crate::rigid_body::{Body, Drift, in_frame, products_share, snapped};
use crate::rigid_body_trials::{Axes, RigidTrial, SNAP_DEGREES};
use crate::rotation::{self as rot, M3, Q, V3, dot, inv, mat_mul, matrix, mul, norm, transpose};
use crate::text::{fmt_with, number};

fn sig(x: f64) -> String {
    number(x, 3)
}

/// The moments and where G is, under the boxes.
pub fn info(body: &Body) -> String {
    let (moments, _) = body.principal();
    let g = body.centre();
    let place = if body.point > 0.0 {
        format!(
            "; G is {}, {}, {} mm from the shape's center",
            sig(1000.0 * g[0]),
            sig(1000.0 * g[1]),
            sig(1000.0 * g[2])
        )
    } else {
        String::new()
    };
    format!(
        "Principal moments I₁, I₂, I₃ = {}, {}, {} ×10⁻³ kg·m²{place}.",
        number(1e3 * moments[0], 4),
        number(1e3 * moments[1], 4),
        number(1e3 * moments[2], 4)
    )
}

/// The Principal axes tab: the tensor as a frame turned in the body sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct AxesView {
    pub tensor: M3, // RᵀIR (kg·m²)
    pub share: f64, // its products beside its moments
    pub snapped: bool,
    pub moments: V3,
    pub note: String,
}

/// The tensor as the frame R (its axes as columns, in the body's) sees it.
pub fn axes_view(body: &Body, r: &M3) -> AxesView {
    let i = body.inertia();
    let (moments, p) = body.principal();
    let t = in_frame(&i, r);
    let share = products_share(&t);
    let on = snapped(r, &p, 1e-6).is_some() || share < 1e-9;
    let biggest = moments.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v));
    let least = moments.iter().fold(f64::INFINITY, |m, v| m.min(*v));
    let note = if biggest - least < 1e-9 * biggest {
        "Every moment is the same (a sphere's): any frame is principal, and there are never products.".to_string()
    } else if on {
        format!(
            "No products of inertia: this frame lies on the principal axes, and its diagonal is the principal moments, \
             {}, {} and {} ×10⁻³ kg·m². Spun about any of them, L is along ω.",
            number(1e3 * moments[0], 4),
            number(1e3 * moments[1], 4),
            number(1e3 * moments[2], 4)
        )
    } else {
        let cos = mat_mul(&transpose(r), &p);
        let worst = cos
            .iter()
            .map(|row| row.iter().fold(0.0f64, |m, v| m.max(v.abs())))
            .fold(f64::INFINITY, f64::min);
        let tilt = worst.min(1.0).acos().to_degrees();
        format!(
            "The products of inertia are {} % of the moments. Turn the frame to shrink them: its worst axis is {}° \
             from the nearest principal axis (within {}° it clicks on).",
            sig(100.0 * share),
            sig(tilt),
            sig(SNAP_DEGREES)
        )
    };
    AxesView {
        tensor: t,
        share,
        snapped: on,
        moments,
        note,
    }
}

/// The frame R turned by the least rotation taking the direction `from` to `to` (both in the body's axes).
pub fn turned(r: &M3, from: &V3, to: &V3) -> M3 {
    let (na, nb) = (norm(from), norm(to));
    let a = from.map(|v| v / na);
    let b = to.map(|v| v / nb);
    let axis = rot::cross(&a, &b);
    let (s, c) = (norm(&axis), dot(&a, &b));
    if s < 1e-12 {
        return *r;
    }
    let k = axis.map(|v| v / s);
    let kk = [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]];
    let k2 = mat_mul(&kk, &kk);
    let turn: M3 =
        std::array::from_fn(|i| std::array::from_fn(|j| rot::EYE[i][j] + s * kk[i][j] + (1.0 - c) * k2[i][j]));
    mat_mul(&turn, r)
}

/// `turned`, then clicked onto the principal axes if every axis is within SNAP_DEGREES of one.
pub fn frame_after_drag(r: &M3, p: &M3, from: &V3, to: &V3) -> M3 {
    let out = turned(r, from, to);
    snapped(&out, p, SNAP_DEGREES).unwrap_or(out)
}

/// The line under the Components tab's plot (`show`: 0 ω, 1 L, 2 τ, 3 I).
pub fn components_note(show: usize, frame: Axes, kicked: bool) -> String {
    match show {
        3 => match frame {
            Axes::Space => "In fixed axes I = B I<sub>body</sub> B<sup>T</sup> changes as the body turns, products of \
                            inertia and all."
                .into(),
            Axes::Body => "Constant (unless you change the body): the mass doesn't move in the body's own axes. With \
                           the point mass off its axes, there are products of inertia."
                .into(),
            Axes::Principal => {
                "Constant and diagonal: the principal axes are the ones without products of inertia.".into()
            }
        },
        1 => {
            let first = if kicked {
                "dL/dt = τ: L changes only while a kick acts."
            } else {
                "No torque: L is fixed in space (changing the body keeps it too); only its components in turning axes \
                 change."
            };
            let axes = if frame == Axes::Space {
                " In fixed axes."
            } else {
                " In axes that turn with the body."
            };
            format!("{first}{axes}")
        }
        0 => "ω = I<sup>−1</sup>L: along L only if it spins about a principal axis (or the body is a sphere). In the \
              principal axes ω's components are what Euler's equations move."
            .into(),
        _ => if kicked {
            "A kick's torque, while it acts (50 ms)."
        } else {
            "No torque: kick it to see one."
        }
        .into(),
    }
}

/// The Orientation tab's numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct OrientationView {
    pub t: f64,
    pub b: M3,
    pub angles: V3, // φ, θ, ψ (degrees)
    pub locked: bool,
    pub rates: V3, // φ̇, θ̇, ψ̇ (rad/s; inf at the lock)
    pub sin_theta: f64,
    pub q: Q,     // unit, q₀ ≥ 0
    pub chi: f64, // degrees
    pub axis: V3,
    pub transform: [[f64; 4]; 4], // the shape's frame (origin at its center) to space's (origin at G)
    pub point: Option<(V3, V3)>,  // the point mass (mm): in the body, and carried to space
}

pub fn orientation_view(t: f64, q: &Q, l: &V3, body: &Body) -> OrientationView {
    let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut q = q.map(|v| v / n);
    if q[0] < 0.0 {
        q = q.map(|v| -v);
    }
    let b = matrix(&q);
    let (phi, theta, psi, locked) = rot::to_euler(&b);
    let w_body = mul(&inv(&body.inertia()), &mul(&transpose(&b), l));
    let rates = rot::euler_rates(theta, psi, &w_body);
    let (chi, axis) = rot::axis_angle(&q);
    let centre = mul(&b, &body.centre());
    let transform = rot::homogeneous(&b, &centre.map(|v| -v));
    let point = (body.point > 0.0).then(|| {
        let p = body.offset;
        let carried: V3 = std::array::from_fn(|i| {
            1000.0 * (transform[i][0] * p[0] + transform[i][1] * p[1] + transform[i][2] * p[2] + transform[i][3])
        });
        (p.map(|v| 1000.0 * v), carried)
    });
    OrientationView {
        t,
        b,
        angles: [phi.to_degrees(), theta.to_degrees(), psi.to_degrees()],
        locked,
        rates: [rates.0, rates.1, rates.2],
        sin_theta: theta.sin(),
        q,
        chi: chi.to_degrees(),
        axis,
        transform,
        point,
    }
}

/// The Orientation tab's stepping three ways, in a line.
pub fn drift_note(d: &Drift, h: f64) -> String {
    let last = |v: &[f64]| v[v.len() - 1];
    let euler = match d.euler.iter().position(|v| !v.is_finite()) {
        Some(i) => format!(
            "The Euler angles met the lock at t = {} s (a rate of 1/sin θ = ∞) and stop there.",
            sig(d.t[i])
        ),
        None => format!(
            "The Euler angles end {}° off; their 1/sin θ reached {}, and the nearer the lock, the worse they step.",
            number(last(&d.euler), 2),
            sig(d.lock.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v)))
        ),
    };
    format!(
        "At a step of {} ms, after {} s: the matrix is {}° off and ‖BᵀB − 1‖ = {}, no longer quite a rotation (left \
         alone, it keeps growing); the quaternion is {}° off and exactly a rotation (made unit each step; left alone \
         its length would be out by {}). {euler} RK4's error falls as the step's fourth power: try the finer step.",
        sig(h * 1000.0),
        sig(last(&d.t)),
        number(last(&d.matrix), 2),
        number(last(&d.orthogonality), 2),
        number(last(&d.quaternion), 2),
        number(last(&d.length), 2)
    )
}

/// The line under the body: |ω|, |L|, the energy and how far ω is from L.
pub fn readout(t: f64, omega: &V3, l: &V3, energy: f64, nudge: &str, pace: f64) -> String {
    let (wn, ln) = (norm(omega), norm(l));
    let apart = if wn * ln > 0.0 {
        (dot(omega, l) / (wn * ln)).clamp(-1.0, 1.0).acos().to_degrees()
    } else {
        0.0
    };
    let mut text = format!(
        "t = {} s: |ω| = {} rad/s, |L| = {} N·m·s, energy ½ω·L = {}; ω is {}° from L.{nudge}",
        number(t, 4),
        sig(wn),
        number(ln, 4),
        fmt_with(energy, "J", 4, "k", "n", false),
        sig(apart)
    );
    if pace < 0.95 {
        text += &format!(
            " Playing at {} % of the speed asked: this fast a spin needs more steps a second than a frame has time for.",
            number(100.0 * pace, 2)
        );
    }
    text
}

pub fn nudge_note(t: &RigidTrial) -> String {
    if t.rate == 0.0 || t.nudge == 0.0 {
        return String::new();
    }
    format!(
        " ω started {}° off principal axis {} (dashed), toward axis {}: the nudge.",
        sig(t.nudge),
        t.spin_axis + 1,
        (t.spin_axis + 1) % 3 + 1
    )
}

// ------------------------------------------------------------------ the spin, from the record

/// The body's axes in space as rows, for each quaternion.
pub fn body_rows(q: &[Q]) -> Vec<M3> {
    q.iter().map(|q| transpose(&matrix(q))).collect()
}

/// ω in the body's axes: I⁻¹ Bᵀ L.
pub fn spin_in_body(body: &Body, q: &[Q], l: &[V3]) -> Vec<V3> {
    let i_inv = inv(&body.inertia());
    q.iter()
        .zip(l)
        .map(|(q, l)| mul(&i_inv, &mul(&transpose(&matrix(q)), l)))
        .collect()
}

/// ω in space: B I⁻¹ Bᵀ L.
pub fn spin_in_space(body: &Body, q: &[Q], l: &[V3]) -> Vec<V3> {
    spin_in_body(body, q, l)
        .iter()
        .zip(q)
        .map(|(w, q)| mul(&matrix(q), w))
        .collect()
}

/// The rows of v as unit vectors, those of ~zero length left out.
pub fn directions(v: &[V3]) -> Vec<V3> {
    v.iter()
        .filter(|r| norm(r) > 1e-12)
        .map(|r| {
            let n = norm(r);
            r.map(|c| c / n)
        })
        .collect()
}

/// A frame's axes in space as rows: space's, the body's (`rows`), or its principal axes (P's columns).
pub fn frame_rows(frame: Axes, rows: &[M3], p: &M3) -> Vec<M3> {
    match frame {
        Axes::Space => vec![rot::EYE; rows.len()],
        Axes::Body => rows.to_vec(),
        Axes::Principal => rows.iter().map(|r| mat_mul(&transpose(p), r)).collect(),
    }
}

/// What the Components tab plots: for SHOW_I the tensor in the frame's axes; else ω, L or τ's components in them.
pub fn components(body: &Body, show: usize, frame: Axes, rows: &[M3], momentum: &[V3], torque: &[V3]) -> InAxes {
    let axes = frame_rows(frame, rows, &body.principal().1);
    if show == SHOW_I {
        let i = body.inertia();
        return InAxes::Tensors(
            axes.iter()
                .zip(rows)
                .map(|(a, r)| {
                    let turn = mat_mul(a, &transpose(r));
                    mat_mul(&mat_mul(&turn, &i), &transpose(&turn))
                })
                .collect(),
        );
    }
    let i_inv = inv(&body.inertia());
    let vectors: Vec<V3> = match show {
        SHOW_W => rows
            .iter()
            .zip(momentum)
            .map(|(r, l)| mul(&transpose(r), &mul(&i_inv, &mul(r, l))))
            .collect(),
        SHOW_L => momentum.to_vec(),
        _ => torque.to_vec(),
    };
    InAxes::Vectors(axes.iter().zip(&vectors).map(|(a, v)| mul(a, v)).collect())
}

// ------------------------------------------------------------------ the Orientation tab's text

/// A rate as the Orientation tab writes it: ∞ at the lock, 0 for round-off, a true minus.
fn rate_text(v: f64) -> String {
    if !v.is_finite() {
        "∞".into()
    } else if v.abs() < 1e-9 {
        "0".into()
    } else {
        sig(v).replace('-', "−")
    }
}

/// The orientation four ways, as the Python page's `_draw_orientation` writes it.
pub fn orientation_parts(o: &OrientationView) -> Vec<Part> {
    use crate::equations_snapshot::{b, column, matrix, words};
    let [phi, theta, psi] = o.angles;
    let locked = if o.locked {
        format!(
            " <b>Locked:</b> sin θ = 0, so φ and ψ turn about the same axis and only their {} is set (ψ is taken as 0).",
            if theta < 1.0 { "sum" } else { "difference" }
        )
    } else {
        String::new()
    };
    let inverse = if o.sin_theta.abs() < rot::LOCK {
        "∞".to_string()
    } else {
        sig(1.0 / o.sin_theta.abs())
    };
    let t4: Vec<Vec<f64>> = o.transform.iter().map(|r| r.to_vec()).collect();
    let mut out = vec![
        Part::Para(format!("<b>At t = {} s</b>, the body's orientation four ways.", number(o.t, 4))),
        Part::Para(
            "<b>1. Rotation matrix</b> B: its columns are the body's axes x, y, z in space (drawn on the body). Nine \
             numbers, held to three by BᵀB = 1; turns compose by multiplying, and a vector's components go from the \
             body's axes to space's as v = B v<sub>b</sub>."
                .into(),
        ),
        Part::Equation(vec![words("B ="), b(matrix(&o.b, false))]),
        Part::Para(
            "<b>2. Euler's angles</b>, z-x-z: turn φ about Z, then θ about the line of nodes (where x has got to), then \
             ψ about the body's z, so B = R<sub>z</sub>(φ) R<sub>x</sub>(θ) R<sub>z</sub>(ψ)."
                .into(),
        ),
        Part::Para(format!("φ = {}°, θ = {}°, ψ = {}°.", sig(phi), sig(theta), sig(psi)).replace('-', "−") + &locked),
        Part::Para(format!(
            "Their rates from ω: φ̇ = (ω₁ sin ψ + ω₂ cos ψ)/sin θ = {}, θ̇ = {}, ψ̇ = ω₃ − φ̇ cos θ = {} rad/s; 1/sin θ = \
             {inverse}. Near θ = 0 or 180° φ̇ and ψ̇ grow without bound, whatever ω is.",
            rate_text(o.rates[0]),
            rate_text(o.rates[1]),
            rate_text(o.rates[2])
        )),
        Part::Para(
            "<b>3. Quaternion</b> q = (cos χ/2, sin χ/2 n̂): every orientation is one turn χ about one axis n̂. Four \
             numbers with |q| = 1; q̇ = ½ q ⊗ (0, ω) has no singular place, which is why the page steps it."
                .into(),
        ),
        Part::Equation(vec![words("q ="), b(column(&o.q)), words("n̂ ="), b(column(&o.axis))]),
        Part::Para(format!("A turn of χ = {}° about n̂.", sig(o.chi))),
        Part::Para(
            "<b>4. Homogeneous transform</b> T, 4 × 4: B with the shape's center's place in space as a fourth column, \
             so a point of the body p (from the shape's center, a 1 as its fourth component) is at T(p, 1) in space, \
             and a direction (0) only turns."
                .into(),
        ),
        Part::Equation(vec![words("T ="), b(crate::equations_snapshot::bracket(&t4, false))]),
    ];
    if let Some((p, carried)) = o.point {
        out.push(Part::Para(
            "The point mass, at p in the body, is at T(p, 1) in space (mm):".into(),
        ));
        out.push(Part::Equation(vec![
            words("T"),
            b(column(&p)),
            words("→"),
            b(column(&carried)),
        ]));
    }
    out
}

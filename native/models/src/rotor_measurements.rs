//! Measuring a running rotor: the *Rotor measurements* page's model, mirroring `core/rotor_measurements.py`.
//!
//! The rotor is the Rotor builder's (`rotor_builder`), run up through its criticals and coasted down. What's measured
//! is what a machine's instruments give, never the force:
//!
//! - **Sensors** (`Sensor`): at each bearing a pair of shaft-relative proximity probes, each reading the shaft's
//!   displacement toward it less the bearing housing's, at an angle and a distance from the bearing the reader sets
//!   (`PROBE_INBOARD` at first); on each pedestal a velocity transducer sideways (H) and one up (V). A probe at angle
//!   α (degrees from top dead center, + to the right) points along n = (sin α, cos α). Each sensor is one row over q
//!   (a probe's) or q' (a velocity's): `rows`, a probe between nodes read through the element's Hermite cubics.
//! - **What drives it** (`forcing`): the disks' unbalance, U Ω² turning with the shaft, a **bow** (`Bow`, pushing by
//!   the shaft's own stiffness, `bow_load`) and a **constant force** (`push_load`), each the same at every speed.
//! - **A single mode** (`one_mode`): a short stiff shaft with one thin disk on two identical bearings, tuned until
//!   its bounce mode has the f_n and ζ asked for.
//! - **What's wrong with the readings** (`Runout`): a surface out of round and a spot of other material, read as
//!   motion, the same at every speed.
//! - **Tracking**: the one-revolution DFT (`Revolutions`) and the constant-bandwidth filter (`BandFilter`), two
//!   equal first-order lags stepped exactly.
//! - `steady_vectors`, `compensate`, `integrate`, and `compatibility`: whether a rotor can be measured here.
//!
//! Golden-checked by `tests/rotor_measurements.rs` against `tests/golden/rotor_measurements_model.json`.

use std::f64::consts::PI;

use faer::{Mat, c64};

use crate::frame::STEEL;
use crate::rotor_builder::{Assembly, Bearing, RPM, Rotor, Section, TWO_PI, assemble, solid_disc};
use crate::rotor_builder_sweep::{Critical, N_BRANCHES, N_SPEEDS, steady_response, sweep, unbalance_load};

/// m: a probe's distance inboard of its bearing, at first.
pub const PROBE_INBOARD: f64 = 0.04;
/// A probe pair vertical and horizontal.
pub const XY: (f64, f64) = (0.0, 90.0);
/// 45°L and 45°R.
pub const DIAGONAL: (f64, f64) = (-45.0, 45.0);
/// A pedestal's transducers: sideways (H), up (V).
pub const VELOCITY_ANGLES: [f64; 2] = [90.0, 0.0];
/// Two equal lags' step reaches 98 % after this many τ: 1 - (1 + x)e^{-x} = 0.98.
pub const SETTLE_TAUS: f64 = 5.8335;
/// rad: an electrical runout spot's width on the surface (its standard deviation).
pub const SCRATCH_WIDTH: f64 = 0.08;
/// rpm.
pub const SLOW_ROLL_MAX: f64 = 300.0;
/// Of the first critical, at most.
pub const SLOW_ROLL_SHARE: f64 = 0.2;
/// A critical whose whirl ratio is below this is a backward mode an unbalance hardly drives.
pub const BACKWARD: f64 = -0.5;
/// m: a single mode's steady peak, its unbalance or its constant force sized for it.
pub const ONE_MODE_PEAK: f64 = 50e-6;

/// Stiff and light: its bending far above the bounce mode.
pub fn one_mode_shaft() -> Section {
    Section::new(0.4, 0.12, 0.10, STEEL, 4)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Shaft relative displacement, m.
    Probe,
    /// Pedestal absolute velocity, m/s.
    Velocity,
}

impl Kind {
    pub fn key(self) -> &'static str {
        match self {
            Kind::Probe => "probe",
            Kind::Velocity => "velocity",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sensor {
    pub kind: Kind,
    pub bearing: usize,
    /// Degrees from top dead center, + to the right.
    pub angle: f64,
    /// m along the shaft.
    pub z: f64,
}

impl Sensor {
    pub fn direction(&self) -> (f64, f64) {
        let a = self.angle.to_radians();
        (a.sin(), a.cos())
    }

    pub fn label(&self) -> String {
        if self.kind == Kind::Velocity {
            let side = if self.angle.abs() < 45.0 { "V" } else { "H" };
            return format!("Pedestal {} {side}", self.bearing + 1);
        }
        format!("Bearing {} {}", self.bearing + 1, angle_label(self.angle))
    }
}

/// Python's `{x:g}`: six significant figures, trailing zeros dropped.
fn g(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    let digits = 5 - x.abs().log10().floor() as i32;
    let s = format!("{:.*}", digits.max(0) as usize, x);
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').into()
    } else {
        s
    }
}

/// 0 → "0°", 45 → "45°R", -45 → "45°L", 90 → "90°R".
pub fn angle_label(angle: f64) -> String {
    let a = (angle + 180.0).rem_euclid(360.0) - 180.0;
    if a.abs() < 1e-9 {
        return "0°".into();
    }
    format!("{}°{}", g(a.abs()), if a > 0.0 { "R" } else { "L" })
}

/// A shaft bent into an arc between its outermost bearings: its sag at midspan (m), at an angle (rad) to the first
/// unbalanced disk's heavy spot (to the keyphasor mark if no disk is unbalanced).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bow {
    pub size: f64,
    pub angle: f64,
}

/// The surface the probes read, out of round once a turn (`size`, at `angle` from the keyphasor mark), with a spot
/// of other material there (`scratch`, read as the surface that far nearer the probe), the same at every bearing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Runout {
    pub size: f64,
    pub angle: f64,
    pub scratch: f64,
}

impl Runout {
    /// What a probe reads off the surface at body angle β (rad, from the mark).
    pub fn reading(&self, beta: f64) -> f64 {
        let d = (beta - self.angle + PI).rem_euclid(TWO_PI) - PI;
        self.size * d.cos() + self.scratch * (-0.5 * (d / SCRATCH_WIDTH).powi(2)).exp()
    }

    /// A probe's runout at shaft angle φ: it sees the surface at body angle (its own polar angle) - φ.
    pub fn at(&self, sensor: &Sensor, phi: f64) -> f64 {
        if sensor.kind != Kind::Probe {
            return 0.0;
        }
        self.reading((90.0 - sensor.angle).to_radians() - phi)
    }

    /// Its 1X vector at a probe: (1/π)∫ r e^{-iφ} dφ over a turn.
    pub fn vector(&self, sensor: &Sensor) -> c64 {
        if sensor.kind != Kind::Probe {
            return c64::new(0.0, 0.0);
        }
        let n = 2048;
        let mut sum = c64::new(0.0, 0.0);
        for k in 0..n {
            let phi = TWO_PI * k as f64 / n as f64;
            sum += c64::from_polar(self.at(sensor, phi), -phi);
        }
        sum * (2.0 / n as f64)
    }
}

// ------------------------------------------------------------------ the sensors

/// Where bearing `bearing`'s probes read the shaft: `distance` from it (m) toward the middle of the bearings' span
/// (of the shaft's, with one bearing), or away from it if negative (outboard), never past that middle nor off the
/// shaft.
pub fn probe_z(rotor: &Rotor, bearing: usize, distance: f64) -> f64 {
    let zs: Vec<f64> = rotor.bearings.iter().map(|b| b.z).collect();
    let middle = if zs.len() > 1 {
        let lo = zs.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = zs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    } else {
        0.5 * rotor.length()
    };
    let z = zs[bearing];
    let inward = if middle >= z { 1.0 } else { -1.0 };
    let step = inward
        * if middle != z && distance > 0.0 {
            distance.min((middle - z).abs())
        } else {
            distance
        };
    (z + step).max(0.0).min(rotor.length())
}

/// Every bearing's two probes (`angles[i]`, `DIAGONAL` where none is given), `distance` inboard of it (`probe_z`),
/// then every pedestal's H and V.
pub fn sensors(rotor: &Rotor, angles: &[(f64, f64)], distance: f64) -> Vec<Sensor> {
    let mut out = Vec::new();
    for i in 0..rotor.bearings.len() {
        let pair = angles.get(i).copied().unwrap_or(DIAGONAL);
        let z = probe_z(rotor, i, distance);
        for angle in [pair.0, pair.1] {
            out.push(Sensor {
                kind: Kind::Probe,
                bearing: i,
                angle,
                z,
            });
        }
    }
    for i in rotor.pedestals() {
        for angle in VELOCITY_ANGLES {
            out.push(Sensor {
                kind: Kind::Velocity,
                bearing: i,
                angle,
                z: rotor.bearings[i].z,
            });
        }
    }
    out
}

/// The row over q reading the shaft's displacement at z in one plane (0: x, 2: y), by the element's cubics.
fn hermite(rotor: &Rotor, nodes: &[f64], z: f64, plane: usize) -> Vec<f64> {
    let mut row = vec![0.0; rotor.n_dof()];
    if nodes.len() < 2 {
        row[plane] = 1.0;
        return row;
    }
    let after = nodes.iter().position(|n| *n >= z).unwrap_or(nodes.len()); // np.searchsorted, left
    let e = (after as i64 - 1).clamp(0, nodes.len() as i64 - 2) as usize;
    let l = nodes[e + 1] - nodes[e];
    let s = ((z - nodes[e]) / l).clamp(0.0, 1.0);
    let (a, b) = (4 * e + plane, 4 * e + 4 + plane);
    row[a] = 1.0 - 3.0 * s * s + 2.0 * s.powi(3);
    row[a + 1] = (s - 2.0 * s * s + s.powi(3)) * l;
    row[b] = 3.0 * s * s - 2.0 * s.powi(3);
    row[b + 1] = (-(s * s) + s.powi(3)) * l;
    row
}

/// C (len(chosen) rows of n_dof): a probe's row reads q, a velocity transducer's q'.
pub fn rows(rotor: &Rotor, chosen: &[Sensor]) -> Vec<Vec<f64>> {
    let nodes = rotor.nodes();
    chosen
        .iter()
        .map(|s| {
            let (nx, ny) = s.direction();
            let p = rotor.pedestal_dof(s.bearing);
            let mut row = vec![0.0; rotor.n_dof()];
            if s.kind == Kind::Probe {
                let (hx, hy) = (hermite(rotor, &nodes, s.z, 0), hermite(rotor, &nodes, s.z, 2));
                for (k, r) in row.iter_mut().enumerate() {
                    *r = nx * hx[k] + ny * hy[k];
                }
                if let Some(p) = p {
                    row[p] -= nx;
                    row[p + 1] -= ny;
                }
            } else {
                let p = p.expect("a velocity transducer sits on a pedestal");
                row[p] = nx;
                row[p + 1] = ny;
            }
            row
        })
        .collect()
}

// ------------------------------------------------------------------ what drives it

/// The first unbalanced disk's heavy spot (rad from the mark; 0 if none is).
pub fn heavy_spot(rotor: &Rotor) -> f64 {
    rotor
        .discs
        .iter()
        .find(|d| d.unbalance != 0.0)
        .map_or(0.0, |d| d.unbalance_angle)
}

/// b (n_dof): the bow at every node, x = Re(b e^{iφ}) (its displacement and slope in x, y = -i x), 0 on the
/// pedestals.
pub fn bow_shape(rotor: &Rotor, bow: Bow) -> Vec<c64> {
    let mut b = vec![c64::new(0.0, 0.0); rotor.n_dof()];
    if bow.size == 0.0 {
        return b;
    }
    let mut zs: Vec<f64> = rotor.bearings.iter().map(|x| x.z).collect();
    zs.sort_by(f64::total_cmp);
    let (lo, hi) = if zs.len() > 1 {
        (zs[0], zs[zs.len() - 1])
    } else {
        (0.0, rotor.length())
    };
    let (c, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
    let turn = c64::from_polar(1.0, heavy_spot(rotor) + bow.angle);
    let minus_i = c64::new(0.0, -1.0);
    for (k, z) in rotor.nodes().into_iter().enumerate() {
        let u = z.clamp(lo, hi);
        let mut w = bow.size * (1.0 - ((u - c) / half).powi(2));
        if z > hi {
            w += -2.0 * bow.size / half * (z - hi);
        }
        if z < lo {
            w += 2.0 * bow.size / half * (z - lo);
        }
        let slope = -2.0 * bow.size * (u - c) / (half * half);
        let i = 4 * k;
        b[i] = turn * w;
        b[i + 1] = turn * slope;
        b[i + 2] = minus_i * w * turn;
        b[i + 3] = minus_i * slope * turn;
    }
    b
}

/// K_s: the shaft's own stiffness, its elements' alone.
pub fn shaft_stiffness(assembly: &Assembly) -> Mat<f64> {
    let n = assembly.n();
    let mut k = Mat::<f64>::zeros(n, n);
    for p in assembly.parts.iter().filter(|p| p.owner.0 == "section") {
        for (a, i) in p.dofs.iter().enumerate() {
            for (b, j) in p.dofs.iter().enumerate() {
                k[(*i, *j)] += p.k[(a, b)];
            }
        }
    }
    k
}

/// B = K_s b (n_dof): the bowed shaft's push toward its bow, f = Re(B e^{iφ}).
pub fn bow_load(assembly: &Assembly, bow: Bow) -> Vec<c64> {
    let k = shaft_stiffness(assembly);
    let b = bow_shape(&assembly.rotor, bow);
    (0..k.nrows())
        .map(|i| (0..k.ncols()).map(|j| b[j] * k[(i, j)]).sum())
        .collect()
}

/// A constant force (N) turning with the shaft at the first disk, at its heavy spot's angle (n_dof), f = Re(B e^{iφ}):
/// the same at every speed, as a bow's load.
pub fn push_load(rotor: &Rotor, size: f64) -> Vec<c64> {
    let mut b = vec![c64::new(0.0, 0.0); rotor.n_dof()];
    if size == 0.0 || rotor.discs.is_empty() {
        return b;
    }
    let j = 4 * rotor.node_at(rotor.discs[0].z);
    let u = c64::from_polar(size, heavy_spot(rotor));
    b[j] += u;
    b[j + 2] += c64::new(0.0, -1.0) * u;
    b
}

/// (P, B): the loads turning with the shaft, F = Ω² P + B (B the bow's and a constant force's).
pub fn forcing(assembly: &Assembly, bow: Bow, push: f64) -> (Vec<c64>, Vec<c64>) {
    let p = unbalance_load(&assembly.rotor);
    let b = bow_load(assembly, bow)
        .into_iter()
        .zip(push_load(&assembly.rotor, push))
        .map(|(a, b)| a + b)
        .collect();
    (p, b)
}

/// Each sensor's steady 1X vector, [speed][sensor], a velocity's iΩ times its displacement's.
pub fn steady_vectors(assembly: &Assembly, chosen: &[Sensor], rpm: &[f64], bow: Bow, push: f64) -> Vec<Vec<c64>> {
    let (p, b) = forcing(assembly, bow, push);
    let q = steady_response(assembly, rpm, &p, Some(&b));
    let c = rows(&assembly.rotor, chosen);
    q.iter()
        .zip(rpm)
        .map(|(q, r)| {
            let w = r * RPM;
            c.iter()
                .zip(chosen)
                .map(|(row, s)| {
                    let v: c64 = row.iter().zip(q).map(|(c, q)| q * *c).sum();
                    if s.kind == Kind::Velocity {
                        c64::new(0.0, w) * v
                    } else {
                        v
                    }
                })
                .collect()
        })
        .collect()
}

// ------------------------------------------------------------------ the vectors

/// Slow-roll compensation: each 1X vector less the one measured at slow roll.
pub fn compensate(vectors: &[Vec<c64>], slow_roll: &[c64]) -> Vec<Vec<c64>> {
    vectors
        .iter()
        .map(|v| v.iter().zip(slow_roll).map(|(a, b)| a - b).collect())
        .collect()
}

/// A velocity's 1X vectors as a displacement's: V/(iΩ) (rows: the speeds; NaN at no speed).
pub fn integrate(vectors: &[Vec<c64>], rpm: &[f64]) -> Vec<Vec<c64>> {
    vectors
        .iter()
        .zip(rpm)
        .map(|(v, r)| {
            let w = r * RPM;
            let iw = c64::new(0.0, if w > 0.0 { w } else { f64::NAN });
            v.iter().map(|x| x / iw).collect()
        })
        .collect()
}

// ------------------------------------------------------------------ tracking

/// A revolution finished, or a filter's reading at a mark: (Ω rad/s, V per channel).
pub type Reading = (f64, Vec<c64>);

/// The 1X vector of every channel over each whole revolution, keyphasor mark to mark (φ = 2πk), fed in order: V =
/// (1/π)∫ s e^{-iφ} dφ by the trapezoids between samples, a sample interval that crosses a mark split there (the
/// signal interpolated). The revolution under way when it starts is skipped. Each revolution's speed is its mean over
/// the angle.
#[derive(Clone, Debug)]
pub struct Revolutions {
    pub channels: usize,
    /// (φ, Ω, s) of the last sample.
    last: Option<(f64, f64, Vec<f64>)>,
    turn: f64,
    whole: bool,
    sum: Vec<c64>,
    speed: f64,
}

impl Revolutions {
    pub fn new(channels: usize) -> Self {
        Self {
            channels,
            last: None,
            turn: 0.0,
            whole: false,
            sum: vec![c64::new(0.0, 0.0); channels],
            speed: 0.0,
        }
    }

    /// One interval's trapezoid, from (φ0, Ω0, s0) to (φ1, Ω1, s1), added to the revolution under way.
    fn add(&mut self, a: (f64, f64, &[f64]), b: (f64, f64, &[f64])) {
        let d = b.0 - a.0;
        let (ea, eb) = (c64::from_polar(1.0, -a.0), c64::from_polar(1.0, -b.0));
        for k in 0..self.channels {
            self.sum[k] += (ea * a.2[k] + eb * b.2[k]) * (0.5 * d);
        }
        self.speed += 0.5 * d * (a.1 + b.1);
    }

    /// Samples (φ, Ω, s per channel); the revolutions finished: (mean Ω rad/s, V per channel).
    pub fn feed(&mut self, phase: &[f64], omega: &[f64], s: &[Vec<f64>]) -> Vec<Reading> {
        let mut done = Vec::new();
        let mut start = 0;
        if self.last.is_none() {
            let Some(p0) = phase.first() else {
                return done;
            };
            self.last = Some((*p0, omega[0], s[0].clone()));
            self.turn = (p0 / TWO_PI).floor();
            self.whole = *p0 == TWO_PI * self.turn;
            start = 1;
        }
        let mut prev_turn = self.turn;
        for j in start..phase.len() {
            let (p0, w0, s0) = self.last.take().expect("set above");
            let (p1, w1, s1) = (phase[j], omega[j], &s[j]);
            let cur = (p1 / TWO_PI).floor();
            if cur > prev_turn {
                let mark = TWO_PI * cur;
                let f = (mark - p0) / (p1 - p0);
                let sb: Vec<f64> = s0.iter().zip(s1).map(|(a, b)| a + f * (b - a)).collect();
                let wb = w0 + f * (w1 - w0);
                self.add((p0, w0, &s0), (mark, wb, &sb));
                if self.whole {
                    done.push((self.speed / TWO_PI, self.sum.iter().map(|v| v / PI).collect()));
                }
                self.turn += 1.0;
                self.whole = true;
                self.sum = vec![c64::new(0.0, 0.0); self.channels];
                self.speed = 0.0;
                self.add((mark, wb, &sb), (p1, w1, s1));
            } else {
                self.add((p0, w0, &s0), (p1, w1, s1));
            }
            prev_turn = cur;
            self.last = Some((p1, w1, s1.clone()));
        }
        done
    }
}

/// The band filter's half-power bandwidth either side of 1X (Hz), for a settling time (s): two equal lags of τ =
/// settling / SETTLE_TAUS pass half the power at √(√2 − 1)/(2πτ).
pub fn band_width(settling: f64) -> f64 {
    (2f64.sqrt() - 1.0).sqrt() / (2.0 * PI * settling.max(1e-6) / SETTLE_TAUS)
}

/// A constant-bandwidth tracking filter on every channel: d = s e^{-iφ} through two equal first-order lags (τ =
/// settling / SETTLE_TAUS), each stepped exactly for d linear between samples; V = 2y, read at each keyphasor mark (y
/// interpolated there). `start` is where it has settled: the 1X vectors it's been reading, steadily at speed Ω and
/// now at angle φ.
#[derive(Clone, Debug)]
pub struct BandFilter {
    pub tau: f64,
    /// Each lag's output.
    y: [Vec<c64>; 2],
    /// (t, φ, Ω, d) of the last sample.
    last: Option<(f64, f64, f64, Vec<c64>)>,
}

impl BandFilter {
    pub fn new(settling: f64, start: &[c64], omega: f64, phase: f64) -> Self {
        let tau = settling.max(1e-6) / SETTLE_TAUS;
        let lag = c64::new(1.0, 0.0) / c64::new(1.0, -2.0 * omega * tau);
        let turn = c64::from_polar(1.0, -2.0 * phase);
        let image: Vec<c64> = start.iter().map(|v| v.conj() * turn * 0.5).collect();
        let first = start.iter().zip(&image).map(|(v, i)| v * 0.5 + i * lag).collect();
        let second = start.iter().zip(&image).map(|(v, i)| v * 0.5 + i * lag * lag).collect();
        Self {
            tau,
            y: [first, second],
            last: None,
        }
    }

    /// The -3 dB bandwidth (Hz): two lags' √(√2 - 1)/(2πτ).
    pub fn bandwidth(&self) -> f64 {
        (2f64.sqrt() - 1.0).sqrt() / (TWO_PI * self.tau)
    }

    /// Samples (t, φ, Ω, s per channel); the readings at the marks passed: (Ω rad/s, V per channel).
    pub fn feed(&mut self, t: &[f64], phase: &[f64], omega: &[f64], s: &[Vec<f64>]) -> Vec<Reading> {
        let mut done = Vec::new();
        let d = |j: usize| -> Vec<c64> {
            let e = c64::from_polar(1.0, -phase[j]);
            s[j].iter().map(|x| e * *x).collect()
        };
        let mut start = 0;
        if self.last.is_none() {
            if t.is_empty() {
                return done;
            }
            self.last = Some((t[0], phase[0], omega[0], d(0)));
            start = 1;
        }
        let mut run: Option<(f64, f64, f64)> = None; // (h, a, g) of the run of equal steps under way
        for j in start..t.len() {
            let (t0, p0, w0, d0) = self.last.take().expect("set above");
            let dj = d(j);
            let h = t[j] - t0;
            let (a, g) = match run {
                Some((hr, a, g)) if (h - hr).abs() <= 1e-9 * hr => (a, g),
                _ => {
                    let a = (-h / self.tau).exp();
                    let g = self.tau * (1.0 - a) / h;
                    run = Some((h, a, g));
                    (a, g)
                }
            };
            let y0 = self.y[1].clone();
            let mut u0 = d0;
            let mut u1 = dj.clone();
            for k in 0..2 {
                let next: Vec<c64> = (0..u1.len())
                    .map(|c| self.y[k][c] * a + u0[c] * (g - a) + u1[c] * (1.0 - g))
                    .collect();
                u0 = if k == 0 { self.y[0].clone() } else { u0 };
                self.y[k] = next.clone();
                u1 = next;
            }
            let y1 = &self.y[1];
            if (p0 / TWO_PI).floor() < (phase[j] / TWO_PI).floor() {
                let mark = TWO_PI * (phase[j] / TWO_PI).floor();
                let f = (mark - p0) / (phase[j] - p0);
                done.push((
                    w0 + f * (omega[j] - w0),
                    y0.iter().zip(y1).map(|(a, b)| (a + (b - a) * f) * 2.0).collect(),
                ));
            }
            self.last = Some((t[j], phase[j], omega[j], dj));
        }
        done
    }
}

// ------------------------------------------------------------------ can it be measured here?

/// Whether a rotor can be run up to `top` rpm and measured here: what stands in the way, the criticals the run passes
/// through that an unbalance drives, and the slow-roll speed.
#[derive(Clone, Debug, PartialEq)]
pub struct Compatibility {
    /// rpm.
    pub top: f64,
    /// The rotor can't be worked out (the check's words).
    pub error: Option<String>,
    /// It has a bearing for the probes.
    pub bearings: bool,
    pub criticals: Vec<Critical>,
    /// rpm where it turns unstable, below `top`.
    pub onset: Option<f64>,
    /// rpm.
    pub slow_roll: f64,
}

impl Compatibility {
    pub fn ok(&self) -> bool {
        self.error.is_none() && self.bearings && !self.criticals.is_empty() && self.onset.is_none()
    }
}

/// The slow-roll speed: SLOW_ROLL_MAX, or SLOW_ROLL_SHARE of the first critical if that's slower.
pub fn slow_roll_rpm(criticals: &[Critical]) -> f64 {
    let first = criticals.iter().map(|c| c.rpm).fold(f64::INFINITY, f64::min);
    SLOW_ROLL_MAX.min(SLOW_ROLL_SHARE * first)
}

/// Whether the rotor can be run up to `top_rpm` and measured: a bearing for the probes, a critical below the top
/// speed that an unbalance drives (not a backward mode, not critically damped), stable all the way.
pub fn compatibility(rotor: &Rotor, top_rpm: f64) -> Compatibility {
    let mut out = Compatibility {
        top: top_rpm,
        error: None,
        bearings: true,
        criticals: Vec::new(),
        onset: None,
        slow_roll: SLOW_ROLL_MAX,
    };
    if rotor.bearings.is_empty() {
        out.bearings = false;
        return out;
    }
    let sw = match assemble(rotor).and_then(|a| sweep(&a, top_rpm, N_SPEEDS, N_BRANCHES)) {
        Ok(sw) => sw,
        Err(e) => {
            out.error = Some(e.to_string());
            return out;
        }
    };
    out.criticals = sw
        .criticals
        .iter()
        .filter(|c| c.whirl > BACKWARD && !c.damped() && 0.0 < c.rpm && c.rpm < top_rpm)
        .copied()
        .collect();
    out.onset = sw.onset.filter(|o| *o < top_rpm);
    out.slow_roll = slow_roll_rpm(&sw.criticals);
    out
}

// ------------------------------------------------------------------ a single mode

/// The lowest mode at rest: its natural frequency (rad/s) and ζ.
fn bounce(assembly: &Assembly) -> (f64, f64) {
    let n = assembly.n();
    let minv = assembly.mass_inverse();
    let mk = minv * assembly.stiffness(0.0);
    let mc = minv * assembly.damping(0.0);
    let a = Mat::<f64>::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
        (true, true) => 0.0,
        (true, false) => f64::from(u8::from(j - n == i)),
        (false, true) => -mk[(i - n, j)],
        (false, false) => -mc[(i - n, j - n)],
    });
    let lam = a.eigenvalues().expect("the bounce mode's eigenvalues");
    let low = lam
        .into_iter()
        .filter(|l| l.im > 1e-6)
        .min_by(|a, b| a.norm().total_cmp(&b.norm()))
        .expect("an oscillating mode");
    (low.norm(), -low.re / low.norm())
}

/// A rotor with one mode an unbalance drives, its undamped natural frequency `rpm` and its damping `zeta`; its
/// unbalance sized for a `ONE_MODE_PEAK` steady peak, or none (`push_size`'s force drives it).
pub fn one_mode(rpm: f64, zeta: f64, unbalance: bool) -> Rotor {
    let sec = one_mode_shaft();
    let mut disc = solid_disc(sec.length / 2.0, STEEL, 0.3, 0.04, 0.0, "Steel disk Ø300 × 40 mm");
    let mass = disc.mass + sec.material.rho * sec.area() * sec.length;
    // |X| at resonance ≈ m e / (2ζ M); a library disk comes with an unbalance of its own
    disc.unbalance = if unbalance {
        ONE_MODE_PEAK * 2.0 * zeta * mass
    } else {
        0.0
    };
    let w = rpm * RPM;
    let (mut k, mut c) = (0.5 * mass * w * w, zeta * mass * w); // each bearing's, a rigid shaft's first guess
    let build = |k: f64, c: f64| Rotor {
        sections: vec![sec],
        discs: vec![disc.clone()],
        bearings: [0.0, sec.length]
            .into_iter()
            .map(|z| Bearing {
                z,
                kxx: k,
                kyy: k,
                cxx: c,
                cyy: c,
                ..Bearing::default()
            })
            .collect(),
        gravity: 0.0,
        ..Rotor::default()
    };
    for _ in 0..4 {
        // the shaft's own flexibility and mass: tune the bearings until the mode is as asked
        let (wn, z) = bounce(&assemble(&build(k, c)).expect("a single mode's rotor"));
        k *= (w / wn).powi(2);
        c *= if z > 0.0 { (zeta / z) * (w / wn) } else { 1.0 };
    }
    build(k, c)
}

/// The constant force (N) that gives a single mode (`one_mode`) a `ONE_MODE_PEAK` steady peak: F/(2ζ k).
pub fn push_size(rotor: &Rotor, zeta: f64) -> f64 {
    let k: f64 = rotor.bearings.iter().map(|b| b.kxx).sum();
    ONE_MODE_PEAK * 2.0 * zeta * k
}

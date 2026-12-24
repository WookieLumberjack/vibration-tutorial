//! The Duffing oscillator, `core/duffing.py`'s, which this mirrors: a mass on a spring that stiffens (or softens) as it
//! stretches, and may pulse: `m x'' + c x' + k (1 + μ cos φ) x + k₃ x³ = F cos φ + noise`, `φ' = Ω(t)`.
//!
//! - Harmonic balance on the first harmonic (`amplitudes`, `steady_phase`, `response_curve` traced by amplitude so
//!   the unstable middle is one curve with the rest, its folds refined by Brent); the linear spring's response.
//! - The pump's first tongue (`tongue_hz`, `parametric_amplitudes`, `parametric_phase`, `parametric_curve`) and the
//!   Ince–Strutt chart by Floquet (`floquet_growth`, RK4 over a pump period for every cell).
//! - The drive (`Drive`): held, or swept a leg at a time, its phase integrated; `plan` the steps' legs, phase
//!   advances and frequencies as `advance` would give them.
//! - `DuffingSimulator`: the linear part stepped exactly (first-order hold), the cubic's and the pump's forces as an
//!   input linear over the step, its end value by scalar Newton (`vib_kernels::newton`'s cubic law, the kernel the
//!   Python calls); each closed drive cycle's first and half harmonics over it and the one before. The pump's noise
//!   is drawn by `practice::Rng`, as the Python's `core/xoshiro.py` draws it.
//! - `measured_jump`, and the presets.
//!
//! Working on it: `tests/duffing.rs` checks each against the Python's (`tests/golden/duffing.json`).

use std::f64::consts::PI;

use vib_kernels::linalg::{Mat, RowsMut, expm_foh};
use vib_kernels::newton::{Law, NewtonSteps};

use crate::numeric::{brent, cubic_roots, searchsorted};
use crate::ode::rk4_step;
use crate::practice::Rng;
use crate::seismic::geomspace;

pub const TWO_PI: f64 = 2.0 * PI;
pub const MAX_STEP: f64 = 0.01; // s
pub const STEPS_PER_PERIOD: f64 = 64.0; // of the drive, or of the stiffest the spring gets
pub const MAX_STEPS_PER_ADVANCE: usize = 100_000;
pub const REACH: f64 = 1.5; // the step resolves the stiffness at this many times the largest amplitude in sight
pub const NEWTON_ITERATIONS: usize = 12;
pub const ESCAPED: f64 = 2.0; // a softening spring's mass this many times the escape amplitude out has run away
pub const RUNAWAY: f64 = 1e3; // m: past this a spring with nothing to stop it (pumped, linear) has grown without bound
pub const NOISE_SEED: u64 = 2; // the pump's noise

/// NumPy's sum of a contiguous run (pairwise, eight partial sums a block), so sums come out as the Python's do.
pub fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut s = -0.0;
        for v in a {
            s += v;
        }
        return s;
    }
    if n <= 128 {
        let mut r: [f64; 8] = std::array::from_fn(|j| a[j]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            s += a[i];
            i += 1;
        }
        return s;
    }
    let mut half = n / 2;
    half -= half % 8;
    np_sum(&a[..half]) + np_sum(&a[half..])
}

/// NumPy's sign: 0 at 0, NaN at NaN.
fn sign(v: f64) -> f64 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else if v == 0.0 {
        0.0
    } else {
        f64::NAN
    }
}

/// `np.linspace(lo, hi, n)`.
pub fn linspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![lo];
    }
    let step = (hi - lo) / (n - 1) as f64;
    (0..n)
        .map(|i| if i == n - 1 { hi } else { i as f64 * step + lo })
        .collect()
}

/// The oscillator and the drive's amplitude: SI throughout (kg, N/m, N·s/m, N/m³, N).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Duffing {
    pub mass: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub cubic: f64, // k₃: > 0 hardening, < 0 softening
    pub force: f64, // the drive's amplitude F
    pub pump: f64,  // μ: the linear stiffness is k (1 + μ cos φ)
    pub noise: f64, // N rms, a random force at each step
}

impl Default for Duffing {
    fn default() -> Self {
        Self {
            mass: 1.0,
            stiffness: 400.0,
            damping: 1.0,
            cubic: 1e5,
            force: 2.0,
            pump: 0.0,
            noise: 0.0,
        }
    }
}

impl Duffing {
    /// The small-amplitude natural frequency (Hz), √(k/m)/2π.
    pub fn natural_hz(&self) -> f64 {
        (self.stiffness / self.mass).sqrt() / TWO_PI
    }

    /// The damping ratio c/(2√(km)) (inf with no linear spring).
    pub fn zeta(&self) -> f64 {
        if self.stiffness > 0.0 {
            self.damping / (2.0 * (self.stiffness * self.mass).sqrt())
        } else {
            f64::INFINITY
        }
    }

    /// A softening spring's escape amplitude (m), its potential's hilltop; inf for a hardening one.
    pub fn escape(&self) -> f64 {
        if self.cubic < 0.0 {
            (self.stiffness / -self.cubic).sqrt()
        } else {
            f64::INFINITY
        }
    }

    /// The spring's force k x + k₃ x³ (N).
    pub fn restoring(&self, x: f64) -> f64 {
        self.stiffness * x + self.cubic * x.powi(3)
    }

    /// The spring's energy k x²/2 + k₃ x⁴/4 (J).
    pub fn potential(&self, x: f64) -> f64 {
        0.5 * self.stiffness * x.powi(2) + 0.25 * self.cubic * x.powi(4)
    }

    /// The spring's stiffness to the first harmonic at amplitude a: k + (3/4) k₃ a² (N/m).
    pub fn kappa(&self, a: f64) -> f64 {
        self.stiffness + 0.75 * self.cubic * (a * a)
    }

    /// The free oscillation's frequency at amplitude a (Hz), by harmonic balance; NaN past κ = 0.
    pub fn backbone_hz(&self, a: f64) -> f64 {
        let kap = self.kappa(a);
        if kap >= 0.0 {
            (kap.max(0.0) / self.mass).sqrt() / TWO_PI
        } else {
            f64::NAN
        }
    }

    /// The amplitude (m) a free oscillation with this much energy (J) swings to (inf past a hilltop).
    pub fn amplitude_of(&self, energy: f64) -> f64 {
        let (k, k3) = (self.stiffness, self.cubic);
        if energy <= 0.0 {
            return 0.0;
        }
        if k3 == 0.0 {
            return if k > 0.0 {
                (2.0 * energy / k).sqrt()
            } else {
                f64::INFINITY
            };
        }
        let disc = 0.25 * k * k + k3 * energy;
        if disc < 0.0 {
            return f64::INFINITY; // over the softening spring's hilltop
        }
        let s = (-0.5 * k + disc.sqrt()) / (0.5 * k3);
        if s >= 0.0 { s.sqrt() } else { f64::INFINITY }
    }
}

// ------------------------------------------------------------------ harmonic balance

/// G(s) − F² and dG/ds at frequency ω (rad/s), s = a².
fn g_terms(osc: &Duffing, omega: f64, s: f64) -> (f64, f64) {
    let alpha = osc.kappa(s.sqrt()) - osc.mass * omega.powi(2);
    let damp = (osc.damping * omega).powi(2);
    (
        s * (alpha.powi(2) + damp) - osc.force.powi(2),
        alpha.powi(2) + damp + 1.5 * osc.cubic * s * alpha,
    )
}

/// The real roots of a polynomial up to a cubic (`np.roots`), filtered as the Python filters them: those whose
/// imaginary part is within `rel` of the largest root's size and whose real part is positive, sorted.
fn positive_roots(c: [f64; 4], rel: f64) -> Vec<f64> {
    let roots = cubic_roots(c[0], c[1], c[2], c[3]);
    let biggest = roots.iter().map(|(r, i)| r.hypot(*i)).fold(0.0, f64::max);
    let mut s: Vec<f64> = roots
        .iter()
        .filter(|(r, i)| i.abs() <= rel * biggest && *r > 0.0)
        .map(|(r, _)| *r)
        .collect();
    s.sort_by(f64::total_cmp);
    s
}

/// The steady amplitudes (m) at one frequency, smallest first, and whether each is stable: the real positive
/// roots of G(a²) = F², below a softening spring's escape amplitude.
pub fn amplitudes(osc: &Duffing, freq_hz: f64) -> (Vec<f64>, Vec<bool>) {
    let w = TWO_PI * freq_hz;
    let alpha = osc.stiffness - osc.mass * w * w;
    let beta = 0.75 * osc.cubic;
    let lin = alpha * alpha + (osc.damping * w).powi(2);
    if osc.force == 0.0 {
        return (vec![0.0], vec![true]);
    }
    let s: Vec<f64> = if beta == 0.0 {
        if lin > 0.0 {
            vec![osc.force.powi(2) / lin]
        } else {
            vec![]
        }
    } else {
        positive_roots([beta * beta, 2.0 * alpha * beta, lin, -(osc.force.powi(2))], 1e-9)
    };
    let a: Vec<f64> = s.iter().map(|s| s.sqrt()).filter(|a| *a < osc.escape()).collect();
    let stable = a.iter().map(|a| g_terms(osc, w, a * a).1 > 0.0).collect();
    (a, stable)
}

/// The lag θ (rad) of the steady response x = a cos(φ − θ) of amplitude a at freq_hz.
pub fn steady_phase(osc: &Duffing, freq_hz: f64, a: f64) -> f64 {
    let w = TWO_PI * freq_hz;
    (osc.damping * w * a).atan2((osc.kappa(a) - osc.mass * w * w) * a)
}

/// Where a stable branch ends: the response jumps from `amplitude` to `lands_at` (m) at freq_hz.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fold {
    pub freq_hz: f64,
    pub amplitude: f64,
    pub lands_at: f64,
}

impl Fold {
    pub fn down(&self) -> bool {
        self.lands_at < self.amplitude
    }
}

/// A piece of a response curve, all stable or all unstable: (Hz, m); neighbors share an end point.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub freq_hz: Vec<f64>,
    pub amplitude: Vec<f64>,
    pub stable: bool,
}

/// The harmonic-balance response: pieces of the curve and its folds.
#[derive(Clone, Debug, PartialEq)]
pub struct ResponseCurve {
    pub pieces: Vec<Piece>,
    pub folds: Vec<Fold>,
    pub tip: f64, // the largest amplitude on the curve (m); inf if it runs off (no damping)
}

impl ResponseCurve {
    fn empty() -> Self {
        Self {
            pieces: vec![],
            folds: vec![],
            tip: 0.0,
        }
    }

    /// The largest amplitude drawn (m).
    pub fn peak(&self) -> f64 {
        self.pieces
            .iter()
            .filter(|p| !p.amplitude.is_empty())
            .map(|p| {
                p.amplitude
                    .iter()
                    .copied()
                    .filter(|v| !v.is_nan())
                    .fold(f64::NAN, f64::max)
            })
            .fold(0.0, f64::max)
    }

    /// The frequencies (Hz) between which two stable amplitudes coexist, if any.
    pub fn band(&self) -> Option<(f64, f64)> {
        if self.folds.len() < 2 {
            return None;
        }
        let mut f: Vec<f64> = self.folds.iter().map(|f| f.freq_hz).collect();
        f.sort_by(f64::total_cmp);
        Some((f[0], f[f.len() - 1]))
    }
}

/// The first sign change of `fun` along the grid `xs`, refined; None if it has none.
fn first_root(fun: impl Fn(f64) -> f64, xs: &[f64]) -> Option<f64> {
    let values: Vec<f64> = xs.iter().map(|x| fun(*x)).collect();
    let i = (0..xs.len().saturating_sub(1)).find(|&i| sign(values[i]) * sign(values[i + 1]) <= 0.0)?;
    if values[i] == 0.0 {
        return Some(xs[i]);
    }
    Some(brent(&fun, xs[i], xs[i + 1], 1e-14 * xs[i + 1], 1e-12))
}

/// The steady response from 0 to about freq_max_hz, by harmonic balance: for each amplitude a,
/// m²W² + (c² − 2mκ)W + κ² − F²/a² = 0 in W = Ω², its two roots meeting at the tip (the discriminant's first
/// zero), where the curve turns back.
pub fn response_curve(osc: &Duffing, freq_max_hz: f64, points: usize) -> ResponseCurve {
    let (m, c, f) = (osc.mass, osc.damping, osc.force);
    if f <= 0.0 {
        return ResponseCurve::empty();
    }
    let w_max = TWO_PI * freq_max_hz.max(osc.natural_hz()).max(1e-6);
    let disc = |a: f64| c.powi(4) - 4.0 * m * osc.kappa(a) * c.powi(2) + 4.0 * m * m * f * f / (a * a);
    let a_min = f / (m * (1.5 * w_max).powi(2) + osc.stiffness + osc.cubic.abs() * 1e-30) * 0.5;
    let mut a_cap = if osc.cubic < 0.0 {
        0.999 * osc.escape()
    } else if osc.cubic > 0.0 {
        // where the backbone passes 3 times the range
        ((m * (3.0 * w_max).powi(2) - osc.stiffness).max(0.0) / (0.75 * osc.cubic)).sqrt()
    } else if osc.stiffness > 0.0 {
        50.0 * f / osc.stiffness
    } else {
        50.0 * f / (m * w_max.powi(2))
    };
    a_cap = a_cap.max(4.0 * a_min);
    let grid = geomspace(a_min, a_cap, 4 * points);
    let tip = first_root(disc, &grid);
    let a_end = tip.unwrap_or(a_cap);
    let mut a = geomspace(a_min, a_end, points);
    if tip.is_some() {
        // crowd the points toward the tip, where the branches turn
        a.extend(
            geomspace(1e-7, 1.0 - a_min / a_end, points / 2)
                .iter()
                .map(|g| a_end * (1.0 - g)),
        );
        a.sort_by(f64::total_cmp);
        a.dedup();
        let n = a.len();
        a[n - 1] = a_end;
    }
    let mut w2_plus = Vec::with_capacity(a.len());
    let mut w2_minus = Vec::with_capacity(a.len());
    for &ai in &a {
        let kap = osc.kappa(ai);
        let b = c * c - 2.0 * m * kap;
        let d = disc(ai).max(0.0);
        w2_plus.push((-b + d.sqrt()) / (2.0 * m * m));
        w2_minus.push((-b - d.sqrt()) / (2.0 * m * m));
    }
    let mut branches: Vec<(Vec<f64>, Vec<f64>)> = vec![];
    let left: Vec<usize> = (0..a.len()).filter(|&i| w2_minus[i] > 0.0).collect();
    if !left.is_empty() {
        // Ω rising from 0, where κ(a) a = F, to the tip
        let mut w_left: Vec<f64> = left.iter().map(|&i| w2_minus[i].sqrt()).collect();
        let mut a_left: Vec<f64> = left.iter().map(|&i| a[i]).collect();
        if let Some(a_static) = first_root(|y| osc.kappa(y) * y - f, &a)
            && a_static < a_left[0]
        {
            w_left.insert(0, 0.0);
            a_left.insert(0, a_static);
        }
        branches.push((w_left, a_left));
    }
    let right: Vec<usize> = (0..a.len()).filter(|&i| w2_plus[i] > 0.0).rev().collect();
    let w_right: Vec<f64> = right.iter().map(|&i| w2_plus[i].sqrt()).collect();
    let a_right: Vec<f64> = right.iter().map(|&i| a[i]).collect();
    if tip.is_some() && !branches.is_empty() {
        // one curve: up the left branch, over the tip, down the right
        let (mut w, mut aa) = branches.remove(0);
        w.extend(w_right);
        aa.extend(a_right);
        branches = vec![(w, aa)];
    } else {
        branches.push((w_right, a_right));
    }

    let mut pieces = vec![];
    let mut folds = vec![];
    for (w, aa) in &branches {
        if w.len() < 2 {
            continue;
        }
        let stable: Vec<bool> = w.iter().zip(aa).map(|(w, a)| g_terms(osc, *w, a * a).1 > 0.0).collect();
        let cuts: Vec<usize> = (1..w.len()).filter(|&i| stable[i] != stable[i - 1]).collect();
        let starts: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).collect();
        let ends: Vec<usize> = cuts.iter().copied().chain(std::iter::once(w.len())).collect();
        for (&s0, &s1) in starts.iter().zip(&ends) {
            let lo = s0.saturating_sub(1); // share the end point with the piece before, so the line is unbroken
            pieces.push(Piece {
                freq_hz: w[lo..s1].iter().map(|w| w / TWO_PI).collect(),
                amplitude: aa[lo..s1].to_vec(),
                stable: stable[s0],
            });
        }
        for &i in &cuts {
            let (f_fold, a_fold) = fold_point(osc, w[i - 1], aa[i - 1], w[i], aa[i]);
            let (others, _) = amplitudes(osc, f_fold); // the fold's double root, and the branch it jumps to
            if !others.is_empty() {
                let mut far = others[0];
                for o in &others {
                    if (o - a_fold).abs() > (far - a_fold).abs() {
                        far = *o;
                    }
                }
                folds.push(Fold {
                    freq_hz: f_fold,
                    amplitude: a_fold,
                    lands_at: far,
                });
            }
        }
    }
    ResponseCurve {
        pieces,
        folds,
        tip: tip.unwrap_or(f64::INFINITY),
    }
}

/// The fold between two neighboring points of the curve, where dG/ds = 0: (Hz, m), found along the amplitude
/// between them, each amplitude's frequency the root of the quadratic in Ω² nearer the line between the points.
fn fold_point(osc: &Duffing, w0: f64, a0: f64, w1: f64, a1: f64) -> (f64, f64) {
    let (m, c, f) = (osc.mass, osc.damping, osc.force);
    let point = |a: f64| -> f64 {
        let kap = osc.kappa(a);
        let b = c * c - 2.0 * m * kap;
        let d = (b * b - 4.0 * m * m * (kap * kap - f * f / (a * a))).max(0.0).sqrt();
        let roots = [
            ((-b + d) / (2.0 * m * m)).max(0.0).sqrt(),
            ((-b - d) / (2.0 * m * m)).max(0.0).sqrt(),
        ];
        let guess = if a1 != a0 {
            w0 + (a - a0) / (a1 - a0) * (w1 - w0)
        } else {
            w0
        };
        if (roots[1] - guess).abs() < (roots[0] - guess).abs() {
            roots[1]
        } else {
            roots[0]
        }
    };
    let slope = |a: f64| g_terms(osc, point(a), a * a).1;
    if a0 == a1 || slope(a0) * slope(a1) > 0.0 {
        return (0.5 * (w0 + w1) / TWO_PI, 0.5 * (a0 + a1));
    }
    let a = brent(slope, a0, a1, 1e-15, 1e-13);
    (point(a) / TWO_PI, a)
}

/// The amplitude (m) the spring would give without its cubic term: F/|k − mΩ² + icΩ|.
pub fn linear_response(osc: &Duffing, freq_hz: &[f64]) -> Vec<f64> {
    freq_hz
        .iter()
        .map(|f| {
            let w = TWO_PI * f;
            osc.force / (osc.stiffness - osc.mass * w * w).hypot(osc.damping * w)
        })
        .collect()
}

// ------------------------------------------------------------------ parametric excitation

/// A gap's describing function: the stiffness the first harmonic sees from a spring k behind a clearance `gap`
/// either way, at swing `amplitude` (0 while it never closes).
pub fn gap_stiffness(k: f64, gap: f64, amplitude: f64) -> f64 {
    if amplitude > gap {
        let r = gap / amplitude;
        k * (1.0 - (2.0 / PI) * (r.asin() + r * (1.0 - r * r).sqrt()))
    } else {
        0.0
    }
}

/// The first tongue's edges (Hz) at the pump's depth: where rest turns unstable, if it does.
pub fn tongue_hz(osc: &Duffing) -> Option<(f64, f64)> {
    let (m, c, k, mu) = (osc.mass, osc.damping, osc.stiffness, osc.pump);
    let w2 = positive_roots(
        [
            0.0,
            m * m / 16.0,
            c * c / 4.0 - m * k / 2.0,
            k * k * (1.0 - mu * mu / 4.0),
        ],
        1e-12,
    );
    if mu <= 0.0 || w2.len() < 2 {
        return None;
    }
    Some((w2[0].sqrt() / TWO_PI, w2[1].sqrt() / TWO_PI))
}

/// The steady half-harmonic amplitudes (m) under the pump alone, smallest (rest) first, and their stability.
pub fn parametric_amplitudes(osc: &Duffing, freq_hz: f64) -> (Vec<f64>, Vec<bool>) {
    let (m, c, k, k3, mu) = (osc.mass, osc.damping, osc.stiffness, osc.cubic, osc.pump);
    let w = TWO_PI * freq_hz;
    let detune = k - m * w * w / 4.0;
    let (pumped, damped) = ((mu * k / 2.0).powi(2), (c * w / 2.0).powi(2));
    let mut out = vec![(0.0, detune * detune + damped > pumped)];
    if k3 != 0.0 && pumped > damped {
        let d = (pumped - damped).sqrt();
        for sign in [1.0, -1.0] {
            let sq = (m * w * w / 4.0 + sign * d - k) / (0.75 * k3);
            if sq > 0.0 && sq.sqrt() < osc.escape() {
                out.push((sq.sqrt(), sign * k3 > 0.0));
            }
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0)); // stable, as `np.argsort`'s quicksort is on three
    (out.iter().map(|o| o.0).collect(), out.iter().map(|o| o.1).collect())
}

/// The lag θ (rad) of the steady half-harmonic swing x = a cos(φ/2 − θ) of amplitude a.
pub fn parametric_phase(osc: &Duffing, freq_hz: f64, a: f64) -> f64 {
    let w = TWO_PI * freq_hz;
    let half_pump = osc.pump * osc.stiffness / 2.0;
    if half_pump != 0.0 {
        0.5 * (-osc.damping * w / 2.0).atan2(-(osc.kappa(a) - osc.mass * w * w / 4.0))
    } else {
        0.0
    }
}

/// The half-harmonic response under the pump, 0 to freq_max_hz: rest (stable outside the tongue), the two
/// swinging branches, and the jumps up from rest at a tongue edge and down to rest where the branches meet.
pub fn parametric_curve(osc: &Duffing, freq_max_hz: f64, points: usize) -> ResponseCurve {
    if osc.pump <= 0.0 {
        return ResponseCurve::empty();
    }
    let (m, c, k, k3, mu) = (osc.mass, osc.damping, osc.stiffness, osc.cubic, osc.pump);
    let f = linspace(0.0, freq_max_hz, points);
    let w: Vec<f64> = f.iter().map(|f| TWO_PI * f).collect();
    let pumped = (mu * k / 2.0).powi(2);
    let damped: Vec<f64> = w.iter().map(|w| (c * w / 2.0).powi(2)).collect();
    let inside: Vec<bool> = (0..f.len())
        .map(|i| (k - m * w[i] * w[i] / 4.0).powi(2) + damped[i] < pumped)
        .collect();
    let mut pieces = vec![];
    let cuts: Vec<usize> = (1..f.len()).filter(|&i| inside[i] != inside[i - 1]).collect();
    let starts: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).collect();
    let ends: Vec<usize> = cuts.iter().copied().chain(std::iter::once(f.len())).collect();
    for (&s0, &s1) in starts.iter().zip(&ends) {
        let lo = s0.saturating_sub(1);
        pieces.push(Piece {
            freq_hz: f[lo..s1].to_vec(),
            amplitude: vec![0.0; s1 - lo],
            stable: !inside[s0],
        });
    }
    let mut folds = vec![];
    let mut tip = 0.0;
    if k3 != 0.0 {
        let d: Vec<f64> = damped
            .iter()
            .map(|dm| if pumped > *dm { (pumped - dm).sqrt() } else { f64::NAN })
            .collect();
        for sign in [1.0, -1.0] {
            let a: Vec<f64> = (0..f.len())
                .map(|i| {
                    let sq = (m * w[i] * w[i] / 4.0 + sign * d[i] - k) / (0.75 * k3);
                    let a = if sq > 0.0 { sq.abs().sqrt() } else { f64::NAN };
                    if a < osc.escape() { a } else { f64::NAN }
                })
                .collect();
            if a.iter().any(|v| v.is_finite()) {
                if sign * k3 > 0.0 {
                    tip = a
                        .iter()
                        .copied()
                        .filter(|v| !v.is_nan())
                        .fold(f64::NEG_INFINITY, f64::max);
                }
                pieces.push(Piece {
                    freq_hz: f.clone(),
                    amplitude: a,
                    stable: sign * k3 > 0.0,
                });
            }
        }
        if let Some((lo, hi)) = tongue_hz(osc) {
            for fe in [lo, hi] {
                let (amps, stable) = parametric_amplitudes(osc, fe);
                let swinging = amps
                    .iter()
                    .zip(&stable)
                    .filter(|(a, s)| **s && **a > 0.0)
                    .map(|(a, _)| *a)
                    .fold(f64::NAN, f64::max);
                if swinging > 1e-6 * f64::max(tip, 1e-300) {
                    folds.push(Fold {
                        freq_hz: fe,
                        amplitude: 0.0,
                        lands_at: swinging,
                    });
                }
            }
        }
        if c > 0.0 {
            let fm = mu * k / c / TWO_PI; // the branches meet
            let (amps, stable) = parametric_amplitudes(osc, fm * (1.0 - 1e-9));
            if fm <= freq_max_hz && amps.len() > 1 && stable[0] {
                let rest = &amps[1..];
                folds.push(Fold {
                    freq_hz: fm,
                    amplitude: rest.iter().sum::<f64>() / rest.len() as f64,
                    lands_at: 0.0,
                });
            }
        }
    }
    ResponseCurve { pieces, folds, tip }
}

/// The pumped linear spring's growth rate over ω_n, a row a depth and a column a ratio: > 0 inside a tongue.
/// x'' + (2ζ/r) x' + (1 + μ cos τ) x/r² = 0 in τ = Ωt, r = Ω/ω_n: the monodromy matrix over one pump period by
/// RK4, its multipliers' product exp(−4πζ/r) (Liouville), its largest |λ| giving σ/ω_n = r ln|λ|/2π.
pub fn floquet_growth(zeta: f64, ratios: &[f64], depths: &[f64], steps: usize) -> Vec<Vec<f64>> {
    let h = TWO_PI / steps as f64;
    depths
        .iter()
        .map(|&mu| {
            ratios
                .iter()
                .map(|&r| {
                    let damp = 2.0 * zeta / r;
                    let inv_r2 = 1.0 / r.powi(2);
                    let rates = |y: &[f64; 3]| [y[1], -damp * y[1] - (1.0 + mu * y[2].cos()) * inv_r2 * y[0], 1.0];
                    let run = |mut y: [f64; 3]| {
                        for _ in 0..steps {
                            y = rk4_step(rates, &y, h);
                        }
                        y
                    };
                    let from_x = run([1.0, 0.0, 0.0]);
                    let from_v = run([0.0, 1.0, 0.0]);
                    let trace = from_x[0] + from_v[1];
                    let det = (-2.0 * TWO_PI * zeta / r).exp();
                    let q = trace * trace - 4.0 * det;
                    let biggest = if q >= 0.0 {
                        (trace + q.sqrt()).abs().max((trace - q.sqrt()).abs()) / 2.0
                    } else {
                        trace.hypot((-q).sqrt()) / 2.0
                    };
                    r * biggest.ln() / TWO_PI
                })
                .collect()
        })
        .collect()
}

// ------------------------------------------------------------------ drive

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sweep {
    Hold,
    Up,
    Down,
    UpDown,
    DownUp,
}

impl Sweep {
    pub const ALL: [Sweep; 5] = [Sweep::Hold, Sweep::Up, Sweep::Down, Sweep::UpDown, Sweep::DownUp];

    /// Its name, the Python's value.
    pub fn text(self) -> &'static str {
        match self {
            Sweep::Hold => "Hold the frequency",
            Sweep::Up => "Sweep up",
            Sweep::Down => "Sweep down",
            Sweep::UpDown => "Sweep up, then down",
            Sweep::DownUp => "Sweep down, then up",
        }
    }

    pub fn from_text(text: &str) -> Option<Sweep> {
        Sweep::ALL.into_iter().find(|s| s.text() == text)
    }
}

/// A leg of a sweep, or the frequency held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leg {
    Up,
    Down,
    Hold,
}

impl Leg {
    pub fn text(self) -> &'static str {
        match self {
            Leg::Up => "up",
            Leg::Down => "down",
            Leg::Hold => "hold",
        }
    }
}

/// The drive's frequency, held or swept linearly between two frequencies, and its phase φ (integrated at the middle
/// of each step's frequency, so the frequency can change without a jump in the force). A sweep's legs each take
/// `sweep_time`; when the last ends the drive holds the frequency it ended at.
#[derive(Clone, Debug, PartialEq)]
pub struct Drive {
    pub freq_hz: f64, // held, or where the sweep is now
    pub start_hz: f64,
    pub end_hz: f64,
    pub sweep_time: f64, // s per leg
    pub mode: Sweep,
    pub phase: f64,
    pub elapsed: f64,   // s into the current leg
    pub legs: Vec<Leg>, // still to run, the current first
}

impl Default for Drive {
    fn default() -> Self {
        Self {
            freq_hz: 3.0,
            start_hz: 2.0,
            end_hz: 6.0,
            sweep_time: 100.0,
            mode: Sweep::Hold,
            phase: 0.0,
            elapsed: 0.0,
            legs: vec![],
        }
    }
}

impl Drive {
    pub fn held(freq_hz: f64) -> Self {
        Self {
            freq_hz,
            ..Self::default()
        }
    }

    /// Start a sweep (from its first leg's start) or hold the frequency where it is.
    pub fn start(&mut self, mode: Sweep) {
        self.mode = mode;
        self.elapsed = 0.0;
        self.legs = match mode {
            Sweep::Hold => vec![],
            Sweep::Up => vec![Leg::Up],
            Sweep::Down => vec![Leg::Down],
            Sweep::UpDown => vec![Leg::Up, Leg::Down],
            Sweep::DownUp => vec![Leg::Down, Leg::Up],
        };
        if let Some(first) = self.legs.first() {
            self.freq_hz = if *first == Leg::Up { self.start_hz } else { self.end_hz };
        }
    }

    /// The leg now: up, down, or hold.
    pub fn leg(&self) -> Leg {
        self.legs.first().copied().unwrap_or(Leg::Hold)
    }

    /// The highest frequency the drive reaches from here.
    pub fn max_hz(&self) -> f64 {
        if self.legs.is_empty() {
            self.freq_hz
        } else {
            self.freq_hz.max(self.start_hz).max(self.end_hz)
        }
    }

    /// The frequency (Hz) `elapsed` s into the current leg (the held one if none).
    pub fn frequency_at(&self, elapsed: f64) -> f64 {
        let Some(leg) = self.legs.first() else {
            return self.freq_hz;
        };
        let mut frac = (elapsed / self.sweep_time).clamp(0.0, 1.0);
        if *leg == Leg::Down {
            frac = 1.0 - frac;
        }
        self.start_hz + (self.end_hz - self.start_hz) * frac
    }

    /// Move on by dt; the phase's advance over it (rad).
    pub fn advance(&mut self, dt: f64) -> f64 {
        let dphi;
        if self.legs.is_empty() {
            dphi = TWO_PI * self.freq_hz * dt;
        } else {
            dphi = TWO_PI * self.frequency_at(self.elapsed + 0.5 * dt) * dt;
            self.elapsed += dt;
            self.freq_hz = self.frequency_at(self.elapsed);
            if self.elapsed >= self.sweep_time - 1e-12 {
                self.legs.remove(0);
                self.elapsed = 0.0;
                if self.legs.is_empty() {
                    self.mode = Sweep::Hold;
                }
            }
        }
        self.phase += dphi;
        dphi
    }

    /// `advance` `steps` times, a leg at a time: each step's leg, phase advance and frequency at its end.
    pub fn plan(&mut self, dt: f64, steps: usize) -> (Vec<Leg>, Vec<f64>, Vec<f64>) {
        let mut legs = Vec::with_capacity(steps);
        let (mut dphi, mut freqs) = (vec![0.0; steps], vec![0.0; steps]);
        let mut k = 0;
        while k < steps {
            let Some(&leg) = self.legs.first() else {
                legs.extend(std::iter::repeat_n(Leg::Hold, steps - k));
                for i in k..steps {
                    dphi[i] = TWO_PI * self.freq_hz * dt;
                    freqs[i] = self.freq_hz;
                }
                break;
            };
            let mut n = steps - k;
            // the elapsed time before each step, and after the last
            let mut elapsed = Vec::with_capacity(n + 1);
            let mut e = self.elapsed;
            elapsed.push(e);
            for _ in 0..n {
                e += dt;
                elapsed.push(e);
            }
            let end = (0..n).find(|&i| elapsed[i + 1] >= self.sweep_time - 1e-12);
            if let Some(i) = end {
                n = i + 1;
            }
            for i in 0..n {
                dphi[k + i] = TWO_PI * self.frequency_at(elapsed[i] + 0.5 * dt) * dt;
                freqs[k + i] = self.frequency_at(elapsed[i + 1]);
            }
            legs.extend(std::iter::repeat_n(leg, n));
            self.phase += np_sum(&dphi[k..k + n]);
            self.elapsed = elapsed[n];
            self.freq_hz = freqs[k + n - 1];
            if end.is_some() {
                self.legs.remove(0);
                self.elapsed = 0.0;
                if self.legs.is_empty() {
                    self.mode = Sweep::Hold;
                }
            }
            k += n;
        }
        (legs, dphi, freqs)
    }
}

// ------------------------------------------------------------------ simulation

/// One cycle of the drive: the response's first harmonic over it, and the state where it began.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cycle {
    pub t: f64,         // s, the cycle's end
    pub freq_hz: f64,   // 1 / its length
    pub amplitude: f64, // m, of x's first harmonic over this cycle and the one before
    pub lag: f64,       // rad, behind the force
    pub leg: Leg,       // the drive's over it
    pub x: f64,         // m and m/s at the cycle's end (φ = 0 mod 2π): the Poincaré section
    pub v: f64,
    pub half: f64, // m, of x's half harmonic (Ω/2) over this cycle and the one before
}

/// Every step of an advance: time, displacement, velocity, force, the drive's frequency, its phase φ (unwrapped).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Samples {
    pub t: Vec<f64>,
    pub x: Vec<f64>,
    pub v: Vec<f64>,
    pub force: Vec<f64>,
    pub freq_hz: Vec<f64>,
    pub cycles: Vec<Cycle>,
    pub phase: Vec<f64>,
}

/// Steps the oscillator under its drive (see the module).
#[derive(Clone, Debug)]
pub struct DuffingSimulator {
    pub osc: Duffing,
    pub drive: Drive,
    pub t: f64,
    pub x: f64,
    pub v: f64,
    pub escaped: bool, // over a softening spring's hilltop, or grown past RUNAWAY
    pub turned: f64,   // the drive's phase φ unwrapped (rad): `drive.phase` is kept wrapped
    rng: Rng,
    noise: f64, // the random force at the current step's start (N)
    cache: Vec<(f64, Duffing, [f64; 8])>,
    tip: f64,
    sums: [f64; 5],
    last: [f64; 5],
    parity: u8,
    began: f64,
}

impl DuffingSimulator {
    pub fn new(osc: Duffing, drive: Drive) -> Self {
        Self::seeded(osc, drive, NOISE_SEED)
    }

    pub fn seeded(osc: Duffing, drive: Drive, seed: u64) -> Self {
        let turned = drive.phase;
        let mut sim = Self {
            osc,
            drive,
            t: 0.0,
            x: 0.0,
            v: 0.0,
            escaped: false,
            turned,
            rng: Rng::new(seed),
            noise: 0.0,
            cache: vec![],
            tip: 0.0,
            sums: [0.0; 5],
            last: [0.0; 5],
            parity: 0,
            began: f64::NAN,
        };
        sim.clear_sums();
        sim.set_tip();
        sim
    }

    fn clear_sums(&mut self) {
        // this cycle's integrals of x cos φ, x sin φ, x cos ψ, x sin ψ (ψ = φ/2, kept continuous over pairs of
        // cycles by the parity) and its length, and the last cycle's
        self.sums = [0.0; 5];
        self.last = [0.0; 5];
        self.parity = 0;
        self.began = f64::NAN;
    }

    /// New parameters; the state carries on.
    pub fn set_system(&mut self, osc: Duffing) {
        self.osc = osc;
        self.cache.clear();
        self.set_tip();
    }

    fn set_tip(&mut self) {
        let top = self.drive.max_hz().max(self.osc.natural_hz()).max(0.1);
        let tips = [
            response_curve(&self.osc, top, 200).tip,
            parametric_curve(&self.osc, top, 200).tip,
        ];
        self.tip = tips.iter().copied().filter(|t| t.is_finite()).fold(f64::NAN, f64::max);
        if self.tip.is_nan() {
            self.tip = 0.0;
        }
    }

    pub fn reset(&mut self) {
        self.t = 0.0;
        self.x = 0.0;
        self.v = 0.0;
        self.escaped = false;
        self.drive.phase = 0.0;
        self.turned = 0.0;
        self.noise = 0.0;
        self.clear_sums();
    }

    pub fn set_state(&mut self, x: f64, v: f64) {
        self.x = x;
        self.v = v;
        self.escaped = false;
        self.clear_sums();
    }

    /// Put the mass on the steady response of amplitude a at the drive's frequency and phase: the forced first
    /// harmonic, or (`half`) the pump's half-harmonic swing.
    pub fn start_on(&mut self, a: f64, half: bool) {
        let w = TWO_PI * self.drive.freq_hz;
        if half {
            let theta = parametric_phase(&self.osc, self.drive.freq_hz, a);
            let psi = 0.5 * self.drive.phase - theta;
            self.set_state(a * psi.cos(), -0.5 * a * w * psi.sin());
            return;
        }
        let theta = steady_phase(&self.osc, self.drive.freq_hz, a);
        self.set_state(
            a * (self.drive.phase - theta).cos(),
            -a * w * (self.drive.phase - theta).sin(),
        );
    }

    /// Kinetic and spring energy (J), the pump's stiffness left out.
    pub fn energy(&self) -> f64 {
        0.5 * self.osc.mass * self.v.powi(2) + self.osc.potential(self.x)
    }

    /// How far out (m) the mass counts as gone: past a softening spring's hilltop, or RUNAWAY.
    pub fn runaway(&self) -> f64 {
        if self.osc.cubic < 0.0 {
            ESCAPED * self.osc.escape()
        } else {
            RUNAWAY
        }
    }

    /// The step (s): STEPS_PER_PERIOD to the drive's period and to the stiffest the spring gets in reach, rounded
    /// down to a power of two.
    pub fn step_size(&self) -> f64 {
        let osc = &self.osc;
        let reach = REACH
            * (if osc.cubic > 0.0 {
                osc.amplitude_of(self.energy())
            } else {
                0.0
            })
            .max(self.tip)
            .max(self.x.abs());
        let stiff = osc.stiffness * (1.0 + osc.pump) + 3.0 * osc.cubic.max(0.0) * reach * reach;
        let f = self.drive.max_hz().max((stiff / osc.mass).sqrt() / TWO_PI);
        let h = if f <= 0.0 {
            MAX_STEP
        } else {
            MAX_STEP.min(1.0 / (STEPS_PER_PERIOD * f))
        };
        2f64.powf(h.log2().floor())
    }

    /// (Φ₀₀, Φ₀₁, Φ₁₀, Φ₁₁, g₀ₓ, g₀ᵥ, g₁ₓ, g₁ᵥ): z₁ = Φ z₀ + g₀ u₀ + g₁ u₁ for the force u, linear over the step.
    fn discrete(&mut self, h: f64) -> [f64; 8] {
        let osc = self.osc;
        if let Some((_, _, d)) = self.cache.iter().find(|(ch, co, _)| {
            *ch == h && co.mass == osc.mass && co.stiffness == osc.stiffness && co.damping == osc.damping
        }) {
            return *d;
        }
        let m = osc.mass;
        let a = Mat::from_rows(2, 2, vec![0.0, 1.0, -osc.stiffness / m, -osc.damping / m]);
        let b = Mat::from_rows(2, 1, vec![0.0, 1.0 / m]);
        let (phi, gamma1, gamma2) = expm_foh(&a, &b, h);
        let g0 = gamma1.combine(1.0, &gamma2, -1.0);
        let d = [
            phi.at(0, 0),
            phi.at(0, 1),
            phi.at(1, 0),
            phi.at(1, 1),
            g0.at(0, 0),
            g0.at(1, 0),
            gamma2.at(0, 0),
            gamma2.at(1, 0),
        ];
        self.cache.push((h, osc, d));
        d
    }

    /// Step on by about `duration` s (whole steps, at most MAX_STEPS_PER_ADVANCE); every step's samples. The input
    /// u = F cos φ + noise − k₃x³ − μk cos(φ) x is linear over each step; its end value depends on x₁, by Newton.
    pub fn advance(&mut self, duration: f64) -> Samples {
        let h = self.step_size();
        let mut steps = ((duration / h).round_ties_even() as usize).min(MAX_STEPS_PER_ADVANCE);
        let osc = self.osc;
        let noise: Vec<f64> = if osc.noise > 0.0 {
            (0..steps).map(|_| osc.noise * self.rng.normal()).collect()
        } else {
            vec![0.0; steps]
        };
        if self.escaped {
            steps = 0;
        }
        // the drive over the steps: each step's leg, the phase at its start (wrapped) and end, the frequency
        let before = self.drive.clone();
        let (legs, dphi, freqs) = self.drive.plan(h, steps);
        let mut start = vec![0.0; steps];
        let mut phi = before.phase.rem_euclid(TWO_PI);
        for (i, d) in dphi.iter().enumerate() {
            start[i] = phi;
            phi += d;
            if phi >= TWO_PI {
                phi -= TWO_PI;
            }
        }
        let end: Vec<f64> = start.iter().zip(&dphi).map(|(s, d)| s + d).collect(); // ≥ 2π where a cycle closes
        let c1: Vec<f64> = end.iter().map(|e| e.cos()).collect();
        let applied: Vec<f64> = (0..steps).map(|i| osc.force * c1[i] + noise[i]).collect();
        let (x0, v0, n0) = (self.x, self.v, self.noise);
        let c0 = before.phase.rem_euclid(TWO_PI).cos();
        let u0 = osc.force * c0 + n0 - (osc.cubic * x0 * x0 + osc.pump * osc.stiffness * c0) * x0;
        let (xs, vs, done) = self.steps(h, x0, v0, u0, &applied, &c1);
        if done > 0 {
            let last = xs[done - 1];
            self.escaped = last.abs() > self.runaway() || !last.is_finite();
        }
        if done < steps {
            // escaped part way: the drive only got as far as the mass did
            self.drive = before.clone();
            phi = self.drive.phase.rem_euclid(TWO_PI);
            for &e in end.iter().take(done) {
                self.drive.advance(h);
                phi = if e >= TWO_PI { e - TWO_PI } else { e };
            }
        }
        let (xs, vs) = (&xs[..done], &vs[..done]);
        let mut ts = Vec::with_capacity(done);
        let mut t = self.t;
        for _ in 0..done {
            t += h;
            ts.push(t);
        }
        let cycles = self.cycles(h, x0, v0, xs, vs, &ts, &start[..done], &end[..done], &legs);
        if done > 0 {
            self.x = xs[done - 1];
            self.v = vs[done - 1];
            self.t = ts[done - 1];
            self.noise = noise[done - 1];
        }
        self.drive.phase = phi;
        let mut phase = Vec::with_capacity(done);
        let mut run = 0.0;
        for d in &dphi[..done] {
            run += d;
            phase.push(self.turned + run);
        }
        if done > 0 {
            self.turned = phase[done - 1];
        }
        Samples {
            t: ts,
            x: xs.to_vec(),
            v: vs.to_vec(),
            force: applied[..done].to_vec(),
            freq_hz: freqs[..done].to_vec(),
            cycles,
            phase,
        }
    }

    /// (x, v) at each step's end, and how many steps it took (to where the mass ran away, or all): the kernel the
    /// Python's `native.NewtonSteps` is.
    fn steps(&mut self, h: f64, x: f64, v: f64, u0: f64, applied: &[f64], c1: &[f64]) -> (Vec<f64>, Vec<f64>, usize) {
        let n = applied.len();
        if n == 0 {
            return (vec![], vec![], 0);
        }
        let [p00, p01, p10, p11, g0x, g0v, g1x, g1v] = self.discrete(h);
        let osc = self.osc;
        let mut kernel = NewtonSteps::new(
            Mat::from_rows(2, 2, vec![p00, p01, p10, p11]),
            Mat::from_rows(2, 1, vec![g0x, g0v]),
            Mat::from_rows(2, 1, vec![g1x, g1v]),
            vec![Law::Cubic {
                col: 0,
                i: 0,
                k3: osc.cubic,
                k1: osc.pump * osc.stiffness,
            }],
            1e-13,
            NEWTON_ITERATIONS,
            Some((0, self.runaway())),
        )
        .expect("the cubic law fits the update");
        let (mut z, mut u) = (vec![0.0; 2 * n], vec![0.0; n]);
        let done = kernel
            .run(
                &[x, v],
                &[u0],
                &Mat::from_rows(n, 1, applied.to_vec()),
                c1,
                RowsMut {
                    data: &mut z,
                    rows: n,
                    cols: 2,
                },
                RowsMut {
                    data: &mut u,
                    rows: n,
                    cols: 1,
                },
            )
            .expect("the steps run");
        (
            z.iter().step_by(2).copied().collect(),
            z.iter().skip(1).step_by(2).copied().collect(),
            done,
        )
    }

    /// The drive cycles that closed over the steps: each one's first and half harmonics by the trapezoidal rule, over
    /// it and the one before (carried across advances in `sums`, `last`, `parity`, `began`).
    #[allow(clippy::too_many_arguments)]
    fn cycles(
        &mut self,
        h: f64,
        x0: f64,
        v0: f64,
        xs: &[f64],
        vs: &[f64],
        ts: &[f64],
        start: &[f64],
        end: &[f64],
        legs: &[Leg],
    ) -> Vec<Cycle> {
        let n = xs.len();
        if n == 0 {
            return vec![];
        }
        let xa: Vec<f64> = std::iter::once(x0).chain(xs[..n - 1].iter().copied()).collect(); // each step's start
        let va: Vec<f64> = std::iter::once(v0).chain(vs[..n - 1].iter().copied()).collect();
        let closes: Vec<usize> = (0..n).filter(|&i| end[i] >= TWO_PI).collect();
        // ψ = φ/2 + π × parity: the parity flips after each step that closes a cycle
        let mut flips = vec![0u32; n];
        for &i in &closes {
            if i + 1 < n {
                flips[i + 1] = 1;
            }
        }
        let mut count = self.parity as u32;
        let half_h = 0.5 * h;
        let mut terms: [Vec<f64>; 5] = std::array::from_fn(|_| Vec::with_capacity(n));
        for i in 0..n {
            count += flips[i];
            let sign = if count % 2 == 1 { -1.0 } else { 1.0 };
            terms[0].push(half_h * (xa[i] * start[i].cos() + xs[i] * end[i].cos()));
            terms[1].push(half_h * (xa[i] * start[i].sin() + xs[i] * end[i].sin()));
            terms[2].push(half_h * (sign * (xa[i] * (0.5 * start[i]).cos() + xs[i] * (0.5 * end[i]).cos())));
            terms[3].push(half_h * (sign * (xa[i] * (0.5 * start[i]).sin() + xs[i] * (0.5 * end[i]).sin())));
            terms[4].push(half_h * 2.0);
        }
        let (mut sums, mut last, mut parity, mut began) = (self.sums, self.last, self.parity, self.began);
        let mut cycles = vec![];
        let mut first = 0;
        for &i in &closes {
            let add: [f64; 5] = std::array::from_fn(|j| sums[j] + np_sum(&terms[j][first..=i]));
            let [sc, ss, hc, hs, span] = add;
            let frac = (TWO_PI - start[i]) / (end[i] - start[i]);
            let pair = span + last[4];
            let (pc, ps) = (sc + last[0], ss + last[1]);
            let half = if last[4] > 0.0 {
                2.0 * (hc + last[2]).hypot(hs + last[3]) / pair
            } else {
                f64::NAN
            };
            let ended = (if i > 0 { ts[i - 1] } else { self.t }) + frac * h;
            let length = if ended > began { ended - began } else { span }; // the first cycle's start isn't known
            cycles.push(Cycle {
                t: ended,
                freq_hz: 1.0 / length,
                amplitude: 2.0 * pc.hypot(ps) / pair,
                lag: ps.atan2(pc),
                leg: legs[i],
                x: xa[i] + frac * (xs[i] - xa[i]),
                v: va[i] + frac * (vs[i] - va[i]),
                half,
            });
            began = ended;
            last = add;
            sums = [0.0; 5];
            parity ^= 1;
            first = i + 1;
        }
        self.sums = std::array::from_fn(|j| sums[j] + np_sum(&terms[j][first..]));
        self.last = last;
        self.parity = parity;
        self.began = began;
        cycles
    }
}

// ------------------------------------------------------------------ measured jumps

/// Where one leg of a sweep jumped (Hz), if its amplitude changed by more than `ratio` within `span` s; None if it
/// changed by less. The frequency is where the biggest such change is halfway through (in log amplitude); the leg's
/// first 2 `span` s are left out. `half` follows the half harmonic; amplitudes below `floor` count as the floor.
pub fn measured_jump(cycles: &[Cycle], leg: Leg, span: f64, ratio: f64, half: bool, floor: f64) -> Option<f64> {
    let run: Vec<&Cycle> = cycles
        .iter()
        .filter(|c| c.leg == leg && (!half || c.half.is_finite()))
        .collect();
    let run: Vec<&Cycle> = match run.first() {
        Some(first) => {
            let from = first.t + 2.0 * span;
            run.iter().copied().filter(|c| c.t >= from).collect()
        }
        None => run,
    };
    if run.len() < 4 {
        return None;
    }
    let t: Vec<f64> = run.iter().map(|c| c.t).collect();
    let a: Vec<f64> = run
        .iter()
        .map(|c| (if half { c.half } else { c.amplitude }).max(floor.max(1e-300)).ln())
        .collect();
    let later: Vec<usize> = t
        .iter()
        .map(|ti| searchsorted(&t, ti + span).min(t.len() - 1))
        .collect();
    let change: Vec<f64> = (0..t.len()).map(|i| a[later[i]] - a[i]).collect();
    let mut i = 0;
    for k in 1..change.len() {
        if change[k].abs() > change[i].abs() {
            i = k;
        }
    }
    if change[i].abs() < ratio.ln() {
        return None;
    }
    let mid = 0.5 * (a[i] + a[later[i]]);
    let past = (i..=later[i]).find(|&k| (a[k] - mid) * sign(change[i]) >= 0.0)?;
    Some(run[past].freq_hz)
}

// ------------------------------------------------------------------ presets

#[derive(Clone, Debug, PartialEq)]
pub struct DuffingPreset {
    pub name: &'static str,
    pub osc: Duffing,
    pub start_hz: f64,
    pub end_hz: f64,
    pub sweep_time: f64, // s per leg
    pub mode: Sweep,
    pub freq_hz: f64, // held (Hold), or where a sweep starts from otherwise
}

/// The presets (`core/duffing.PRESETS`, their notes the Python's).
pub fn presets() -> Vec<DuffingPreset> {
    let d = Duffing::default();
    let p = |name, osc, start_hz, end_hz, sweep_time, mode, freq_hz| DuffingPreset {
        name,
        osc,
        start_hz,
        end_hz,
        sweep_time,
        mode,
        freq_hz,
    };
    vec![
        p("Hardening spring: the jump", d, 2.0, 6.0, 120.0, Sweep::UpDown, 2.0),
        p(
            "Softening spring: the jump",
            Duffing {
                damping: 0.8,
                cubic: -2e4,
                force: 1.25,
                ..d
            },
            1.5,
            4.5,
            120.0,
            Sweep::UpDown,
            1.5,
        ),
        p(
            "Linear spring: no jump",
            Duffing { cubic: 0.0, ..d },
            2.0,
            6.0,
            120.0,
            Sweep::UpDown,
            2.0,
        ),
        p("Two stable states", d, 2.0, 6.0, 120.0, Sweep::Hold, 4.0),
        p(
            "Escape from the well",
            Duffing {
                cubic: -4e4,
                force: 1.25,
                ..d
            },
            1.0,
            4.5,
            120.0,
            Sweep::Down,
            4.5,
        ),
        p(
            "Parametric resonance",
            Duffing {
                cubic: 0.0,
                force: 0.0,
                pump: 0.3,
                noise: 1e-3,
                ..d
            },
            5.0,
            8.0,
            120.0,
            Sweep::Hold,
            2.0 / TWO_PI * 20.0,
        ),
        p(
            "Parametric resonance, hardening",
            Duffing {
                force: 0.0,
                pump: 0.3,
                noise: 1e-3,
                ..d
            },
            5.0,
            8.0,
            120.0,
            Sweep::Hold,
            2.0 / TWO_PI * 20.0,
        ),
        p(
            "Parametric sweep: the jump",
            Duffing {
                force: 0.0,
                pump: 0.3,
                noise: 1e-2,
                ..d
            },
            5.0,
            8.0,
            180.0,
            Sweep::DownUp,
            8.0,
        ),
        p(
            "Chaos (Ueda)",
            Duffing {
                stiffness: 0.0,
                damping: 0.05,
                cubic: 1.0,
                force: 7.5,
                ..d
            },
            0.05,
            0.5,
            120.0,
            Sweep::Hold,
            1.0 / TWO_PI,
        ),
    ]
}

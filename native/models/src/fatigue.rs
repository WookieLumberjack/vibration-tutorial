//! Fatigue under random vibration, `core/fatigue.py`, which this mirrors: rainflow counting, Basquin's S–N curve,
//! Miner's sum, and the spectral methods.
//!
//! Any stress PSD's spectral moments (`random_vibration::spectral_moments`) give the rates of zero crossings and peaks
//! and the irregularity factor α₂ = m₂/√(m₀m₄) (`rates_of`; 1 for a narrow band). The damage rate under a Basquin
//! curve N = N_ref (S/S_ref)^(−b) (S the stress range) is worked out from them two ways, the narrow-band (Rayleigh)
//! formula and Dirlik's empirical range distribution (`narrow_band_rate`, `dirlik_rate`, and their range densities),
//! and counted a third: Miner's sum (`miner`) over a record's rainflow cycles, `rainflow` (ASTM E1049's three-point
//! algorithm) on a whole record or `Rainflow` as it arrives (a live run's). The Python's `Stress` and `synthesize`
//! (a record with a given PSD, the tests' check on the counting) aren't ported: the page never calls them.
//!
//! Checked against `tests/golden/fatigue.json` (`tests/fatigue.rs`).

use std::collections::VecDeque;

use crate::numeric::gamma;

/// What the moments give: RMS σ, zero up-crossings ν₀ and peaks ν_p per second, α₂ = ν₀/ν_p, and Dirlik's
/// x_m = (m₁/m₀)√(m₂/m₄).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rates {
    pub sigma: f64,
    pub nu0: f64,
    pub nup: f64,
    pub alpha2: f64,
    pub xm: f64,
}

/// What the moments m₀, m₁, m₂, m₄ give (any PSD's: a live run's response, scaled to stress).
pub fn rates_of(moments: [f64; 4]) -> Rates {
    let [m0, m1, m2, m4] = moments;
    let (nu0, nup) = ((m2 / m0).sqrt(), (m4 / m2).sqrt());
    Rates {
        sigma: m0.sqrt(),
        nu0,
        nup,
        alpha2: nu0 / nup,
        xm: (m1 / m0) * (m2 / m4).sqrt(),
    }
}

/// Basquin's S–N curve on stress ranges: N = n_ref (S/s_ref)^(−b) cycles to failure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Curve {
    pub b: f64,
    pub s_ref: f64, // MPa range at n_ref cycles
    pub n_ref: f64,
}

impl Default for Curve {
    fn default() -> Self {
        Self {
            b: 3.0,
            s_ref: 80.0,
            n_ref: 2e6,
        }
    }
}

impl Curve {
    /// N S^b.
    #[allow(non_snake_case)] // the Python's name, the curve's constant
    pub fn K(&self) -> f64 {
        self.n_ref * self.s_ref.powf(self.b)
    }

    /// Cycles to failure at the range `s` (infinite at 0).
    pub fn cycles(&self, s: f64) -> f64 {
        self.K() / s.powf(self.b)
    }
}

/// Damage per second if every up-crossing is one cycle of a Rayleigh amplitude (range 2a):
/// ν₀ (2√2 σ)^b Γ(1 + b/2) / K.
pub fn narrow_band_rate(r: &Rates, curve: &Curve) -> f64 {
    r.nu0 * (2.0 * 2f64.sqrt() * r.sigma).powf(curve.b) * gamma(1.0 + curve.b / 2.0) / curve.K()
}

/// Narrow-band ranges (per MPa) of a process of RMS s: S = 2a, a Rayleigh in s.
pub fn rayleigh_pdf_of(s: f64, ranges: &[f64]) -> Vec<f64> {
    ranges
        .iter()
        .map(|x| x / (4.0 * s * s) * (-x * x / (8.0 * s * s)).exp())
        .collect()
}

/// (D₁, D₂, D₃, Q, R) of Dirlik's range distribution, from the rates.
pub fn dirlik_parameters_of(r: &Rates) -> (f64, f64, f64, f64, f64) {
    let (g, xm) = (r.alpha2, r.xm);
    let d1 = 2.0 * (xm - g * g) / (1.0 + g * g);
    let rr = (g - xm - d1 * d1) / (1.0 - g - d1 + d1 * d1);
    let d2 = (1.0 - g - d1 + d1 * d1) / (1.0 - rr);
    let d3 = 1.0 - d1 - d2;
    let q = 1.25 * (g - d3 - d2 * rr) / d1;
    (d1, d2, d3, q, rr)
}

/// Dirlik's density of rainflow ranges (per MPa): an exponential and two Rayleighs in Z = S/2√m₀.
pub fn dirlik_pdf_of(r: &Rates, ranges: &[f64]) -> Vec<f64> {
    let (d1, d2, d3, q, rr) = dirlik_parameters_of(r);
    let s = r.sigma;
    ranges
        .iter()
        .map(|x| {
            let z = x / (2.0 * s);
            let p = d1 / q * (-z / q).exp()
                + d2 * z / (rr * rr) * (-z * z / (2.0 * rr * rr)).exp()
                + d3 * z * (-z * z / 2.0).exp();
            p / (2.0 * s)
        })
        .collect()
}

/// Damage per second by Dirlik: ν_p ∫ S^b p(S) dS / K, in closed form term by term.
pub fn dirlik_rate(r: &Rates, curve: &Curve) -> f64 {
    let (d1, d2, d3, q, rr) = dirlik_parameters_of(r);
    let b = curve.b;
    let ezb =
        d1 * q.powf(b) * gamma(1.0 + b) + 2f64.sqrt().powf(b) * gamma(1.0 + b / 2.0) * (d2 * rr.abs().powf(b) + d3);
    r.nup * (2.0 * r.sigma).powf(b) * ezb / curve.K()
}

/// The turning points of x (its first and last samples kept).
pub fn reversals(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n < 2 {
        return x.to_vec();
    }
    let mut out = vec![x[0]];
    for i in 1..n - 1 {
        if (x[i] - x[i - 1]) * (x[i + 1] - x[i]) < 0.0 {
            out.push(x[i]);
        }
    }
    out.push(x[n - 1]);
    out
}

/// (ranges, counts): ASTM E1049's three-point rainflow count, a full cycle 1 and a half cycle 0.5.
pub fn rainflow(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (mut ranges, mut counts) = (Vec::new(), Vec::new());
    let mut stack: Vec<f64> = Vec::new();
    for p in reversals(x) {
        stack.push(p);
        while stack.len() >= 3 {
            let k = stack.len();
            let big_x = (stack[k - 1] - stack[k - 2]).abs();
            let y = (stack[k - 2] - stack[k - 3]).abs();
            if big_x < y {
                break;
            }
            ranges.push(y);
            if k == 3 {
                // Y holds the start: half a cycle, and the start goes
                counts.push(0.5);
                stack.remove(0);
            } else {
                counts.push(1.0);
                let last = stack.pop().expect("three on the stack");
                stack.truncate(stack.len() - 2);
                stack.push(last);
            }
        }
    }
    for w in stack.windows(2) {
        ranges.push((w[1] - w[0]).abs());
        counts.push(0.5);
    }
    (ranges, counts)
}

pub const RECENT: usize = 60; // the reversals and closed cycles kept for drawing

/// `rainflow` as the record arrives (a live run's): `add(x)` takes the next samples, finds the reversals among them
/// (one held back until the next sample shows it turned) and counts each cycle the three-point rule closes. Fed a
/// whole record at once or in pieces, its count is `rainflow`'s.
///
/// For drawing the count as it goes, each reversal is numbered as it's read (`read`): `recent` holds the last
/// `RECENT` (number, value), `ids` the numbers of the stack's, and `closed` the last `RECENT` cycles let go (the
/// numbers of their two reversals, the range, the count).
#[derive(Clone, Debug, Default)]
pub struct Rainflow {
    pub ranges: Vec<f64>,
    pub counts: Vec<f64>,
    pub stack: Vec<f64>,
    pub ids: Vec<usize>,
    pub read: usize,
    pub recent: VecDeque<(usize, f64)>,
    pub closed: VecDeque<(usize, usize, f64, f64)>,
    last: Option<f64>,    // the newest sample, its turn not yet known
    rising: Option<bool>, // which way it was going
    started: bool,        // the record's first sample is a reversal (kept, as `reversals` keeps it)
}

impl Rainflow {
    pub fn new() -> Self {
        Self::default()
    }

    /// The newest sample, its turn not yet known.
    pub fn last(&self) -> Option<f64> {
        self.last
    }

    pub fn add(&mut self, x: &[f64]) {
        for &v in x {
            let Some(last) = self.last else {
                self.last = Some(v);
                continue;
            };
            if v == last {
                continue;
            }
            let rising = v > last;
            if !self.started {
                self.push(last);
                self.started = true;
            } else if Some(rising) != self.rising {
                self.push(last);
            }
            self.rising = Some(rising);
            self.last = Some(v);
        }
    }

    fn push(&mut self, p: f64) {
        self.stack.push(p);
        self.ids.push(self.read);
        if self.recent.len() == RECENT {
            self.recent.pop_front();
        }
        self.recent.push_back((self.read, p));
        self.read += 1;
        while self.stack.len() >= 3 {
            let (stack, ids) = (&mut self.stack, &mut self.ids);
            let k = stack.len();
            let big_x = (stack[k - 1] - stack[k - 2]).abs();
            let y = (stack[k - 2] - stack[k - 3]).abs();
            if big_x < y {
                break;
            }
            self.ranges.push(y);
            let closed = if k == 3 {
                // Y holds the start: half a cycle, and the start goes
                self.counts.push(0.5);
                let c = (ids[0], ids[1], y, 0.5);
                stack.remove(0);
                ids.remove(0);
                c
            } else {
                self.counts.push(1.0);
                let c = (ids[k - 3], ids[k - 2], y, 1.0);
                let (last, last_id) = (stack.pop().expect("on the stack"), ids.pop().expect("on the stack"));
                stack.truncate(k - 3);
                ids.truncate(k - 3);
                stack.push(last);
                ids.push(last_id);
                c
            };
            if self.closed.len() == RECENT {
                self.closed.pop_front();
            }
            self.closed.push_back(closed);
        }
    }

    /// The half cycles the open stack and the newest sample would give, were the record to end now.
    pub fn residue(&self) -> (Vec<f64>, Vec<f64>) {
        let mut points = self.stack.clone();
        if let Some(last) = self.last {
            points.push(last);
        }
        let ranges: Vec<f64> = points.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
        let counts = vec![0.5; ranges.len()];
        (ranges, counts)
    }

    /// (ranges, counts) so far, with the residue's half cycles (as `rainflow` gives a whole record) or without.
    pub fn counted(&self, residue: bool) -> (Vec<f64>, Vec<f64>) {
        let (mut ranges, mut counts) = (self.ranges.clone(), self.counts.clone());
        if residue {
            let (r, c) = self.residue();
            ranges.extend(r);
            counts.extend(c);
        }
        (ranges, counts)
    }
}

/// Σ nᵢ / Nᵢ, over the ranges above 0.
pub fn miner(ranges: &[f64], counts: &[f64], curve: &Curve) -> f64 {
    ranges
        .iter()
        .zip(counts)
        .filter(|(r, _)| **r > 0.0)
        .map(|(r, c)| c / curve.cycles(*r))
        .sum()
}

/// The counted cycles in each bin of `edges`, as `np.histogram(ranges, edges, weights=counts)`: each bin half open
/// but the last, which holds its right edge.
pub fn histogram(ranges: &[f64], counts: &[f64], edges: &[f64]) -> Vec<f64> {
    let bins = edges.len().saturating_sub(1);
    let mut out = vec![0.0; bins];
    if bins == 0 {
        return out;
    }
    let (lo, hi) = (edges[0], edges[bins]);
    for (r, c) in ranges.iter().zip(counts) {
        if *r < lo || *r > hi {
            continue;
        }
        let i = if *r == hi {
            bins - 1
        } else {
            edges.partition_point(|e| e <= r) - 1
        };
        out[i] += c;
    }
    out
}

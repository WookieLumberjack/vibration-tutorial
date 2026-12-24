//! Band-limited random inputs stepped live, ported from `core/noise.py`: white knots, a filter carried as states, and
//! a chain they drive.
//!
//! A live random input is exact under the FOH update when it's built from two parts:
//!
//! - **White knots** (`Knots`): independent Gaussian samples, `rms` each, one every `per` steps and linear between,
//!   their one-sided PSD `knot_psd`, 2 rms² h_s sinc⁴(f h_s). The draws are the app's own generator's
//!   (`practice::Rng`), not NumPy's: the same seed gives other numbers than the Python's, the same statistics.
//! - **A shaping filter** (`Shaping`): x' = A x + b w, out = c x, carried as states beside the structure's.
//!   `butterworth(order, f_hi, f_lo)` is a band, its states scipy's (`zpk2ss`: the controller canonical form of the
//!   poles' and zeros' polynomials), its power gain worked out from its poles and zeros, which a band of 16 poles
//!   spanning decades needs (its polynomials' coefficients span too many to evaluate).
//!
//! `driven_chain` puts them on the chain: each stream onto a mass as a force (N), or onto the base as its
//! acceleration (m/s², the base then integrated), through its filter or straight in; and other forces straight onto
//! masses.
//!
//! Working on it: `tests/noise.rs` checks the filters, the knots and the driven chain against
//! `tests/golden/noise.json`.

use std::collections::BTreeMap;

use faer::c64;
use vib_kernels::linalg::Mat;

use crate::Result;
use crate::chain::ChainSystem;
use crate::oscillator::TWO_PI;
use crate::practice::Rng;

/// A stream's target: the base, not a mass.
pub const BASE: i64 = -1;

/// A filter white noise goes through, as states: x' = A x + b w, out = c x (nothing passed straight through); its
/// zeros, poles and gain, for its power gain.
#[derive(Clone)]
pub struct Shaping {
    pub a: Mat,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub zeros: Vec<c64>,
    pub poles: Vec<c64>,
    pub k: f64,
}

impl Shaping {
    pub fn order(&self) -> usize {
        self.b.len()
    }

    /// |H(i2πf)|², the power gain at f (Hz): |k Π(s − z) / Π(s − p)|².
    pub fn gain(&self, f: f64) -> f64 {
        let s = c64::new(0.0, TWO_PI * f);
        let mut h = c64::new(self.k, 0.0);
        for z in &self.zeros {
            h *= s - z;
        }
        for p in &self.poles {
            h /= s - p;
        }
        h.norm_sqr()
    }
}

/// scipy's analog Butterworth prototype's poles (`buttap`): −e^{iπm/2n}, m = −n+1, −n+3, …, n−1.
fn prototype(order: usize) -> Vec<c64> {
    let n = order as f64;
    (0..order)
        .map(|j| {
            let m = -n + 1.0 + 2.0 * j as f64;
            -c64::cis(std::f64::consts::PI * m / (2.0 * n))
        })
        .collect()
}

/// The monic polynomial with these roots, highest power first (`numpy.poly`), its real part.
fn poly(roots: &[c64]) -> Vec<f64> {
    let mut a = vec![c64::new(1.0, 0.0)];
    for r in roots {
        let mut next = a.clone();
        next.push(c64::new(0.0, 0.0));
        for (k, d) in a.iter().enumerate() {
            next[k + 1] -= d * r;
        }
        a = next;
    }
    a.into_iter().map(|v| v.re).collect()
}

/// A Butterworth band as a `Shaping`: low-pass of `order` poles at f_hi, and high-pass at f_lo if it's above 0;
/// unit gain across the band (`noise.butterworth`).
pub fn butterworth(order: usize, f_hi: f64, f_lo: f64) -> Result<Shaping> {
    if order < 1 {
        return Err("a flat band has no filter".into());
    }
    let proto = prototype(order);
    // low-pass at w_hi (`lp2lp_zpk`): the poles scaled, the gain w_hi^n
    let w_hi = TWO_PI * f_hi;
    let mut poles: Vec<c64> = proto.iter().map(|p| p * w_hi).collect();
    let mut zeros: Vec<c64> = Vec::new();
    let mut k = w_hi.powi(order as i32);
    if f_lo > 0.0 {
        // high-pass at w_lo (`lp2hp_zpk`): n zeros at 0, the poles w_lo / p, the gain 1 (the prototype's Π(−p) = 1)
        let w_lo = TWO_PI * f_lo;
        let mut prod = c64::new(1.0, 0.0);
        for p in &proto {
            prod *= -p;
        }
        zeros.extend(std::iter::repeat_n(c64::new(0.0, 0.0), order));
        poles.extend(proto.iter().map(|p| c64::new(w_lo, 0.0) / p));
        k *= (c64::new(1.0, 0.0) / prod).re;
    }
    // `zpk2ss`: the transfer function's polynomials (`zpk2tf`), then the controller canonical form (`tf2ss`)
    let den = poly(&poles);
    let num: Vec<f64> = poly(&zeros).iter().map(|v| v * k).collect();
    let n = den.len() - 1;
    if num.len() > n {
        return Err("the band's filter must not pass the noise straight through".into());
    }
    let mut padded = vec![0.0; n + 1 - num.len()];
    padded.extend(num);
    let mut a = Mat::zeros(n, n);
    for j in 0..n {
        a.set(0, j, -den[j + 1]);
    }
    for i in 1..n {
        a.set(i, i - 1, 1.0);
    }
    let mut b = vec![0.0; n];
    b[0] = 1.0;
    let c = padded[1..].to_vec(); // num[1:] − num[0] den[1:], num[0] being 0
    Ok(Shaping {
        a,
        b,
        c,
        zeros,
        poles,
        k,
    })
}

/// sin(πx)/(πx), 1 at 0 (`numpy.sinc`).
pub fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let y = std::f64::consts::PI * x;
        y.sin() / y
    }
}

/// The one-sided PSD of white knots `rms` each, `spacing` s apart and linear between: 2 rms² h sinc⁴(f h).
pub fn knot_psd(f: f64, rms: f64, spacing: f64) -> f64 {
    2.0 * rms * rms * spacing * sinc(f * spacing).powi(4)
}

/// Where unit normal draws come from: the app's generator (`practice::Rng`), or a test's replay of the Python's.
pub trait Normal: Send {
    fn normal(&mut self) -> f64;
}

impl Normal for Rng {
    fn normal(&mut self) -> f64 {
        Rng::normal(self)
    }
}

impl Normal for Box<dyn Normal> {
    fn normal(&mut self) -> f64 {
        (**self).normal()
    }
}

/// White Gaussian knots, `rms` each, one every `per` steps and linear between, for `streams` streams (`Knots`).
///
/// Sample i falls on step i·per; sample 0 is drawn only if a step falls between it and sample 1 (per > 1).
/// `next(steps)` gives the next steps' values and moves on; `last` is the value at the step now (0 at the start).
/// Each sample is drawn once, in order, as unit normals scaled by `rms` when used.
pub struct Knots {
    pub streams: usize,
    pub rms: f64,
    pub rng: Box<dyn Normal>,
    pub per: usize,
    pub step: i64,
    pub last: Vec<f64>,
    unit: BTreeMap<i64, Vec<f64>>,
}

impl Knots {
    pub fn new(streams: usize, rms: f64, rng: impl Normal + 'static, per: usize) -> Self {
        Self {
            streams,
            rms,
            rng: Box::new(rng),
            per,
            step: 0,
            last: vec![0.0; streams],
            unit: BTreeMap::new(),
        }
    }

    /// Draw afresh from here (the samples ahead not kept).
    pub fn forget(&mut self) {
        self.unit.clear();
    }

    /// The values at the next `steps` steps: a row a step, a column a stream.
    pub fn next(&mut self, steps: usize) -> Vec<Vec<f64>> {
        let per = self.per as i64;
        let (first, last) = (self.step + 1, self.step + steps as i64);
        let (lo, hi) = (first.div_euclid(per), last.div_euclid(per) + 1);
        for i in lo..=hi {
            if !self.unit.contains_key(&i) {
                let draw = (0..self.streams).map(|_| self.rng.normal()).collect();
                self.unit.insert(i, draw);
            }
        }
        self.unit.retain(|i, _| *i >= lo);
        let values: Vec<Vec<f64>> = (lo..=hi)
            .map(|i| self.unit[&i].iter().map(|u| self.rms * u).collect())
            .collect();
        let out: Vec<Vec<f64>> = (first..=last)
            .map(|idx| {
                let at = (idx.div_euclid(per) - lo) as usize;
                let frac = idx.rem_euclid(per) as f64 / per as f64;
                let next = (at + 1).min((hi - lo) as usize);
                (0..self.streams)
                    .map(|s| values[at][s] * (1.0 - frac) + values[next][s] * frac)
                    .collect()
            })
            .collect();
        self.step = last;
        if let Some(row) = out.last() {
            self.last = row.clone();
        }
        out
    }

    /// `next(steps)` with the value now first, as the FOH update takes its inputs: steps + 1 rows.
    pub fn with_last(&mut self, steps: usize) -> Vec<Vec<f64>> {
        let before = self.last.clone();
        let mut rows = vec![before];
        rows.extend(self.next(steps));
        rows
    }
}

/// The chain with its random streams (and other forces) as inputs: x' = A x + B u (`DrivenChain`).
///
/// The state is the masses' x, then v, then the base's x_g and v_g if it's in, then each stream's filter states;
/// the inputs are the streams' knots, then the other forces. `stream_rows` gives each stream's output, the force on
/// its mass (N) or the base's acceleration (m/s²), from [state, inputs].
#[derive(Clone)]
pub struct DrivenChain {
    pub a: Mat,
    pub b: Mat,
    pub base: bool,
    pub filters: usize, // the first filter state
    pub stream_rows: Mat,
}

/// The chain driven by one random stream a target (a mass's index, or `BASE`), each through `shaping` (None:
/// straight in), and by other forces straight onto the masses `forces`; the base in the state if a stream shakes it
/// or if `base` (`driven_chain`).
pub fn driven_chain(
    system: &ChainSystem,
    targets: &[i64],
    shaping: Option<&Shaping>,
    forces: &[usize],
    base: bool,
) -> DrivenChain {
    let n = system.n();
    let base = base || targets.contains(&BASE);
    let (_, c, k) = system.matrices();
    let m = system.masses();
    let nf = shaping.map_or(0, |s| s.order());
    let first = 2 * n + if base { 2 } else { 0 };
    let size = first + targets.len() * nf;
    let inputs = targets.len() + forces.len();
    let mut a = Mat::zeros(size, size);
    let mut b = Mat::zeros(size, inputs);
    for (i, mi) in m.iter().enumerate() {
        a.set(i, n + i, 1.0);
        for j in 0..n {
            a.set(n + i, j, -k.at(i, j) / mi);
            a.set(n + i, n + j, -c.at(i, j) / mi);
        }
    }
    if base {
        a.set(n, 2 * n, system.stiffness()[0] / m[0]); // spring and damper 1 pull mass 1 toward the base
        a.set(n, 2 * n + 1, system.damping()[0] / m[0]);
        a.set(2 * n, 2 * n + 1, 1.0); // x_g' = v_g
    }
    let mut rows = Mat::zeros(targets.len(), size + inputs);
    for (j, &target) in targets.iter().enumerate() {
        let (into, scale) = if target == BASE {
            (2 * n + 1, 1.0) // v_g' = a_g
        } else {
            (n + target as usize, 1.0 / m[target as usize]) // v' = f/m on the mass
        };
        match shaping {
            Some(s) => {
                let at = first + j * nf;
                for p in 0..nf {
                    for q in 0..nf {
                        a.set(at + p, at + q, s.a.at(p, q));
                    }
                    b.set(at + p, j, s.b[p]);
                    a.set(into, at + p, a.at(into, at + p) + s.c[p] * scale);
                    rows.set(j, at + p, s.c[p]);
                }
            }
            None => {
                b.set(into, j, b.at(into, j) + scale);
                rows.set(j, size + j, 1.0);
            }
        }
    }
    for (j, &mass) in forces.iter().enumerate() {
        let col = targets.len() + j;
        b.set(n + mass, col, b.at(n + mass, col) + 1.0 / m[mass]);
    }
    DrivenChain {
        a,
        b,
        base,
        filters: first,
        stream_rows: rows,
    }
}

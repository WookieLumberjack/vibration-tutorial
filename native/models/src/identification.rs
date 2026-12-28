//! Modal parameter extraction from a measured FRF column H(ω) (force at one mass, every response): the Python's
//! `core/identification.py`, checked against it by `tests/golden/identification.json`.
//!
//! Every method returns identified modes in pole–residue form,
//!
//! ```text
//! H_j(ω) ≈ Σ_r [ R⁺_jr / (iω − λ_r) + R⁻_jr / (iω − λ_r*) ] + U_j − L_j / ω²
//! ```
//!
//! with λ_r = −ζ_r ω_r + i ω_r √(1 − ζ_r²); U stands in for the modes above the band, L for those below.
//!
//! * Peak picking: a mode at each peak of the mode indicator, its damping from the half-power bandwidth, its shape
//!   from the FRF at the peak.
//! * Circle fit (Kennedy–Pancu): ω_r and ζ from the angles round the mobility's circle, each response's constant from
//!   a local fit. The Python fits the angles with SciPy's `least_squares` (trust region, bounded); this fits them by
//!   Levenberg–Marquardt held inside the same bounds, which lands on the same minimum to its tolerance (the golden
//!   test holds the two to 1e-6), not to the last digit.
//! * LSCF + LSFD: a common denominator at every order up to the largest (its physical poles, each order's classified
//!   against the order below's: the stabilization diagram), then the chosen poles' residues and the residual terms by
//!   linear least squares. `lsrf` is the same in powers of s rather than z.
//!
//! H is held as rows, one a frequency line: `h[f][j]`, response j.

use std::cmp::Ordering;

use faer::linalg::solvers::Solve;
use faer::{Mat as FMat, c64};

use crate::modal::{ModalResult, mac};
use crate::oscillator::TWO_PI;

pub const PEAK_PROMINENCE: f64 = 0.05; // decades of the mode indicator a peak must rise above its surroundings
pub const MIN_CIRCLE_POINTS: usize = 5;
pub const STABLE_FREQ: f64 = 0.01; // relative change allowed between orders for a "stable" pole
pub const STABLE_DAMPING: f64 = 0.05;
pub const AUTO_RUN: usize = 5; // orders a column of stable poles must span for automatic selection
pub const MAX_ZETA: f64 = 0.5; // poles more damped than this are not taken as modes
pub const MATCH_FREQ: f64 = 0.1; // an identified mode further than this from an exact one is not that mode

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Peak,
    Circle,
    Lscf,
}

impl Method {
    pub const ALL: [Method; 3] = [Method::Peak, Method::Circle, Method::Lscf];

    pub fn name(self) -> &'static str {
        match self {
            Method::Peak => "Peak picking (half-power)",
            Method::Circle => "Circle fit",
            Method::Lscf => "LSCF + LSFD (stabilization)",
        }
    }

    /// By the Python's enum name ("PEAK", "CIRCLE", "LSCF").
    pub fn from_name(name: &str) -> Option<Method> {
        match name {
            "PEAK" => Some(Method::Peak),
            "CIRCLE" => Some(Method::Circle),
            "LSCF" => Some(Method::Lscf),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stability {
    New,       // no match at the previous order
    Frequency, // frequency within STABLE_FREQ
    Stable,    // frequency and damping within their limits
}

#[derive(Clone, Debug, PartialEq)]
pub struct IdentifiedMode {
    pub pole: c64,       // λ, Im > 0
    pub plus: Vec<c64>,  // residues R⁺ of λ
    pub minus: Vec<c64>, // residues R⁻ of λ*
}

impl IdentifiedMode {
    pub fn fn_hz(&self) -> f64 {
        self.pole.norm() / TWO_PI
    }

    pub fn fd_hz(&self) -> f64 {
        self.pole.im / TWO_PI
    }

    pub fn zeta(&self) -> f64 {
        -self.pole.re / self.pole.norm()
    }

    /// The complex shape from the residues, its largest entry 1 + 0i.
    pub fn shape(&self) -> Vec<c64> {
        let top = argmax(&self.plus.iter().map(|r| r.norm()).collect::<Vec<_>>());
        let d = self.plus[top];
        self.plus.iter().map(|r| r / d).collect()
    }

    /// The same mode, its pole moved σ to the right (undoing an exponential window).
    pub fn shifted(&self, sigma: f64) -> IdentifiedMode {
        IdentifiedMode {
            pole: c64::new(self.pole.re + sigma, self.pole.im),
            ..self.clone()
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Identification {
    pub method: Method,
    pub modes: Vec<IdentifiedMode>,
    pub upper: Vec<c64>, // U
    pub lower: Vec<c64>, // L
    pub notes: Vec<String>,
}

impl Identification {
    /// The fitted FRF, a row a frequency.
    pub fn synthesize(&self, freqs_hz: &[f64]) -> Vec<Vec<c64>> {
        freqs_hz
            .iter()
            .map(|&f| {
                let w = TWO_PI * f;
                let iw = c64::new(0.0, w);
                (0..self.upper.len())
                    .map(|j| {
                        let mut h = self.upper[j] - self.lower[j] / (w * w);
                        for m in &self.modes {
                            h += m.plus[j] / (iw - m.pole) + m.minus[j] / (iw - m.pole.conj());
                        }
                        h
                    })
                    .collect()
            })
            .collect()
    }

    /// Every pole moved σ to the right; the residuals kept.
    pub fn shifted(&self, sigma: f64) -> Identification {
        Identification {
            modes: self.modes.iter().map(|m| m.shifted(sigma)).collect(),
            ..self.clone()
        }
    }
}

fn argmax(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

fn argmin(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x < v[best] {
            best = i;
        }
    }
    best
}

/// Python's `%.3g`: three significant digits, trailing zeros dropped, e-notation outside 1e-4 to 1e3.
pub fn g3(x: f64) -> String {
    if x == 0.0 || !x.is_finite() {
        return format!("{x}");
    }
    let e = x.abs().log10().floor() as i32;
    let rounded = format!("{:.2e}", x); // d.dde±x, the exponent after rounding
    let exp: i32 = rounded.split('e').nth(1).and_then(|s| s.parse().ok()).unwrap_or(e);
    if !(-4..3).contains(&exp) {
        let (m, _) = rounded.split_once('e').unwrap();
        let m = if m.contains('.') {
            m.trim_end_matches('0').trim_end_matches('.')
        } else {
            m
        };
        return format!("{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    }
    let decimals = (2 - exp).max(0) as usize;
    let s = format!("{x:.decimals$}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

pub fn band_mask(freqs: &[f64], band: (f64, f64)) -> Vec<bool> {
    freqs.iter().map(|&f| f > 0.0 && f >= band.0 && f <= band.1).collect()
}

/// Σ over responses of |H_j| / max |H_j|: every response counts equally, peaks at every mode.
pub fn mode_indicator(h: &[Vec<c64>]) -> Vec<f64> {
    let n = h.first().map_or(0, |r| r.len());
    let peak: Vec<f64> = (0..n)
        .map(|j| h.iter().map(|r| r[j].norm()).fold(0.0, f64::max))
        .collect();
    h.iter()
        .map(|r| {
            r.iter()
                .zip(&peak)
                .map(|(x, p)| x.norm() / if *p > 0.0 { *p } else { 1.0 })
                .sum()
        })
        .collect()
}

pub fn pole_from(fn_hz: f64, zeta: f64) -> c64 {
    let wn = TWO_PI * fn_hz;
    c64::new(-zeta * wn, wn * (1.0 - zeta * zeta).max(0.0).sqrt())
}

/// The mode A / ((iω − λ)(iω − λ*)) in residue form.
pub fn sdof_mode(pole: c64, a: &[c64]) -> IdentifiedMode {
    let d = pole - pole.conj();
    IdentifiedMode {
        pole,
        plus: a.iter().map(|x| x / d).collect(),
        minus: a.iter().map(|x| -x / d).collect(),
    }
}

fn empty(method: Method, n: usize, modes: Vec<IdentifiedMode>, notes: Vec<String>) -> Identification {
    Identification {
        method,
        modes,
        upper: vec![c64::new(0.0, 0.0); n],
        lower: vec![c64::new(0.0, 0.0); n],
        notes,
    }
}

// ------------------------------------------------------------ peak picking

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Peak {
    pub index: usize,   // into the full frequency array
    pub channel: usize, // the response with the largest |H| there
    pub fn_hz: f64,
    pub zeta: f64,
}

/// SciPy's `find_peaks(x, prominence=least)`: the local maxima (a flat top's middle sample), each with its
/// prominence, those at least `least`. Returns (peaks, prominences).
pub fn find_peaks_prominent(x: &[f64], least: f64) -> (Vec<usize>, Vec<f64>) {
    let n = x.len();
    let mut peaks = Vec::new();
    let mut i = 1;
    while n >= 3 && i < n - 1 {
        if x[i - 1] < x[i] {
            let mut ahead = i + 1;
            while ahead < n - 1 && x[ahead] == x[i] {
                ahead += 1;
            }
            if x[ahead] < x[i] {
                peaks.push((i + ahead - 1) / 2);
                i = ahead;
            }
        }
        i += 1;
    }
    let mut kept = Vec::new();
    let mut proms = Vec::new();
    for &p in &peaks {
        // left: down to the first higher sample (or the start), the lowest on the way
        let mut left_min = x[p];
        let mut j = p as isize;
        while j >= 0 && x[j as usize] <= x[p] {
            left_min = left_min.min(x[j as usize]);
            j -= 1;
        }
        let mut right_min = x[p];
        let mut j = p;
        while j < n && x[j] <= x[p] {
            right_min = right_min.min(x[j]);
            j += 1;
        }
        let prom = x[p] - left_min.max(right_min);
        if prom >= least {
            kept.push(p);
            proms.push(prom);
        }
    }
    (kept, proms)
}

/// The mode indicator's peaks in the band with their half-power damping: at most `max_modes`, lowest first.
pub fn find_peaks(freqs: &[f64], h: &[Vec<c64>], band: (f64, f64), max_modes: usize) -> Vec<Peak> {
    let idx: Vec<usize> = band_mask(freqs, band)
        .iter()
        .enumerate()
        .filter_map(|(i, m)| m.then_some(i))
        .collect();
    if idx.len() < 3 {
        return vec![];
    }
    let rows: Vec<Vec<c64>> = idx.iter().map(|&i| h[i].clone()).collect();
    let mif: Vec<f64> = mode_indicator(&rows).iter().map(|v| v.max(1e-300).log10()).collect();
    let (found, proms) = find_peaks_prominent(&mif, PEAK_PROMINENCE);
    // the strongest max_modes (numpy's argsort reversed: on a tie, the later first)
    let mut by: Vec<usize> = (0..found.len()).collect();
    by.sort_by(|&a, &b| proms[a].total_cmp(&proms[b]));
    by.reverse();
    let mut chosen: Vec<usize> = by.into_iter().take(max_modes).map(|k| found[k]).collect();
    chosen.sort();
    let f: Vec<f64> = idx.iter().map(|&i| freqs[i]).collect();
    let mut peaks = Vec::new();
    for p in chosen {
        let g = idx[p];
        let c = argmax(&h[g].iter().map(|x| x.norm()).collect::<Vec<_>>());
        let mag: Vec<f64> = rows.iter().map(|r| r[c].norm()).collect();
        if let Some(zeta) = half_power_damping(&f, &mag, p) {
            peaks.push(Peak {
                index: g,
                channel: c,
                fn_hz: freqs[g],
                zeta,
            });
        }
    }
    peaks
}

/// ζ = (f₂ − f₁) / (2 f_p) from where |H| falls to peak / √2; with one side only, its half-width doubled.
pub fn half_power_damping(f: &[f64], mag: &[f64], p: usize) -> Option<f64> {
    let (f1, f2) = half_power_points(f, mag, p);
    let width = match (f1, f2) {
        (None, None) => return None,
        (Some(a), Some(b)) => b - a,
        _ => 2.0 * (f2.unwrap_or(f[p]) - f1.unwrap_or(f[p])),
    };
    Some(width.abs() / (2.0 * f[p]))
}

/// Where |H| falls to peak / √2 either side of line `p`, interpolated between lines (None: not inside the data).
pub fn half_power_points(f: &[f64], mag: &[f64], p: usize) -> (Option<f64>, Option<f64>) {
    let level = mag[p] / 2f64.sqrt();
    let mut f1 = None;
    let mut f2 = None;
    for i in (1..=p).rev() {
        if mag[i - 1] < level {
            f1 = Some(f[i - 1] + (level - mag[i - 1]) * (f[i] - f[i - 1]) / (mag[i] - mag[i - 1]));
            break;
        }
    }
    for i in p..mag.len().saturating_sub(1) {
        if mag[i + 1] < level {
            f2 = Some(f[i] + (mag[i] - level) * (f[i + 1] - f[i]) / (mag[i] - mag[i + 1]));
            break;
        }
    }
    (f1, f2)
}

pub fn peak_picking(freqs: &[f64], h: &[Vec<c64>], band: (f64, f64), max_modes: usize) -> Identification {
    let n = h.first().map_or(0, |r| r.len());
    let mut modes = Vec::new();
    for pk in find_peaks(freqs, h, band, max_modes) {
        let pole = pole_from(pk.fn_hz, pk.zeta);
        let wr = TWO_PI * pk.fn_hz;
        let k = c64::new(0.0, 2.0 * pk.zeta * wr * wr); // at resonance H = A / (2i ζ ω_r²)
        let a: Vec<c64> = h[pk.index].iter().map(|x| k * x).collect();
        modes.push(sdof_mode(pole, &a));
    }
    let notes = if modes.is_empty() {
        vec!["No peaks found in the band.".to_string()]
    } else {
        vec![]
    };
    empty(Method::Peak, n, modes, notes)
}

// -------------------------------------------------------------- circle fit

/// The least-squares (Kåsa) circle through complex points: (center, radius).
pub fn fit_circle(z: &[c64]) -> (c64, f64) {
    let a = FMat::<f64>::from_fn(z.len(), 3, |i, j| match j {
        0 => 2.0 * z[i].re,
        1 => 2.0 * z[i].im,
        _ => 1.0,
    });
    let b = FMat::<f64>::from_fn(z.len(), 1, |i, _| z[i].norm_sqr());
    let x = lstsq_real(&a, &b);
    let (ca, cb, cc) = (x[(0, 0)], x[(1, 0)], x[(2, 0)]);
    (c64::new(ca, cb), (cc + ca * ca + cb * cb).max(0.0).sqrt())
}

/// numpy's `lstsq` (rcond at its default) on real matrices, through the SVD.
pub fn lstsq_real(a: &FMat<f64>, b: &FMat<f64>) -> FMat<f64> {
    let svd = a.thin_svd().expect("an SVD");
    let (u, s, v) = (svd.U(), svd.S(), svd.V());
    let k = s.dim();
    let top = (0..k).map(|i| s[i]).fold(0.0f64, f64::max);
    let cut = top * a.nrows().max(a.ncols()) as f64 * f64::EPSILON;
    let mut x = FMat::<f64>::zeros(a.ncols(), b.ncols());
    for i in 0..k {
        if s[i] <= cut {
            continue;
        }
        for c in 0..b.ncols() {
            let beta: f64 = (0..a.nrows()).map(|r| u[(r, i)] * b[(r, c)]).sum::<f64>() / s[i];
            for r in 0..a.ncols() {
                x[(r, c)] += v[(r, i)] * beta;
            }
        }
    }
    x
}

/// numpy's `lstsq` on complex matrices, through the SVD.
pub fn lstsq_complex(a: &FMat<c64>, b: &FMat<c64>) -> FMat<c64> {
    let svd = a.thin_svd().expect("an SVD");
    let (u, s, v) = (svd.U(), svd.S(), svd.V());
    let k = s.dim();
    let top = (0..k).map(|i| s[i].re).fold(0.0f64, f64::max);
    let cut = top * a.nrows().max(a.ncols()) as f64 * f64::EPSILON;
    let mut x = FMat::<c64>::zeros(a.ncols(), b.ncols());
    for i in 0..k {
        if s[i].re <= cut {
            continue;
        }
        for c in 0..b.ncols() {
            let beta: c64 = (0..a.nrows()).map(|r| u[(r, i)].conj() * b[(r, c)]).sum::<c64>() / s[i].re;
            for r in 0..a.ncols() {
                x[(r, c)] += v[(r, i)] * beta;
            }
        }
    }
    x
}

/// Each peak's ω_r and ζ from the angles on the mobility circle; each response's constant locally.
pub fn circle_fit(freqs: &[f64], h: &[Vec<c64>], band: (f64, f64), max_modes: usize) -> Identification {
    let n = h.first().map_or(0, |r| r.len());
    let mut modes = Vec::new();
    let mut notes = Vec::new();
    let df = if freqs.len() > 1 {
        let mut d: Vec<f64> = freqs.windows(2).map(|w| w[1] - w[0]).collect();
        median(&mut d)
    } else {
        1.0
    };
    let mask = band_mask(freqs, band);
    for pk in find_peaks(freqs, h, band, max_modes) {
        let half = (3.0 * pk.zeta * pk.fn_hz).max(2.5 * df);
        let sel: Vec<usize> = (0..freqs.len())
            .filter(|&i| mask[i] && (freqs[i] - pk.fn_hz).abs() <= half)
            .collect();
        let (mut wr, mut zeta) = (TWO_PI * pk.fn_hz, pk.zeta);
        if sel.len() < MIN_CIRCLE_POINTS {
            notes.push(format!(
                "{} Hz: only {} lines on the circle; kept the peak-picking values.",
                g3(pk.fn_hz),
                sel.len()
            ));
        } else {
            let w: Vec<f64> = sel.iter().map(|&i| TWO_PI * freqs[i]).collect();
            let hc: Vec<c64> = sel.iter().map(|&i| h[i][pk.channel]).collect();
            let (a, b) = circle_parameters(&w, &hc, TWO_PI * pk.fn_hz, pk.zeta);
            if !(band.0..=band.1).contains(&(a / TWO_PI)) {
                notes.push(format!(
                    "{} Hz: the circle fit left the band; kept the peak-picking values.",
                    g3(pk.fn_hz)
                ));
            } else {
                (wr, zeta) = (a, b);
            }
        }
        let pole = pole_from(wr / TWO_PI, zeta);
        // each response: H_j = A_j / (ω_r² − ω² + 2i ζ ω_r ω) + B_j over the same lines
        let a: Vec<c64> = if sel.len() >= 2 {
            let basis = FMat::<c64>::from_fn(sel.len(), 2, |r, c| {
                if c == 1 {
                    return c64::new(1.0, 0.0);
                }
                let w = TWO_PI * freqs[sel[r]];
                c64::new(1.0, 0.0) / c64::new(wr * wr - w * w, 2.0 * zeta * wr * w)
            });
            let rhs = FMat::<c64>::from_fn(sel.len(), n, |r, j| h[sel[r]][j]);
            let coef = lstsq_complex(&basis, &rhs);
            (0..n).map(|j| coef[(0, j)]).collect()
        } else {
            let k = c64::new(0.0, 2.0 * zeta * wr * wr);
            h[pk.index].iter().map(|x| k * x).collect()
        };
        modes.push(sdof_mode(pole, &a));
    }
    if modes.is_empty() {
        notes.push("No peaks found in the band.".to_string());
    }
    empty(Method::Circle, n, modes, notes)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn wrap(a: f64) -> f64 {
    c64::new(a.cos(), a.sin()).arg()
}

/// (ω_r, ζ) from the angles of the mobility points about the fitted circle's center: Y − center turns by
/// −2 atan(x) from the resonance point, x = (ω² − ω_r²) / (2ζ ω_r ω); the resonance direction, ω_r and ζ are
/// fitted to the measured angles, ω_r within half to one and a half times the peak's, ζ within 1e-6 to 1.
pub fn circle_parameters(w: &[f64], h: &[c64], wr0: f64, zeta0: f64) -> (f64, f64) {
    let y: Vec<c64> = w.iter().zip(h).map(|(w, h)| c64::new(0.0, *w) * h).collect();
    let (centre, _) = fit_circle(&y);
    let phi: Vec<f64> = y.iter().map(|y| (y - centre).arg()).collect();
    let k = argmin(&w.iter().map(|x| (x - wr0).abs()).collect::<Vec<_>>());
    let lower = [f64::NEG_INFINITY, 0.5 * wr0, 1e-6];
    let upper = [f64::INFINITY, 1.5 * wr0, 1.0];
    let residual = |p: &[f64; 3]| -> Vec<f64> {
        let (phi_r, wr, zeta) = (p[0], p[1], p[2]);
        w.iter()
            .zip(&phi)
            .map(|(w, ph)| {
                let x = (w * w - wr * wr) / (2.0 * zeta * wr * w);
                wrap(ph - phi_r + 2.0 * x.atan())
            })
            .collect()
    };
    let jacobian = |p: &[f64; 3]| -> Vec<[f64; 3]> {
        let (wr, zeta) = (p[1], p[2]);
        w.iter()
            .map(|w| {
                let x = (w * w - wr * wr) / (2.0 * zeta * wr * w);
                let g = 2.0 / (1.0 + x * x);
                let dx_dwr = -(w * w + wr * wr) / (2.0 * zeta * wr * wr * w);
                let dx_dz = -x / zeta;
                [-1.0, g * dx_dwr, g * dx_dz]
            })
            .collect()
    };
    let clamp = |p: &mut [f64; 3]| {
        for i in 0..3 {
            p[i] = p[i].clamp(lower[i], upper[i]);
        }
    };
    let cost = |r: &[f64]| r.iter().map(|v| v * v).sum::<f64>();
    let mut p = [phi[k], wr0, zeta0.clamp(1e-4, 0.99)];
    let mut r = residual(&p);
    let mut c = cost(&r);
    let mut lambda = 1.0; // small first steps, as a trust region starts: the minimum nearest the peak
    for _ in 0..500 {
        let j = jacobian(&p);
        // scaled normal equations, (JᵀJ + λ diag(JᵀJ)) δ = −Jᵀr
        let mut a = [[0.0; 3]; 3];
        let mut g = [0.0; 3];
        for (row, ri) in j.iter().zip(&r) {
            for u in 0..3 {
                g[u] += row[u] * ri;
                for v in 0..3 {
                    a[u][v] += row[u] * row[v];
                }
            }
        }
        if g.iter().map(|x| x.abs()).fold(0.0, f64::max) < 1e-14 {
            break;
        }
        let mut improved = false;
        for _ in 0..30 {
            let m = FMat::<f64>::from_fn(3, 3, |u, v| {
                a[u][v] + if u == v { lambda * a[u][u].max(1e-30) } else { 0.0 }
            });
            let rhs = FMat::<f64>::from_fn(3, 1, |u, _| -g[u]);
            let d = m.partial_piv_lu().solve(&rhs);
            let mut q = [p[0] + d[(0, 0)], p[1] + d[(1, 0)], p[2] + d[(2, 0)]];
            clamp(&mut q);
            let rq = residual(&q);
            let cq = cost(&rq);
            if cq < c {
                let step = (0..3)
                    .map(|i| ((q[i] - p[i]) / p[i].abs().max(1e-12)).abs())
                    .fold(0.0, f64::max);
                let gain = c - cq;
                p = q;
                r = rq;
                c = cq;
                lambda = (lambda / 3.0).max(1e-12);
                improved = true;
                if step < 1e-13 || gain <= 1e-15 * c.max(1e-300) {
                    return (p[1], p[2]);
                }
                break;
            }
            lambda *= 4.0;
        }
        if !improved {
            break;
        }
    }
    (p[1], p[2])
}

// ------------------------------------------------------------------- LSCF

/// Poles of the LSCF fit at every model order (only physical ones: Im > 0, stable, in the band).
#[derive(Clone, Debug, PartialEq)]
pub struct Stabilization {
    pub orders: Vec<usize>,
    pub poles: Vec<Vec<c64>>,
    pub status: Vec<Vec<Stability>>,
    pub runs: Vec<Vec<usize>>, // per order and pole: consecutive lower orders it has stayed stable over
    pub band: (f64, f64),
}

impl Stabilization {
    pub fn pole(&self, order: usize, i: usize) -> c64 {
        let k = self.orders.iter().position(|o| *o == order).expect("an order fitted");
        self.poles[k][i]
    }
}

/// A common denominator of every order 1..max_order in z = e^{iω Δt}, Δt = 1/(2 f_max); each order's physical
/// poles. `real`: the numerators' coefficients real too, as a real system's FRF has.
pub fn lscf(freqs: &[f64], h: &[Vec<c64>], band: (f64, f64), max_order: usize, real: bool) -> Stabilization {
    common(freqs, h, band, max_order, real, true)
}

/// `lscf`'s model in powers of s = iω/ω_top (the rational fraction polynomial, Richardson and Formenti 1982).
pub fn lsrf(freqs: &[f64], h: &[Vec<c64>], band: (f64, f64), max_order: usize, real: bool) -> Stabilization {
    common(freqs, h, band, max_order, real, false)
}

/// The roots of Σ αᵣ zʳ (numpy's `roots` on α reversed: leading zeros dropped, trailing ones zero roots).
pub fn poly_roots(alpha: &[f64]) -> Vec<c64> {
    let top = alpha.iter().rposition(|a| *a != 0.0);
    let bottom = alpha.iter().position(|a| *a != 0.0);
    let (Some(top), Some(bottom)) = (top, bottom) else {
        return vec![];
    };
    let mut roots = vec![c64::new(0.0, 0.0); bottom];
    let p: Vec<f64> = alpha[bottom..=top].iter().rev().copied().collect(); // highest first
    let n = p.len() - 1;
    if n >= 1 {
        let a = FMat::<f64>::from_fn(n, n, |i, j| {
            if i == 0 {
                -p[j + 1] / p[0]
            } else if i == j + 1 {
                1.0
            } else {
                0.0
            }
        });
        roots.extend(a.eigenvalues().unwrap_or_default());
    }
    roots
}

fn common(
    freqs: &[f64],
    h: &[Vec<c64>],
    band: (f64, f64),
    max_order: usize,
    real: bool,
    z_domain: bool,
) -> Stabilization {
    let mask = band_mask(freqs, band);
    let sel: Vec<usize> = (0..freqs.len()).filter(|&i| mask[i]).collect();
    let f: Vec<f64> = sel.iter().map(|&i| freqs[i]).collect();
    let n = h.first().map_or(0, |r| r.len());
    let (lo, hi) = band;
    let f_top = if f.is_empty() {
        hi
    } else {
        f.iter().copied().fold(f64::MIN, f64::max)
    };
    let dt = 1.0 / (2.0 * f_top);
    let p_max = max_order.min(f.len().saturating_sub(1));
    let om = FMat::<c64>::from_fn(f.len(), p_max + 1, |i, r| {
        if z_domain {
            let a = TWO_PI * f[i] * dt * r as f64;
            c64::new(a.cos(), a.sin())
        } else {
            c64::new(0.0, f[i] / f_top).powi(r as i32)
        }
    });
    let part = |m: FMat<c64>| -> FMat<c64> {
        if real {
            FMat::from_fn(m.nrows(), m.ncols(), |i, j| c64::new(m[(i, j)].re, 0.0))
        } else {
            m
        }
    };
    let omh = om.adjoint().to_owned();
    let r0 = part(&omh * &om);
    let rms: Vec<f64> = (0..n)
        .map(|j| (sel.iter().map(|&i| h[i][j].norm_sqr()).sum::<f64>() / f.len().max(1) as f64).sqrt())
        .collect();
    let mut s_all = Vec::new();
    let mut t_all = Vec::new();
    for j in 0..n {
        let wj = 1.0 / if rms[j] > 0.0 { rms[j] } else { 1.0 };
        let hj: Vec<c64> = sel.iter().map(|&i| h[i][j] * wj).collect();
        let hom = FMat::<c64>::from_fn(f.len(), p_max + 1, |i, r| hj[i] * om[(i, r)]);
        let aom = FMat::<c64>::from_fn(f.len(), p_max + 1, |i, r| om[(i, r)] * hj[i].norm_sqr());
        let s = part(&omh * &hom);
        s_all.push(FMat::<c64>::from_fn(p_max + 1, p_max + 1, |a, b| -s[(a, b)]));
        t_all.push(part(&omh * &aom));
    }
    let mut out = Stabilization {
        orders: vec![],
        poles: vec![],
        status: vec![],
        runs: vec![],
        band,
    };
    for p in 1..=p_max {
        let k = p + 1;
        let r = r0.submatrix(0, 0, k, k).to_owned();
        let lu = r.partial_piv_lu();
        let mut m = FMat::<f64>::zeros(k, k);
        for (s, t) in s_all.iter().zip(&t_all) {
            let sp = s.submatrix(0, 0, k, k).to_owned();
            let x = lu.solve(&sp);
            let prod = sp.adjoint() * &x;
            for a in 0..k {
                for b in 0..k {
                    m[(a, b)] += (t[(a, b)] - prod[(a, b)]).re;
                }
            }
        }
        let mp = m.submatrix(0, 0, p, p).to_owned();
        let rhs = FMat::<f64>::from_fn(p, 1, |i, _| m[(i, p)]);
        let sol = mp.partial_piv_lu().solve(&rhs);
        if (0..p).any(|i| !sol[(i, 0)].is_finite()) {
            continue; // numpy's LinAlgError: a singular system
        }
        let mut alpha: Vec<f64> = (0..p).map(|i| -sol[(i, 0)]).collect();
        alpha.push(1.0);
        let z = poly_roots(&alpha);
        let lam: Vec<c64> = if z_domain {
            z.iter().filter(|z| z.norm() > 0.0).map(|z| z.ln() / dt).collect()
        } else {
            z.iter().map(|z| z * (TWO_PI * f_top)).collect()
        };
        let mut lam: Vec<c64> = lam
            .into_iter()
            .filter(|l| {
                let fnz = l.norm() / TWO_PI;
                l.im > 0.0 && l.re < 0.0 && fnz >= lo && fnz <= hi
            })
            .collect();
        lam.sort_by(|a, b| a.norm().total_cmp(&b.norm()));
        let (st, run) = classify(&lam, out.poles.last(), out.runs.last());
        out.orders.push(p);
        out.poles.push(lam);
        out.status.push(st);
        out.runs.push(run);
    }
    out
}

/// Each pole's stability against the order below's (`prev`, None at the first), and its run of them.
pub fn classify(lam: &[c64], prev: Option<&Vec<c64>>, prev_runs: Option<&Vec<usize>>) -> (Vec<Stability>, Vec<usize>) {
    let mut status = Vec::new();
    let mut runs = vec![0; lam.len()];
    for (i, l) in lam.iter().enumerate() {
        let Some(prev) = prev.filter(|p| !p.is_empty()) else {
            status.push(Stability::New);
            continue;
        };
        let j = argmin(&prev.iter().map(|q| (q.norm() - l.norm()).abs()).collect::<Vec<_>>());
        let df = (prev[j].norm() - l.norm()).abs() / l.norm();
        let (z0, z1) = (-prev[j].re / prev[j].norm(), -l.re / l.norm());
        let dz = (z1 - z0).abs() / z1.max(1e-12);
        if df > STABLE_FREQ {
            status.push(Stability::New);
        } else if dz > STABLE_DAMPING {
            status.push(Stability::Frequency);
        } else {
            status.push(Stability::Stable);
            runs[i] = prev_runs.expect("given with prev")[j] + 1;
        }
    }
    (status, runs)
}

/// (order, index) of one pole per column of the diagram stable over at least AUTO_RUN orders: stable poles within
/// STABLE_FREQ of each other are one column; each is represented by its pole with the longest run (the highest
/// order on a tie).
pub fn auto_select(stab: &Stabilization) -> Vec<(usize, usize)> {
    let mut stable: Vec<(f64, usize, usize, usize)> = Vec::new();
    for (k, &order) in stab.orders.iter().enumerate() {
        for (i, (l, st)) in stab.poles[k].iter().zip(&stab.status[k]).enumerate() {
            if *st == Stability::Stable && -l.re / l.norm() <= MAX_ZETA {
                stable.push((l.norm(), stab.runs[k][i], order, i));
            }
        }
    }
    stable.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(&b.3))
    });
    let mut columns: Vec<Vec<(f64, usize, usize, usize)>> = Vec::new();
    for item in stable {
        match columns.last_mut() {
            Some(col) if item.0 - col.last().unwrap().0 <= STABLE_FREQ * item.0 => col.push(item),
            _ => columns.push(vec![item]),
        }
    }
    let mut chosen = Vec::new();
    for col in columns {
        let mut orders: Vec<usize> = col.iter().map(|c| c.2).collect();
        orders.sort();
        orders.dedup();
        if orders.len() < AUTO_RUN {
            continue;
        }
        // Python's max: the first of the largest (run, order)
        let mut best = col[0];
        for c in &col[1..] {
            if (c.1, c.2) > (best.1, best.2) {
                best = *c;
            }
        }
        chosen.push((best.2, best.3));
    }
    chosen
}

/// Residues of the given poles and the residual terms, by linear least squares over the band. `real`: a pole's
/// conjugate has the conjugate residue (per response: Re R, Im R for each pole, U and L, real); not: every residue
/// its own, complex.
pub fn lsfd(freqs: &[f64], h: &[Vec<c64>], band: (f64, f64), poles: &[c64], real: bool) -> Identification {
    let mask = band_mask(freqs, band);
    let sel: Vec<usize> = (0..freqs.len()).filter(|&i| mask[i]).collect();
    let n = h.first().map_or(0, |r| r.len());
    if poles.is_empty() || sel.len() < 2 * poles.len() + 2 {
        let note = if poles.is_empty() {
            "No poles selected."
        } else {
            "Too few lines in the band for the poles selected."
        };
        return empty(Method::Lscf, n, vec![], vec![note.to_string()]);
    }
    let f: Vec<f64> = sel.iter().map(|&i| freqs[i]).collect();
    let hs: Vec<Vec<c64>> = sel.iter().map(|&i| h[i].clone()).collect();
    if !real {
        return complex_lsfd(&f, &hs, poles);
    }
    let m = poles.len();
    let basis = |i: usize, c: usize| -> c64 {
        let iw = c64::new(0.0, TWO_PI * f[i]);
        if c < 2 * m {
            let lam = poles[c / 2];
            let (a, b) = (c64::new(1.0, 0.0) / (iw - lam), c64::new(1.0, 0.0) / (iw - lam.conj()));
            if c.is_multiple_of(2) {
                a + b
            } else {
                c64::new(0.0, 1.0) * (a - b)
            }
        } else if c == 2 * m {
            c64::new(1.0, 0.0)
        } else {
            c64::new(-1.0 / (TWO_PI * f[i]).powi(2), 0.0)
        }
    };
    let x = stacked_lstsq(f.len(), 2 * m + 2, &basis, &hs);
    let modes = (0..m)
        .map(|r| {
            let rr: Vec<c64> = (0..n).map(|j| c64::new(x[(2 * r, j)], x[(2 * r + 1, j)])).collect();
            IdentifiedMode {
                pole: poles[r],
                minus: rr.iter().map(|v| v.conj()).collect(),
                plus: rr,
            }
        })
        .collect();
    Identification {
        method: Method::Lscf,
        modes,
        upper: (0..n).map(|j| c64::new(x[(2 * m, j)], 0.0)).collect(),
        lower: (0..n).map(|j| c64::new(x[(2 * m + 1, j)], 0.0)).collect(),
        notes: vec![],
    }
}

/// The real least squares of [Re B; Im B] x = [Re H; Im H], B's columns scaled to unit norm first (as the Python's).
fn stacked_lstsq(rows: usize, cols: usize, basis: &dyn Fn(usize, usize) -> c64, h: &[Vec<c64>]) -> FMat<f64> {
    let n = h.first().map_or(0, |r| r.len());
    let a = FMat::<f64>::from_fn(2 * rows, cols, |i, c| {
        let b = basis(i % rows, c);
        if i < rows { b.re } else { b.im }
    });
    let scale: Vec<f64> = (0..cols)
        .map(|c| (0..2 * rows).map(|i| a[(i, c)].powi(2)).sum::<f64>().sqrt())
        .collect();
    let a = FMat::<f64>::from_fn(2 * rows, cols, |i, c| a[(i, c)] / scale[c]);
    let rhs = FMat::<f64>::from_fn(
        2 * rows,
        n,
        |i, j| {
            if i < rows { h[i][j].re } else { h[i - rows][j].im }
        },
    );
    let x = lstsq_real(&a, &rhs);
    FMat::from_fn(cols, n, |c, j| x[(c, j)] / scale[c])
}

/// `lsfd` with every residue its own: R⁺ of λ, R⁻ of λ*, U and L, complex.
fn complex_lsfd(f: &[f64], h: &[Vec<c64>], poles: &[c64]) -> Identification {
    let n = h.first().map_or(0, |r| r.len());
    let m = poles.len();
    let cols = 2 * m + 2;
    let b = FMat::<c64>::from_fn(f.len(), cols, |i, c| {
        let iw = c64::new(0.0, TWO_PI * f[i]);
        if c < 2 * m {
            let lam = if c.is_multiple_of(2) {
                poles[c / 2]
            } else {
                poles[c / 2].conj()
            };
            c64::new(1.0, 0.0) / (iw - lam)
        } else if c == 2 * m {
            c64::new(1.0, 0.0)
        } else {
            c64::new(-1.0 / (TWO_PI * f[i]).powi(2), 0.0)
        }
    });
    let scale: Vec<f64> = (0..cols)
        .map(|c| (0..f.len()).map(|i| b[(i, c)].norm_sqr()).sum::<f64>().sqrt())
        .collect();
    let b = FMat::<c64>::from_fn(f.len(), cols, |i, c| b[(i, c)] / scale[c]);
    let rhs = FMat::<c64>::from_fn(f.len(), n, |i, j| h[i][j]);
    let x = lstsq_complex(&b, &rhs);
    let x = FMat::<c64>::from_fn(cols, n, |c, j| x[(c, j)] / scale[c]);
    let row = |c: usize| -> Vec<c64> { (0..n).map(|j| x[(c, j)]).collect() };
    Identification {
        method: Method::Lscf,
        modes: (0..m)
            .map(|r| IdentifiedMode {
                pole: poles[r],
                plus: row(2 * r),
                minus: row(2 * r + 1),
            })
            .collect(),
        upper: row(2 * m),
        lower: row(2 * m + 1),
        notes: vec![],
    }
}

// ------------------------------------------------------------- comparison

#[derive(Clone, Debug, PartialEq)]
pub struct ModeMatch {
    pub mode: Option<usize>,                // 1-based exact mode number; None: spurious
    pub exact: Option<c64>,                 // the exact pole
    pub identified: Option<IdentifiedMode>, // None: missed
    pub mac: f64,
}

/// MAC of each identified shape (rows) with each exact damped shape (columns), the exact read at `dofs` (None:
/// every mass).
pub fn mac_matrix(modes: &[IdentifiedMode], result: &ModalResult, dofs: Option<&[usize]>) -> Vec<Vec<f64>> {
    let exact: Vec<Vec<c64>> = result
        .modes
        .iter()
        .filter_map(|m| m.damped.as_ref())
        .map(|d| match dofs {
            None => d.shape.clone(),
            Some(dofs) => dofs.iter().map(|&i| d.shape[i]).collect(),
        })
        .collect();
    modes
        .iter()
        .map(|m| {
            let s = m.shape();
            exact.iter().map(|e| mac(&s, e)).collect()
        })
        .collect()
}

/// Identified modes paired with exact ones: best MAC first, frequencies within MATCH_FREQ. Exact modes left over
/// (below f_max) are missed; identified ones left over spurious. In order of |pole|.
pub fn match_modes(
    modes: &[IdentifiedMode],
    result: &ModalResult,
    f_max: f64,
    dofs: Option<&[usize]>,
) -> Vec<ModeMatch> {
    let exact: Vec<(usize, &crate::modal::ComplexMode)> = result
        .modes
        .iter()
        .filter_map(|m| m.damped.as_ref().map(|d| (m.index, d)))
        .collect();
    let macs = mac_matrix(modes, result, dofs);
    let mut order: Vec<(f64, usize, usize)> = (0..modes.len())
        .flat_map(|i| (0..exact.len()).map(move |j| (i, j)))
        .map(|(i, j)| (macs[i][j], i, j))
        .collect();
    order.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal)); // stable, as Python's sorted
    let mut pairs: Vec<Option<usize>> = vec![None; exact.len()];
    let mut used_i = vec![false; modes.len()];
    let mut used_j = vec![false; exact.len()];
    for (_, i, j) in order {
        if used_i[i] || used_j[j] {
            continue;
        }
        let fe = exact[j].1.fn_hz();
        if (modes[i].fn_hz() - fe).abs() > MATCH_FREQ * fe {
            continue;
        }
        pairs[j] = Some(i);
        used_i[i] = true;
        used_j[j] = true;
    }
    let mut out = Vec::new();
    for (j, (index, damped)) in exact.iter().enumerate() {
        if let Some(i) = pairs[j] {
            out.push(ModeMatch {
                mode: Some(*index),
                exact: Some(damped.eigenvalue),
                identified: Some(modes[i].clone()),
                mac: macs[i][j],
            });
        } else if damped.fn_hz() <= f_max {
            out.push(ModeMatch {
                mode: Some(*index),
                exact: Some(damped.eigenvalue),
                identified: None,
                mac: 0.0,
            });
        }
    }
    for (i, found) in modes.iter().enumerate() {
        if !used_i[i] {
            out.push(ModeMatch {
                mode: None,
                exact: None,
                identified: Some(found.clone()),
                mac: 0.0,
            });
        }
    }
    let pole = |r: &ModeMatch| -> f64 {
        match r.exact {
            Some(e) => e.norm(),
            None => r.identified.as_ref().expect("a spurious mode").pole.norm(),
        }
    };
    out.sort_by(|a, b| pole(a).total_cmp(&pole(b)));
    out
}

// ------------------------------------------------------------ complex or real modes

/// How far a shape's entries spread from a line through the origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complexity {
    pub mpc: f64,   // modal phase collinearity: 1 real, 0 spread evenly
    pub mpd: f64,   // mean phase deviation from the best-fit line, degrees, weighted by |ψ_i|
    pub angle: f64, // the best-fit line's angle, rad
}

/// MPC and MPD of a complex shape; both the same for ψ times any complex number.
pub fn complexity(psi: &[c64]) -> Complexity {
    let sxx: f64 = psi.iter().map(|p| p.re * p.re).sum();
    let syy: f64 = psi.iter().map(|p| p.im * p.im).sum();
    let sxy: f64 = psi.iter().map(|p| p.re * p.im).sum();
    let total = sxx + syy;
    if total <= 0.0 {
        return Complexity {
            mpc: 1.0,
            mpd: 0.0,
            angle: 0.0,
        };
    }
    let mpc = ((sxx - syy).powi(2) + 4.0 * sxy * sxy) / (total * total);
    let angle = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let turn = c64::new((-angle).cos(), (-angle).sin());
    let (mut num, mut den) = (0.0, 0.0);
    for p in psi {
        let t = p * turn;
        let mut dev = t.im.atan2(t.re).to_degrees();
        dev = (dev + 90.0).rem_euclid(180.0) - 90.0;
        if dev == -90.0 {
            dev = 90.0;
        }
        num += p.norm() * dev.abs();
        den += p.norm();
    }
    Complexity {
        mpc,
        mpd: num / den,
        angle,
    }
}

/// LSFD with real modes: each A_r / ((iω − λ)(iω − λ*)), A_r real, so R = A/(λ − λ*) is purely imaginary and only
/// its imaginary part is fitted, with the residual terms. The modes and the fit's FRF (a row a line).
pub fn real_mode_lsfd(freqs: &[f64], h: &[Vec<c64>], poles: &[c64]) -> (Vec<IdentifiedMode>, Vec<Vec<c64>>) {
    let n = h.first().map_or(0, |r| r.len());
    let m = poles.len();
    let basis = |i: usize, c: usize| -> c64 {
        let iw = c64::new(0.0, TWO_PI * freqs[i]);
        if c < m {
            let lam = poles[c];
            let (a, b) = (c64::new(1.0, 0.0) / (iw - lam), c64::new(1.0, 0.0) / (iw - lam.conj()));
            c64::new(0.0, 1.0) * (a - b)
        } else if c == m {
            c64::new(1.0, 0.0)
        } else {
            c64::new(-1.0 / (TWO_PI * freqs[i]).powi(2), 0.0)
        }
    };
    let x = stacked_lstsq(freqs.len(), m + 2, &basis, h);
    let modes = (0..m)
        .map(|r| IdentifiedMode {
            pole: poles[r],
            plus: (0..n).map(|j| c64::new(0.0, x[(r, j)])).collect(),
            minus: (0..n).map(|j| c64::new(0.0, -x[(r, j)])).collect(),
        })
        .collect();
    let fit = (0..freqs.len())
        .map(|i| {
            (0..n)
                .map(|j| (0..m + 2).map(|c| basis(i, c) * x[(c, j)]).sum())
                .collect()
        })
        .collect();
    (modes, fit)
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Method, Method::from_name);

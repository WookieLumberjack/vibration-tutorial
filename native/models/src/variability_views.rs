//! What Variability's panels show, `view_models/variability.py`'s panel functions, worked out from its live run and
//! its state with no egui: the ring drawn (`ring_picture`), the picked blade's free body and trace, the blades'
//! responses over the tuned ring's and the readout, and the three tabs (Scatter: `chains_view`; Ring modes:
//! `modes_view`; Forced: `forced_view`). Checked against the Python by `tests/golden/variability_views.json`.

use crate::Result;
use crate::chain::ChainSystem;
use crate::free_body::{Arrow, ArrowScale, FreeBody, arrow, fsum};
use crate::live_ring::{LiveRing, PERIODS};
use crate::modal_test_views::FORCE_FLOOR;
use crate::oscillator::TWO_PI;
use crate::plot::Curve;
use crate::text::{fixed, number as sig};
use crate::variability::{
    MonteCarlo, Ring, Scatter, amplification, amplification_curve, chain_modes, forced, linspace, monte_carlo,
    participation, ring_modes, sensitivity_sigma, sweep_grid, tuned_band, whitehead,
};
use crate::variability_trials::{FORCE, SWEEP_RATE, pattern_cov, sweep_span, tuned_amplitude, tuned_peak};

pub const TRACE_S: f64 = 3.0; // s of the run the trace shows (about 50 periods)
pub const SETTLED: f64 = 0.01; // the blades' amplitudes within this (relative) of steady: settled
pub const LEVELS: [f64; 7] = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]; // the Forced tab's mistuning levels
pub const SEEDS: u64 = 12; // mistuning patterns per level
pub const DISK_R: f64 = 1.0; // the disk's radius, display units
pub const BLADE_R: f64 = 1.6; // a blade's mass's, at rest
pub const MAX_SWING: f64 = 0.22; // display units: the largest blade's swing, drawn
pub const COLORS: usize = 8;
pub const ROUND_OFF: f64 = 1e-12; // a frequency's spread, relative, under which it's round-off (the Scatter tab's table)
pub const TIE: f64 = 1e-6; // blades within this of the largest, relative, are tied: the first is the worst

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0f64, |a, v| a.max(v.abs()))
}

/// The worst blade: the first within TIE of the largest, so round-off doesn't pick among a tuned ring's equals.
fn worst_blade(ratios: &[f64]) -> usize {
    let top = ratios.iter().fold(f64::NEG_INFINITY, |a, v| a.max(*v));
    ratios.iter().position(|v| *v >= top * (1.0 - TIE)).unwrap_or(0)
}

fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for (i, v) in values.iter().enumerate() {
        if *v > values[best] {
            best = i;
        }
    }
    best
}

// ------------------------------------------------------------- the ring drawn
/// The ring (display units, the disk's center at 0): each blade's spring to the disk, the coupling springs, the
/// blades' masses and each one's share of the largest response (`heat`, 0…1), the forces' arrows, the grips (name,
/// blade, x, y), the picked blade's mass; `swing` the scale's: display units a meter.
#[derive(Clone, Debug, PartialEq)]
pub struct RingPicture {
    pub springs: Curve,
    pub couplings: Curve,
    pub masses: Curve,
    pub heat: Vec<f64>,
    pub forces: Curve,
    pub spots: Vec<(String, usize, f64, f64)>,
    pub picked: Curve,
    pub swing: f64,
}

type Pt = [f64; 2];

fn add(a: Pt, b: Pt) -> Pt {
    [a[0] + b[0], a[1] + b[1]]
}

fn sub(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}

fn times(k: f64, a: Pt) -> Pt {
    [k * a[0], k * a[1]]
}

/// A spring from p0 to p1 (straight ends `end` of its length), then a gap (NaN).
fn zigzag(p0: Pt, p1: Pt, coils: usize, amp: f64, end: f64, xs: &mut Vec<f64>, ys: &mut Vec<f64>) {
    let d = sub(p1, p0);
    let length = d[0].hypot(d[1]);
    if length <= 0.0 {
        xs.extend([p0[0], f64::NAN]);
        ys.extend([p0[1], f64::NAN]);
        return;
    }
    let u = times(1.0 / length, d);
    let nrm = [-d[1] / length, d[0] / length];
    let inner = linspace(end, 1.0 - end, 2 * coils + 1);
    let mut s = vec![0.0, end];
    s.extend_from_slice(&inner[1..inner.len() - 1]);
    s.extend([1.0 - end, 1.0]);
    let m = s.len();
    for (i, si) in s.iter().enumerate() {
        let side = if i >= 2 && i < m - 2 {
            if (i - 2) % 2 == 0 { amp } else { -amp }
        } else {
            0.0
        };
        let p = add(add(p0, times(si * length, u)), times(side, nrm));
        xs.push(p[0]);
        ys.push(p[1]);
    }
    xs.push(f64::NAN);
    ys.push(f64::NAN);
}

/// An arrow from `at` along `vec`, with its head, then a gap.
fn arrow_path(at: Pt, vec: Pt, xs: &mut Vec<f64>, ys: &mut Vec<f64>) {
    let length = vec[0].hypot(vec[1]);
    if length < 1e-3 {
        return;
    }
    let tip = add(at, vec);
    let u = times(1.0 / length, vec);
    let nrm = [-u[1], u[0]];
    let head = 0.06f64.min(0.5 * length);
    let a = add(sub(tip, times(head, u)), times(0.5 * head, nrm));
    let b = sub(sub(tip, times(head, u)), times(0.5 * head, nrm));
    xs.extend([at[0], tip[0], f64::NAN, a[0], tip[0], b[0], f64::NAN]);
    ys.extend([at[1], tip[1], f64::NAN, a[1], tip[1], b[1], f64::NAN]);
}

/// Each blade's angle: blade 1 at the top, the rest clockwise.
pub fn angles(n: usize) -> Vec<f64> {
    (0..n)
        .map(|j| std::f64::consts::FRAC_PI_2 - TWO_PI * j as f64 / n as f64)
        .collect()
}

/// Each blade's share of the largest response so far: its fitted amplitude, or its peak while sweeping.
pub fn heat(run: &LiveRing) -> Vec<f64> {
    let size: Vec<f64> = if run.drive.sweep > 0.0 {
        run.peaks.clone()
    } else {
        match run.amplitudes(PERIODS) {
            Some(a) => a.iter().map(|v| v.norm()).collect(),
            None => run.peaks.clone(),
        }
    };
    let top = size.iter().fold(f64::NEG_INFINITY, |a, v| a.max(*v));
    if top > 0.0 {
        size.iter().map(|v| v / top).collect()
    } else {
        vec![0.0; run.n()]
    }
}

/// The ring now (or at `at`, scrubbed back), its blades swung `gain` display units a meter (within MAX_SWING).
pub fn ring_picture(run: &LiveRing, gain: f64, blade: usize, at: Option<f64>) -> RingPicture {
    let n = run.n();
    let mut x = run.x().to_vec();
    if let Some(at) = at {
        let len = run.record.len();
        if len > 0 {
            let i = run.record.t.partition_point(|t| *t < at).min(len - 1);
            x = run.record.row(i)[..n].to_vec();
        }
    }
    let a = angles(n);
    let radial: Vec<Pt> = a.iter().map(|t| [t.cos(), t.sin()]).collect();
    let tangent: Vec<Pt> = a.iter().map(|t| [t.sin(), -t.cos()]).collect(); // + clockwise
    let roots: Vec<Pt> = radial.iter().map(|r| times(DISK_R, *r)).collect();
    let masses: Vec<Pt> = (0..n)
        .map(|j| {
            let swing = (gain * x[j]).clamp(-MAX_SWING, MAX_SWING);
            add(times(BLADE_R, radial[j]), times(swing, tangent[j]))
        })
        .collect();
    let (mut sx, mut sy) = (Vec::new(), Vec::new());
    for j in 0..n {
        zigzag(
            roots[j],
            sub(masses[j], times(0.07, radial[j])),
            4,
            0.05,
            0.15,
            &mut sx,
            &mut sy,
        );
    }
    let pairs: Vec<(usize, usize)> = if n == 2 {
        vec![(0, 1)]
    } else {
        (0..n).map(|j| (j, (j + 1) % n)).collect()
    };
    let (mut cx, mut cy) = (Vec::new(), Vec::new());
    for &(j, k) in &pairs {
        let d = sub(masses[k], masses[j]);
        let gap = times(0.07 / d[0].hypot(d[1]).max(1e-9), d);
        zigzag(add(masses[j], gap), sub(masses[k], gap), 3, 0.03, 0.2, &mut cx, &mut cy);
    }
    let (mut fx, mut fy) = (Vec::new(), Vec::new());
    let forces = run.forces();
    for j in 0..n {
        let sign = if forces[j] > 0.0 {
            1.0
        } else if forces[j] < 0.0 {
            -1.0
        } else {
            0.0
        };
        arrow_path(
            add(masses[j], times(0.09 * sign, tangent[j])),
            times(0.25 * forces[j] / FORCE, tangent[j]),
            &mut fx,
            &mut fy,
        );
    }
    let mut spots: Vec<(String, usize, f64, f64)> = (0..n)
        .map(|j| {
            let mid = times(0.5, add(roots[j], masses[j]));
            ("blade".to_string(), j, mid[0], mid[1])
        })
        .collect();
    let (j0, j1) = pairs[0];
    let handle = add(
        times(0.5, add(masses[j0], masses[j1])),
        times(0.06, add(radial[j0], radial[j1])),
    );
    spots.push(("coupling".into(), 0, handle[0], handle[1]));
    let b = blade.min(n - 1);
    RingPicture {
        springs: Curve::new(sx, sy),
        couplings: Curve::new(cx, cy),
        masses: Curve::new(
            masses.iter().map(|p| p[0]).collect(),
            masses.iter().map(|p| p[1]).collect(),
        ),
        heat: heat(run),
        forces: Curve::new(fx, fy),
        spots,
        picked: Curve::point(masses[b][0], masses[b][1]),
        swing: gain,
    }
}

// ------------------------------------------------------------- the picked blade
fn floored(name: &str, symbol: &str, value: f64, role: &str, short: Option<&str>) -> Arrow {
    arrow(
        name,
        symbol,
        if value.abs() < FORCE_FLOOR { 0.0 } else { value },
        role,
        short,
    )
}

/// The forces on the picked blade now (+ clockwise): its spring to the disk, the coupling springs to its neighbors,
/// its damper, the engine-order force; their net is m a.
pub fn free_body(run: &LiveRing, blade: usize, scale: Option<&mut ArrowScale>) -> FreeBody {
    let n = run.n();
    let j = blade.min(n - 1);
    let (x, v) = (&run.z[..n], &run.z[n..]);
    let r = &run.ring;
    let kc = r.coupling * r.stiffness;
    let c = 2.0 * r.zeta * r.mass * TWO_PI * r.blade_hz();
    let mut arrows = vec![floored(
        "spring",
        "k(1 + δ)x",
        -run.stiffnesses()[j] * x[j],
        "energy.potential",
        Some("k"),
    )];
    if n == 2 {
        arrows.push(floored(
            "coupling",
            "kc(x₊ − x)",
            kc * (x[1 - j] - x[j]),
            "energy.potential",
            Some("kc"),
        ));
    } else {
        arrows.push(floored(
            "coupling behind",
            "kc(x₋ − x)",
            kc * (x[(j + n - 1) % n] - x[j]),
            "energy.potential",
            Some("kc₋"),
        ));
        arrows.push(floored(
            "coupling ahead",
            "kc(x₊ − x)",
            kc * (x[(j + 1) % n] - x[j]),
            "energy.potential",
            Some("kc₊"),
        ));
    }
    arrows.push(floored("damper", "cẋ", -c * v[j], "energy.dissipated", Some("c")));
    arrows.push(floored(
        "drive",
        "F cos(φ + 2πEj/N)",
        run.forces()[j],
        "force",
        Some("F"),
    ));
    let net = floored("net", "mẍ", fsum(arrows.iter().map(|a| a.value)), "strong", None);
    let top = largest(arrows.iter().chain(std::iter::once(&net)).map(|a| a.value));
    let k = match scale {
        Some(scale) => scale.update(run.t, top),
        None if top > 0.0 => 1.0 / top,
        None => 0.0,
    };
    FreeBody {
        arrows,
        net,
        scale: k,
        ..FreeBody::default()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TraceView {
    pub picked: Curve, // the picked blade's displacement (m)
    pub tuned: f64,    // m: the tuned ring's steady amplitude at this frequency (0 while sweeping)
    pub span: (f64, f64),
    pub top: f64, // m: the largest shown
}

pub fn trace(run: &LiveRing, blade: usize) -> TraceView {
    let n = run.n();
    let j = blade.min(n - 1);
    let r = &run.record;
    let end = run.t.max(TRACE_S);
    let span = (end - TRACE_S, end);
    let d = run.drive;
    let tuned = if d.sweep > 0.0 {
        0.0
    } else {
        d.force * tuned_amplitude(&run.ring, d.engine_order, d.freq)
    };
    let from = r.window_start(TRACE_S);
    if from >= r.len() {
        return TraceView {
            picked: Curve::empty(),
            tuned,
            span,
            top: tuned,
        };
    }
    let y = r.column(j, from);
    let top = largest(y.iter().copied()).max(tuned);
    TraceView {
        picked: Curve::new(r.t[from..].to_vec(), y),
        tuned,
        span,
        top,
    }
}

// ------------------------------------------------------------- the blades' responses
/// Each blade's response over the tuned ring's (blade j at j + 1): dwelling, its amplitude so far over the tuned
/// ring's steady one at this frequency; sweeping, its peak so far over the tuned ring's steady peak. `worst` (0-based)
/// and its ratio; `bound` Whitehead's; `error` how far the dwell's amplitudes are from steady (0 while sweeping);
/// empty before a whole period since the last change (dwelling).
#[derive(Clone, Debug, PartialEq)]
pub struct BladesView {
    pub bars: Curve,
    pub worst: usize,
    pub ratio: f64,
    pub bound: f64,
    pub error: f64,
    pub sweeping: bool,
    pub periods: usize,
}

impl BladesView {
    pub fn is_empty(&self) -> bool {
        self.bars.x.is_empty()
    }
}

pub fn blades_view(run: &LiveRing) -> BladesView {
    let (n, d) = (run.n(), run.drive);
    let bound = whitehead(n);
    let idx: Vec<f64> = (1..=n).map(|j| j as f64).collect();
    if d.sweep > 0.0 {
        let top = d.force * tuned_peak(&run.ring, d.engine_order);
        let ratios: Vec<f64> = if top > 0.0 {
            run.peaks.iter().map(|p| p / top).collect()
        } else {
            vec![0.0; n]
        };
        let worst = worst_blade(&ratios);
        return BladesView {
            ratio: ratios[worst],
            bars: Curve::new(idx, ratios),
            worst,
            bound,
            error: 0.0,
            sweeping: true,
            periods: 0,
        };
    }
    let Some(x) = run.amplitudes(PERIODS) else {
        return BladesView {
            bars: Curve::empty(),
            worst: 0,
            ratio: 0.0,
            bound,
            error: f64::INFINITY,
            sweeping: false,
            periods: 0,
        };
    };
    let tuned = d.force * tuned_amplitude(&run.ring, d.engine_order, d.freq);
    let size: Vec<f64> = x.iter().map(|v| v.norm()).collect();
    let ratios: Vec<f64> = if tuned > 0.0 {
        size.iter().map(|v| v / tuned).collect()
    } else {
        vec![0.0; n]
    };
    let exact: Vec<f64> = forced(&run.ring, d.engine_order, &[d.freq], &run.deltas)[0]
        .iter()
        .map(|v| d.force * v)
        .collect();
    let norm = |v: &[f64]| v.iter().map(|a| a * a).sum::<f64>().sqrt();
    let error = if exact.iter().any(|v| *v != 0.0) {
        let off: Vec<f64> = size.iter().zip(&exact).map(|(a, b)| a - b).collect();
        norm(&off) / norm(&exact)
    } else {
        0.0
    };
    let worst = worst_blade(&ratios);
    BladesView {
        ratio: ratios[worst],
        bars: Curve::new(idx, ratios),
        worst,
        bound,
        error,
        sweeping: false,
        periods: run.drive_periods().min(4),
    }
}

/// Where the drive is, how far the response has settled, and which blade takes most.
pub fn readout(run: &LiveRing, view: &BladesView) -> String {
    let d = run.drive;
    let pattern = pattern_cov(&run.deltas);
    let ring_text = if pattern > 0.0 {
        format!(
            "{} blades, coupling {} %, the blades' stiffnesses {} % RMS apart",
            run.n(),
            sig(100.0 * run.ring.coupling, 3),
            sig(pattern, 2)
        )
    } else {
        format!(
            "{} blades, coupling {} %, tuned",
            run.n(),
            sig(100.0 * run.ring.coupling, 3)
        )
    };
    if view.sweeping {
        let (lo, hi) = sweep_span(&run.ring);
        let place = if d.freq >= d.to {
            "swept to the end".to_string()
        } else {
            format!(
                "sweeping, now {} Hz of {} to {}",
                sig(d.freq, 4),
                sig(lo, 4),
                sig(hi, 4)
            )
        };
        return format!(
            "{ring_text}; engine order {}, {place}. The worst blade so far, blade {}, peaks at {} times the tuned \
             ring's steady peak (Whitehead's bound {}; a sweep at {} Hz/s reaches about 93 % of steady).",
            d.engine_order,
            view.worst + 1,
            fixed(view.ratio, 2),
            fixed(view.bound, 2),
            sig(SWEEP_RATE, 3)
        );
    }
    if view.is_empty() {
        return format!("{ring_text}. Waiting for a whole period of the force since the last change.");
    }
    let state = if view.error > SETTLED {
        format!(
            "Building: {} period{} in, {} % from steady",
            view.periods,
            if view.periods != 1 { "s" } else { "" },
            sig(100.0 * view.error, 2)
        )
    } else {
        "Settled".to_string()
    };
    let least = view.bars.y.iter().fold(f64::INFINITY, |a, v| a.min(*v));
    format!(
        "{state}. {ring_text}; engine order {} at {} Hz. Blade {} answers {} times the tuned ring's amplitude, the \
         least {} times.",
        d.engine_order,
        sig(d.freq, 4),
        view.worst + 1,
        fixed(view.ratio, 2),
        fixed(least, 2)
    )
}

// ------------------------------------------------------------- the Scatter tab
/// The receptance's frequencies: from under the lowest mode to over the highest (900, spaced evenly in log).
pub fn frf_grid(system: &ChainSystem) -> Result<Vec<f64>> {
    let f0 = chain_modes(&system.linear())?.0;
    let lo = f0.iter().find(|f| **f > 1e-6).map_or(0.1, |f| 0.3 * f);
    let last = *f0.last().expect("a mode");
    let hi = if last > 0.0 { 1.8 * last } else { 10.0 };
    Ok(geomspace(lo, hi, 900))
}

/// `np.geomspace(a, b, n)`: evenly in log, its ends exact.
pub fn geomspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let mut out: Vec<f64> = linspace(a.log10(), b.log10(), n)
        .iter()
        .map(|e| 10f64.powf(*e))
        .collect();
    if let (Some(first), true) = (out.first_mut(), n > 0) {
        *first = a;
    }
    if let Some(last) = out.last_mut() {
        *last = b;
    }
    out
}

/// The scattered chains, the top mass's receptance.
pub fn chains(system: &ChainSystem, sc: Scatter, count: usize, f: &[f64]) -> Result<MonteCarlo> {
    let n = system.n();
    monte_carlo(system, sc, count, f, n - 1, n - 1, 1)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Histogram {
    pub edges: Vec<f64>,   // the bins' edges, one more than
    pub density: Vec<f64>, // their densities (a step curve's)
    pub normal: Curve,     // the first-order normal curve (empty if σ is 0)
    pub role: String,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChainsView {
    pub low: Curve,
    pub high: Curve,
    pub samples: Vec<Curve>,
    pub nominal: Curve,
    pub head: Vec<String>, // the table's: mode, nominal, mean, σ (Monte Carlo), σ (first order), σ/f
    pub rows: Vec<Vec<String>>, // a mode a row
    pub peak: String,      // the band at the nominal peak, under the table
    pub histograms: Vec<Histogram>,
    pub span: f64, // % either side
    pub note: String,
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// The population standard deviation (`np.std`).
fn std(v: &[f64]) -> f64 {
    let m = mean(v);
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64).sqrt()
}

/// `np.histogram(values, edges, density=True)`'s densities: each bin half-open but the last.
fn histogram(values: &[f64], edges: &[f64]) -> Vec<f64> {
    let bins = edges.len() - 1;
    let mut counts = vec![0usize; bins];
    let (lo, hi) = (edges[0], edges[bins]);
    for v in values {
        if *v < lo || *v > hi {
            continue;
        }
        let k = edges.partition_point(|e| e <= v).saturating_sub(1).min(bins - 1);
        counts[k] += 1;
    }
    let total: usize = counts.iter().sum();
    (0..bins)
        .map(|k| counts[k] as f64 / (total as f64 * (edges[k + 1] - edges[k])))
        .collect()
}

pub fn chains_view(system: &ChainSystem, sc: Scatter, f: &[f64], mc: &MonteCarlo) -> Result<ChainsView> {
    let n = system.n();
    let (low, high) = mc.band(5.0, 95.0);
    let samples = mc
        .frf
        .iter()
        .take(5)
        .map(|row| Curve::new(f.to_vec(), row.clone()))
        .collect();
    let sigma = sensitivity_sigma(system, sc)?;
    let column = |r: usize| mc.freqs.iter().map(|row| row[r]).collect::<Vec<f64>>();
    let rows = (0..n)
        .map(|r| {
            let col = column(r);
            // chains whose masses and springs don't scatter share their frequencies: their spread is round-off
            let spread = std(&col);
            let spread = if spread <= ROUND_OFF * mc.nominal_freqs[r] {
                0.0
            } else {
                spread
            };
            vec![
                (r + 1).to_string(),
                sig(mc.nominal_freqs[r], 4),
                sig(mean(&col), 4),
                sig(spread, 3),
                sig(sigma[r], 3),
                format!("{} %", sig(100.0 * spread / mc.nominal_freqs[r], 3)),
            ]
        })
        .collect();
    let peak = argmax(&mc.nominal_frf);
    let peak_text = format!(
        "At the nominal peak ({} Hz) the band spans {} to {} times the nominal receptance; {} chains.",
        sig(f[peak], 3),
        sig(low[peak] / mc.nominal_frf[peak], 2),
        sig(high[peak] / mc.nominal_frf[peak], 2),
        mc.freqs.len()
    );
    let modes = mc.nominal_freqs.len();
    let dev: Vec<Vec<f64>> = mc
        .freqs
        .iter()
        .map(|row| {
            (0..modes)
                .map(|r| 100.0 * (row[r] / mc.nominal_freqs[r] - 1.0))
                .map(|d| if d.abs() < 1e-7 { 0.0 } else { d }) // round-off (%), counted in the bins at 0
                .collect()
        })
        .collect();
    let pct: Vec<f64> = (0..modes).map(|r| 100.0 * sigma[r] / mc.nominal_freqs[r]).collect();
    let span = largest(dev.iter().flatten().copied()).max(1e-3) * 1.1;
    let edges = linspace(-span, span, 41);
    let x = linspace(-span, span, 300);
    let histograms = (0..modes.min(4))
        .map(|r| {
            let col: Vec<f64> = dev.iter().map(|row| row[r]).collect();
            let normal = if pct[r] > 0.0 {
                Curve::new(
                    x.clone(),
                    x.iter()
                        .map(|v| (-0.5 * (v / pct[r]).powi(2)).exp() / (pct[r] * (TWO_PI).sqrt()))
                        .collect(),
                )
            } else {
                Curve::empty()
            };
            Histogram {
                density: histogram(&col, &edges),
                edges: edges.clone(),
                normal,
                role: format!("mode.{}", r % COLORS),
                name: format!("mode {}", r + 1),
            }
        })
        .collect();
    Ok(ChainsView {
        low: Curve::new(f.to_vec(), low),
        high: Curve::new(f.to_vec(), high),
        samples,
        nominal: Curve::new(f.to_vec(), mc.nominal_frf.clone()),
        head: [
            "mode",
            "nominal (Hz)",
            "mean",
            "σ (Monte Carlo)",
            "σ (first order)",
            "σ/f",
        ]
        .map(String::from)
        .to_vec(),
        rows,
        peak: peak_text,
        histograms,
        span,
        note:
            "Solid: the scattered chains' frequency deviations from nominal; dashed: the first-order normal curve. A \
               mode with σ = 0 doesn't move."
                .into(),
    })
}

// ------------------------------------------------------------- the Ring modes tab
#[derive(Clone, Debug, PartialEq)]
pub struct ModesView {
    pub tuned: Curve,    // the chosen mode's blade amplitudes, tuned (largest 1)
    pub mistuned: Curve, // and the live ring's
    pub pn_tuned: Curve, // each mode's frequency and participation number, tuned
    pub pn_mistuned: Curve,
    pub now: Curve, // the chosen mode's, mistuned
    pub n: usize,
    pub note: String,
}

pub fn modes_view(r: &Ring, d: &[f64], mode: usize) -> Result<ModesView> {
    let n = r.blades;
    let m = mode.clamp(1, n) - 1;
    let (ft, pt) = ring_modes(r, &vec![0.0; n])?;
    let (fm, pm) = ring_modes(r, d)?;
    let x: Vec<f64> = (1..=n).map(|j| j as f64).collect();
    let (nt, nm) = (participation(&pt), participation(&pm));
    let (lo, hi) = tuned_band(r);
    let cov = pattern_cov(d);
    let note = format!(
        "Mode {}: tuned {} Hz, moving {} blades; this ring {} Hz, moving {}. The tuned band runs {} to {} Hz; the \
         blades {} % RMS apart against a coupling of {} % (ratio {}).",
        m + 1,
        sig(ft[m], 4),
        sig(nt[m], 2),
        sig(fm[m], 4),
        sig(nm[m], 2),
        sig(lo, 4),
        sig(hi, 4),
        sig(cov, 2),
        sig(100.0 * r.coupling, 3),
        sig(cov / (100.0 * r.coupling), 2)
    );
    let shape = |phi: &vib_kernels::linalg::Mat| {
        let col: Vec<f64> = (0..n).map(|j| phi.at(j, m)).collect();
        let top = largest(col.iter().copied());
        col.iter().map(|v| v / top).collect::<Vec<f64>>()
    };
    Ok(ModesView {
        tuned: Curve::new(x.clone(), shape(&pt)),
        mistuned: Curve::new(x, shape(&pm)),
        pn_tuned: Curve::new(ft, nt),
        now: Curve::point(fm[m], nm[m]),
        pn_mistuned: Curve::new(fm, nm),
        n,
        note,
    })
}

// ------------------------------------------------------------- the Forced tab
#[derive(Clone, Debug, PartialEq)]
pub struct ForcedView {
    pub f: Vec<f64>,
    pub blades: Vec<Curve>, // each blade's steady amplitude over the sweep, m/N
    pub tuned: Curve,
    pub mean: Curve, // the amplification against mistuning (%), mean over SEEDS patterns
    pub top: Curve,  // and the worst pattern's
    pub now: Curve,  // the live ring's pattern: its scatter, its amplification
    pub bound: f64,
    pub note: String,
}

/// The amplification against mistuning for a ring of `blades` at `coupling`: (mean, worst) at each of LEVELS.
pub fn curve(blades: usize, coupling: f64, engine_order: i64) -> (Vec<f64>, Vec<f64>) {
    let ring = Ring {
        blades,
        coupling,
        ..Ring::default()
    };
    amplification_curve(&ring, engine_order, &LEVELS, SEEDS)
}

/// The Forced tab, its amplification curve (`curve`, slow: the page keeps it) given.
pub fn forced_view(r: &Ring, d: &[f64], engine_order: i64, amp: &(Vec<f64>, Vec<f64>)) -> ForcedView {
    let n = r.blades;
    let f = sweep_grid(r, 900);
    let x = forced(r, engine_order, &f, d);
    let tuned = forced(r, engine_order, &f, &vec![0.0; n]);
    let (mean, top) = amp;
    let levels: Vec<f64> = LEVELS.iter().map(|l| 100.0 * l).collect();
    let a = amplification(r, engine_order, d);
    let cov = pattern_cov(d);
    let bound = whitehead(n);
    let worst = argmax(top);
    let note = format!(
        "This ring's pattern ({} % RMS): the worst blade peaks at {} times the tuned ring's. Over {} patterns a level \
         the worst reaches {} (at {} %); Whitehead's bound for {} blades is {} (dotted).",
        sig(cov, 2),
        fixed(a, 2),
        SEEDS,
        fixed(top.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v)), 2),
        sig(levels[worst], 3),
        n,
        fixed(bound, 2)
    );
    ForcedView {
        blades: (0..n)
            .map(|j| Curve::new(f.clone(), x.iter().map(|row| row[j]).collect()))
            .collect(),
        tuned: Curve::new(
            f.clone(),
            tuned
                .iter()
                .map(|row| row.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v)))
                .collect(),
        ),
        mean: Curve::new(levels.clone(), mean.clone()),
        top: Curve::new(levels.clone(), top.clone()),
        now: if cov > 0.0 {
            Curve::point(cov.max(levels[0]), a)
        } else {
            Curve::empty()
        },
        f,
        bound,
        note,
    }
}

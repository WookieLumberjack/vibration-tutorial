//! Modal parameters from a running rotor's 1X vectors: the *Rotor measurements* page's fits, mirroring
//! `core/rotor_fits.py`.
//!
//! A run-up or coast-down gives each sensor's 1X vector against the speed (`rotor_measurements`). What's fitted:
//!
//! - **Prepared** (`prepare`): sorted by speed, a velocity's vectors integrated to a displacement's if asked, the
//!   slow-roll vector taken off if given, then **weighted** (`Weight`): as measured, or over Ω² (an unbalance's
//!   response over Ω² is the FRF times its fixed U).
//! - **Methods** (`Method`), each over a band of speeds round a critical: *half-power* (API 684's amplification
//!   factor), *phase slope* (the steepest climb of the lag, ζ = 1/(Ω_n dφ/dΩ)), the *circle fit* (Kennedy–Pancu),
//!   and *LSCF* or *LSRF* with LSFD (a common denominator, its poles chosen from the stabilization diagram by
//!   `run_select`, columns of poles stable in frequency over `AUTO_RUN` orders, or the reader's picks). The swept
//!   fit, which models the run, is `rotor_swept_fit`.
//! - **Compared** (`compare`): each exact critical against the found mode nearest it.
//! - **MAC against speed** (`mac_by_speed`, `exact_grid` + `mac_on_grid`), `auto_mac` and `shape_mac`.
//!
//! Golden-checked by `tests/rotor_fits.rs` against `tests/golden/rotor_fits.json`.

use faer::c64;

use crate::identification::{
    self as ident, AUTO_RUN, MAX_ZETA, MIN_CIRCLE_POINTS, STABLE_FREQ, Stability, Stabilization,
};
use crate::rotor_builder::{Assembly, REDUCED, RPM, modes};
use crate::rotor_builder_sweep::Critical;
use crate::rotor_measurements::{Kind, Sensor, integrate, rows};
use crate::rotor_sweep::lag_degrees;

/// Vectors a phase slope is fitted over.
pub const SLOPE_POINTS: usize = 5;
/// LSCF's highest order.
pub const MAX_ORDER: usize = 24;
/// A found mode further than this share of the critical's speed from it isn't that critical.
pub const MATCH: f64 = 0.1;
/// Exact modes the MAC against speed compares with.
pub const MAC_BRANCHES: usize = 6;
/// A circle fit's ζ outside these ran to its bounds: there was no circle to fit.
pub const CIRCLE_ZETA: (f64, f64) = (1e-5, 0.9);
/// A phase slope's ζ above this: the phase barely climbs, no critical in the band for that sensor.
pub const FLAT: f64 = 0.5;
/// The exact modes' speed grid: this many evenly over the run.
pub const GRID_POINTS: usize = 120;
/// And this many more within GRID_SPAN of each critical, where the MAC turns fastest.
pub const GRID_NEAR: usize = 30;
pub const GRID_SPAN: f64 = 0.08;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weight {
    None,
    Unbalance,
}

impl Weight {
    pub const ALL: [Weight; 2] = [Weight::None, Weight::Unbalance];

    pub fn name(self) -> &'static str {
        match self {
            Weight::None => "As measured",
            Weight::Unbalance => "Over Ω² (unbalance)",
        }
    }

    /// The Python's member name.
    pub fn key(self) -> &'static str {
        match self {
            Weight::None => "NONE",
            Weight::Unbalance => "UNBALANCE",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    HalfPower,
    PhaseSlope,
    Circle,
    Lsrf,
    Lscf,
    /// `rotor_swept_fit`: needs the legs' ramps, so the page fits it, not `fit`.
    Swept,
}

impl Method {
    pub const ALL: [Method; 6] = [
        Method::HalfPower,
        Method::PhaseSlope,
        Method::Circle,
        Method::Lsrf,
        Method::Lscf,
        Method::Swept,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Method::HalfPower => "Half-power",
            Method::PhaseSlope => "Phase slope",
            Method::Circle => "Circle fit",
            Method::Lsrf => "LSRF (rational fraction)",
            Method::Lscf => "LSCF (PolyMAX)",
            Method::Swept => "Swept (run modeled)",
        }
    }

    /// The Python's member name.
    pub fn key(self) -> &'static str {
        match self {
            Method::HalfPower => "HALF_POWER",
            Method::PhaseSlope => "PHASE_SLOPE",
            Method::Circle => "CIRCLE",
            Method::Lsrf => "LSRF",
            Method::Lscf => "LSCF",
            Method::Swept => "SWEPT",
        }
    }

    pub fn from_key(key: &str) -> Option<Method> {
        Method::ALL.into_iter().find(|m| m.key() == key)
    }

    /// One sensor, one mode.
    pub fn single(self) -> bool {
        matches!(self, Method::HalfPower | Method::PhaseSlope | Method::Circle)
    }

    /// A common denominator: a stabilization diagram, all sensors or one.
    pub fn poles(self) -> bool {
        matches!(self, Method::Lsrf | Method::Lscf)
    }
}

/// The vectors as fitted: speeds ascending (rpm), [speed][sensor], displacements where integrated, weighted.
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub rpm: Vec<f64>,
    pub vectors: Vec<Vec<c64>>,
    pub weight: Weight,
}

impl Prepared {
    pub fn band(&self, lo: f64, hi: f64) -> Vec<bool> {
        self.rpm.iter().map(|r| *r >= lo && *r <= hi).collect()
    }

    fn band_index(&self, lo: f64, hi: f64) -> Vec<usize> {
        (0..self.rpm.len())
            .filter(|i| self.rpm[*i] >= lo && self.rpm[*i] <= hi)
            .collect()
    }

    pub fn sensors(&self) -> usize {
        self.vectors.first().map_or(0, Vec::len)
    }

    fn column(&self, idx: &[usize], sensor: usize) -> Vec<c64> {
        idx.iter().map(|i| self.vectors[*i][sensor]).collect()
    }
}

/// A leg's vectors ready to fit: sorted, velocities integrated (`integrated`), the slow-roll vector (measured at
/// `slow_rpm`) taken off if given, then weighted.
pub fn prepare(
    rpm: &[f64],
    vectors: &[Vec<c64>],
    sensors: &[Sensor],
    slow_roll: Option<&[c64]>,
    slow_rpm: f64,
    integrated: bool,
    weight: Weight,
) -> Prepared {
    let mut order: Vec<usize> = (0..rpm.len()).collect();
    order.sort_by(|a, b| rpm[*a].total_cmp(&rpm[*b])); // stable
    let r: Vec<f64> = order.iter().map(|i| rpm[*i]).collect();
    let mut v: Vec<Vec<c64>> = order.iter().map(|i| vectors[*i].clone()).collect();
    let velocity: Vec<bool> = sensors.iter().map(|s| s.kind == Kind::Velocity).collect();
    let mut slow = slow_roll.map(<[c64]>::to_vec);
    if integrated && velocity.iter().any(|x| *x) {
        let done = integrate(&v, &r);
        for (row, d) in v.iter_mut().zip(&done) {
            for (j, is) in velocity.iter().enumerate() {
                if *is {
                    row[j] = d[j];
                }
            }
        }
        if let Some(slow) = slow.as_mut() {
            let d = integrate(std::slice::from_ref(slow), &[slow_rpm]);
            for (j, is) in velocity.iter().enumerate() {
                if *is {
                    slow[j] = d[0][j];
                }
            }
        }
    }
    if let Some(slow) = &slow {
        for row in v.iter_mut() {
            for (x, s) in row.iter_mut().zip(slow) {
                *x -= s;
            }
        }
    }
    if weight == Weight::Unbalance {
        for (row, r) in v.iter_mut().zip(&r) {
            let w2 = (r * RPM).powi(2);
            for x in row.iter_mut() {
                *x /= w2;
            }
        }
    }
    Prepared {
        rpm: r,
        vectors: v,
        weight,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Found {
    /// The damped critical speed: where its damped frequency meets 1X.
    pub rpm: f64,
    pub zeta: f64,
    /// At the sensors.
    pub shape: Vec<c64>,
    /// The sensor a single-sensor fit used.
    pub sensor: Option<usize>,
}

/// What a single-sensor method read off the data, to draw on its plot, in the prepared vectors' units.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Inputs {
    /// Half-power's peak (rpm, |V|).
    pub peak: Option<(f64, f64)>,
    /// Its half-power speeds (None: that side not reached).
    pub half: (Option<f64>, Option<f64>),
    /// Phase slope's steepest point (rpm, lag in degrees, unwrapped as fitted) and its slope (degrees per rpm).
    pub steep: Option<(f64, f64, f64)>,
    /// The speeds it fitted the slope over.
    pub window: Option<(f64, f64)>,
    /// The circle fit's points.
    pub points: Option<Vec<c64>>,
    /// Its circle (center, radius).
    pub circle: Option<(c64, f64)>,
    /// The vector nearest its Ω_n.
    pub resonance: Option<c64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpeedFit {
    pub method: Method,
    pub found: Vec<Found>,
    /// (rpm, vectors [speed][sensor]): LSCF's synthesized fit.
    pub curve: Option<(Vec<f64>, Vec<Vec<c64>>)>,
    pub stabilization: Option<Stabilization>,
    /// LSCF: the diagram's poles used, (order, index).
    pub chosen: Vec<(usize, usize)>,
    /// LSCF: each found mode's column, in orders (`column_span`).
    pub spans: Vec<usize>,
    /// LSCF: each found mode's column's poles stable in damping too.
    pub damped: Vec<usize>,
    /// What went wrong, as codes the page words: "few", "edge", "no climb", "flat", "no circle", "unstable";
    /// LSFD's own sentences pass through.
    pub notes: Vec<String>,
    pub inputs: Option<Inputs>,
}

impl SpeedFit {
    fn new(method: Method) -> Self {
        Self {
            method,
            found: Vec::new(),
            curve: None,
            stabilization: None,
            chosen: Vec::new(),
            spans: Vec::new(),
            damped: Vec::new(),
            notes: Vec::new(),
            inputs: None,
        }
    }

    fn note(&mut self, s: &str) {
        self.notes.push(s.into());
    }
}

// ------------------------------------------------------------------ single-sensor methods

fn first_max(x: &[f64]) -> usize {
    let mut best = 0;
    for (i, v) in x.iter().enumerate() {
        if *v > x[best] {
            best = i;
        }
    }
    best
}

fn peak(p: &Prepared, sensor: usize, lo: f64, hi: f64) -> Option<(Vec<usize>, usize)> {
    let idx = p.band_index(lo, hi);
    if idx.len() < 3 {
        return None;
    }
    let mag: Vec<f64> = idx.iter().map(|i| p.vectors[*i][sensor].norm()).collect();
    let k = first_max(&mag);
    let at = idx[k];
    Some((idx, at))
}

/// API 684's half-power: AF = N_c/(N₂ - N₁), ζ = 1/(2 AF), on one sensor's amplitude in the band.
pub fn half_power(p: &Prepared, sensor: usize, lo: f64, hi: f64) -> SpeedFit {
    let mut out = SpeedFit::new(Method::HalfPower);
    let Some((idx, k)) = peak(p, sensor, lo, hi) else {
        out.note("few");
        return out;
    };
    let r: Vec<f64> = idx.iter().map(|i| p.rpm[*i]).collect();
    let mag: Vec<f64> = idx.iter().map(|i| p.vectors[*i][sensor].norm()).collect();
    let at = k - idx[0];
    let zeta = ident::half_power_damping(&r, &mag, at);
    out.inputs = Some(Inputs {
        peak: Some((p.rpm[k], mag[at])),
        half: ident::half_power_points(&r, &mag, at),
        ..Inputs::default()
    });
    let Some(zeta) = zeta else {
        out.note("edge");
        return out;
    };
    out.found.push(Found {
        rpm: p.rpm[k],
        zeta,
        shape: p.vectors[k].clone(),
        sensor: Some(sensor),
    });
    out
}

/// API 684's amplification factor, 1/(2ζ).
pub fn amplification(zeta: f64) -> f64 {
    if zeta > 0.0 { 1.0 / (2.0 * zeta) } else { f64::INFINITY }
}

/// A straight line's slope fitted to (x, y) by least squares: numpy's `polyfit(x, y, 1)[0]`.
fn slope(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let sxy: f64 = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum();
    let sxx: f64 = x.iter().map(|a| (a - mx).powi(2)).sum();
    sxy / sxx
}

/// The critical where the lag climbs fastest, ζ = 1/(Ω_n dφ/dΩ) there (φ in rad, Ω in rpm).
pub fn phase_slope(p: &Prepared, sensor: usize, lo: f64, hi: f64) -> SpeedFit {
    let mut out = SpeedFit::new(Method::PhaseSlope);
    let idx = p.band_index(lo, hi);
    if idx.len() < SLOPE_POINTS + 2 {
        out.note("few");
        return out;
    }
    let r: Vec<f64> = idx.iter().map(|i| p.rpm[*i]).collect();
    let phi: Vec<f64> = lag_degrees(&p.column(&idx, sensor), None)
        .into_iter()
        .map(f64::to_radians)
        .collect();
    let half = SLOPE_POINTS / 2;
    let slopes: Vec<f64> = (half..r.len() - half)
        .map(|i| slope(&r[i - half..=i + half], &phi[i - half..=i + half]))
        .collect();
    let j = first_max(&slopes);
    let i = j + half;
    out.inputs = Some(Inputs {
        steep: Some((r[i], phi[i].to_degrees(), slopes[j].to_degrees())),
        window: Some((r[i - half], r[i + half])),
        ..Inputs::default()
    });
    if slopes[j] <= 0.0 {
        out.note("no climb");
        return out;
    }
    if j == 0 || j == slopes.len() - 1 {
        out.note("edge");
    }
    let zeta = 1.0 / (r[i] * slopes[j]);
    if zeta > FLAT {
        out.note("flat");
    }
    out.found.push(Found {
        rpm: r[i],
        zeta,
        shape: p.vectors[idx[i]].clone(),
        sensor: Some(sensor),
    });
    out
}

/// Kennedy–Pancu on one sensor: Ω_n and ζ from the angles about the circle's center, started from the half-power
/// values.
pub fn circle(p: &Prepared, sensor: usize, lo: f64, hi: f64) -> SpeedFit {
    let mut out = SpeedFit::new(Method::Circle);
    let start = half_power(p, sensor, lo, hi);
    let Some(f0) = start.found.first() else {
        out.notes.extend(start.notes);
        return out;
    };
    let reach = (3.0 * f0.zeta * f0.rpm).max(1e-9);
    let idx: Vec<usize> = (0..p.rpm.len())
        .filter(|i| p.rpm[*i] >= lo && p.rpm[*i] <= hi && (p.rpm[*i] - f0.rpm).abs() <= reach)
        .collect();
    let kept = Found {
        sensor: Some(sensor),
        ..f0.clone()
    };
    if idx.len() < MIN_CIRCLE_POINTS {
        out.note("few");
        out.found.push(kept);
        return out;
    }
    let w: Vec<f64> = idx.iter().map(|i| p.rpm[*i] * RPM).collect();
    let h = p.column(&idx, sensor);
    let (wr, zeta) = ident::circle_parameters(&w, &h, f0.rpm * RPM, f0.zeta);
    let gaps: Vec<f64> = p.rpm.iter().map(|r| (r - wr / RPM).abs()).collect();
    let k = (0..gaps.len()).fold(0, |b, i| if gaps[i] < gaps[b] { i } else { b });
    out.inputs = Some(Inputs {
        points: Some(h.clone()),
        circle: Some(ident::fit_circle(&h)),
        resonance: Some(p.vectors[k][sensor]),
        ..Inputs::default()
    });
    if !(lo <= wr / RPM && wr / RPM <= hi && CIRCLE_ZETA.0 < zeta && zeta < CIRCLE_ZETA.1) {
        out.note("no circle");
        out.found.push(kept);
        return out;
    }
    let rpm = wr / RPM * (1.0 - zeta * zeta).max(0.0).sqrt(); // the damped crossing
    out.found.push(Found {
        rpm,
        zeta,
        shape: p.vectors[k].clone(),
        sensor: Some(sensor),
    });
    out
}

// ------------------------------------------------------------------ LSCF

/// A pole held in a column: (|λ|, order, index).
pub type Held = (f64, usize, usize);

/// (|λ|, order, index) of every pole stable in frequency and not overdamped, by frequency.
fn held(stab: &Stabilization) -> Vec<Held> {
    let mut out = Vec::new();
    for (k, order) in stab.orders.iter().enumerate() {
        for (i, (lam, st)) in stab.poles[k].iter().zip(&stab.status[k]).enumerate() {
            let z = -lam.re / lam.norm();
            if matches!(st, Stability::Frequency | Stability::Stable) && 0.0 < z && z <= MAX_ZETA {
                out.push((lam.norm(), *order, i));
            }
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    out
}

/// The held poles in columns, each no wider than 2 STABLE_FREQ; an order may sit in one twice. Chained where each
/// is within STABLE_FREQ of the next, then a chain too wide split at its widest gap, again until each fits.
pub fn columns(stab: &Stabilization) -> Vec<Vec<Held>> {
    let mut chains: Vec<Vec<Held>> = Vec::new();
    for item in held(stab) {
        match chains.last_mut() {
            Some(c) if item.0 - c[c.len() - 1].0 <= STABLE_FREQ * item.0 => c.push(item),
            _ => chains.push(vec![item]),
        }
    }
    let mut cols: Vec<Vec<Held>> = Vec::new();
    while let Some(c) = chains.pop() {
        if c.len() < 2 || c[c.len() - 1].0 - c[0].0 <= 2.0 * STABLE_FREQ * c[c.len() - 1].0 {
            cols.push(c);
            continue;
        }
        let gaps: Vec<f64> = c.windows(2).map(|w| w[1].0 - w[0].0).collect();
        let j = first_max(&gaps); // the widest gap
        chains.push(c[..=j].to_vec());
        chains.push(c[j + 1..].to_vec());
    }
    cols.sort_by(|a, b| a[0].0.total_cmp(&b[0].0)); // stable, as Python's
    cols
}

fn orders_in(col: &[Held]) -> usize {
    let mut o: Vec<usize> = col.iter().map(|h| h.1).collect();
    o.sort_unstable();
    o.dedup();
    o.len()
}

/// (order, index) of one pole per column of a run's stabilization diagram.
pub fn run_select(stab: &Stabilization) -> Vec<(usize, usize)> {
    columns(stab)
        .iter()
        .filter(|col| orders_in(col) >= AUTO_RUN) // its orders, not its poles
        .map(|col| middle(stab, col))
        .collect()
}

fn median(x: &[f64]) -> f64 {
    let mut s = x.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

/// The column's pole nearest its median in frequency and damping together, each over the column's own spread
/// (median absolute deviation).
pub fn middle(stab: &Stabilization, col: &[Held]) -> (usize, usize) {
    let lam: Vec<c64> = col.iter().map(|(_, o, i)| stab.pole(*o, *i)).collect();
    let w: Vec<f64> = lam.iter().map(|l| l.norm()).collect();
    let z: Vec<f64> = lam.iter().map(|l| (-l.re / l.norm()).ln()).collect();
    let spread = |x: &[f64]| -> Vec<f64> {
        let m = median(x);
        let d: Vec<f64> = x.iter().map(|v| (v - m).abs()).collect();
        let md = median(&d);
        let md = if md == 0.0 { 1.0 } else { md };
        d.iter().map(|v| v / md).collect()
    };
    let (sw, sz) = (spread(&w), spread(&z));
    let score: Vec<f64> = sw.iter().zip(&sz).map(|(a, b)| a + b).collect();
    let mut k = 0;
    for j in 1..col.len() {
        if score[j] < score[k] || (score[j] == score[k] && col[j].1 > col[k].1) {
            k = j;
        }
    }
    (col[k].1, col[k].2)
}

/// The pole (order, index)'s column: how many orders it held its frequency over, and how many of its poles held
/// their damping too ((0, 0): it isn't held).
pub fn column_span(stab: &Stabilization, order: usize, i: usize) -> (usize, usize) {
    for col in columns(stab) {
        if col.iter().any(|(_, o, j)| *o == order && *j == i) {
            let both = col
                .iter()
                .filter(|(_, o, j)| {
                    let k = stab.orders.iter().position(|x| x == o).expect("an order fitted");
                    stab.status[k][*j] == Stability::Stable
                })
                .count();
            return (orders_in(&col), both);
        }
    }
    (0, 0)
}

/// LSCF (or LSRF, `method`) + LSFD on `sensors` (one, or all) over the band: complex numerators and residues. The
/// poles are the stabilization diagram's `picks` ((order, index), the reader's), or `run_select`'s.
pub fn lscf(
    p: &Prepared,
    sensors: &[usize],
    lo: f64,
    hi: f64,
    picks: Option<&[(usize, usize)]>,
    max_order: usize,
    method: Method,
) -> SpeedFit {
    let mut out = SpeedFit::new(method);
    let mask = p.band(lo, hi);
    if mask.iter().filter(|m| **m).count() < 4 {
        out.note("few");
        return out;
    }
    let f: Vec<f64> = p.rpm.iter().map(|r| r / 60.0).collect(); // the 1X frequency, Hz
    let h: Vec<Vec<c64>> = p
        .vectors
        .iter()
        .map(|row| sensors.iter().map(|s| row[*s]).collect())
        .collect();
    let band = (lo / 60.0, hi / 60.0);
    let stab = if method == Method::Lsrf {
        ident::lsrf(&f, &h, band, max_order, false)
    } else {
        ident::lscf(&f, &h, band, max_order, false)
    };
    let chosen: Vec<(usize, usize)> = match picks {
        Some(picks) if !picks.is_empty() => picks
            .iter()
            .filter(|(o, i)| {
                stab.orders
                    .iter()
                    .position(|x| x == o)
                    .is_some_and(|k| *i < stab.poles[k].len())
            })
            .copied()
            .collect(),
        _ => run_select(&stab),
    };
    out.chosen = chosen.clone();
    let spans: Vec<(usize, usize)> = chosen.iter().map(|(o, i)| column_span(&stab, *o, *i)).collect();
    out.spans = spans.iter().map(|s| s.0).collect();
    out.damped = spans.iter().map(|s| s.1).collect();
    if chosen.is_empty() {
        out.stabilization = Some(stab);
        out.note("unstable");
        return out;
    }
    let poles: Vec<c64> = chosen.iter().map(|(o, i)| stab.pole(*o, *i)).collect();
    out.stabilization = Some(stab);
    let fit = ident::lsfd(&f, &h, band, &poles, false);
    out.notes.extend(fit.notes.iter().cloned());
    let width = p.sensors();
    for m in &fit.modes {
        let mut full = vec![c64::new(0.0, 0.0); width];
        for (k, s) in sensors.iter().enumerate() {
            full[*s] = m.plus[k];
        }
        out.found.push(Found {
            rpm: m.fd_hz() * 60.0,
            zeta: m.zeta(),
            shape: full,
            sensor: (sensors.len() == 1).then_some(sensors[0]),
        });
    }
    let r: Vec<f64> = p.rpm.iter().zip(&mask).filter(|(_, m)| **m).map(|(r, _)| *r).collect();
    let synth = fit.synthesize(&r.iter().map(|r| r / 60.0).collect::<Vec<_>>());
    let curve = synth
        .into_iter()
        .map(|row| {
            let mut full = vec![c64::new(f64::NAN, 0.0); width];
            for (k, s) in sensors.iter().enumerate() {
                full[*s] = row[k];
            }
            full
        })
        .collect();
    out.curve = Some((r, curve));
    out
}

/// A fit by `method` over the band: a single-sensor method on `sensors[0]`, LSCF on all of `sensors` (with the
/// reader's `picks`, if any). The swept fit models the run: `rotor_swept_fit::swept`, not one leg's vectors.
pub fn fit(
    p: &Prepared,
    method: Method,
    sensors: &[usize],
    lo: f64,
    hi: f64,
    picks: Option<&[(usize, usize)]>,
) -> SpeedFit {
    match method {
        Method::Lsrf | Method::Lscf => lscf(p, sensors, lo, hi, picks, MAX_ORDER, method),
        Method::HalfPower => half_power(p, sensors[0], lo, hi),
        Method::PhaseSlope => phase_slope(p, sensors[0], lo, hi),
        Method::Circle => circle(p, sensors[0], lo, hi),
        Method::Swept => panic!("the swept fit models the run: `rotor_swept_fit::swept`, not one leg's vectors"),
    }
}

// ------------------------------------------------------------------ against the exact rotor

#[derive(Clone, Debug, PartialEq)]
pub struct Comparison {
    pub critical: Critical,
    /// None: missed.
    pub found: Option<Found>,
}

impl Comparison {
    /// The found critical less the exact, as a share of it.
    pub fn rpm_error(&self) -> f64 {
        self.found
            .as_ref()
            .map_or(f64::NAN, |f| f.rpm / self.critical.rpm - 1.0)
    }

    pub fn zeta_error(&self) -> f64 {
        self.found
            .as_ref()
            .map_or(f64::NAN, |f| f.zeta / self.critical.zeta - 1.0)
    }
}

/// Each exact critical in the band with the found mode nearest it (within MATCH of its speed), each found mode used
/// once, nearest pairs first.
pub fn compare(found: &[Found], criticals: &[Critical], lo: f64, hi: f64) -> Vec<Comparison> {
    let crit: Vec<Critical> = criticals
        .iter()
        .filter(|c| lo <= c.rpm && c.rpm <= hi)
        .copied()
        .collect();
    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    for (i, c) in crit.iter().enumerate() {
        for (j, f) in found.iter().enumerate() {
            pairs.push(((f.rpm - c.rpm).abs() / c.rpm, i, j));
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0)); // stable
    let mut taken_c: Vec<Option<usize>> = vec![None; crit.len()];
    let mut taken_f = vec![false; found.len()];
    for (gap, i, j) in pairs {
        if gap > MATCH || taken_c[i].is_some() || taken_f[j] {
            continue;
        }
        taken_c[i] = Some(j);
        taken_f[j] = true;
    }
    crit.into_iter()
        .zip(taken_c)
        .map(|(c, j)| Comparison {
            critical: c,
            found: j.map(|j| found[j].clone()),
        })
        .collect()
}

/// The complex MAC |aᴴb|²/(aᴴa bᴴb), 0 if either is 0.
pub fn mac(a: &[c64], b: &[c64]) -> f64 {
    let dot = |x: &[c64], y: &[c64]| -> c64 { x.iter().zip(y).map(|(x, y)| x.conj() * y).sum() };
    let den = (dot(a, a) * dot(b, b)).re;
    if den > 0.0 { dot(a, b).norm_sqr() / den } else { 0.0 }
}

/// Every sensor's row read on q: a velocity transducer's as the displacement it integrates to.
fn displacement_rows(assembly: &Assembly, sensors: &[Sensor]) -> Vec<Vec<f64>> {
    rows(&assembly.rotor, sensors)
}

/// C times a mode's shape: what each sensor reads of it.
fn read(c: &[Vec<f64>], shapes: &faer::Mat<c64>, k: usize) -> Vec<c64> {
    c.iter()
        .map(|row| row.iter().enumerate().map(|(i, v)| shapes[(i, k)] * *v).sum())
        .collect()
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpeedMac {
    pub rpm: Vec<f64>,
    /// [speed][branch]: each speed's measured vectors against each exact mode there.
    pub mac: Vec<Vec<f64>>,
    /// [speed][branch]: the exact modes' damped frequencies (NaN past the modes there are).
    pub hz: Vec<Vec<f64>>,
    pub whirl: Vec<Vec<f64>>,
}

/// The modes at speed Ω for a MAC: in `basis` (one for the run), or at each speed's own with oil films.
fn modes_for(
    assembly: &Assembly,
    w: f64,
    basis: Option<&crate::rotor_builder::Basis>,
) -> crate::rotor_builder::WhirlModes {
    let own;
    let b = if assembly.films.is_empty() {
        basis
    } else {
        own = assembly.basis(w, REDUCED, &[]);
        own.as_ref()
    };
    modes(assembly, w, b).expect("the whirl modes")
}

/// The MAC of the measured vectors (displacements) at each speed with each exact whirl mode at that speed, read by
/// the same sensors. Weighting doesn't change it (a real factor a row).
pub fn mac_by_speed(assembly: &Assembly, sensors: &[Sensor], p: &Prepared, branches: usize) -> SpeedMac {
    let c = displacement_rows(assembly, sensors);
    let top = p.rpm.iter().copied().fold(0.0, f64::max);
    let basis = if assembly.films.is_empty() {
        assembly.basis(0.5 * top * RPM, REDUCED, &[])
    } else {
        None
    };
    let n = p.rpm.len();
    let mut out = SpeedMac {
        rpm: p.rpm.clone(),
        mac: vec![vec![0.0; branches]; n],
        hz: vec![vec![f64::NAN; branches]; n],
        whirl: vec![vec![0.0; branches]; n],
    };
    for (i, r) in p.rpm.iter().enumerate() {
        let m = modes_for(assembly, r * RPM, basis.as_ref());
        let k = branches.min(m.hz.len());
        for j in 0..k {
            out.mac[i][j] = mac(&p.vectors[i], &read(&c, &m.shapes, j));
            out.hz[i][j] = m.hz[j];
            out.whirl[i][j] = m.whirl[j];
        }
    }
    out
}

/// The speeds (rpm) the exact modes are solved at once a run: evenly up to the top, denser near each critical.
pub fn grid_speeds(top_rpm: f64, criticals: &[f64]) -> Vec<f64> {
    let lin = |a: f64, b: f64, n: usize| -> Vec<f64> {
        (0..n)
            .map(|i| {
                if n == 1 {
                    a
                } else {
                    a + (b - a) * i as f64 / (n - 1) as f64
                }
            })
            .collect()
    };
    let mut r: Vec<f64> = lin(0.0, top_rpm, GRID_POINTS)[1..].to_vec();
    for c in criticals.iter().filter(|c| 0.0 < **c && **c < top_rpm) {
        r.extend(lin((1.0 - GRID_SPAN) * c, (1.0 + GRID_SPAN) * c, GRID_NEAR));
    }
    r.sort_by(f64::total_cmp);
    r.dedup();
    r.retain(|x| *x > 0.0 && *x <= top_rpm);
    r
}

/// The exact whirl modes solved once on a speed grid (`grid_speeds`), read at every sensor.
#[derive(Clone, Debug, PartialEq)]
pub struct ExactGrid {
    pub rpm: Vec<f64>,
    /// [speed][sensor][branch].
    pub shapes: Vec<Vec<Vec<c64>>>,
    /// [speed][branch], NaN past the modes there are.
    pub hz: Vec<Vec<f64>>,
    pub whirl: Vec<Vec<f64>>,
}

pub fn exact_grid(assembly: &Assembly, sensors: &[Sensor], rpm: &[f64], branches: usize) -> ExactGrid {
    let c = displacement_rows(assembly, sensors);
    let top = rpm.iter().copied().fold(0.0, f64::max);
    let basis = if assembly.films.is_empty() {
        assembly.basis(0.5 * top * RPM, REDUCED, &[])
    } else {
        None
    };
    let g = rpm.len();
    let mut out = ExactGrid {
        rpm: rpm.to_vec(),
        shapes: vec![vec![vec![c64::new(0.0, 0.0); branches]; sensors.len()]; g],
        hz: vec![vec![f64::NAN; branches]; g],
        whirl: vec![vec![0.0; branches]; g],
    };
    for (i, r) in rpm.iter().enumerate() {
        let m = modes_for(assembly, r * RPM, basis.as_ref());
        let k = branches.min(m.hz.len());
        for j in 0..k {
            for (s, v) in read(&c, &m.shapes, j).into_iter().enumerate() {
                out.shapes[i][s][j] = v;
            }
            out.hz[i][j] = m.hz[j];
            out.whirl[i][j] = m.whirl[j];
        }
    }
    out
}

/// `mac_by_speed` read off the grid: at each grid speed within the leg's, its nearest measured vector against each
/// exact mode there, over the sensors `use_`.
pub fn mac_on_grid(grid: &ExactGrid, p: &Prepared, use_: &[usize]) -> SpeedMac {
    let branches = grid.hz.first().map_or(0, Vec::len);
    let empty = SpeedMac {
        rpm: Vec::new(),
        mac: Vec::new(),
        hz: Vec::new(),
        whirl: Vec::new(),
    };
    let (Some(lo), Some(hi)) = (p.rpm.first(), p.rpm.last()) else {
        return empty;
    };
    let n = p.rpm.len();
    let mut out = empty;
    for (i, g) in grid.rpm.iter().enumerate() {
        if *g < *lo || *g > *hi {
            continue;
        }
        let after = p.rpm.iter().position(|r| r >= g).unwrap_or(n); // np.searchsorted, left
        let mut near = after.clamp(1, n.saturating_sub(1).max(1));
        if n > 1 && (g - p.rpm[near - 1]) < (p.rpm[near] - g) {
            near -= 1;
        }
        let near = near.min(n - 1);
        let measured: Vec<c64> = use_.iter().map(|s| p.vectors[near][*s]).collect();
        let row = (0..branches)
            .map(|b| {
                if grid.hz[i][b].is_finite() {
                    let exact: Vec<c64> = use_.iter().map(|s| grid.shapes[i][*s][b]).collect();
                    mac(&measured, &exact)
                } else {
                    0.0
                }
            })
            .collect();
        out.rpm.push(*g);
        out.mac.push(row);
        out.hz.push(grid.hz[i].clone());
        out.whirl.push(grid.whirl[i].clone());
    }
    out
}

/// The AutoMAC of the exact modes at their own criticals, read at the sensors `use_` (N × N): how far those sensors
/// tell the modes apart.
pub fn auto_mac(assembly: &Assembly, sensors: &[Sensor], criticals: &[Critical], use_: &[usize]) -> Vec<Vec<f64>> {
    let all = displacement_rows(assembly, sensors);
    let c: Vec<Vec<f64>> = use_.iter().map(|i| all[*i].clone()).collect();
    let cols: Vec<Vec<c64>> = criticals
        .iter()
        .map(|cr| {
            let w = cr.rpm * RPM;
            let m = modes_for(assembly, w, None);
            read(&c, &m.shapes, cr.branch)
        })
        .collect();
    cols.iter().map(|a| cols.iter().map(|b| mac(a, b)).collect()).collect()
}

/// A found shape's MAC with each exact whirl mode at its critical speed (branches), read by the same sensors; NaN
/// for a shape at one sensor.
pub fn shape_mac(assembly: &Assembly, sensors: &[Sensor], found: &Found, branches: usize) -> Vec<f64> {
    let c = displacement_rows(assembly, sensors);
    let m = modes_for(assembly, found.rpm * RPM, None);
    let k = branches.min(m.hz.len());
    let use_: Vec<usize> = (0..found.shape.len())
        .filter(|i| found.shape[*i].norm() > 0.0)
        .collect();
    let mut out = vec![f64::NAN; branches];
    if use_.len() < 2 {
        return out; // one entry: any shape matches it
    }
    let a: Vec<c64> = use_.iter().map(|i| found.shape[*i]).collect();
    for (j, o) in out.iter_mut().enumerate().take(k) {
        let exact = read(&c, &m.shapes, j);
        let b: Vec<c64> = use_.iter().map(|i| exact[*i]).collect();
        *o = mac(&a, &b);
    }
    out
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Method, Method::from_key);
crate::plain_by_name!(Weight, |n: &str| Weight::ALL.into_iter().find(|w| w.key() == n));

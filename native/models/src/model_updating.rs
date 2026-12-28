//! Model updating and correlation, mirroring `core/model_updating.py`: a model of the chain set against a modal test
//! of it.
//!
//! The structure is the chain tested; the model is a copy of it with errors in it, element by element (`Errors`,
//! factors on the structure's masses, springs and dampers), so it follows the structure when that changes.
//!
//! **The test.** `measure` gets the structure's modes as a test would: by the virtual modal test (`oma::hammer_modes`,
//! at `sample_rate`), its noise and identification errors and all, or the exact modes with noise added to their
//! frequencies, damping and shapes. Every mass is recorded; `Test::with_sensors` picks which correlation reads.
//!
//! **Correlation** (`correlate`): the MAC of each test shape (complex) with each of the model's undamped shapes at
//! the sensors; each test mode paired with the model mode it matches best, best MAC first, at least `MIN_MAC`
//! (`pair`); the frequency error against the model's |λ|/2π; the auto-MAC; and COMAC per sensor, each test shape
//! scaled to its model shape first (`comac`).
//!
//! **Updating** (`update`, a run of `gauss_newton_step`s, the live page's one a press): Gauss–Newton on θ = ln p for
//! the chosen `Parameter`s (`updated_errors` multiplies the model's errors by e^θ), the residual (`residual`: relative
//! frequency, then the shapes at the sensors turned real onto the model's and weighted, then relative ζ) over the
//! pairs at the start, J by finite differences, Tikhonov λ²‖θ‖², the step clamped to `STEP_LIMIT`, and least squares
//! with `RCOND`, so a direction the data can't see isn't chased. `frequency_sensitivity` is the closed form.
//!
//! **The draws.** The exact modes' noise and the hammer test's are the app's generator's (`practice::Rng`), not
//! NumPy's: the same seed gives other numbers than the Python app. The golden test runs the Python on the app's draws.
//!
//! Working on it: `tests/model_updating.rs`, golden-checked against `tests/golden/model_updating.json` (the elliptic
//! filter, the hammer test's blocks and modes, the measured modes, the correlation, the sensitivities, the residuals
//! and the updating's steps).

use faer::{Mat as FMat, c64};

use crate::Result;
use crate::chain::ChainSystem;
use crate::complex_modes::complexity;
use crate::modal::{ModalResult, mac, modal_analysis};
use crate::practice::Rng;

pub const MIN_MAC: f64 = 0.5; // a test mode pairs only with a model mode whose shape it matches at least this well
pub const NOISE_F: f64 = 0.005; // the quick test's noise: frequencies (relative), damping ratios (relative)
pub const NOISE_ZETA: f64 = 0.05;
pub const NOISE_SHAPE: f64 = 0.02; // shapes (of the peak)
pub const SHAPE_WEIGHT: f64 = 1.0; // a shape residual (an entry of the shape, peak 1) against a relative frequency one
pub const STEP_LIMIT: f64 = 0.5; // at most this much change in ln p per iteration
pub const FD_STEP: f64 = 1e-6;
pub const RCOND: f64 = 1e-3; // singular values under this times the largest count as zero

/// Where the test's modes come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Hammer,
    Exact,
}

impl Source {
    pub fn name(self) -> &'static str {
        match self {
            Source::Hammer => "Virtual modal test (hammer)",
            Source::Exact => "Exact modes + noise",
        }
    }

    pub fn from_name(name: &str) -> Option<Source> {
        [Source::Hammer, Source::Exact].into_iter().find(|s| s.name() == name)
    }
}

/// The model's errors: factors on the structure's masses, springs and dampers, element by element.
#[derive(Clone, Debug, PartialEq)]
pub struct Errors {
    pub mass: Vec<f64>,
    pub stiffness: Vec<f64>,
    pub damping: Vec<f64>,
}

impl Errors {
    pub fn none(n: usize) -> Errors {
        Errors {
            mass: vec![1.0; n],
            stiffness: vec![1.0; n],
            damping: vec![1.0; n],
        }
    }

    /// Cut to n elements, or ones added.
    pub fn resized(&self, n: usize) -> Errors {
        let fit = |a: &[f64]| (0..n).map(|i| a.get(i).copied().unwrap_or(1.0)).collect();
        Errors {
            mass: fit(&self.mass),
            stiffness: fit(&self.stiffness),
            damping: fit(&self.damping),
        }
    }

    /// The structure with these errors (friction left out: the model is linear).
    pub fn model(&self, structure: &ChainSystem) -> Result<ChainSystem> {
        let times = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).collect::<Vec<_>>();
        ChainSystem::new(
            times(structure.masses(), &self.mass),
            times(structure.stiffness(), &self.stiffness),
            times(structure.damping(), &self.damping),
            vec![0.0; structure.n()],
            1.0,
        )
    }

    fn of(&mut self, kind: Kind) -> &mut Vec<f64> {
        match kind {
            Kind::Mass => &mut self.mass,
            Kind::Spring => &mut self.stiffness,
            Kind::Damper => &mut self.damping,
        }
    }

    fn get(&self, kind: Kind) -> &[f64] {
        match kind {
            Kind::Mass => &self.mass,
            Kind::Spring => &self.stiffness,
            Kind::Damper => &self.damping,
        }
    }
}

/// One measured mode: its frequency, damping and complex shape at every mass.
#[derive(Clone, Debug, PartialEq)]
pub struct TestMode {
    pub fn_hz: f64,
    pub zeta: f64,
    pub shape: Vec<c64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Test {
    pub source: Source,
    pub modes: Vec<TestMode>, // by frequency
    pub sensors: Vec<bool>,   // which masses have a sensor
}

impl Test {
    /// The same test read at other sensors (the virtual test records every mass; this picks).
    pub fn with_sensors(&self, sensors: Vec<bool>) -> Test {
        Test {
            sensors,
            ..self.clone()
        }
    }

    /// A mode's shape at the sensors.
    pub fn at_sensors(&self, shape: &[c64]) -> Vec<c64> {
        shape
            .iter()
            .zip(&self.sensors)
            .filter(|(_, s)| **s)
            .map(|(v, _)| *v)
            .collect()
    }

    /// The measured shapes at the sensors, one a mode.
    pub fn shapes(&self) -> Vec<Vec<c64>> {
        self.modes.iter().map(|m| self.at_sensors(&m.shape)).collect()
    }
}

/// The virtual modal test page's sample rate: a passband that clears the highest mode by 25 %.
pub fn sample_rate(result: &ModalResult) -> f64 {
    use crate::measurement::AA_CUTOFF;
    let top = result
        .complex_modes
        .iter()
        .filter(|m| m.is_oscillatory())
        .map(|m| m.fn_hz())
        .fold(f64::NEG_INFINITY, f64::max);
    let top = if top.is_finite() { top } else { 1.0 };
    let need = 1.25 * top * 2.0 / AA_CUTOFF;
    let scale = 10f64.powf(need.log10().floor() - 1.0);
    (need / scale).ceil() * scale
}

/// The structure's modes as a test sees them (`measure`); correlation reads them at the sensors only. `result` is
/// the structure's (linear) modal analysis, worked out if not given.
pub fn measure(
    structure: &ChainSystem,
    source: Source,
    sensors: Vec<bool>,
    seed: u64,
    result: Option<&ModalResult>,
) -> Result<Test> {
    let linear = structure.linear();
    let owned;
    let result = match result {
        Some(r) => r,
        None => {
            owned = modal_analysis(&linear)?;
            &owned
        }
    };
    let mut modes: Vec<TestMode> = match source {
        Source::Hammer => {
            let mut draws = crate::measurement::impact_draws(seed);
            let (found, _) = crate::oma::hammer_modes(&linear, result, sample_rate(result), &mut draws)?;
            found
                .iter()
                .map(|m| TestMode {
                    fn_hz: m.fn_hz(),
                    zeta: m.zeta(),
                    shape: m.shape(),
                })
                .collect()
        }
        Source::Exact => {
            let mut rng = Rng::new(seed);
            result
                .modes
                .iter()
                .filter_map(|m| m.damped.as_ref())
                .map(|d| {
                    let n = d.shape.len();
                    let re: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
                    let im: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
                    let shape = d
                        .shape
                        .iter()
                        .zip(re.iter().zip(&im))
                        .map(|(p, (a, b))| p + NOISE_SHAPE * c64::new(*a, *b) / 2f64.sqrt())
                        .collect();
                    let fn_hz = d.fn_hz() * (1.0 + NOISE_F * rng.normal());
                    let zeta = d.zeta() * (1.0 + NOISE_ZETA * rng.normal());
                    TestMode { fn_hz, zeta, shape }
                })
                .collect()
        }
    };
    modes.sort_by(|a, b| a.fn_hz.total_cmp(&b.fn_hz));
    Ok(Test { source, modes, sensors })
}

/// A test mode and the model mode it pairs with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pair {
    pub test: usize,  // into Test::modes
    pub model: usize, // the undamped model mode
    pub mac: f64,
    pub f_test: f64,
    pub f_model: f64,
}

impl Pair {
    /// (f_model − f_test) / f_test.
    pub fn error(&self) -> f64 {
        self.f_model / self.f_test - 1.0
    }
}

#[derive(Clone, Debug)]
pub struct Correlation {
    pub model: ChainSystem,
    pub result: ModalResult, // the model's modes
    pub test: Test,
    pub macs: Vec<Vec<f64>>, // test modes × model modes
    pub pairs: Vec<Pair>,    // by test mode
    pub auto_mac: Vec<Vec<f64>>,
    pub comac: Vec<f64>, // a sensor each
}

impl Correlation {
    /// The model's undamped shapes at the sensors, one a mode.
    pub fn model_shapes(&self) -> Vec<Vec<f64>> {
        model_shapes(&self.result, &self.test.sensors)
    }
}

fn model_shapes(result: &ModalResult, sensors: &[bool]) -> Vec<Vec<f64>> {
    result
        .modes
        .iter()
        .map(|m| {
            m.shape
                .iter()
                .zip(sensors)
                .filter(|(_, s)| **s)
                .map(|(v, _)| *v)
                .collect()
        })
        .collect()
}

fn real(v: &[f64]) -> Vec<c64> {
    v.iter().map(|x| c64::new(*x, 0.0)).collect()
}

/// `mac_matrix`: each of a's shapes against each of b's.
pub fn mac_matrix(a: &[Vec<c64>], b: &[Vec<c64>]) -> Vec<Vec<f64>> {
    a.iter().map(|x| b.iter().map(|y| mac(x, y)).collect()).collect()
}

/// Each test mode with the model mode it matches best, best MAC first; none under `min_mac`.
pub fn pair(macs: &[Vec<f64>], f_test: &[f64], f_model: &[f64], min_mac: f64) -> Vec<Pair> {
    let mut cells: Vec<(usize, usize)> = (0..macs.len())
        .flat_map(|i| (0..macs[i].len()).map(move |j| (i, j)))
        .collect();
    cells.sort_by(|a, b| macs[b.0][b.1].total_cmp(&macs[a.0][a.1])); // stable: row by row among ties
    let (mut used_t, mut used_m) = (Vec::new(), Vec::new());
    let mut out = Vec::new();
    for (i, j) in cells {
        if macs[i][j] < min_mac {
            break;
        }
        if used_t.contains(&i) || used_m.contains(&j) {
            continue;
        }
        out.push(Pair {
            test: i,
            model: j,
            mac: macs[i][j],
            f_test: f_test[i],
            f_model: f_model[j],
        });
        used_t.push(i);
        used_m.push(j);
    }
    out.sort_by_key(|p| p.test);
    out
}

/// COMAC at each sensor over the pairs, each test shape scaled to its model shape first; NaN without pairs.
pub fn comac(test: &[Vec<c64>], model: &[Vec<f64>], pairs: &[Pair]) -> Vec<f64> {
    let sensors = test
        .first()
        .map(|v| v.len())
        .or(model.first().map(|v| v.len()))
        .unwrap_or(0);
    if pairs.is_empty() {
        return vec![f64::NAN; sensors];
    }
    let scaled: Vec<Vec<c64>> = pairs
        .iter()
        .map(|p| {
            let (psi, phi) = (&test[p.test], &model[p.model]);
            let num: c64 = psi.iter().zip(phi).map(|(a, b)| a.conj() * b).sum();
            let den: f64 = psi.iter().map(|a| a.norm_sqr()).sum();
            psi.iter().map(|a| a * (num / den)).collect()
        })
        .collect();
    (0..sensors)
        .map(|i| {
            let num: f64 = pairs
                .iter()
                .zip(&scaled)
                .map(|(p, s)| (s[i] * model[p.model][i]).norm())
                .sum();
            let den = scaled.iter().map(|s| s[i].norm_sqr()).sum::<f64>()
                * pairs.iter().map(|p| model[p.model][i].powi(2)).sum::<f64>();
            if den > 0.0 { num * num / den } else { f64::NAN }
        })
        .collect()
}

/// A model mode's frequency as the test measures it: |λ|/2π, the undamped one where it's overdamped.
fn f_model(mode: &crate::modal::Mode) -> f64 {
    mode.damped.as_ref().map_or(mode.fn_hz(), |d| d.fn_hz())
}

/// The model (the structure with its errors) against the test.
pub fn correlate(structure: &ChainSystem, errors: &Errors, test: &Test, min_mac: f64) -> Result<Correlation> {
    let model = errors.model(structure)?;
    let result = modal_analysis(&model)?;
    let shapes = test.shapes();
    let phis = model_shapes(&result, &test.sensors);
    let macs = mac_matrix(&shapes, &phis.iter().map(|v| real(v)).collect::<Vec<_>>());
    let f_test: Vec<f64> = test.modes.iter().map(|m| m.fn_hz).collect();
    let f_mod: Vec<f64> = result.modes.iter().map(f_model).collect();
    let pairs = pair(&macs, &f_test, &f_mod, min_mac);
    let comac = comac(&shapes, &phis, &pairs);
    Ok(Correlation {
        auto_mac: mac_matrix(&shapes, &shapes),
        model,
        result,
        test: test.clone(),
        macs,
        pairs,
        comac,
    })
}

// ------------------------------------------------------------------ updating

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Mass,
    Spring,
    Damper,
}

impl Kind {
    pub fn letter(self) -> &'static str {
        match self {
            Kind::Mass => "m",
            Kind::Spring => "k",
            Kind::Damper => "c",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Parameter {
    pub kind: Kind,
    pub element: usize, // 0-based
}

impl Parameter {
    pub fn name(&self) -> String {
        format!("{}{}", self.kind.letter(), self.element + 1)
    }
}

/// Every element of each kind, kind by kind.
pub fn parameters(n: usize, kinds: &[Kind]) -> Vec<Parameter> {
    kinds
        .iter()
        .flat_map(|&kind| (0..n).map(move |element| Parameter { kind, element }))
        .collect()
}

/// The model's errors with each parameter multiplied by e^θ (θ = 0: the model as it is).
pub fn updated_errors(errors: &Errors, params: &[Parameter], theta: &[f64]) -> Errors {
    let mut out = errors.clone();
    for (p, t) in params.iter().zip(theta) {
        out.of(p.kind)[p.element] *= t.exp();
    }
    out
}

/// ∂ln f_r/∂ln p for each undamped mode r and parameter p, in closed form: a spring's share of the mode's strain
/// energy halved, minus a mass's share of its kinetic energy halved; a damper's 0. A row a mode.
pub fn frequency_sensitivity(model: &ChainSystem, result: &ModalResult, params: &[Parameter]) -> Vec<Vec<f64>> {
    result
        .modes
        .iter()
        .map(|mode| {
            let (phi, w2) = (&mode.shape_mass_normalized, mode.omega_n * mode.omega_n);
            params
                .iter()
                .map(|p| {
                    let j = p.element;
                    match p.kind {
                        Kind::Spring if w2 > 0.0 => {
                            let stretch = phi[j] - if j > 0 { phi[j - 1] } else { 0.0 };
                            model.stiffness()[j] * stretch * stretch / (2.0 * w2)
                        }
                        Kind::Mass => -model.masses()[j] * phi[j] * phi[j] / 2.0,
                        _ => 0.0,
                    }
                })
                .collect()
        })
        .collect()
}

/// What the updating fits: the paired frequencies always, the shapes and damping ratios if asked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Residuals {
    pub shapes: bool,
    pub damping: bool,
    pub shape_weight: f64,
}

impl Default for Residuals {
    fn default() -> Self {
        Residuals {
            shapes: true,
            damping: false,
            shape_weight: SHAPE_WEIGHT,
        }
    }
}

/// A complex test shape turned onto its best-fit line and scaled onto a real model shape.
fn realized(psi: &[c64], phi: &[f64]) -> Vec<f64> {
    let turn = c64::from_polar(1.0, -complexity(psi).angle);
    let real: Vec<f64> = psi.iter().map(|p| (p * turn).re).collect();
    let den: f64 = real.iter().map(|v| v * v).sum();
    if den > 0.0 {
        let scale = real.iter().zip(phi).map(|(a, b)| a * b).sum::<f64>() / den;
        real.iter().map(|v| v * scale).collect()
    } else {
        real
    }
}

/// Test minus model for the (test, model) pairs: frequencies relative, then shapes, then ζ relative.
pub fn residual(
    structure: &ChainSystem,
    errors: &Errors,
    test: &Test,
    pairs: &[(usize, usize)],
    what: &Residuals,
) -> Result<Vec<f64>> {
    let result = modal_analysis(&errors.model(structure)?)?;
    let (mut f, mut s, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for &(t, m) in pairs {
        let mode = &result.modes[m];
        f.push(1.0 - f_model(mode) / test.modes[t].fn_hz);
        if what.shapes {
            let phi: Vec<f64> = mode
                .shape
                .iter()
                .zip(&test.sensors)
                .filter(|(_, s)| **s)
                .map(|(v, _)| *v)
                .collect();
            let r = realized(&test.at_sensors(&test.modes[t].shape), &phi);
            s.extend(r.iter().zip(&phi).map(|(a, b)| what.shape_weight * (a - b)));
        }
        if what.damping {
            let z_model = mode.damped.as_ref().map_or(1.0, |d| d.zeta());
            z.push(1.0 - z_model / test.modes[t].zeta);
        }
    }
    f.extend(s);
    f.extend(z);
    Ok(f)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Iteration {
    pub theta: Vec<f64>,    // ln of each parameter's change so far
    pub errors: Errors,     // the model's errors then
    pub cost: f64,          // ‖residual‖
    pub singular: Vec<f64>, // the Jacobian's singular values at the start of the step
}

#[derive(Clone, Debug, PartialEq)]
pub struct Update {
    pub params: Vec<Parameter>,
    pub pairs: Vec<(usize, usize)>,
    pub history: Vec<Iteration>, // the first is the model as it was
}

impl Update {
    pub fn errors(&self) -> &Errors {
        &self.history.last().expect("the start at least").errors
    }

    /// Each parameter's model value over the structure's: 1 where the updating found the truth.
    pub fn factors(&self, errors: Option<&Errors>) -> Vec<f64> {
        let e = errors.unwrap_or(self.errors());
        self.params.iter().map(|p| e.get(p.kind)[p.element]).collect()
    }
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// numpy's `lstsq(a, b, rcond)`: the least-norm least-squares solution, singular values at most `rcond` times the
/// largest taken as zero.
fn lstsq(a: &FMat<f64>, b: &[f64], rcond: f64) -> Vec<f64> {
    let svd = a.thin_svd().expect("an SVD");
    let (u, s, v) = (svd.U(), svd.S(), svd.V());
    let k = s.dim();
    let top = (0..k).map(|i| s[i]).fold(0.0f64, f64::max);
    let mut x = vec![0.0; a.ncols()];
    for i in 0..k {
        if s[i] <= rcond * top {
            continue;
        }
        let beta: f64 = (0..a.nrows()).map(|r| u[(r, i)] * b[r]).sum::<f64>() / s[i];
        for (r, xr) in x.iter_mut().enumerate() {
            *xr += v[(r, i)] * beta;
        }
    }
    x
}

/// One Gauss–Newton step on ln p from `theta` (the change so far from `start`): it minimizes ‖r + JΔ‖² +
/// λ²‖θ + Δ‖², λ the regularization, J by finite differences, the step clamped to `STEP_LIMIT`. The iteration it
/// reaches, and its largest change in ln p.
#[allow(clippy::too_many_arguments)]
pub fn gauss_newton_step(
    structure: &ChainSystem,
    start: &Errors,
    test: &Test,
    params: &[Parameter],
    pairs: &[(usize, usize)],
    theta: &[f64],
    what: &Residuals,
    regularization: f64,
) -> Result<(Iteration, f64)> {
    let r_at = |th: &[f64]| residual(structure, &updated_errors(start, params, th), test, pairs, what);
    let r = r_at(theta)?;
    let np = params.len();
    let mut columns = Vec::with_capacity(np);
    for j in 0..np {
        let mut th = theta.to_vec();
        th[j] += FD_STEP;
        let rj = r_at(&th)?;
        columns.push(rj.iter().zip(&r).map(|(a, b)| (a - b) / FD_STEP).collect::<Vec<_>>());
    }
    let rows = r.len();
    let jac = FMat::<f64>::from_fn(rows, np, |i, j| columns[j][i]);
    let mut singular: Vec<f64> = jac
        .singular_values()
        .map_err(|e| format!("J's singular values: {e:?}"))?;
    singular.sort_by(|a, b| b.total_cmp(a));
    let a = FMat::<f64>::from_fn(rows + np, np, |i, j| {
        if i < rows {
            columns[j][i]
        } else if i - rows == j {
            regularization
        } else {
            0.0
        }
    });
    let b: Vec<f64> = r
        .iter()
        .map(|v| -v)
        .chain(theta.iter().map(|t| -regularization * t))
        .collect();
    let mut step = lstsq(&a, &b, RCOND);
    let biggest = step.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if biggest > STEP_LIMIT {
        for v in &mut step {
            *v *= STEP_LIMIT / biggest;
        }
    }
    let theta: Vec<f64> = theta.iter().zip(&step).map(|(a, b)| a + b).collect();
    let errors = updated_errors(start, params, &theta);
    let cost = norm(&r_at(&theta)?);
    Ok((
        Iteration {
            theta,
            errors,
            cost,
            singular,
        },
        biggest,
    ))
}

/// Gauss–Newton on ln p, `iterations` steps of `gauss_newton_step` (fewer once a step stops moving), the pairs the
/// correlation's at the start, kept fixed.
pub fn update(
    structure: &ChainSystem,
    errors: &Errors,
    test: &Test,
    params: &[Parameter],
    what: &Residuals,
    regularization: f64,
    iterations: usize,
) -> Result<Update> {
    let pairs: Vec<(usize, usize)> = correlate(structure, errors, test, MIN_MAC)?
        .pairs
        .iter()
        .map(|p| (p.test, p.model))
        .collect();
    let mut theta = vec![0.0; params.len()];
    let r = residual(structure, errors, test, &pairs, what)?;
    let mut history = vec![Iteration {
        theta: theta.clone(),
        errors: errors.clone(),
        cost: norm(&r),
        singular: Vec::new(),
    }];
    if !pairs.is_empty() && !params.is_empty() {
        for _ in 0..iterations {
            let (step, biggest) =
                gauss_newton_step(structure, errors, test, params, &pairs, &theta, what, regularization)?;
            theta = step.theta.clone();
            history.push(step);
            if biggest < 1e-8 {
                break;
            }
        }
    }
    Ok(Update {
        params: params.to_vec(),
        pairs,
        history,
    })
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Source, [Source::Hammer, Source::Exact]);
crate::plain_by_name!(Kind, [Kind::Mass, Kind::Spring, Kind::Damper]);

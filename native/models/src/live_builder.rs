//! The Rotor builder's live run, `view_models/live_builder.py`'s `LiveBuilder`: the rotor the reader built, spun
//! up through its criticals, pushed and tapped, swung in a mode, changed as it runs.
//!
//! The rotor is `rotor_builder`'s, stepped exactly by the FOH update in the Ritz basis the sweeps use
//! (`Assembly::basis`, q = T p; the whole model when it has fewer DOFs), the magnets' controllers' states after p
//! and p'. The speed's terms are held over chunks in which the speed moves by at most `SPEED_STEP` of itself; the
//! forces are taken at every step's end, so the unbalance turns with the shaft exactly as it ramps. A rotor on oil
//! films takes a new basis once the speed has moved past `BASIS_SPAN` of the one it was made at; whenever the basis
//! changes (that, or a live edit) the motion's q and q' join the new one (`keep`), so they carry over exactly.
//!
//! The step is `STEPS_A_TURN` to a revolution, or `STEPS_A_MODE` to the first mode's period if that's shorter, at
//! most `MAX_STEP`. At a steady speed it's whole steps of that size, the part of a step left over carried to the next
//! `advance` (`owed`); a ramp's chunks are fitted to the ramp.
//!
//! What the reader does: `start`, `set_speed`, `set_ramp`, `push` (held until `push(node, 0)`), `tap`, `swing`,
//! `set_rotor` (the motion carried on if the mesh is the same, the energy's jump booked; otherwise stopped, at rest),
//! `advance` (tripped once a node whirls past `TRIP`). What's drawn from it: `q`, `qdot`, `acceleration`, `moments`,
//! `bearing_forces`, `part_forces`, the record (the speed, the mark's angle, every point's x and y, a sample a step)
//! and `sweeps`, the run's 1X vectors at every point, a revolution a row.
//!
//! Working on it: each item mirrors its Python, checked by `tests/live_builder.rs` against
//! `tests/golden/builder_live.json` (scripted runs: a run-up, films, magnets, edits, swings, a pedestal, a seal,
//! the trip). The basis' vectors' signs are the solver's, so the state `z` is never compared, only q and q'.

use std::collections::HashMap;

use faer::linalg::solvers::{DenseSolveCore, Solve};
use faer::{Mat, c64};
use vib_kernels::linalg::{Mat as KMat, expm_foh};

use crate::Result;
use crate::live_signals::SampleBuffer;
use crate::rotor_builder::{Assembly, Basis, REDUCED, RPM, Rotor, Selection, TWO_PI, assemble, modes};
use crate::rotor_builder_sweep::unbalance_load;
use crate::rotor_sweep::{RevolutionTracker, TrackedSweep};

/// Steps a revolution.
pub const STEPS_A_TURN: f64 = 48.0;
/// Steps a period of the first mode.
pub const STEPS_A_MODE: f64 = 32.0;
/// s.
pub const MAX_STEP: f64 = 2e-3;
/// The share of itself the speed moves by in one chunk of held matrices.
pub const SPEED_STEP: f64 = 0.01;
/// rad/s: the least change a chunk is held over.
pub const SPEED_FLOOR: f64 = 2.0;
/// An oil-filmed rotor's basis is made again once the speed moves past this share of its own.
pub const BASIS_SPAN: f64 = 0.25;
/// Steps in one `advance`.
pub const MAX_STEPS: usize = 40_000;
/// rpm/s, the default ramp rate.
pub const RAMP: f64 = 500.0;
/// m: a node's whirl past which the run trips.
pub const TRIP: f64 = 10e-3;
/// Samples the record keeps.
pub const CAPACITY: usize = 60_000;
/// Seconds of shape kept for the scrub to go back over (`Shapes`), the time strip's span.
pub const SHAPE_SECONDS: f64 = 2.0;
/// The shortest gap between kept shapes (s): 40 a revolution at 3000 rpm.
pub const SHAPE_GAP: f64 = 5e-4;

/// Every DOF over the last `SHAPE_SECONDS`, a row at most every `SHAPE_GAP`, in f32 (the drawing's precision), for
/// the scrub to draw the rotor as it was. The record keeps only the points' translations, and the Ritz basis the
/// run steps in changes under it, so the shapes are kept in full. A new rotor starts them again.
#[derive(Clone, Debug, Default)]
pub struct Shapes {
    pub columns: usize,
    pub t: Vec<f64>,
    pub q: Vec<f32>, // row-major, `columns` a row
}

impl Shapes {
    pub fn new(columns: usize) -> Self {
        Self {
            columns,
            t: vec![],
            q: vec![],
        }
    }

    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }

    fn push(&mut self, t: f64, q: &[f64]) {
        if q.len() != self.columns || self.t.last().is_some_and(|last| t - last < SHAPE_GAP) {
            return;
        }
        self.t.push(t);
        self.q.extend(q.iter().map(|x| *x as f32));
        if self.t[0] < t - 2.0 * SHAPE_SECONDS {
            // in batches, so a row isn't moved every step
            let start = self.t.partition_point(|s| *s < t - SHAPE_SECONDS);
            self.t.drain(..start);
            self.q.drain(..start * self.columns);
        }
    }

    /// Every DOF at time `s`, between the rows either side of it (None outside what's kept).
    pub fn at(&self, s: f64) -> Option<Vec<f64>> {
        let (first, last) = (*self.t.first()?, *self.t.last()?);
        if s < first || s > last {
            return None;
        }
        let row = |i: usize| &self.q[i * self.columns..(i + 1) * self.columns];
        let j = self.t.partition_point(|t| *t < s).min(self.t.len() - 1);
        if j == 0 || self.t[j] == s {
            return Some(row(j).iter().map(|x| *x as f64).collect());
        }
        let w = (s - self.t[j - 1]) / (self.t[j] - self.t[j - 1]);
        let (a, b) = (row(j - 1), row(j));
        Some(
            a.iter()
                .zip(b)
                .map(|(a, b)| *a as f64 + w * (*b as f64 - *a as f64))
                .collect(),
        )
    }
}
/// s: changes closer than this share one mark (`live_run.MARK_GAP`).
const MARK_GAP: f64 = 0.25;
/// Maps kept (`foh.MapCache(24)`).
const MAPS: usize = 24;

/// The Bode points taken on one rotor: stale once it's changed.
#[derive(Clone, Debug)]
pub struct Sweep {
    pub tracked: TrackedSweep,
    pub stale: bool,
}

/// A live change's energy (J): the stored energy after it less before.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jump {
    pub t: f64,
    pub energy: f64,
}

/// The FOH update over one step: z₁ = Φ z₀ + Γ0 u₀ + Γ1 u₁ (u the generalized forces).
struct Foh {
    phi: Mat<f64>,
    g0: Mat<f64>,
    g1: Mat<f64>,
}

/// The rotor's matrices, reduced: q = T p.
struct Model {
    basis: Option<Basis>,
    /// rad/s: the speed the basis was made at.
    omega: f64,
    t: Mat<f64>,
    m: Mat<f64>,
    minv: Mat<f64>,
    /// rad/s: the first undamped mode at the basis' speed (0: none).
    first: f64,
    maps: HashMap<(i64, i64), std::rc::Rc<Foh>>,
}

impl Model {
    fn r(&self) -> usize {
        self.m.nrows()
    }
}

fn kmat(a: &Mat<f64>) -> KMat {
    let mut k = KMat::zeros(a.nrows(), a.ncols());
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            k.set(i, j, a[(i, j)]);
        }
    }
    k
}

fn fmat(a: &KMat) -> Mat<f64> {
    Mat::from_fn(a.rows, a.cols, |i, j| a.at(i, j))
}

fn mat_vec(a: &Mat<f64>, v: &[f64]) -> Vec<f64> {
    (0..a.nrows())
        .map(|i| (0..a.ncols()).map(|j| a[(i, j)] * v[j]).sum())
        .collect()
}

/// Aᵀ v.
fn mat_t_vec(a: &Mat<f64>, v: &[f64]) -> Vec<f64> {
    (0..a.ncols())
        .map(|j| (0..a.nrows()).map(|i| a[(i, j)] * v[i]).sum())
        .collect()
}

fn solve(a: &Mat<f64>, b: &[f64]) -> Vec<f64> {
    let rhs = Mat::from_fn(b.len(), 1, |i, _| b[i]);
    let x = a.partial_piv_lu().solve(rhs);
    (0..b.len()).map(|i| x[(i, 0)]).collect()
}

/// The model in its basis at speed Ω, the vectors `keep` added to it, so they're held exactly.
fn model(assembly: &Assembly, omega: f64, keep: &[Vec<f64>]) -> Model {
    let basis = assembly.basis(omega, REDUCED, keep);
    let n = assembly.n();
    let t = basis.as_ref().map_or_else(|| Mat::identity(n, n), |b| b.t.clone());
    let m = t.transpose() * &assembly.m * &t;
    let minv = m.partial_piv_lu().inverse();
    let first = assembly.lowest_frequency(omega, basis.as_ref());
    Model {
        basis,
        omega,
        t,
        m,
        minv,
        first,
        maps: HashMap::new(),
    }
}

/// Where the parts are and what kinds: a change to it is a mesh change.
fn same_layout(a: &Rotor, b: &Rotor) -> bool {
    let discs = |r: &Rotor| r.discs.iter().map(|d| d.z).collect::<Vec<_>>();
    let bearings = |r: &Rotor| {
        r.bearings
            .iter()
            .map(|b| (b.z, b.kind, b.pedestal.is_some()))
            .collect::<Vec<_>>()
    };
    let seals = |r: &Rotor| r.seals.iter().map(|s| s.z).collect::<Vec<_>>();
    discs(a) == discs(b) && bearings(a) == bearings(b) && seals(a) == seals(b)
}

fn same_mesh(a: &Rotor, b: &Rotor, na: &Assembly, nb: &Assembly) -> bool {
    let (x, y) = (a.nodes(), b.nodes());
    // NumPy's allclose: |x - y| <= 1e-8 + 1e-5 |y|
    x.len() == y.len()
        && x.iter().zip(&y).all(|(p, q)| (p - q).abs() <= 1e-8 + 1e-5 * q.abs())
        && same_layout(a, b)
        && na.n_control() == nb.n_control()
}

/// Python's `round(x, digits)` near enough for a cache key.
fn key(x: f64, digits: i32) -> i64 {
    (x * 10f64.powi(digits)).round() as i64
}

pub struct LiveBuilder {
    pub rotor: Rotor,
    pub assembly: Assembly,
    /// rad/s.
    pub target: f64,
    pub omega: f64,
    /// rad/s².
    pub ramp: f64,
    /// rad: the mark's angle.
    pub phase: f64,
    t: f64,
    /// s asked for and not yet stepped, under a step (at a steady speed).
    pub owed: f64,
    model: Model,
    z: Vec<f64>,
    hand: Vec<f64>,
    pub tripped: bool,
    /// The speed (rpm), the mark's angle, every point's x, then every point's y.
    pub record: SampleBuffer,
    pub shapes: Shapes,
    pub changed_at: f64,
    pub edits: Vec<f64>,
    pub jumps: Vec<Jump>,
    pub sweeps: Vec<Sweep>,
    tracker: RevolutionTracker,
    /// A load turning with the shaft besides the unbalance, Re(B e^{iφ}) on every DOF, the same at every speed
    /// (`live_measurement`'s bow and push, its `forcing`); empty: none.
    pub(crate) turning: Vec<c64>,
    /// Whether the steps feed the Bode points (`sweeps`): `live_measurement` tracks its own sensors instead.
    pub(crate) track: bool,
    /// The steps taken since it was last emptied, kept for a run built on this one to read (`live_measurement`'s
    /// `_take`); None: not kept.
    pub(crate) samples: Option<Samples>,
}

/// Steps' times, speeds (rad/s), angles and states, and where each chunk of held matrices ended.
#[derive(Clone, Debug, Default)]
pub(crate) struct Samples {
    pub ends: Vec<usize>,
    pub t: Vec<f64>,
    pub omega: Vec<f64>,
    pub phase: Vec<f64>,
    pub z: Vec<Vec<f64>>,
}

impl LiveBuilder {
    pub fn new(rotor: Rotor, rpm: f64, at_speed: bool) -> Result<Self> {
        let assembly = assemble(&rotor)?;
        let m = model(&assembly, 0.0, &[]);
        let mut live = Self {
            record: SampleBuffer::new(2 + 2 * rotor.points(), CAPACITY),
            shapes: Shapes::default(),
            rotor,
            assembly,
            target: 0.0,
            omega: 0.0,
            ramp: RAMP * RPM,
            phase: 0.0,
            t: 0.0,
            owed: 0.0,
            model: m,
            z: vec![],
            hand: vec![],
            tripped: false,
            changed_at: 0.0,
            edits: vec![],
            jumps: vec![],
            sweeps: vec![],
            tracker: RevolutionTracker::default(),
            turning: vec![],
            track: true,
            samples: None,
        };
        let rotor = live.rotor.clone();
        live.start(rotor, rpm, at_speed)?;
        Ok(live)
    }

    // ------------------------------------------------------------- what the reader does

    /// From rest, heading for `rpm` (or already turning at it, still): the clock, the record and the Bode points
    /// start again.
    pub fn start(&mut self, rotor: Rotor, rpm: f64, at_speed: bool) -> Result<()> {
        self.assembly = assemble(&rotor)?;
        self.record = SampleBuffer::new(2 + 2 * rotor.points(), CAPACITY);
        self.shapes = Shapes::new(self.assembly.n());
        self.rotor = rotor;
        self.target = rpm.max(0.0) * RPM;
        self.omega = if at_speed { self.target } else { 0.0 };
        self.phase = 0.0;
        self.t = 0.0;
        self.owed = 0.0;
        self.model = model(&self.assembly, self.basis_speed(self.target), &[]);
        self.z = vec![0.0; 2 * self.model.r() + self.assembly.n_control()];
        self.hand = vec![0.0; self.assembly.n()];
        self.tripped = false;
        self.changed_at = 0.0;
        self.edits.clear();
        self.jumps.clear();
        self.sweeps.clear();
        self.new_sweep();
        Ok(())
    }

    pub fn set_speed(&mut self, rpm: f64) {
        self.target = rpm.max(0.0) * RPM;
    }

    pub fn set_ramp(&mut self, rpm_per_s: f64) {
        self.ramp = rpm_per_s.max(1e-6) * RPM;
    }

    /// The hand on `node` (N, f_x + i f_y); 0 lets go.
    pub fn push(&mut self, node: usize, force: c64) {
        self.hand = vec![0.0; self.assembly.n()];
        if force != c64::new(0.0, 0.0) {
            self.hand[4 * node] = force.re;
            self.hand[4 * node + 2] = force.im;
        }
        self.mark_change();
    }

    pub fn held(&self) -> bool {
        self.hand.iter().any(|f| *f != 0.0)
    }

    /// A blow on `node` (N·s, J_x + i J_y): each mass takes its share of the momentum at once.
    pub fn tap(&mut self, node: usize, impulse: c64) {
        let mut j = vec![0.0; self.assembly.n()];
        j[4 * node] = impulse.re;
        j[4 * node + 2] = impulse.im;
        let r = self.model.r();
        let dv = mat_vec(&self.model.minv, &mat_t_vec(&self.model.t, &j));
        for (i, d) in dv.iter().enumerate() {
            self.z[r + i] += d;
        }
        self.mark_change();
    }

    /// Start the run from whirl mode `mode` at the speed now, its largest translation `size` (m), moving as it
    /// moves (false: there's no such mode).
    pub fn swing(&mut self, mode: usize, size: f64) -> Result<bool> {
        let m = modes(&self.assembly, self.omega, self.model.basis.as_ref())?;
        if mode >= m.hz.len() {
            return Ok(false);
        }
        let n = self.assembly.n();
        let shape: Vec<c64> = (0..n).map(|i| m.shapes[(i, mode)] * size).collect();
        let zeta = m.zeta[mode];
        let lam = c64::new(-zeta / (1.0 - zeta * zeta).max(1e-12).sqrt(), 1.0) * (TWO_PI * m.hz[mode]);
        let q: Vec<f64> = shape.iter().map(|s| s.re).collect();
        let v: Vec<f64> = shape.iter().map(|s| (lam * s).re).collect();
        self.set_motion(&q, &v);
        let r = self.model.r();
        self.z[2 * r..].iter_mut().for_each(|x| *x = 0.0);
        self.mark_change();
        Ok(true)
    }

    /// The rotor edited as it runs: true if the motion carried on, false if its mesh changed and it stopped.
    pub fn set_rotor(&mut self, rotor: Rotor) -> Result<bool> {
        let assembly = assemble(&rotor)?;
        if !same_mesh(&self.rotor, &rotor, &self.assembly, &assembly) {
            let rpm = self.target / RPM;
            self.start(rotor, rpm, false)?;
            return Ok(false);
        }
        let before = self.energy();
        let q = self.q();
        let momentum = mat_vec(&self.assembly.m, &self.qdot());
        let r = self.model.r();
        let control = self.z[2 * r..].to_vec();
        let v = solve(&assembly.m, &momentum);
        self.rotor = rotor;
        self.assembly = assembly;
        self.model = model(&self.assembly, self.basis_speed(self.omega), &[q.clone(), v]);
        let r = self.model.r();
        self.z = vec![0.0; 2 * r + self.assembly.n_control()];
        let p = solve(&self.model.m, &mat_t_vec(&self.model.t, &mat_vec(&self.assembly.m, &q)));
        let pdot = mat_vec(&self.model.minv, &mat_t_vec(&self.model.t, &momentum));
        self.z[..r].copy_from_slice(&p);
        self.z[r..2 * r].copy_from_slice(&pdot);
        self.z[2 * r..].copy_from_slice(&control);
        self.jumps.push(Jump {
            t: self.t,
            energy: self.energy() - before,
        });
        for s in &mut self.sweeps {
            s.stale = true;
        }
        self.new_sweep();
        self.mark_change();
        Ok(true)
    }

    pub fn clear_sweeps(&mut self) {
        self.sweeps.clear();
        self.new_sweep();
    }

    fn mark_change(&mut self) {
        self.changed_at = self.changed_at.max(self.t);
        match self.edits.last_mut() {
            Some(last) if self.t - *last < MARK_GAP => *last = self.t,
            _ => self.edits.push(self.t),
        }
    }

    // ------------------------------------------------------------- the state

    pub fn t(&self) -> f64 {
        self.t
    }

    pub fn rpm(&self) -> f64 {
        self.omega / RPM
    }

    /// The Ritz basis now, q = T p (the identity: the whole model).
    pub fn basis_t(&self) -> &Mat<f64> {
        &self.model.t
    }

    /// The reduced mass matrix's inverse, (Tᵀ M T)⁻¹.
    pub fn reduced_mass_inverse(&self) -> &Mat<f64> {
        &self.model.minv
    }

    /// The state: p, p' and the magnets' controllers' (in the basis: never compared with the Python's).
    pub fn state(&self) -> &[f64] {
        &self.z
    }

    pub fn q(&self) -> Vec<f64> {
        mat_vec(&self.model.t, &self.z[..self.model.r()])
    }

    pub fn qdot(&self) -> Vec<f64> {
        let r = self.model.r();
        mat_vec(&self.model.t, &self.z[r..2 * r])
    }

    fn set_motion(&mut self, q: &[f64], qdot: &[f64]) {
        let r = self.model.r();
        let fit = |v: &[f64]| solve(&self.model.m, &mat_t_vec(&self.model.t, &mat_vec(&self.assembly.m, v)));
        let (p, pdot) = (fit(q), fit(qdot));
        self.z[..r].copy_from_slice(&p);
        self.z[r..2 * r].copy_from_slice(&pdot);
    }

    /// The basis made again at its speed with `vectors` added, so they're held exactly (`live_measurement`'s bow's
    /// shape): the motion at rest.
    pub(crate) fn hold_in_basis(&mut self, vectors: &[Vec<f64>]) {
        self.model = model(&self.assembly, self.model.omega, vectors);
        self.z = vec![0.0; 2 * self.model.r() + self.assembly.n_control()];
    }

    /// The state now as the steady state under the loads at this speed (`live_measurement._steady_start`): z =
    /// Re(Z e^{iφ}), Z = (iΩ - A)⁻¹ B F, F the unbalance's Ω² U and the load turning with the shaft.
    pub(crate) fn hold_steady(&mut self) {
        let (w, r) = (self.omega, self.model.r());
        let a = self.assembly.state_matrix(w, self.model.basis.as_ref());
        let ns = a.nrows();
        let u = unbalance_load(&self.rotor);
        let f: Vec<c64> = (0..u.len())
            .map(|i| u[i] * (w * w) + self.turning.get(i).copied().unwrap_or_default())
            .collect();
        let t = &self.model.t;
        let tf: Vec<c64> = (0..r).map(|j| (0..t.nrows()).map(|i| f[i] * t[(i, j)]).sum()).collect();
        let mut b = Mat::<c64>::zeros(ns, 1);
        for i in 0..r {
            b[(r + i, 0)] = (0..r).map(|j| tf[j] * self.model.minv[(i, j)]).sum();
        }
        let m = Mat::<c64>::from_fn(ns, ns, |i, j| {
            let d = if i == j { c64::new(0.0, w) } else { c64::new(0.0, 0.0) };
            d - c64::new(a[(i, j)], 0.0)
        });
        let z = m.partial_piv_lu().solve(b);
        let turn = c64::from_polar(1.0, self.phase);
        self.z = (0..ns).map(|i| (z[(i, 0)] * turn).re).collect();
    }

    fn basis_speed(&self, omega: f64) -> f64 {
        if self.assembly.films.is_empty() { 0.0 } else { omega }
    }

    /// Kinetic plus strain (J): ½q'ᵀMq' + ½qᵀK_s q, K_s the stiffness's symmetric part at the speed now.
    pub fn energy(&self) -> f64 {
        let (q, v) = (self.q(), self.qdot());
        let k = self.assembly.stiffness(self.omega);
        let mv = mat_vec(&self.assembly.m, &v);
        let kq = mat_vec(&k, &q);
        let ktq = mat_t_vec(&k, &q);
        0.5 * v.iter().zip(&mv).map(|(a, b)| a * b).sum::<f64>()
            + 0.25
                * q.iter()
                    .zip(kq.iter().zip(&ktq))
                    .map(|(a, (b, c))| a * (b + c))
                    .sum::<f64>()
    }

    /// The loads on every DOF at one instant: the unbalance, U Ω² turning with the shaft (and U Ω̇ behind it as it
    /// speeds up), and the hand.
    fn forcing(&self, p: &[c64], omega: f64, phase: f64, alpha: f64) -> Vec<f64> {
        let turn = c64::from_polar(1.0, phase);
        let s = c64::new(omega * omega, -alpha);
        let mut f: Vec<f64> = p.iter().zip(&self.hand).map(|(u, h)| (s * u * turn).re + h).collect();
        for (x, b) in f.iter_mut().zip(&self.turning) {
            *x += (b * turn).re;
        }
        f
    }

    /// q'' now (n): from the state's derivative, the loads included.
    pub fn acceleration(&self) -> Vec<f64> {
        let r = self.model.r();
        let a = self.assembly.state_matrix(self.omega, self.model.basis.as_ref());
        let alpha = self.alpha(self.omega);
        let f = self.forcing(&unbalance_load(&self.rotor), self.omega, self.phase, alpha);
        let zdot = mat_vec(&a, &self.z);
        let push = mat_vec(&self.model.minv, &mat_t_vec(&self.model.t, &f));
        let pddot: Vec<f64> = (0..r).map(|i| zdot[r + i] + push[i]).collect();
        mat_vec(&self.model.t, &pddot)
    }

    fn alpha(&self, omega: f64) -> f64 {
        let gap = self.target - omega;
        if gap.abs() < 1e-12 {
            0.0
        } else {
            self.ramp.copysign(gap)
        }
    }

    // ------------------------------------------------------------- stepping

    fn step(&self, omega: f64) -> f64 {
        let mut h = MAX_STEP;
        if omega > 0.0 {
            h = h.min(TWO_PI / omega / STEPS_A_TURN);
        }
        if self.model.first > 0.0 {
            h = h.min(TWO_PI / self.model.first / STEPS_A_MODE);
        }
        h
    }

    fn maps(&mut self, omega: f64, h: f64) -> std::rc::Rc<Foh> {
        let k = (key(omega, 6), key(h, 12));
        if let Some(f) = self.model.maps.get(&k) {
            return f.clone();
        }
        if self.model.maps.len() >= MAPS {
            self.model.maps.clear();
        }
        let r = self.model.r();
        let a = self.assembly.state_matrix(omega, self.model.basis.as_ref());
        let mut b = Mat::<f64>::zeros(a.nrows(), r);
        for i in 0..r {
            for j in 0..r {
                b[(r + i, j)] = self.model.minv[(i, j)];
            }
        }
        let (phi, g1, g2) = expm_foh(&kmat(&a), &kmat(&b), h);
        let f = std::rc::Rc::new(Foh {
            phi: fmat(&phi),
            g0: fmat(&g1.combine(1.0, &g2, -1.0)),
            g1: fmat(&g2),
        });
        self.model.maps.insert(k, f.clone());
        f
    }

    /// Run on `duration` s; the steps taken (0 once tripped).
    pub fn advance(&mut self, duration: f64) -> usize {
        if self.tripped || duration <= 0.0 {
            return 0;
        }
        let end = self.t + self.owed + duration;
        let mut steps = 0;
        while self.t < end - 1e-12 && steps < MAX_STEPS && !self.tripped {
            let k = self.chunk(end, MAX_STEPS - steps);
            if k == 0 {
                break;
            }
            steps += k;
        }
        self.owed = if steps < MAX_STEPS {
            (end - self.t).max(0.0)
        } else {
            0.0
        };
        steps
    }

    fn chunk(&mut self, end: f64, most: usize) -> usize {
        let (w0, target) = (self.omega, self.target);
        if !self.assembly.films.is_empty() && (w0 - self.model.omega).abs() > BASIS_SPAN * self.model.omega.max(50.0) {
            let (q, v) = (self.q(), self.qdot());
            let control = self.z[2 * self.model.r()..].to_vec();
            self.model = model(&self.assembly, w0, &[q.clone(), v.clone()]);
            let r = self.model.r();
            self.z = vec![0.0; 2 * r + self.assembly.n_control()];
            self.set_motion(&q, &v);
            self.z[2 * r..].copy_from_slice(&control);
        }
        let alpha = self.alpha(w0);
        let mut span = end - self.t;
        if alpha != 0.0 {
            let reach = (target - w0).abs() / self.ramp;
            span = span.min(reach).min((SPEED_STEP * w0).max(SPEED_FLOOR) / self.ramp);
        }
        let w_mid = w0 + alpha * span / 2.0;
        let mut h = self.step(w_mid.max(w0 + alpha * span));
        let k = if alpha != 0.0 {
            let k = ((span / h - 1e-9).ceil() as usize).min(most).max(1);
            if span / k as f64 <= h * (1.0 + 1e-9) {
                h = span / k as f64;
            }
            k
        } else {
            let k = ((span / h + 1e-9) as usize).min(most);
            if k == 0 {
                return 0;
            }
            k
        };
        let foh = self.maps(w_mid, h);
        let (lo, hi) = (w0.min(target), w0.max(target));
        let p = unbalance_load(&self.rotor);
        let r = self.model.r();
        let ns = self.z.len();
        let (t0, phase0) = (self.t, self.phase);
        let mut times = Vec::with_capacity(k);
        let mut omegas = Vec::with_capacity(k);
        let mut phases = Vec::with_capacity(k);
        let mut states = Vec::with_capacity(k);
        let mut u_prev = mat_t_vec(&self.model.t, &self.forcing(&p, w0, phase0, alpha));
        let mut z = self.z.clone();
        for j in 1..=k {
            // as NumPy works them out: a mark falls on a sample at a steady speed (a step a whole fraction of a
            // turn), and the last bit of φ says which revolution it starts
            let t = t0 + h * j as f64;
            let tau = t - t0;
            let mut w = w0 + alpha * tau;
            if alpha != 0.0 {
                w = w.clamp(lo, hi);
            }
            let ph = phase0 + w0 * tau + 0.5 * alpha * (tau * tau);
            let u = mat_t_vec(&self.model.t, &self.forcing(&p, w, ph, alpha));
            let mut next = vec![0.0; ns];
            for (i, nx) in next.iter_mut().enumerate() {
                let mut s = 0.0;
                for c in 0..ns {
                    s += foh.phi[(i, c)] * z[c];
                }
                for c in 0..r {
                    s += foh.g0[(i, c)] * u_prev[c] + foh.g1[(i, c)] * u[c];
                }
                *nx = s;
            }
            z = next;
            u_prev = u;
            times.push(t);
            omegas.push(w);
            phases.push(ph);
            states.push(z.clone());
        }
        self.z = z;
        self.t = times[k - 1];
        let w_end = omegas[k - 1];
        self.omega = if (target - w_end).abs() > 1e-9 { w_end } else { target };
        self.phase = phases[k - 1];
        self.take(&times, &omegas, &phases, &states);
        k
    }

    fn take(&mut self, t: &[f64], omega: &[f64], phase: &[f64], z: &[Vec<f64>]) {
        let r = self.model.r();
        let (xs, ys) = self.rotor.translations();
        let cols = 2 + xs.len() + ys.len();
        let mut rows = Vec::with_capacity(t.len() * cols);
        let mut xy = Vec::with_capacity(t.len());
        let mut biggest = 0.0_f64;
        for (i, zi) in z.iter().enumerate() {
            let q = mat_vec(&self.model.t, &zi[..r]);
            rows.push(omega[i] / RPM);
            rows.push(phase[i]);
            rows.extend(xs.iter().map(|d| q[*d]));
            rows.extend(ys.iter().map(|d| q[*d]));
            self.shapes.push(t[i], &q);
            let at: Vec<[f64; 2]> = xs.iter().zip(&ys).map(|(a, b)| [q[*a], q[*b]]).collect();
            biggest = at.iter().fold(biggest, |m, p| m.max(p[0].hypot(p[1])));
            xy.push(at);
        }
        self.record.extend(t, &rows);
        if self.track {
            let sweep = &mut self.sweeps.last_mut().expect("a sweep from the start").tracked;
            self.tracker.feed(sweep, phase, omega, &xy);
        }
        if let Some(kept) = &mut self.samples {
            kept.t.extend(t);
            kept.omega.extend(omega);
            kept.phase.extend(phase);
            kept.z.extend(z.iter().cloned());
            kept.ends.push(kept.t.len());
        }
        if biggest > TRIP {
            self.tripped = true;
        }
    }

    fn new_sweep(&mut self) {
        self.sweeps.push(Sweep {
            tracked: TrackedSweep::new(self.ramp / RPM, true),
            stale: false,
        });
        self.tracker = RevolutionTracker::default();
    }

    // ------------------------------------------------------------- what's drawn

    /// The largest point translation over the record's last `seconds` (m).
    pub fn largest_swing(&self, seconds: f64) -> f64 {
        let n = self.rotor.points();
        let from = self.record.window_start(seconds);
        (from..self.record.len())
            .map(|i| {
                let row = self.record.row(i);
                (0..n)
                    .map(|p| row[2 + p].powi(2) + row[2 + n + p].powi(2))
                    .fold(0.0, f64::max)
            })
            .fold(0.0, f64::max)
            .sqrt()
    }

    /// Each shaft element's bending moment at its two ends (N·m): the two planes' together.
    pub fn moments(&self) -> Vec<[f64; 2]> {
        self.moments_of(&self.q())
    }

    /// Each section's bending moment at its two ends, of the displacements `q` (N·m).
    pub fn moments_of(&self, q: &[f64]) -> Vec<[f64; 2]> {
        self.assembly
            .parts
            .iter()
            .filter(|p| p.owner.0 == "section")
            .map(|p| {
                let local: Vec<f64> = p.dofs.iter().map(|d| q[*d]).collect();
                let fe = mat_vec(&p.k, &local);
                [fe[1].hypot(fe[3]), fe[5].hypot(fe[7])]
            })
            .collect()
    }

    /// Each bearing's push on the shaft now, f_x + i f_y (N).
    pub fn bearing_forces(&self) -> Vec<c64> {
        (0..self.rotor.bearings.len())
            .map(|i| self.part_forces(("bearing", i))["net"])
            .collect()
    }

    /// The forces on a disk, or on the shaft at a bearing or a seal, or on a pedestal, cut free (N, f_x + i f_y),
    /// by name (`LiveBuilder.part_forces`): a bearing's or a seal's `spring`, `damper`, `control` and `net`; a
    /// disk's `unbalance`, `hand`, `shaft`, `net` (= m a) and `gyroscopic` (N·m); a pedestal's `bearing`, `spring`,
    /// `damper` and `net`.
    pub fn part_forces(&self, selection: Selection) -> HashMap<&'static str, c64> {
        let (kind, i) = selection;
        let (q, v) = (self.q(), self.qdot());
        let a = &self.assembly;
        let mut out = HashMap::new();
        if kind == "pedestal" {
            let p = self
                .rotor
                .pedestal_dof(i)
                .expect("a pedestal is picked only under a bearing on one");
            let ped = self.rotor.bearings[i].pedestal.expect("a pedestal");
            let acc = self.acceleration();
            out.insert("bearing", -self.part_forces(("bearing", i))["net"]);
            out.insert("spring", -c64::new(ped.kx * q[p], ped.ky * q[p + 1]));
            out.insert("damper", -c64::new(ped.cx * v[p], ped.cy * v[p + 1]));
            out.insert("net", c64::new(ped.mx * acc[p], ped.my * acc[p + 1]));
            return out;
        }
        let part = a
            .parts
            .iter()
            .find(|p| p.owner == selection)
            .unwrap_or_else(|| panic!("no part {selection:?}"));
        let d = &part.dofs;
        let at = |x: &[f64]| d.iter().map(|k| x[*k]).collect::<Vec<_>>();
        if kind == "bearing" || kind == "seal" {
            let fs = mat_vec(&part.stiffness(self.omega), &at(&q));
            let fd = mat_vec(&part.damping(self.omega), &at(&v));
            let spring = -c64::new(fs[0], fs[1]);
            let damper = -c64::new(fd[0], fd[1]);
            let mut control = c64::new(0.0, 0.0);
            let mut k = 2 * self.model.r();
            for (dof, _, m) in &a.axes {
                let (_, _, c) = m.state_space();
                if d.contains(dof) {
                    let f = -m.current_gain() * c.iter().zip(&self.z[k..k + c.len()]).map(|(a, b)| a * b).sum::<f64>();
                    control += if *dof == d[0] {
                        c64::new(f, 0.0)
                    } else {
                        c64::new(0.0, f)
                    };
                }
                k += c.len();
            }
            out.insert("spring", spring);
            out.insert("damper", damper);
            out.insert("control", control);
            out.insert("net", spring + damper + control);
            return out;
        }
        let disc = &self.rotor.discs[i];
        let node = self.rotor.node_at(disc.z);
        let acc = self.acceleration();
        let ma = c64::new(acc[4 * node], acc[4 * node + 2]) * disc.mass;
        let u = c64::from_polar(disc.unbalance, self.phase + disc.unbalance_angle);
        let unbalance = u * c64::new(self.omega * self.omega, -self.alpha(self.omega));
        let hand = c64::new(self.hand[4 * node], self.hand[4 * node + 2]);
        let moment: Vec<f64> = mat_vec(&part.g, &at(&v)).iter().map(|x| -self.omega * x).collect();
        out.insert("unbalance", unbalance);
        out.insert("hand", hand);
        out.insert("shaft", ma - unbalance - hand);
        out.insert("net", ma);
        out.insert("gyroscopic", c64::new(moment[1], moment[3]));
        out
    }
}

//! The Frame builder's forced response, worked two ways: the conventional real-mode model and the state space
//! (`core/frame_response.py`).
//!
//! Conventional: each undamped mode a single oscillator, c_r = φ_rᵀ C φ_r plus Rayleigh's α + βω_r², the off-diagonal
//! φ_rᵀ C φ_s dropped. State space: the whole M q̈ + C q̇ + K q = f, first order, massless undamped DOFs condensed out
//! statically, a massless DOF with a damper a first-order state of its own. `formulations` pairs the state space's
//! poles with the undamped modes (MAC plus the frequency's log ratio, a linear assignment). `frf` is the receptance
//! by A's eigenvectors (a direct solve where they're ill-conditioned); `response` steps a load exactly, its own states
//! stacked under A, one matrix exponential a step.

use faer::linalg::solvers::Solve;
use faer::{Mat as FMat, c64};
use vib_kernels::linalg::{Mat, balanced, expm, solve};

use crate::Result;
use crate::complex_modes::{Complexity, complexity, linear_sum_assignment};
use crate::frame::{Assembly, Frame, Modes, TWO_PI, assemble, condense, modes};
use crate::modal::mac;

pub const SAMPLES: usize = 2400; // in a time response
pub const RECORD_PERIODS: f64 = 12.0; // of the first mode, in a response's record
pub const DRIVE_PERIODS: f64 = 20.0; // of a harmonic load's
pub const FRF_MODES: usize = 8; // the FRF's band reaches past this many modes
pub const FRF_POINTS: usize = 600;
pub const OSCILLATES: f64 = 1e-6; // |Im λ| above this × |λ|: a mode, not a real root
pub const STILL: f64 = 1e-9; // |λ| below this × the largest: a rigid (mechanism) root
pub const WELL_POSED: f64 = 1e10; // cond of A's eigenvectors above this: work the FRF by solving instead

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoadKind {
    Harmonic,
    Impulse,
    Step,
}

pub const LOAD_KINDS: [LoadKind; 3] = [LoadKind::Harmonic, LoadKind::Impulse, LoadKind::Step];

impl LoadKind {
    pub fn name(self) -> &'static str {
        match self {
            LoadKind::Harmonic => "Harmonic",
            LoadKind::Impulse => "Impulse",
            LoadKind::Step => "Step",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            LoadKind::Harmonic => "HARMONIC",
            LoadKind::Impulse => "IMPULSE",
            LoadKind::Step => "STEP",
        }
    }
}

/// A force on one DOF (N; a moment on a turn, N·m), from rest at t = 0: F sin Ωt, an impulse of F·1 s, or a step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Load {
    pub node: usize,
    pub dof: usize, // 0 u, 1 v, 2 θ
    pub kind: LoadKind,
    pub size: f64,
    pub hz: f64,
}

impl Default for Load {
    fn default() -> Self {
        Self {
            node: 0,
            dof: 1,
            kind: LoadKind::Impulse,
            size: 100.0,
            hz: 10.0,
        }
    }
}

impl Load {
    pub fn index(&self) -> usize {
        3 * self.node + self.dof
    }
}

/// (α, β) of C = αM + βK with ζ at the first two modes of hz (only β, ζ at mode 1, if there is one).
pub fn rayleigh(zeta: f64, hz: &[f64]) -> (f64, f64) {
    let w: Vec<f64> = hz.iter().filter(|h| **h > 0.0).map(|h| TWO_PI * h).collect();
    if zeta <= 0.0 || w.is_empty() {
        return (0.0, 0.0);
    }
    if w.len() == 1 {
        return (0.0, 2.0 * zeta / w[0]);
    }
    let (w1, w2) = (w[0], w[1]);
    (2.0 * zeta * w1 * w2 / (w1 + w2), 2.0 * zeta / (w1 + w2))
}

/// x' = A x + B f, f the force on every DOF; every DOF's displacement is `out` x.
#[derive(Clone)]
pub struct StateModel {
    pub a: Mat,
    pub b: Mat,                     // (states, n_dof)
    pub out: Mat,                   // (n_dof, states)
    pub kept: Option<Vec<usize>>,   // the state space's: the DOF each displacement state is
    pub moving: Option<Vec<usize>>, // ... and which of them have a velocity state (in order, after them)
}

impl StateModel {
    pub fn size(&self) -> usize {
        self.a.rows
    }
}

fn inverse(a: &Mat) -> Mat {
    solve(a.clone(), Mat::eye(a.rows))
}

fn symmetrized(a: &Mat) -> Mat {
    let n = a.rows;
    Mat::from_rows(
        n,
        n,
        (0..n * n)
            .map(|k| 0.5 * (a.at(k / n, k % n) + a.at(k % n, k / n)))
            .collect(),
    )
}

fn mask(mask: &[bool]) -> Vec<usize> {
    mask.iter().enumerate().filter(|(_, m)| **m).map(|(i, _)| i).collect()
}

fn row_zero(a: &Mat, i: usize) -> bool {
    a.row(i).iter().all(|x| *x == 0.0)
}

/// The 2-norm condition number of a complex matrix (`np.linalg.cond`).
fn cond_c(a: &FMat<c64>) -> f64 {
    let s = a.singular_values().unwrap_or_default();
    let (top, low) = (
        s.iter().copied().fold(0.0, f64::max),
        s.iter().copied().fold(f64::INFINITY, f64::min),
    );
    if low > 0.0 { top / low } else { f64::INFINITY }
}

/// The state space of the whole M, C, K (the dampers and the Rayleigh damping), massless undamped DOFs condensed out;
/// a massless DOF with a damper keeps a first-order state (`exact_model`).
pub fn exact_model(frame: &Frame, a: &Assembly, result: &Modes) -> Result<StateModel> {
    let free = a.free_dofs();
    let (mut m, mut c, mut k) = (
        a.m.select(&free, &free),
        a.c.select(&free, &free),
        a.k.select(&free, &free),
    );
    let mass: Vec<bool> = (0..free.len()).map(|i| !row_zero(&m, i)).collect();
    let damped: Vec<bool> = (0..free.len()).map(|i| !mass[i] && !row_zero(&c, i)).collect();
    let keep: Vec<bool> = (0..free.len()).map(|i| mass[i] || damped[i]).collect();
    let r = if keep.iter().all(|k| *k) {
        Mat::eye(free.len())
    } else {
        let (kr, mr, r) = condense(&k, &m, &keep)?;
        let kept = mask(&keep);
        c = c.select(&kept, &kept); // the dropped DOFs have no damping: R's static part adds none
        k = kr;
        m = mr;
        r
    };
    let (alpha, beta) = rayleigh(frame.zeta, &result.hz);
    let c = c.combine(1.0, &m.combine(alpha, &k, beta), 1.0);
    let (m, c, k) = (symmetrized(&m), symmetrized(&c), symmetrized(&k));
    let kept_mask: Vec<bool> = mask(&keep).iter().map(|&i| mass[i]).collect();
    let damped_kept: Vec<bool> = mask(&keep).iter().map(|&i| damped[i]).collect();
    let (qm, qd) = (mask(&kept_mask), mask(&damped_kept));
    let (nk, nm) = (keep.iter().filter(|k| **k).count(), qm.len());
    let all: Vec<usize> = (0..nk).collect();
    let mut aa = Mat::zeros(nk + nm, nk + nm);
    let mut bk = Mat::zeros(nk + nm, nk);
    let minv = inverse(&m.select(&qm, &qm));
    let mut cv = c.select(&qm, &qm);
    let mut kq = k.select(&qm, &all);
    for (p, &q) in qm.iter().enumerate() {
        aa.set(q, nk + p, 1.0);
        for (s, _) in qm.iter().enumerate() {
            bk.set(nk + p, qm[s], minv.at(p, s));
        }
    }
    if !qd.is_empty() {
        // C_dd q̇_d = f_d − C_dm v − K_d q
        let cdd = c.select(&qd, &qd);
        if crate::substructure::cond(&cdd) > 1e12 {
            return Err("A damper's massless end can move with nothing to resist it: add a mass or a spring.".into());
        }
        let d = inverse(&cdd);
        let (cmd, cdm) = (c.select(&qm, &qd), c.select(&qd, &qm));
        let d_cdm = d.matmul(&cdm);
        let d_kd = d.matmul(&k.select(&qd, &all));
        for (p, &q) in qd.iter().enumerate() {
            for s in 0..nm {
                aa.set(q, nk + s, -d_cdm.at(p, s));
            }
            for s in 0..nk {
                aa.set(q, s, -d_kd.at(p, s));
            }
            for (s, &q2) in qd.iter().enumerate() {
                bk.set(q, q2, d.at(p, s));
            }
        }
        cv = cv.combine(1.0, &cmd.matmul(&d_cdm), -1.0);
        kq = kq.combine(1.0, &cmd.matmul(&d_kd), -1.0);
        let mcd = minv.matmul(&cmd).matmul(&d);
        for p in 0..nm {
            for (s, &q2) in qd.iter().enumerate() {
                bk.set(nk + p, q2, -mcd.at(p, s));
            }
        }
    }
    let mk = minv.matmul(&kq);
    let mc = minv.matmul(&cv);
    for p in 0..nm {
        for s in 0..nk {
            aa.set(nk + p, s, -mk.at(p, s));
        }
        for s in 0..nm {
            aa.set(nk + p, nk + s, -mc.at(p, s));
        }
    }
    let n_dof = frame.n_dof();
    let mut b = Mat::zeros(nk + nm, n_dof);
    // B[:, free] = Bk Rᵀ
    for i in 0..nk + nm {
        for (f, &dof) in free.iter().enumerate() {
            let v: f64 = (0..nk).map(|s| bk.at(i, s) * r.at(f, s)).sum();
            b.set(i, dof, v);
        }
    }
    let mut out = Mat::zeros(n_dof, nk + nm);
    for (f, &dof) in free.iter().enumerate() {
        for s in 0..nk {
            out.set(dof, s, r.at(f, s));
        }
    }
    let kept_dofs = mask(&keep).iter().map(|&i| free[i]).collect();
    Ok(StateModel {
        a: aa,
        b,
        out,
        kept: Some(kept_dofs),
        moving: Some(qm),
    })
}

/// c_r = φ_rᵀ C φ_r for each mode, with the Rayleigh part α + βω_r² (`modal_damping`).
pub fn modal_damping(frame: &Frame, a: &Assembly, result: &Modes) -> Vec<f64> {
    let phi = &result.shapes;
    let (alpha, beta) = rayleigh(frame.zeta, &result.hz);
    let cphi = a.c.matmul(phi);
    (0..phi.cols)
        .map(|r| {
            let w = TWO_PI * result.hz[r];
            (0..phi.rows).map(|i| phi.at(i, r) * cphi.at(i, r)).sum::<f64>() + alpha + beta * w * w
        })
        .collect()
}

/// One oscillator per undamped mode, ΦᵀCΦ's diagonal kept: p'' + c_r p' + ω_r² p = φ_rᵀ f, q = Φ p.
pub fn conventional_model(frame: &Frame, a: &Assembly, result: &Modes) -> StateModel {
    let phi = &result.shapes;
    let n = phi.cols;
    let c = modal_damping(frame, a, result);
    let mut aa = Mat::zeros(2 * n, 2 * n);
    for r in 0..n {
        let w = TWO_PI * result.hz[r];
        aa.set(r, n + r, 1.0);
        aa.set(n + r, r, -w * w);
        aa.set(n + r, n + r, -c[r]);
    }
    let n_dof = frame.n_dof();
    let mut b = Mat::zeros(2 * n, n_dof);
    let mut out = Mat::zeros(n_dof, 2 * n);
    for r in 0..n {
        for i in 0..n_dof {
            b.set(n + r, i, phi.at(i, r));
            out.set(i, r, phi.at(i, r));
        }
    }
    StateModel {
        a: aa,
        b,
        out,
        kept: None,
        moving: None,
    }
}

/// An undamped mode beside the state space's mode that pairs with it.
#[derive(Clone, Debug)]
pub struct DampedMode {
    pub index: usize,
    pub hz: f64,                 // undamped
    pub zeta_conventional: f64,  // c_r / 2ω_r
    pub pole: Option<c64>,       // the exact pole (Im > 0); None if overdamped (or a mechanism)
    pub shape: Option<Vec<c64>>, // its ψ over every DOF, largest entry 1
    pub measures: Option<Complexity>,
}

impl DampedMode {
    pub fn hz_exact(&self) -> f64 {
        self.pole.map_or(f64::NAN, |p| p.norm() / TWO_PI)
    }

    pub fn zeta_exact(&self) -> f64 {
        self.pole.map_or(f64::NAN, |p| -p.re / p.norm())
    }
}

#[derive(Clone)]
pub struct Formulations {
    pub result: Modes,
    pub exact: StateModel,
    pub conventional: StateModel,
    pub modes: Vec<DampedMode>,
    pub roots: Vec<f64>, // the state space's real roots that aren't rigid (1/s, < 0), descending
    pub proportional: bool,
}

fn to_faer(a: &Mat) -> FMat<f64> {
    FMat::from_fn(a.rows, a.cols, |i, j| a.at(i, j))
}

/// A's eigenvalues and eigenvectors (`np.linalg.eig`), the vectors' scale their own.
fn eig(a: &Mat) -> Result<(Vec<c64>, FMat<c64>)> {
    let n = a.rows;
    if n == 0 {
        return Ok((vec![], FMat::zeros(0, 0)));
    }
    // balanced first, as LAPACK's geev is: a stiff frame's A spans ω² from its first mode to its shear modes
    let (ab, d) = balanced(a);
    let e = to_faer(&ab)
        .eigen()
        .map_err(|e| format!("the state matrix's eigenvalues: {e:?}"))?;
    let lam = (0..n).map(|i| e.S()[i]).collect();
    let v = FMat::from_fn(n, n, |i, j| e.U()[(i, j)] * d[i]);
    Ok((lam, v))
}

pub fn formulations(frame: &Frame, assembly: Option<&Assembly>, result: Option<&Modes>) -> Result<Formulations> {
    let owned_a;
    let a = match assembly {
        Some(a) => a,
        None => {
            owned_a = assemble(frame);
            &owned_a
        }
    };
    let result = match result {
        Some(r) => r.clone(),
        None => modes(frame, Some(a))?,
    };
    let exact = exact_model(frame, a, &result)?;
    let conventional = conventional_model(frame, a, &result);
    let (lam, v) = eig(&exact.a)?;
    let top = lam.iter().fold(0.0f64, |m, l| m.max(l.norm()));
    let upper: Vec<usize> = (0..lam.len())
        .filter(|&i| lam[i].im > OSCILLATES * lam[i].norm())
        .collect();
    let n_dof = frame.n_dof();
    // ψ = out V[:, upper]
    let psi: Vec<Vec<c64>> = upper
        .iter()
        .map(|&k| {
            (0..n_dof)
                .map(|i| (0..exact.out.cols).map(|s| v[(s, k)] * exact.out.at(i, s)).sum())
                .collect()
        })
        .collect();
    let elastic: Vec<usize> = (0..result.hz.len()).filter(|&r| result.hz[r] > 0.0).collect();
    let mut pole: Vec<Option<usize>> = vec![None; result.hz.len()];
    if !upper.is_empty() && !elastic.is_empty() {
        let shape = |r: usize| -> Vec<c64> { (0..n_dof).map(|i| c64::new(result.shapes.at(i, r), 0.0)).collect() };
        let cost: Vec<Vec<f64>> = elastic
            .iter()
            .map(|&r| {
                let s = shape(r);
                (0..upper.len())
                    .map(|k| 1.0 - mac(&s, &psi[k]) + (lam[upper[k]].norm() / (TWO_PI * result.hz[r])).ln().abs())
                    .collect()
            })
            .collect();
        let (rows, cols) = linear_sum_assignment(&cost);
        for (r, c) in rows.iter().zip(&cols) {
            pole[elastic[*r]] = Some(*c);
        }
    }
    let c = modal_damping(frame, a, &result);
    let mut out = Vec::with_capacity(result.hz.len());
    for r in 0..result.hz.len() {
        let w = TWO_PI * result.hz[r];
        let zeta = if w > 0.0 { c[r] / (2.0 * w) } else { f64::NAN };
        match pole[r] {
            Some(k) => {
                let p = &psi[k];
                let mut big = 0;
                for (i, x) in p.iter().enumerate() {
                    if x.norm() > p[big].norm() {
                        big = i;
                    }
                }
                let shape: Vec<c64> = p.iter().map(|x| x / p[big]).collect();
                let measures = complexity(&shape);
                out.push(DampedMode {
                    index: r,
                    hz: result.hz[r],
                    zeta_conventional: zeta,
                    pole: Some(lam[upper[k]]),
                    shape: Some(shape),
                    measures: Some(measures),
                });
            }
            None => out.push(DampedMode {
                index: r,
                hz: result.hz[r],
                zeta_conventional: zeta,
                pole: None,
                shape: None,
                measures: None,
            }),
        }
    }
    let mut roots: Vec<f64> = lam
        .iter()
        .filter(|l| l.im.abs() <= OSCILLATES * l.norm())
        .map(|l| l.re)
        .filter(|re| *re < -STILL * top)
        .collect();
    roots.sort_by(|a, b| b.total_cmp(a));
    // ΦᵀCΦ diagonal, to round-off
    let phi = &result.shapes;
    let coupling = transpose_times(phi, &a.c.matmul(phi));
    let n = coupling.rows;
    let (mut off, mut all) = (0.0f64, 0.0f64);
    for i in 0..n {
        for j in 0..n {
            let x = coupling.at(i, j).abs();
            all = all.max(x);
            if i != j {
                off = off.max(x);
            }
        }
    }
    let proportional = off <= 1e-9 * all.max(1e-300);
    Ok(Formulations {
        result,
        exact,
        conventional,
        modes: out,
        roots,
        proportional,
    })
}

/// Aᵀ B.
pub fn transpose_times(a: &Mat, b: &Mat) -> Mat {
    let mut out = Mat::zeros(a.cols, b.cols);
    for i in 0..a.cols {
        for j in 0..b.cols {
            out.set(i, j, (0..a.rows).map(|k| a.at(k, i) * b.at(k, j)).sum());
        }
    }
    out
}

// -------------------------------------------------------------------- frequency response

fn geomspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let (la, lb) = (a.ln(), b.ln());
    (0..n)
        .map(|i| {
            if i + 1 == n {
                b
            } else if i == 0 {
                a
            } else {
                (la + (lb - la) * i as f64 / (n - 1) as f64).exp()
            }
        })
        .collect()
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            if n == 1 {
                a
            } else {
                a + (b - a) * i as f64 / (n - 1) as f64
            }
        })
        .collect()
}

/// Hz: log-spaced over the first FRF_MODES modes, denser over each; none falls on a natural frequency (`frf_grid`).
pub fn frf_grid(hz: &[f64], points: usize) -> Vec<f64> {
    let fn_: Vec<f64> = hz.iter().copied().filter(|h| *h > 0.0).take(FRF_MODES).collect();
    if fn_.is_empty() {
        return geomspace(0.1, 100.0, points);
    }
    let lo = fn_.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = fn_.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut all = geomspace(0.3 * lo, 1.3 * hi, points);
    let around = linspace(-0.08, 0.08, 80); // an even count: f itself left out
    for f in &fn_ {
        all.extend(around.iter().map(|d| f * (1.0 + d)));
    }
    all.sort_by(f64::total_cmp);
    all.dedup();
    all
}

/// The receptance from a force on DOF `inp` to DOF `out`'s displacement (m/N), at each frequency (`frf`).
pub fn frf(model: &StateModel, freqs_hz: &[f64], inp: usize, out: usize) -> Result<Vec<c64>> {
    let n = model.size();
    let b: Vec<f64> = (0..n).map(|i| model.b.at(i, inp)).collect();
    let c: Vec<f64> = model.out.row(out).to_vec();
    let (lam, v) = eig(&model.a)?;
    if n > 0 && cond_c(&v) < WELL_POSED {
        let bc = FMat::<c64>::from_fn(n, 1, |i, _| c64::new(b[i], 0.0));
        let vb = v.partial_piv_lu().solve(&bc);
        let weight: Vec<c64> = (0..n)
            .map(|k| (0..n).map(|i| v[(i, k)] * c[i]).sum::<c64>() * vb[(k, 0)])
            .collect();
        return Ok(freqs_hz
            .iter()
            .map(|f| {
                let s = c64::new(0.0, TWO_PI * f);
                (0..n).map(|k| weight[k] / (s - lam[k])).sum()
            })
            .collect());
    }
    Ok(state_receptance(&model.a, &b, &c, freqs_hz))
}

/// c (iω I − A)⁻¹ b at each frequency (`modal.state_receptance`), NaN where singular.
pub fn state_receptance(a: &Mat, b: &[f64], c: &[f64], freqs_hz: &[f64]) -> Vec<c64> {
    let n = a.rows;
    freqs_hz
        .iter()
        .map(|f| {
            let s = TWO_PI * f;
            let z = FMat::<c64>::from_fn(n, n, |i, j| c64::new(-a.at(i, j), if i == j { s } else { 0.0 }));
            let rhs = FMat::<c64>::from_fn(n, 1, |i, _| c64::new(b[i], 0.0));
            let x = z.partial_piv_lu().solve(&rhs);
            (0..n).map(|i| x[(i, 0)] * c[i]).sum()
        })
        .collect()
}

// -------------------------------------------------------------------- time response

/// The times (s) a response is worked out at: RECORD_PERIODS of the first mode, or DRIVE_PERIODS of a harmonic
/// load if that's longer (`record`).
pub fn record(hz: &[f64], load: &Load) -> Vec<f64> {
    let mut span = hz.iter().find(|h| **h > 0.0).map_or(1.0, |f| RECORD_PERIODS / f);
    if load.kind == LoadKind::Harmonic && load.hz > 0.0 {
        span = span.max(DRIVE_PERIODS / load.hz);
    }
    linspace(0.0, span, SAMPLES)
}

/// A sine drive as two more states: z' = A z + b sin Ωt becomes w' = A' w for w = (z, s, c) (`foh.with_harmonic`).
pub fn with_harmonic(a: &Mat, b: &[f64], omega: f64) -> Mat {
    let n = a.rows;
    let mut out = Mat::zeros(n + 2, n + 2);
    for (i, bi) in b.iter().enumerate().take(n) {
        for j in 0..n {
            out.set(i, j, a.at(i, j));
        }
        out.set(i, n, *bi);
    }
    out.set(n, n + 1, omega);
    out.set(n + 1, n, -omega);
    out
}

/// Every DOF's displacement (len(t), n_dof) under the load, from rest, exactly at each time (t evenly spaced from
/// 0): the load's own states stacked under A, one exponential a step (`response`).
pub fn response(model: &StateModel, load: &Load, t: &[f64]) -> Vec<Vec<f64>> {
    let n = model.size();
    let b: Vec<f64> = (0..n).map(|i| model.b.at(i, load.index()) * load.size).collect();
    let (a, z0) = match load.kind {
        LoadKind::Impulse => (model.a.clone(), b.clone()),
        LoadKind::Step => {
            let mut a = Mat::zeros(n + 1, n + 1);
            for (i, bi) in b.iter().enumerate() {
                for j in 0..n {
                    a.set(i, j, model.a.at(i, j));
                }
                a.set(i, n, *bi);
            }
            let mut z0 = vec![0.0; n + 1];
            z0[n] = 1.0;
            (a, z0)
        }
        LoadKind::Harmonic => {
            // (s, c) from (0, 1): s = sin Ωt
            let a = with_harmonic(&model.a, &b, TWO_PI * load.hz);
            let mut z0 = vec![0.0; n + 2];
            z0[n + 1] = 1.0;
            (a, z0)
        }
    };
    let h = if t.len() > 1 { t[1] - t[0] } else { 0.0 };
    let ah = Mat::from_rows(a.rows, a.cols, a.data.iter().map(|x| x * h).collect());
    let phi = expm(&ah);
    let mut z = z0;
    let mut out = Vec::with_capacity(t.len());
    let n_dof = model.out.rows;
    for step in 0..t.len() {
        if step > 0 {
            let mut next = vec![0.0; z.len()];
            phi.mul_add(&z, &mut next);
            z = next;
        }
        out.push(
            (0..n_dof)
                .map(|i| (0..n).map(|s| model.out.at(i, s) * z[s]).sum())
                .collect(),
        );
    }
    out
}

#[derive(Clone)]
pub struct Responses {
    pub freqs: Vec<f64>, // Hz
    pub frf_exact: Vec<c64>,
    pub frf_conventional: Vec<c64>,
    pub t: Vec<f64>,
    pub exact: Vec<Vec<f64>>, // (samples, n_dof)
    pub conventional: Vec<Vec<f64>>,
}

/// Both models' FRF (the load's DOF to `out`) and time response to the load.
pub fn responses(f: &Formulations, load: &Load, out: usize) -> Result<Responses> {
    let freqs = frf_grid(&f.result.hz, FRF_POINTS);
    let t = record(&f.result.hz, load);
    Ok(Responses {
        frf_exact: frf(&f.exact, &freqs, load.index(), out)?,
        frf_conventional: frf(&f.conventional, &freqs, load.index(), out)?,
        exact: response(&f.exact, load, &t),
        conventional: response(&f.conventional, load, &t),
        freqs,
        t,
    })
}

//! Modal coupling of two subsystems, each reduced to one equivalent oscillator (`core/modal_coupling.py`).
//!
//! The chain is split after mass j: A, masses 1..j on their own ground (its tip free), and B, the rest, its first
//! spring and damper tied to ground. One mode of each becomes a single-DOF oscillator, and the two are joined the way
//! A and B are, B's on A's: ground —[k_a, c_a]— m_a —[k_b, c_b]— m_b. B's oscillator takes its mode's effective mass
//! Γ² (Γ = φᵀM1, φ mass-normalized), the rest of B (its residual mass) riding on m_a; A's takes its mode's modal mass
//! at the tip, 1/φ_tip², or its effective mass. Each keeps its mode's frequency and modal damping. With the tip modal
//! mass and the residual mass the 2-DOF model is the Rayleigh–Ritz projection of the chain: its frequencies are upper
//! bounds of the chain's.

use faer::Mat as FMat;
use faer::c64;
use vib_kernels::linalg::Mat;

use crate::Result;
use crate::chain::{ChainSystem, assemble_chain};
use crate::modal::{ModalResult, complexified, mac, normal_modes, receptance};
use crate::oscillator::TWO_PI;

pub const ROUND_OFF: f64 = 1e-9; // a relative frequency error below this is round-off: the 2-DOF model is exact
pub const A_MASSES: [&str; 2] = ["tip", "effective"]; // how A's oscillator mass is chosen
pub const SWEEPS: [&str; 2] = ["frequency", "mass"];
pub const FRF_POINTS: [&str; 2] = ["interface", "free"]; // A's tip, or B's tip (the chain's free end)

/// A's oscillator mass's name, as the page shows it (`A_MASS_NAMES`).
pub fn a_mass_name(a_mass: &str) -> &'static str {
    if a_mass == "tip" {
        "modal mass at the interface"
    } else {
        "effective mass (base)"
    }
}

/// One side of the split, grounded, with its own modes (mass-normalized) (`Subsystem`).
#[derive(Clone)]
pub struct Subsystem {
    pub name: &'static str, // "A" or "B"
    pub dofs: Vec<usize>,   // global 0-based, ascending
    pub m: Mat,
    pub c: Mat,
    pub k: Mat,
    pub omegas: Vec<f64>, // rad/s, undamped
    pub phi: Mat,         // columns: mass-normalized modes, signed so that Γ ≥ 0
}

impl Subsystem {
    pub fn size(&self) -> usize {
        self.dofs.len()
    }

    pub fn total_mass(&self) -> f64 {
        (0..self.size()).map(|i| self.m.at(i, i)).sum()
    }

    pub fn fn_hz(&self) -> Vec<f64> {
        self.omegas.iter().map(|w| w / TWO_PI).collect()
    }

    /// Γ_r = φ_rᵀ M 1: how much a rigid motion of the base drives mode r.
    pub fn participation(&self) -> Vec<f64> {
        let n = self.size();
        let m1: Vec<f64> = (0..n).map(|i| (0..n).map(|j| self.m.at(i, j)).sum()).collect();
        (0..n)
            .map(|r| (0..n).map(|i| self.phi.at(i, r) * m1[i]).sum())
            .collect()
    }

    /// Γ_r² (kg); they sum to the total mass.
    pub fn effective_masses(&self) -> Vec<f64> {
        self.participation().iter().map(|g| g * g).collect()
    }

    /// φ_rᵀ C φ_r (1/s): 2ζ_rω_r for a mass-normalized mode.
    pub fn modal_damping(&self) -> Vec<f64> {
        let n = self.size();
        (0..n)
            .map(|r| {
                (0..n)
                    .map(|i| {
                        (0..n)
                            .map(|j| self.phi.at(i, r) * self.c.at(i, j) * self.phi.at(j, r))
                            .sum::<f64>()
                    })
                    .sum()
            })
            .collect()
    }

    /// The modal damping ratio φᵀCφ / 2ω; NaN for a rigid-body mode.
    pub fn zetas(&self) -> Vec<f64> {
        self.modal_damping()
            .iter()
            .zip(&self.omegas)
            .map(|(d, w)| if *w > 1e-9 { d / (2.0 * w) } else { f64::NAN })
            .collect()
    }

    /// 1/φ_tip² (kg): each mode's modal mass at the last DOF; ∞ where the tip doesn't move.
    pub fn tip_masses(&self) -> Vec<f64> {
        let last = self.size() - 1;
        (0..self.size())
            .map(|r| {
                let tip = self.phi.at(last, r);
                if tip.abs() > 1e-12 {
                    1.0 / (tip * tip)
                } else {
                    f64::INFINITY
                }
            })
            .collect()
    }

    /// Mode r's shape, mass-normalized.
    pub fn mode(&self, r: usize) -> Vec<f64> {
        (0..self.size()).map(|i| self.phi.at(i, r)).collect()
    }
}

/// A = masses 1..split on the ground; B = the rest, its first element tied to ground (`subsystems`).
pub fn subsystems(system: &ChainSystem, split: usize) -> Result<(Subsystem, Subsystem)> {
    let n = system.n();
    if !(1..n).contains(&split) {
        return Err("the split must leave at least one mass on each side".into());
    }
    let side = |name: &'static str, from: usize, to: usize| -> Result<Subsystem> {
        let (m, c, k) = (
            &system.masses()[from..to],
            &system.damping()[from..to],
            &system.stiffness()[from..to],
        );
        let size = to - from;
        let mut mm = Mat::zeros(size, size);
        for (i, v) in m.iter().enumerate() {
            mm.set(i, i, *v);
        }
        let (cc, kk) = (assemble_chain(c), assemble_chain(k));
        // Γ positive; if it's 0, the largest entry
        let (w2, phi) = normal_modes(&kk, &mm, Some(&vec![1.0; size]), false)?;
        Ok(Subsystem {
            name,
            dofs: (from..to).collect(),
            m: mm,
            c: cc,
            k: kk,
            omegas: w2.iter().map(|w| w.max(0.0).sqrt()).collect(),
            phi,
        })
    };
    Ok((side("A", 0, split)?, side("B", split, n)?))
}

/// An equivalent single-DOF oscillator (`Oscillator`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Oscillator {
    pub m: f64, // kg
    pub k: f64, // N/m
    pub c: f64, // N·s/m
}

impl Oscillator {
    pub fn omega(&self) -> f64 {
        (self.k / self.m).sqrt()
    }

    pub fn fn_hz(&self) -> f64 {
        self.omega() / TWO_PI
    }

    pub fn zeta(&self) -> Option<f64> {
        (self.k > 0.0).then(|| self.c / (2.0 * (self.k * self.m).sqrt()))
    }
}

/// The two equivalent oscillators joined, B's on A's, and the 2-DOF model's modes (`CoupledModel`).
#[derive(Clone)]
pub struct CoupledModel {
    pub system: ChainSystem,
    pub split: usize,  // masses in A
    pub mode_a: usize, // 0-based
    pub mode_b: usize,
    pub a_mass: &'static str, // one of A_MASSES
    pub residual: bool,       // B's residual mass added to A's oscillator
    pub a: Subsystem,
    pub b: Subsystem,
    pub osc_a: Oscillator, // without the residual mass
    pub osc_b: Oscillator,
    pub m_residual: f64, // kg, B's mass not in its mode
    pub m: Mat,          // 2 × 2, coordinates [u_a, u_b]
    pub c: Mat,
    pub k: Mat,
    pub omegas: [f64; 2],        // rad/s, undamped
    pub zetas: [Option<f64>; 2], // the exact damping ratio of each (None: overdamped)
    pub eta: Mat,                // 2 × 2, undamped mode shapes in [u_a, u_b], columns, M-orthonormal
    pub shapes: Mat,             // N × 2, the same modes on the chain (largest |entry| = +1)
}

impl CoupledModel {
    /// A's oscillator's mass in the 2-DOF model, with the residual mass if added.
    pub fn m_a(&self) -> f64 {
        self.m.at(0, 0)
    }

    pub fn fn_hz(&self) -> [f64; 2] {
        self.omegas.map(|w| w / TWO_PI)
    }

    /// μ = m_b / m_a (with the residual mass, if added).
    pub fn mass_ratio(&self) -> f64 {
        self.osc_b.m / self.m_a()
    }

    /// f_B / f_A of the two uncoupled modes; ∞ if A's is 0.
    pub fn freq_ratio(&self) -> f64 {
        let wa = self.osc_a.omega();
        if wa > 0.0 {
            self.osc_b.omega() / wa
        } else {
            f64::INFINITY
        }
    }

    /// With the tip modal mass and the residual mass the model is Rayleigh–Ritz: an upper bound (A's effective mass
    /// is its tip modal mass too when A is one mass, so this checks the mass itself).
    pub fn rayleigh_ritz(&self) -> bool {
        let tip = self.a.tip_masses()[self.mode_a];
        self.residual && (self.osc_a.m - tip).abs() <= 1e-9 * tip.abs()
    }

    /// 2-DOF mode r's shape on the chain.
    pub fn shape(&self, r: usize) -> Vec<f64> {
        (0..self.shapes.rows).map(|i| self.shapes.at(i, r)).collect()
    }
}

/// Reduce A to its mode `mode_a` and B to its mode `mode_b` (0-based), and join them (`coupled_model`).
pub fn coupled_model(
    system: &ChainSystem,
    split: usize,
    mode_a: usize,
    mode_b: usize,
    a_mass: &str,
    residual: bool,
) -> Result<CoupledModel> {
    let a_mass: &'static str = match a_mass {
        "tip" => "tip",
        "effective" => "effective",
        _ => return Err("a_mass must be one of ('tip', 'effective')".to_string()),
    };
    let (a, b) = subsystems(system, split)?;
    if mode_a >= a.size() || mode_b >= b.size() {
        return Err("no such mode".into());
    }
    let m_a = if a_mass == "tip" {
        let m = a.tip_masses()[mode_a];
        if !m.is_finite() {
            return Err(format!(
                "A's mode {} does not move m{split} (its tip), so it cannot couple to B there",
                mode_a + 1
            ));
        }
        m
    } else {
        a.effective_masses()[mode_a]
    };
    let m_b = b.effective_masses()[mode_b];
    let small = 1e-9 * system.masses().iter().sum::<f64>();
    if m_a < small {
        return Err(format!("A's mode {} has no effective mass along x", mode_a + 1));
    }
    if m_b < small {
        return Err(format!(
            "B's mode {} has (almost) no effective mass along x: a motion of its base does not excite it, so it \
             cannot couple to A",
            mode_b + 1
        ));
    }
    let osc_a = Oscillator {
        m: m_a,
        k: m_a * a.omegas[mode_a].powi(2),
        c: m_a * a.modal_damping()[mode_a],
    };
    let osc_b = Oscillator {
        m: m_b,
        k: m_b * b.omegas[mode_b].powi(2),
        c: m_b * b.modal_damping()[mode_b],
    };
    let m_res = b.total_mass() - m_b;
    let m = Mat::from_rows(2, 2, vec![m_a + if residual { m_res } else { 0.0 }, 0.0, 0.0, m_b]);
    let k = two_dof(osc_a.k, osc_b.k);
    let c = two_dof(osc_a.c, osc_b.c);
    let (w2, eta) = normal_modes(&k, &m, None, false)?;
    let shapes = chain_shapes(&a, &b, mode_a, mode_b, &eta);
    let zetas = exact_zetas(&m, &c, &k, &w2);
    Ok(CoupledModel {
        system: system.clone(),
        split,
        mode_a,
        mode_b,
        a_mass,
        residual,
        a,
        b,
        osc_a,
        osc_b,
        m_residual: m_res,
        m,
        c,
        k,
        omegas: [w2[0].max(0.0).sqrt(), w2[1].max(0.0).sqrt()],
        zetas,
        eta,
        shapes,
    })
}

/// The stiffness (or damping) matrix of ground —a— 1 —b— 2 (`two_dof`).
pub fn two_dof(a: f64, b: f64) -> Mat {
    Mat::from_rows(2, 2, vec![a + b, -b, -b, b])
}

/// The 2-DOF mode shapes [u_a, u_b] drawn on the chain (`chain_shapes`): A in its mode scaled to u_a at its tip; B
/// moving rigidly with its base, A's tip, plus its own mode Γφ(u_b − u_a) relative to it.
pub fn chain_shapes(a: &Subsystem, b: &Subsystem, mode_a: usize, mode_b: usize, eta: &Mat) -> Mat {
    let phi_a = a.mode(mode_a);
    let last = phi_a[phi_a.len() - 1];
    let tip = if last.abs() > 1e-12 { last } else { 1.0 };
    let g = b.participation()[mode_b];
    let phi_b: Vec<f64> = b.mode(mode_b).iter().map(|p| p * g).collect();
    let n = a.size() + b.size();
    let mut x = Mat::zeros(n, 2);
    for col in 0..2 {
        let (u_a, u_b) = (eta.at(0, col), eta.at(1, col));
        for (i, p) in phi_a.iter().enumerate() {
            x.set(i, col, p / tip * u_a);
        }
        for (i, p) in phi_b.iter().enumerate() {
            x.set(a.size() + i, col, u_a + p * (u_b - u_a));
        }
        // the largest |entry| (the first of several tied, as NumPy's argmax) is +1
        let mut big = 0;
        for i in 0..n {
            if x.at(i, col).abs() > x.at(big, col).abs() {
                big = i;
            }
        }
        let s = x.at(big, col);
        for i in 0..n {
            x.set(i, col, x.at(i, col) / s);
        }
    }
    x
}

/// The oscillatory eigenvalues (Im > 0) of M x'' + C x' + K x = 0, by |λ| (`substructure.damped_poles`, for a
/// positive definite M).
pub fn damped_poles(m: &Mat, c: &Mat, k: &Mat) -> Vec<c64> {
    let n = m.rows;
    // A = [[0, I], [−M⁻¹K, −M⁻¹C]]
    let minv = vib_kernels::linalg::solve(m.clone(), Mat::eye(n));
    let (mk, mc) = (minv.matmul(k), minv.matmul(c));
    let a = FMat::<f64>::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
        (true, true) => 0.0,
        (true, false) => f64::from(u8::from(j - n == i)),
        (false, true) => -mk.at(i - n, j),
        (false, false) => -mc.at(i - n, j - n),
    });
    let Ok(lam) = a.eigenvalues() else {
        return Vec::new();
    };
    let lam: Vec<c64> = lam
        .into_iter()
        .filter(|l| l.re.is_finite() && l.im.is_finite())
        .collect();
    let top = lam.iter().map(|l| l.norm()).fold(0.0, f64::max);
    let tol = 1e-6 * top.max(1.0);
    let mut upper: Vec<c64> = lam.into_iter().filter(|l| l.im > tol).collect();
    upper.sort_by(|p, q| p.norm().total_cmp(&q.norm()));
    upper
}

/// The exact damping ratio of the damped pole nearest each undamped frequency (`_zetas`).
fn exact_zetas(m: &Mat, c: &Mat, k: &Mat, w2: &[f64]) -> [Option<f64>; 2] {
    let mut poles = damped_poles(m, c, k);
    let mut out = [None, None];
    for (r, w2) in w2.iter().take(2).enumerate() {
        let w = w2.max(0.0).sqrt();
        if poles.is_empty() || w <= 1e-9 {
            continue;
        }
        let i = (0..poles.len())
            .min_by(|&p, &q| (poles[p].norm() - w).abs().total_cmp(&(poles[q].norm() - w).abs()))
            .unwrap_or(0);
        let p = poles.remove(i);
        out[r] = Some(-p.re / p.norm());
    }
    out
}

/// One 2-DOF mode against the chain's mode it stands for (`CoupledComparison`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoupledComparison {
    pub index: usize, // 1-based 2-DOF mode
    pub fn_hz: f64,   // 2-DOF
    pub zeta: Option<f64>,
    pub full_index: usize, // 1-based chain mode with the largest MAC
    pub fn_full: f64,
    pub zeta_full: Option<f64>, // exact
    pub mac: f64,
}

impl CoupledComparison {
    /// The 2-DOF frequency's relative error; 0 within `ROUND_OFF` (the model is the chain there).
    pub fn error(&self) -> Option<f64> {
        (self.fn_full > 0.0).then(|| {
            let err = (self.fn_hz - self.fn_full) / self.fn_full;
            if err.abs() < ROUND_OFF { 0.0 } else { err }
        })
    }

    pub fn zeta_error(&self) -> Option<f64> {
        match (self.zeta, self.zeta_full) {
            (Some(z), Some(zf)) if zf != 0.0 => Some((z - zf) / zf),
            _ => None,
        }
    }
}

/// Pair each 2-DOF mode with a different chain mode, the pair with the larger total MAC (`compare_coupled`).
pub fn compare_coupled(model: &CoupledModel, full: &ModalResult) -> Vec<CoupledComparison> {
    let count = full.modes.len();
    let macs: Vec<Vec<f64>> = (0..2)
        .map(|r| {
            let s = complexified(&model.shape(r));
            full.modes.iter().map(|m| mac(&s, &complexified(&m.shape))).collect()
        })
        .collect();
    let best = if count > 1 {
        let mut best = (0, 1);
        let mut score = f64::NEG_INFINITY;
        for s in 0..count {
            for t in 0..count {
                if s == t {
                    continue;
                }
                let v = macs[0][s] + macs[1][t] - 1e-9 * (s + t) as f64;
                if v > score {
                    score = v; // the first of several tied, as Python's max
                    best = (s, t);
                }
            }
        }
        best
    } else {
        (0, 0)
    };
    let fns = model.fn_hz();
    [best.0, best.1]
        .iter()
        .enumerate()
        .map(|(r, &s)| {
            let mode = &full.modes[s];
            CoupledComparison {
                index: r + 1,
                fn_hz: fns[r],
                zeta: model.zetas[r],
                full_index: s + 1,
                fn_full: mode.fn_hz(),
                zeta_full: mode.damped.as_ref().map(|d| d.zeta()),
                mac: macs[r][s],
            }
        })
        .collect()
}

/// t with x = tᵀ[u_a, u_b] at the chosen point of the chain; a force F there is tF on [m_a, m_b] (`point_vector`):
/// the interface is u_a, the free end u_a + g(u_b − u_a), g = Γφ_tip of B's mode.
pub fn point_vector(model: &CoupledModel, point: &str) -> Result<[f64; 2]> {
    match point {
        "interface" => Ok([1.0, 0.0]),
        "free" => {
            let last = model.b.size() - 1;
            let g = model.b.participation()[model.mode_b] * model.b.phi.at(last, model.mode_b);
            Ok([1.0 - g, g])
        }
        _ => Err("point must be one of ('interface', 'free')".to_string()),
    }
}

/// The chain's 0-based DOF at the chosen point: A's tip or B's tip (the last mass) (`chain_dof`).
pub fn chain_dof(model: &CoupledModel, point: &str) -> usize {
    if point == "interface" {
        model.split - 1
    } else {
        model.system.n() - 1
    }
}

/// The 2-DOF model's drive-point receptance x/F at the interface or the free end (`coupled_frf`).
pub fn coupled_frf(model: &CoupledModel, freqs_hz: &[f64], point: &str) -> Result<Vec<c64>> {
    let t = point_vector(model, point)?;
    let f = [c64::new(t[0], 0.0), c64::new(t[1], 0.0)];
    Ok(receptance(&model.m, &model.c, &model.k, freqs_hz, &f)
        .iter()
        .map(|x| x[0] * t[0] + x[1] * t[1])
        .collect())
}

/// One side's drive-point receptance on its own at its tip, with every mode of it (`alone_frf`): A at its free tip,
/// B removed; B at its tip (the chain's free end), A removed and B's base on the ground.
pub fn alone_frf(model: &CoupledModel, freqs_hz: &[f64], side: &str) -> Result<Vec<c64>> {
    let sub = match side {
        "A" => &model.a,
        "B" => &model.b,
        _ => return Err("side must be 'A' or 'B'".into()),
    };
    let n = sub.size();
    let mut f = vec![c64::new(0.0, 0.0); n];
    f[n - 1] = c64::new(1.0, 0.0);
    Ok(receptance(&sub.m, &sub.c, &sub.k, freqs_hz, &f)
        .iter()
        .map(|x| x[n - 1])
        .collect())
}

/// The natural frequencies as B is made stiffer (frequency) or heavier (mass), everything else fixed (`Sweep`).
#[derive(Clone, Debug, PartialEq)]
pub struct Sweep {
    pub kind: &'static str,
    pub x: Vec<f64>,            // f_B / f_A, or μ = m_b / m_a
    pub f_a: Vec<f64>,          // Hz, A's mode alone, at each x
    pub f_b: Vec<f64>,          // Hz, B's mode alone
    pub two_dof: Vec<[f64; 2]>, // Hz
    pub full: Vec<Vec<f64>>,    // Hz, the whole chain
    pub x_now: f64,
}

/// `points` from `lo` to `hi`, evenly spaced in log (`np.geomspace`).
fn geomspace(lo: f64, hi: f64, points: usize) -> Vec<f64> {
    let (a, b) = (lo.log10(), hi.log10());
    (0..points)
        .map(|i| {
            if i == 0 {
                lo
            } else if i == points - 1 {
                hi
            } else {
                10f64.powf(a + (b - a) * i as f64 / (points - 1) as f64)
            }
        })
        .collect()
}

/// Scale B's springs (frequency: f_B changes, μ doesn't) or all of B (mass: μ changes, f_B doesn't), its dampers
/// keeping their ratios; the 2-DOF model and the whole chain solved at each point, undamped (`sweep`).
pub fn sweep(model: &CoupledModel, kind: &str, points: usize) -> Result<Sweep> {
    let (kind, x_now, lo, hi): (&'static str, f64, f64, f64) = match kind {
        "frequency" => {
            let x = model.freq_ratio();
            if !x.is_finite() || x <= 0.0 {
                return Err("a mode at 0 Hz has no frequency ratio to sweep".into());
            }
            ("frequency", x, 0.25f64.min(x / 1.5), 4.0f64.max(1.5 * x))
        }
        "mass" => {
            let x = model.mass_ratio();
            ("mass", x, 0.005f64.min(x / 2.0), 2.0f64.max(2.0 * x))
        }
        _ => return Err("kind must be one of ('frequency', 'mass')".to_string()),
    };
    let mut x = geomspace(lo, hi, points);
    // x_now joins the grid, unless a point is already on it (to round-off, which differs between machines)
    if !x.iter().any(|g| (g / x_now - 1.0).abs() < ROUND_OFF) {
        x.push(x_now);
        x.sort_by(f64::total_cmp);
    }
    let sys = &model.system;
    let split = model.split;
    let (mut f_a, mut f_b, mut two, mut full) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &xi in &x {
        let s = if kind == "frequency" {
            (xi / x_now).powi(2)
        } else {
            xi / x_now
        };
        let (k_scale, m_scale) = if kind == "frequency" { (s, 1.0) } else { (s, s) };
        let scaled = |v: &[f64], by: f64| -> Vec<f64> {
            v.iter()
                .enumerate()
                .map(|(i, x)| if i >= split { x * by } else { *x })
                .collect()
        };
        let sys_ = ChainSystem::new(
            scaled(sys.masses(), m_scale),
            scaled(sys.stiffness(), k_scale),
            scaled(sys.damping(), (k_scale * m_scale).sqrt()),
            sys.friction().to_vec(),
            sys.static_ratio(),
        )?;
        let cm = coupled_model(&sys_, split, model.mode_a, model.mode_b, model.a_mass, model.residual)?;
        f_a.push(cm.osc_a.fn_hz());
        f_b.push(cm.osc_b.fn_hz());
        two.push(cm.fn_hz());
        let (m, _, k) = sys_.matrices();
        let (w2, _) = normal_modes(&k, &m, None, false)?;
        full.push(w2.iter().map(|w| w.max(0.0).sqrt() / TWO_PI).collect());
    }
    Ok(Sweep {
        kind,
        x,
        f_a,
        f_b,
        two_dof: two,
        full,
        x_now,
    })
}

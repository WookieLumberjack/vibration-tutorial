//! Back expansion: each substructure's interior motion after the coupled solve (`core/back_expansion.py`).
//!
//! The coupled solve has only the reduced coordinates r = [q, x_b]; the interior is recovered from each
//! substructure's rows of T, x_i = T_ib x_b + T_iq q (the coupled recovery). Boundary only drops the q part and drags
//! the interior statically, x_i = −K_ii⁻¹K_ib x_b; enhanced re-solves every interior DOF with the coupled solve's
//! x_b(t) imposed, M_ii x_i'' + C_ii x_i' + K_ii x_i = −K_ib x_b − C_ib x_b', stepped with the reduced model in one
//! exact first-order-hold update. Loads are the spring forces k_e (x_e − x_{e−1}) of each recovered motion.

use vib_kernels::linalg::{Mat, solve};

use crate::Result;
use crate::cms_response::{CmsResponse, LinearStepper, condensation};
use crate::forcing::ForceController;
use crate::substructure::{CmsModel, cond};

pub const RECOVERIES: [&str; 3] = ["coupled", "boundary", "enhanced"];

/// A recovery's name, as the page writes it (`RECOVERY_NAMES`).
pub fn recovery_name(recovery: &str) -> &'static str {
    match recovery {
        "coupled" => "Coupled solution (T r)",
        "boundary" => "Boundary only (static)",
        _ => "Enhanced (re-solved)",
    }
}

/// A reduced model's recovery matrices, in the chain's DOF order (`Recovery`): each takes the reduced coordinates r
/// and gives the physical displacements, the boundary's x_b itself in every one.
#[derive(Clone)]
pub struct Recovery {
    pub nq: usize,
    pub boundary: Vec<usize>,
    pub interior: Vec<usize>,
    pub t: Mat,                  // N × n_red
    pub guyan: Option<Mat>,      // N × n_b: T_b with −K_ii⁻¹K_ib in the interior; None when K_ii is singular
    pub owners: Vec<Vec<usize>>, // each substructure's interior
    pub stiffness: Vec<f64>,
}

impl Recovery {
    pub fn new(model: &CmsModel) -> Self {
        let n = model.system.n();
        let nq = model.n_modal();
        let boundary = model.boundary.clone();
        let interior: Vec<usize> = (0..n).filter(|i| !boundary.contains(i)).collect();
        let nb = boundary.len();
        let b_cols: Vec<usize> = (nq..nq + nb).collect();
        let all: Vec<usize> = (0..n).collect();
        let mut guyan = Some(model.t.select(&all, &b_cols));
        if !interior.is_empty() {
            let (_, _, k) = model.system.matrices();
            let kii = k.select(&interior, &interior);
            if cond(&kii) > 1e12 {
                guyan = None; // an interior mass joined to no boundary by a spring: no static shape
            } else if let Some(g) = guyan.as_mut() {
                let s = solve(kii, k.select(&interior, &boundary));
                for (a, &i) in interior.iter().enumerate() {
                    for c in 0..nb {
                        g.set(i, c, -s.at(a, c));
                    }
                }
            }
        }
        Self {
            nq,
            boundary,
            interior,
            t: model.t.clone(),
            guyan,
            owners: model.substructures.iter().map(|s| s.interior.clone()).collect(),
            stiffness: model.system.stiffness().to_vec(),
        }
    }

    /// The substructure whose interior this DOF is; None for a boundary DOF.
    pub fn owner(&self, dof: usize) -> Option<usize> {
        self.owners.iter().position(|o| o.contains(&dof))
    }

    fn apply(&self, cols: std::ops::Range<usize>, r: &[f64]) -> Vec<f64> {
        (0..self.t.rows)
            .map(|i| cols.clone().map(|j| self.t.at(i, j) * r[j]).sum())
            .collect()
    }

    /// T r.
    pub fn coupled(&self, r: &[f64]) -> Vec<f64> {
        self.apply(0..self.t.cols, r)
    }

    /// T_b x_b: what the boundary drags along.
    pub fn from_boundary(&self, r: &[f64]) -> Vec<f64> {
        self.apply(self.nq..self.t.cols, r)
    }

    /// T_q q: what the kept component modes add (0 on the boundary).
    pub fn from_modes(&self, r: &[f64]) -> Vec<f64> {
        self.apply(0..self.nq, r)
    }

    /// −K_ii⁻¹K_ib x_b in the interior; None when K_ii is singular.
    pub fn boundary_only(&self, r: &[f64]) -> Option<Vec<f64>> {
        let g = self.guyan.as_ref()?;
        Some(
            (0..g.rows)
                .map(|i| (0..g.cols).map(|c| g.at(i, c) * r[self.nq + c]).sum())
                .collect(),
        )
    }

    /// k_e (x_e − x_{e−1}) for every spring.
    pub fn spring_forces(&self, x: &[f64]) -> Vec<f64> {
        (0..x.len())
            .map(|e| self.stiffness[e] * (x[e] - if e == 0 { 0.0 } else { x[e - 1] }))
            .collect()
    }
}

/// An advance's samples, a row a step (`RecoverySamples`).
#[derive(Clone, Debug, Default)]
pub struct RecoverySamples {
    pub t: Vec<f64>,
    pub force: Vec<f64>,
    pub x_full: Vec<Vec<f64>>,     // the chain, the truth
    pub r: Vec<Vec<f64>>,          // the coupled solve's reduced coordinates [q, x_b]
    pub x_enhanced: Vec<Vec<f64>>, // the boundary from r, the interior re-solved with it imposed
}

/// `CmsResponse` with the reduced coordinates and the enhanced interior recovery (`RecoveryResponse`).
#[derive(Clone)]
pub struct RecoveryResponse {
    pub run: CmsResponse,
    pub recovery: Recovery,
    s: Mat,
    d: Vec<f64>,
    ni: usize,
}

impl RecoveryResponse {
    pub fn new(model: CmsModel, force: ForceController, dof: Option<usize>) -> Result<Self> {
        let mut run = CmsResponse::new(model, force, dof)?;
        let recovery = Recovery::new(&run.model);
        let system = run.model.system.clone();
        let (s, d, _) = condensation(&run.model, run.dof);
        let (i, b) = (recovery.interior.clone(), recovery.boundary.clone());
        let (x, x_f) = (run.x.clone(), run.x_f.clone());
        let (ni, nm) = (i.len(), x.cols);
        let ny = run.red.a.rows; // [m, m']
        let (_, c, k) = system.matrices();
        let minv: Vec<f64> = i.iter().map(|&j| 1.0 / system.masses()[j]).collect();
        let size = ny + 2 * ni;
        let mut a = Mat::zeros(size, size);
        for r in 0..ny {
            for col in 0..ny {
                a.set(r, col, run.red.a.at(r, col));
            }
        }
        let (w, v) = (ny, ny + ni);
        // The imposed boundary motion: x_b = X_b m + x_f,b F and x_b' = X_b m' + x_f,b F'.
        let kib = |r: usize, col: usize| minv[r] * k.at(i[r], b[col]);
        let cib = |r: usize, col: usize| minv[r] * c.at(i[r], b[col]);
        for r in 0..ni {
            a.set(w + r, v + r, 1.0);
            for col in 0..ni {
                a.set(v + r, w + col, -minv[r] * k.at(i[r], i[col]));
                a.set(v + r, v + col, -minv[r] * c.at(i[r], i[col]));
            }
            for col in 0..nm {
                let (kx, cx): (f64, f64) = (0..b.len())
                    .map(|j| (kib(r, j) * x.at(b[j], col), cib(r, j) * x.at(b[j], col)))
                    .fold((0.0, 0.0), |(p, q), (s, t)| (p + s, q + t));
                a.set(v + r, col, -kx);
                a.set(v + r, nm + col, -cx);
            }
        }
        let mut bvec = run.red.b.clone();
        bvec.extend(std::iter::repeat_n(0.0, ni));
        bvec.extend((0..ni).map(|r| -(0..b.len()).map(|j| kib(r, j) * x_f[b[j]]).sum::<f64>()));
        if let Some(at) = i.iter().position(|&j| j == run.dof) {
            bvec[ny + ni + at] += minv[at];
        }
        let mut b_du = run.red.b_du.clone().unwrap_or_else(|| vec![0.0; ny]);
        b_du.extend(std::iter::repeat_n(0.0, ni));
        b_du.extend((0..ni).map(|r| -(0..b.len()).map(|j| cib(r, j) * x_f[b[j]]).sum::<f64>()));
        let b_du = b_du.iter().any(|v| *v != 0.0).then_some(b_du);
        run.red = LinearStepper::new(a, bvec, b_du);
        Ok(Self {
            run,
            recovery,
            s,
            d,
            ni,
        })
    }

    pub fn reset(&mut self) {
        self.run.reset();
    }

    /// The boundary from the coupled solve, the interior re-solved.
    pub fn x_enhanced(&self) -> Vec<f64> {
        let mut x = self.run.x_reduced();
        let ny = self.run.red.a.rows - 2 * self.ni;
        for (a, &i) in self.recovery.interior.iter().enumerate() {
            x[i] = self.run.red.z[ny + a];
        }
        x
    }

    /// The reduced coordinates now, r = S m + d F.
    pub fn r(&self) -> Vec<f64> {
        self.reduced_coordinates(&self.run.red.z, self.run.u)
    }

    fn reduced_coordinates(&self, z: &[f64], u: f64) -> Vec<f64> {
        (0..self.s.rows)
            .map(|i| (0..self.s.cols).map(|j| self.s.at(i, j) * z[j]).sum::<f64>() + self.d[i] * u)
            .collect()
    }

    /// Advance by about `duration` s, every step's samples.
    pub fn record(&mut self, duration: f64) -> RecoverySamples {
        let run = self.run.run(duration);
        let n = self.run.model.system.n();
        let ny = 2 * self.s.cols;
        let mut out = RecoverySamples {
            t: run.t,
            force: run.force.clone(),
            x_full: run.full.iter().map(|z| z[..n].to_vec()).collect(),
            ..RecoverySamples::default()
        };
        for (z, &u) in run.reduced.iter().zip(&run.force) {
            let r = self.reduced_coordinates(z, u);
            let mut x = self.recovery.coupled(&r);
            for (a, &i) in self.recovery.interior.iter().enumerate() {
                x[i] = z[ny + a];
            }
            out.r.push(r);
            out.x_enhanced.push(x);
        }
        out
    }
}

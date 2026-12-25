//! The chain of masses, springs and dampers (and Coulomb friction): `core/model.py`'s `ChainSystem`, its
//! matrices and first-order form, `core/energy.py`'s energies, `change_masses` and `held`, which every live
//! change and stick–slip test shares, and the chain's element forces, a pluck's shape and a slow drag's (with
//! friction, the masses that slide found by trial).
//!
//! Element i joins mass i-1 to mass i, element 0 the ground to mass 0, so K and C are tridiagonal and M diagonal:
//! M⁻¹ is a division by each mass, as `second_order`'s `solve` gives for a diagonal M.

use vib_kernels::linalg::Mat;

use crate::Result;

pub const DEFAULT_MASS: f64 = 1.0; // kg
pub const DEFAULT_STIFFNESS: f64 = 400.0; // N/m
pub const DEFAULT_DAMPING: f64 = 2.0; // N·s/m

/// The chain: SI units (kg, N/m, N·s/m, N of sliding friction on each mass), `static_ratio` the static friction
/// over the sliding, the same for every mass.
#[derive(Clone, Debug, PartialEq)]
pub struct ChainSystem {
    masses: Vec<f64>,
    stiffness: Vec<f64>,
    damping: Vec<f64>,
    friction: Vec<f64>,
    static_ratio: f64,
}

impl ChainSystem {
    /// The chain, checked as `ChainSystem.__post_init__` checks it.
    pub fn new(
        masses: Vec<f64>,
        stiffness: Vec<f64>,
        damping: Vec<f64>,
        friction: Vec<f64>,
        static_ratio: f64,
    ) -> Result<Self> {
        let n = masses.len();
        if n == 0 || stiffness.len() != n || damping.len() != n || friction.len() != n {
            return Err("masses, stiffness, damping and friction must have the same nonzero length".into());
        }
        if masses.iter().any(|&m| m <= 0.0) {
            return Err("masses must be positive".into());
        }
        if [&stiffness, &damping, &friction]
            .iter()
            .any(|a| a.iter().any(|&v| v < 0.0))
        {
            return Err("stiffness, damping and friction must be non-negative".into());
        }
        if static_ratio < 1.0 {
            return Err("static friction can't be less than sliding friction (static_ratio >= 1)".into());
        }
        Ok(Self {
            masses,
            stiffness,
            damping,
            friction,
            static_ratio,
        })
    }

    /// n equal masses, springs and dampers, without friction.
    pub fn uniform(n: usize, mass: f64, stiffness: f64, damping: f64) -> Result<Self> {
        Self::new(vec![mass; n], vec![stiffness; n], vec![damping; n], vec![0.0; n], 1.0)
    }

    pub fn n(&self) -> usize {
        self.masses.len()
    }

    /// The same chain without its friction: what a linear model of it holds (`ChainSystem(m, k, c)`).
    pub fn linear(&self) -> ChainSystem {
        let n = self.n();
        Self {
            masses: self.masses.clone(),
            stiffness: self.stiffness.clone(),
            damping: self.damping.clone(),
            friction: vec![0.0; n],
            static_ratio: 1.0,
        }
    }

    pub fn masses(&self) -> &[f64] {
        &self.masses
    }

    pub fn stiffness(&self) -> &[f64] {
        &self.stiffness
    }

    pub fn damping(&self) -> &[f64] {
        &self.damping
    }

    pub fn friction(&self) -> &[f64] {
        &self.friction
    }

    pub fn static_ratio(&self) -> f64 {
        self.static_ratio
    }

    /// The most friction can hold each mass with while it sticks (N).
    pub fn static_friction(&self) -> Vec<f64> {
        self.friction.iter().map(|f| self.static_ratio * f).collect()
    }

    pub fn has_friction(&self) -> bool {
        self.friction.iter().any(|&f| f > 0.0)
    }

    /// (M, C, K).
    pub fn matrices(&self) -> (Mat, Mat, Mat) {
        let n = self.n();
        let mut m = Mat::zeros(n, n);
        for (i, &mi) in self.masses.iter().enumerate() {
            m.set(i, i, mi);
        }
        (m, assemble_chain(&self.damping), assemble_chain(&self.stiffness))
    }

    /// (A, B): z' = A z + B f with z = [x, v] and f a force on each mass (`state_space`).
    pub fn state_space(&self) -> (Mat, Mat) {
        let n = self.n();
        let (_, c, k) = self.matrices();
        let mut a = Mat::zeros(2 * n, 2 * n);
        let mut b = Mat::zeros(2 * n, n);
        for (i, &m) in self.masses.iter().enumerate() {
            a.set(i, n + i, 1.0);
            for j in 0..n {
                a.set(n + i, j, -(k.at(i, j) / m));
                a.set(n + i, n + j, -(c.at(i, j) / m));
            }
            b.set(n + i, i, 1.0 / m);
        }
        (a, b)
    }

    /// Σ ½ mᵢ vᵢ² (J).
    pub fn kinetic_energy(&self, v: &[f64]) -> f64 {
        self.masses.iter().zip(v).map(|(m, v)| 0.5 * m * v * v).sum()
    }

    /// Σ ½ kᵢ (xᵢ − xᵢ₋₁)², x₋₁ the ground (J).
    pub fn potential_energy(&self, x: &[f64]) -> f64 {
        let mut before = 0.0;
        let mut total = 0.0;
        for (k, &xi) in self.stiffness.iter().zip(x) {
            let stretch = xi - before;
            total += 0.5 * k * stretch * stretch;
            before = xi;
        }
        total
    }

    pub fn stored_energy(&self, x: &[f64], v: &[f64]) -> f64 {
        self.kinetic_energy(v) + self.potential_energy(x)
    }
}

/// The tridiagonal matrix of a grounded chain of two-node elements (`assemble_chain`).
pub fn assemble_chain(values: &[f64]) -> Mat {
    let n = values.len();
    let mut mat = Mat::zeros(n, n);
    for (i, &v) in values.iter().enumerate() {
        mat.set(i, i, mat.at(i, i) + v);
        if i > 0 {
            mat.set(i - 1, i - 1, mat.at(i - 1, i - 1) + v);
            mat.set(i - 1, i, mat.at(i - 1, i) - v);
            mat.set(i, i - 1, mat.at(i, i - 1) - v);
        }
    }
    mat
}

/// Whether static friction holds a mass at rest against `pull`, to within rounding (`model.held`).
pub fn held(pull: f64, static_friction: f64) -> bool {
    pull.abs() <= static_friction * (1.0 + 1e-9)
}

/// What a live change of masses does: the new rates, and the energy it books (`model.MassChange`).
#[derive(Clone, Debug, PartialEq)]
pub struct MassChange {
    pub rates: Vec<f64>,
    pub carried_off: f64,
    pub capture_loss: f64,
}

/// A live change of masses, each mass its own piece (`change_masses` with E = I): a lighter mass drops what it
/// loses at its speed; a heavier one captures its extra at rest, keeping m v.
pub fn change_masses(m_old: &[f64], m_new: &[f64], rates: &[f64]) -> MassChange {
    let kept: Vec<f64> = m_old.iter().zip(m_new).map(|(a, b)| a.min(*b)).collect();
    let carried = 0.5
        * m_old
            .iter()
            .zip(&kept)
            .zip(rates)
            .map(|((m, k), u)| (m - k) * u * u)
            .sum::<f64>();
    if kept == m_new {
        return MassChange {
            rates: rates.to_vec(),
            carried_off: carried,
            capture_loss: 0.0,
        };
    }
    let new: Vec<f64> = kept.iter().zip(m_new).zip(rates).map(|((k, m), r)| k * r / m).collect();
    let before: f64 = kept.iter().zip(rates).map(|(k, r)| k * r * r).sum();
    let after: f64 = m_new.iter().zip(&new).map(|(m, r)| m * r * r).sum();
    MassChange {
        rates: new,
        carried_off: carried,
        capture_loss: 0.5 * before - 0.5 * after,
    }
}

/// A live change of masses whose pieces move at u = E q̇ (`change_masses` with `pieces` E, one row a piece): a
/// lighter piece drops what it loses at its speed; then a heavier one captures its extra at rest, keeping the
/// momentum Eᵀ diag(m) E q̇.
pub fn change_pieces(m_old: &[f64], m_new: &[f64], rates: &[f64], pieces: &[Vec<f64>]) -> MassChange {
    let n = rates.len();
    let u: Vec<f64> = pieces
        .iter()
        .map(|e| e.iter().zip(rates).map(|(a, r)| a * r).sum())
        .collect();
    let kept: Vec<f64> = m_old.iter().zip(m_new).map(|(a, b)| a.min(*b)).collect();
    let carried = 0.5
        * m_old
            .iter()
            .zip(&kept)
            .zip(&u)
            .map(|((m, k), v)| (m - k) * v * v)
            .sum::<f64>();
    if kept == m_new {
        return MassChange {
            rates: rates.to_vec(),
            carried_off: carried,
            capture_loss: 0.0,
        };
    }
    // Eᵀ diag(m) E
    let gram = |m: &[f64]| {
        let mut g = vib_kernels::linalg::Mat::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                g.set(i, j, pieces.iter().zip(m).map(|(e, mk)| e[i] * mk * e[j]).sum());
            }
        }
        g
    };
    let (middle, heavier) = (gram(&kept), gram(m_new));
    let mut rhs = vec![0.0; n];
    middle.mul_add(rates, &mut rhs);
    let new = vib_kernels::linalg::solve(heavier.clone(), vib_kernels::linalg::Mat::from_rows(n, 1, rhs.clone())).data;
    let quad = |g: &vib_kernels::linalg::Mat, v: &[f64]| {
        let mut gv = vec![0.0; n];
        g.mul_add(v, &mut gv);
        gv.iter().zip(v).map(|(a, b)| a * b).sum::<f64>()
    };
    let capture = 0.5 * quad(&middle, rates) - 0.5 * quad(&heavier, &new);
    MassChange {
        rates: new,
        carried_off: carried,
        capture_loss: capture,
    }
}

impl ChainSystem {
    /// A copy with n masses, padded with the last element's values (`ChainSystem.resized`).
    pub fn resized(&self, n: usize) -> Result<Self> {
        let fit = |a: &[f64]| -> Vec<f64> { (0..n).map(|i| a[i.min(a.len() - 1)]).collect() };
        Self::new(
            fit(&self.masses),
            fit(&self.stiffness),
            fit(&self.damping),
            fit(&self.friction),
            self.static_ratio,
        )
    }

    /// Whether `other` is this chain, to rounding (`ChainSystem.same_as`).
    pub fn same_as(&self, other: &ChainSystem) -> bool {
        let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-8 + 1e-5 * y.abs());
        other.n() == self.n()
            && close(&self.masses, &other.masses)
            && close(&self.stiffness, &other.stiffness)
            && close(&self.damping, &other.damping)
            && close(&self.friction, &other.friction)
            && (self.static_ratio - other.static_ratio).abs()
                <= 1e-9 * self.static_ratio.abs().max(other.static_ratio.abs())
    }
}

/// The tension in each spring kᵢ(xᵢ − xᵢ₋₁) and damper cᵢ(vᵢ − vᵢ₋₁) (N), x₋₁ the ground (`model.element_forces`).
pub fn element_forces(system: &ChainSystem, x: &[f64], v: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let stretch = |a: &[f64], i: usize| a[i] - if i == 0 { 0.0 } else { a[i - 1] };
    let n = system.n();
    (
        (0..n).map(|i| system.stiffness[i] * stretch(x, i)).collect(),
        (0..n).map(|i| system.damping[i] * stretch(v, i)).collect(),
    )
}

/// The least-squares, least-norm solution of A x = b for a symmetric A (numpy's `lstsq`: eigenvalues under
/// ε·n of the largest are dropped).
pub fn symmetric_lstsq(a: &Mat, b: &[f64]) -> Vec<f64> {
    use faer::Mat as FMat;
    let n = a.rows;
    let sym = FMat::from_fn(n, n, |i, j| 0.5 * (a.at(i, j) + a.at(j, i)));
    let Ok(evd) = crate::numeric::self_adjoint_eigen(sym.as_ref()) else {
        return vec![f64::NAN; n];
    };
    let s: Vec<f64> = (0..n).map(|i| evd.S()[i]).collect();
    let top = s.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let cut = f64::EPSILON * n as f64 * top;
    let mut x = vec![0.0; n];
    for (k, &sk) in s.iter().enumerate() {
        if sk.abs() <= cut {
            continue;
        }
        let along: f64 = (0..n).map(|i| evd.U()[(i, k)] * b[i]).sum::<f64>() / sk;
        for (i, xi) in x.iter_mut().enumerate() {
            *xi += along * evd.U()[(i, k)];
        }
    }
    x
}

/// The static displacements (m) with mass `dof` held at `x_dof` and no other load: K_ff x_f = −K_fd x_d, least
/// squares where a part is held by no spring (`model.pluck_shape`).
pub fn pluck_shape(system: &ChainSystem, dof: usize, x_dof: f64) -> Vec<f64> {
    let k = system.matrices().2;
    let n = system.n();
    let mut x = vec![0.0; n];
    x[dof] = x_dof;
    let free: Vec<usize> = (0..n).filter(|&i| i != dof).collect();
    if !free.is_empty() {
        let rhs: Vec<f64> = free.iter().map(|&i| -k.at(i, dof) * x_dof).collect();
        let sol = symmetric_lstsq(&k.select(&free, &free), &rhs);
        for (j, &i) in free.iter().enumerate() {
            x[i] = sol[j];
        }
    }
    x
}

/// The displacements (m) after mass `dof` is moved slowly from `x` (at rest) to `x_dof`: with friction each other
/// mass sticks while its pull is within static friction, or slides until the pull falls to sliding friction, the
/// sliding set found by trial (`model.drag_shape`).
pub fn drag_shape(system: &ChainSystem, x: &[f64], dof: usize, x_dof: f64) -> Vec<f64> {
    if !system.has_friction() {
        return pluck_shape(system, dof, x_dof);
    }
    let k = system.matrices().2;
    let n = system.n();
    let (fk, fs) = (system.friction(), system.static_friction());
    let mut old = x.to_vec();
    old[dof] = x_dof;
    let mut sliding = vec![false; n];
    let mut way = vec![0.0; n];
    let mut y = old.clone();
    let pull_of = |y: &[f64], i: usize| -> f64 { -(0..n).map(|j| k.at(i, j) * y[j]).sum::<f64>() };
    for _ in 0..4 * n + 4 {
        y = old.clone();
        let s: Vec<usize> = (0..n).filter(|&i| sliding[i]).collect();
        if !s.is_empty() {
            let rhs: Vec<f64> = s
                .iter()
                .map(|&i| -fk[i] * way[i] - (0..n).map(|j| k.at(i, j) * old[j]).sum::<f64>())
                .collect();
            let d = symmetric_lstsq(&k.select(&s, &s), &rhs);
            for (j, &i) in s.iter().enumerate() {
                y[i] += d[j];
            }
        }
        let backwards: Vec<usize> = (0..n)
            .filter(|&i| sliding[i] && fk[i] > 0.0 && way[i] * (y[i] - old[i]) < 0.0)
            .collect();
        if !backwards.is_empty() {
            for i in backwards {
                sliding[i] = false;
            }
            continue;
        }
        let slips: Vec<usize> = (0..n)
            .filter(|&i| i != dof && !sliding[i] && !held(pull_of(&y, i), fs[i]))
            .collect();
        if slips.is_empty() {
            break;
        }
        for i in slips {
            way[i] = pull_of(&y, i).signum();
            sliding[i] = true;
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_masses_assemble_as_the_python() {
        let s = ChainSystem::new(vec![1.0, 2.0], vec![100.0, 50.0], vec![1.0, 0.5], vec![0.0; 2], 1.0).unwrap();
        let (_, c, k) = s.matrices();
        assert_eq!(k.data, vec![150.0, -50.0, -50.0, 50.0]);
        assert_eq!(c.data, vec![1.5, -0.5, -0.5, 0.5]);
        let (a, b) = s.state_space();
        assert_eq!(a.at(2, 0), -150.0);
        assert_eq!(a.at(3, 1), -25.0);
        assert_eq!(b.at(3, 1), 0.5);
        assert_eq!(s.potential_energy(&[0.1, 0.3]), 0.5 * 100.0 * 0.01 + 0.5 * 50.0 * 0.04);
    }

    #[test]
    fn a_capture_keeps_momentum_and_a_release_keeps_speed() {
        let c = change_masses(&[1.0], &[3.0], &[2.0]);
        assert_eq!(c.rates, vec![2.0 / 3.0]);
        assert!((c.capture_loss - (2.0 - 0.5 * 3.0 * 4.0 / 9.0)).abs() < 1e-15);
        let c = change_masses(&[3.0], &[1.0], &[2.0]);
        assert_eq!((c.rates[0], c.carried_off, c.capture_loss), (2.0, 4.0, 0.0));
    }

    #[test]
    fn a_bad_chain_is_refused() {
        assert!(ChainSystem::new(vec![], vec![], vec![], vec![], 1.0).is_err());
        assert!(ChainSystem::new(vec![0.0], vec![1.0], vec![0.0], vec![0.0], 1.0).is_err());
        assert!(ChainSystem::new(vec![1.0], vec![1.0], vec![0.0], vec![1.0], 0.5).is_err());
    }
}

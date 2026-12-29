//! The disc rubbing on a stator ring (`rotor.stator_force`, `_rub_solve`) and the rotor's rub step
//! (`RotorSimulator._rub_steps_reference`).

use crate::Result;
use crate::linalg::{Mat, RowsMut, max_abs};

/// The ring: (clearance, stiffness, damping, friction μ, centre x, centre y), as `rotor.Stator` gives them.
pub type Ring = (f64, f64, f64, f64, f64, f64);

/// (f_x, f_y, N, J): `rotor.stator_force`, line for line (its docstring has the derivation).
fn stator_force(ring: &Ring, slip0: f64, radius: f64, y: &[f64; 4], omega: f64) -> (f64, f64, f64, [f64; 8]) {
    let &(clearance, k, c, mu, cx, cy) = ring;
    let (dx, dy) = (y[0] - cx, y[1] - cy);
    let rho = dx.hypot(dy);
    let pen = rho - clearance;
    if pen <= 0.0 || rho == 0.0 {
        return (0.0, 0.0, 0.0, [0.0; 8]);
    }
    let (nx, ny) = (dx / rho, dy / rho); // out from the ring's centre
    let (tx, ty) = (-ny, nx); // along the ring, in the direction of spin
    let (vn, vt) = (nx * y[2] + ny * y[3], tx * y[2] + ty * y[3]);
    let normal = k * pen + c * vn;
    if normal <= 0.0 {
        // pulling away faster than the ring springs back: no contact
        return (0.0, 0.0, 0.0, [0.0; 8]);
    }
    let s = radius * omega + vt;
    let root = (s * s + slip0 * slip0).sqrt();
    let (sat, dsat) = (s / root, slip0 * slip0 / (root * root * root));
    let (gx, gy) = (nx + mu * sat * tx, ny + mu * sat * ty); // f = -N g
    let dn = [k * nx + c * vt / rho * tx, k * ny + c * vt / rho * ty, c * nx, c * ny];
    let ds = [-vn / rho * tx, -vn / rho * ty, tx, ty];
    let mut jac = [0.0; 8];
    for (row, (g, n, t)) in [(gx, nx, tx), (gy, ny, ty)].into_iter().enumerate() {
        let turn = (t - mu * sat * n) / rho;
        let dg = [
            turn * tx + mu * t * dsat * ds[0],
            turn * ty + mu * t * dsat * ds[1],
            mu * t * dsat * ds[2],
            mu * t * dsat * ds[3],
        ];
        for i in 0..4 {
            jac[4 * row + i] = -(g * dn[i] + normal * dg[i]);
        }
    }
    (-normal * gx, -normal * gy, normal, jac)
}

pub struct RubSteps {
    phi: Mat,
    r0: Mat,          // (n_states × 2): Γ0's columns at the disc
    r1: Mat,          // and Γ1's
    rows: [usize; 4], // the disc's x, y, x', y' in the state
    e: [f64; 8],      // (4 × 2): R1's rows there
    ring: Ring,
    slip: f64,
    radius: f64,
    tol: f64,
    iterations: usize,
}

impl RubSteps {
    /// (r, N): `_rub_solve`, Newton from the guess r, each step cut back until it shrinks the residual.
    fn solve(&self, yb: &[f64; 4], mut r: [f64; 2], omega: f64) -> ([f64; 2], f64) {
        let at = |r: &[f64; 2]| {
            let mut y = *yb;
            for (i, v) in y.iter_mut().enumerate() {
                *v += self.e[2 * i] * r[0] + self.e[2 * i + 1] * r[1];
            }
            let (fx, fy, normal, jac) = stator_force(&self.ring, self.slip, self.radius, &y, omega);
            ([r[0] - fx, r[1] - fy], jac, normal)
        };
        let (mut res, mut jac, mut normal) = at(&r);
        for _ in 0..self.iterations {
            let size = max_abs(&res);
            if size <= self.tol {
                break;
            }
            // (I - J E) dr = -R
            let mut m = [1.0, 0.0, 0.0, 1.0];
            for i in 0..2 {
                for j in 0..2 {
                    m[2 * i + j] -= (0..4).map(|k| jac[4 * i + k] * self.e[2 * k + j]).sum::<f64>();
                }
            }
            let det = m[0] * m[3] - m[1] * m[2];
            let dr = [
                (-res[0] * m[3] + res[1] * m[1]) / det,
                (-res[1] * m[0] + res[0] * m[2]) / det,
            ];
            let mut t = 1.0;
            loop {
                let trial = [r[0] + t * dr[0], r[1] + t * dr[1]];
                let (rt, jt, nt) = at(&trial);
                if max_abs(&rt) < size || t < 1e-3 {
                    (r, res, jac, normal) = (trial, rt, jt, nt);
                    break;
                }
                t *= 0.5;
            }
        }
        (r, normal)
    }
}

impl RubSteps {
    /// The rub steps over the FOH update Φ, Γ0, Γ1 at a held speed, the disc at `xd`, `yd` of q (n_dof long).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        phi: Mat,
        g0: Mat,
        g1: Mat,
        n_dof: usize,
        xd: usize,
        yd: usize,
        ring: Ring,
        slip: f64,
        radius: f64,
        tol: f64,
        iterations: usize,
    ) -> Result<Self> {
        let ns = phi.rows;
        phi.check("Phi", ns, ns)?;
        g0.check("G0", ns, n_dof)?;
        g1.check("G1", ns, n_dof)?;
        if 2 * n_dof > ns || xd >= n_dof || yd >= n_dof {
            return Err("the disc's DOFs don't match the matrices".into());
        }
        let all: Vec<usize> = (0..ns).collect();
        let (r0, r1) = (g0.select(&all, &[xd, yd]), g1.select(&all, &[xd, yd]));
        let rows = [xd, yd, n_dof + xd, n_dof + yd];
        let mut e = [0.0; 8];
        for (i, &row) in rows.iter().enumerate() {
            e[2 * i] = r1.at(row, 0);
            e[2 * i + 1] = r1.at(row, 1);
        }
        Ok(RubSteps {
            phi,
            r0,
            r1,
            rows,
            e,
            ring,
            slip,
            radius,
            tol,
            iterations,
        })
    }

    /// `_rub_steps_reference`'s loop: from the state z (Ω was omega0 there), steps to the speeds w1 under
    /// the loads' part of the update, `drive` (n_states × n), writing q into `out`'s rows and the ring's
    /// force, push and heat into `rubs`' (n × 4). Returns the last state.
    pub fn steps(
        &self,
        z: &[f64],
        drive: &Mat,
        w1: &[f64],
        omega0: f64,
        mut out: RowsMut,
        mut rubs: RowsMut,
    ) -> Result<Vec<f64>> {
        let ns = self.phi.rows;
        let n = w1.len();
        if z.len() != ns
            || (drive.rows, drive.cols) != (ns, n)
            || out.rows != n
            || out.cols > ns
            || rubs.dim() != (n, 4)
        {
            return Err("the state, loads or outputs don't match the matrices".into());
        }
        let n_out = out.cols;
        let mut z = z.to_vec();
        let pick = |z: &[f64]| [z[self.rows[0]], z[self.rows[1]], z[self.rows[2]], z[self.rows[3]]];
        let (fx, fy, _, _) = stator_force(&self.ring, self.slip, self.radius, &pick(&z), omega0);
        let mut r = [fx, fy];
        let mut zb = vec![0.0; ns];
        let (mu, cx, cy) = (self.ring.3, self.ring.4, self.ring.5);
        for (j, &omega) in w1.iter().enumerate() {
            for (i, v) in zb.iter_mut().enumerate() {
                *v = drive.at(i, j);
            }
            self.phi.mul_add(&z, &mut zb);
            self.r0.mul_add(&r, &mut zb);
            let (new, normal) = self.solve(&pick(&zb), r, omega);
            r = new;
            z.copy_from_slice(&zb);
            self.r1.mul_add(&r, &mut z);
            out.row(j).copy_from_slice(&z[..n_out]);
            let mut heat = 0.0;
            if normal != 0.0 {
                // the drag's work on the slip, μ N sat(s) s
                let [x, y, vx, vy] = pick(&z);
                let rho = (x - cx).hypot(y - cy);
                let slip = self.radius * omega + ((x - cx) * vy - (y - cy) * vx) / rho;
                heat = mu * normal * slip * slip / (slip * slip + self.slip * self.slip).sqrt();
            }
            rubs.row(j).copy_from_slice(&[r[0], r[1], normal, heat]);
        }
        Ok(z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::expm_foh;

    /// The disc alone, a mass `m` on springs `k` both ways: its FOH update at steps of `h` (Φ, and Γ0 = Γ1 − Γ2 on
    /// the step's first force, Γ2 on its last), and its rub steps on `ring`.
    fn disc(m: f64, k: f64, h: f64, ring: Ring) -> RubSteps {
        let w2 = k / m;
        let a = Mat::from_rows(
            4,
            4,
            vec![
                0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -w2, 0.0, 0.0, 0.0, 0.0, -w2, 0.0, 0.0,
            ],
        );
        let b = Mat::from_rows(4, 2, vec![0.0, 0.0, 0.0, 0.0, 1.0 / m, 0.0, 0.0, 1.0 / m]);
        let (phi, g1, g2) = expm_foh(&a, &b, h);
        let g0 = g1.combine(1.0, &g2, -1.0);
        RubSteps::new(phi, g0, g2, 2, 0, 1, ring, 0.01, 0.05, 1e-12, 50).unwrap()
    }

    /// `data` as `n` rows of 4.
    fn rows(data: &mut [f64], n: usize) -> RowsMut<'_> {
        RowsMut { rows: n, cols: 4, data }
    }

    /// `n` steps from `z` at speed ω: the states and the ring's (f_x, f_y, N, heat) each step.
    fn run(steps: &RubSteps, z: &[f64; 4], n: usize, omega: f64) -> (Vec<f64>, Vec<f64>) {
        let (mut out, mut rubs) = (vec![0.0; 4 * n], vec![0.0; 4 * n]);
        let drive = Mat::zeros(4, n);
        let last = steps
            .steps(z, &drive, &vec![omega; n], omega, rows(&mut out, n), rows(&mut rubs, n))
            .unwrap();
        assert_eq!(&last[..], &out[4 * (n - 1)..]);
        (out, rubs)
    }

    #[test]
    fn inside_its_clearance_the_disc_never_touches_the_ring() {
        // whirling at 0.5 mm in a 1 mm clearance: no force, no heat, and the disc's own free orbit
        let ring: Ring = (1e-3, 1e7, 100.0, 0.2, 0.0, 0.0);
        let steps = disc(10.0, 1e5, 1e-4, ring);
        let w = 100.0f64; // √(k/m)
        let (out, rubs) = run(&steps, &[5e-4, 0.0, 0.0, 5e-4 * w], 400, 300.0);
        assert!(rubs.iter().all(|&r| r == 0.0));
        for (j, s) in out.chunks(4).enumerate() {
            let t = (j + 1) as f64 * 1e-4;
            let (x, y) = (5e-4 * (w * t).cos(), 5e-4 * (w * t).sin());
            assert!((s[0] - x).abs() < 1e-12 && (s[1] - y).abs() < 1e-12, "step {j}: {s:?}");
        }
    }

    #[test]
    fn pushed_into_the_ring_the_disc_is_pushed_back_and_rubs_it_hot() {
        // let go 0.1 mm into the ring, spinning: the ring pushes back in toward its centre and the drag heats it
        let ring: Ring = (1e-3, 1e7, 100.0, 0.2, 0.0, 0.0);
        let steps = disc(10.0, 1e5, 1e-5, ring);
        let (_, rubs) = run(&steps, &[1.1e-3, 0.0, 0.0, 0.0], 20, 300.0);
        let first = &rubs[..4];
        assert!(first[2] > 0.0, "in contact: N = {}", first[2]);
        assert!(first[0] < 0.0, "pushed back in: f_x = {}", first[0]);
        assert!(first[3] > 0.0, "the drag's heat: {}", first[3]);
    }
}

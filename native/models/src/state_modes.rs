//! State-space modes (`core/state_modes.py`): a basis of the two masses' state that uncouples any damping.
//!
//! The two masses' M ẍ + C ẋ + K x = 0 is written first order in the state z = [x, ẋ] (four coordinates):
//! ż = A z, A = [[0, I], [−M⁻¹K, −M⁻¹C]] (`bases::state_matrix`). A **basis** of the state is a 4 × 4 matrix B whose
//! columns are four state vectors, kept in **pairs** (a plane the page draws each), and the coordinates in it are
//! w = B⁻¹z, so ẇ = (B⁻¹AB) w: four 2 × 2 blocks, the diagonal ones each pair's own motion, the off-diagonal ones the
//! coupling between them.
//!
//! The bases (`BASES`): each mass's x and ẋ/ω̂ (`mass_basis`), the modes of M and K with their velocities
//! (`undamped_basis`), A's own eigenvectors, each conjugate pair's Re y and Im y (`state_basis`: block diagonal
//! whatever C is), and the reader's guessed shapes ψ = (1, ρ), each made into a pair as A's own are with the λ it asks
//! for (`shape_basis`, `fitted_eigenvalue`). Each ψ is scaled to unit length and turned to be as real as it can be
//! (ψᵀψ real and positive, its larger real part positive), so with proportional damping it is the undamped mode's φ
//! exactly, and whatever scale an eigensolver hands back, the basis is the same.
//!
//! Written for the page's two masses (a 4-state), on fixed arrays; A's eigenvectors from faer's general eigensolver.
//! Working on it: `tests/state_modes.rs` checks every function against `tests/golden/state_modes.json`.

use faer::{Mat as FMat, c64};
use vib_kernels::linalg::{Mat, solve};

use crate::bases::{M2, state_matrix, unit};

pub const BASES: [&str; 3] = ["mass", "undamped", "state"];
pub const LEAST_SWING: f64 = 1e-3; // a guessed shape's λ swings at least this of |λ| (`fitted_eigenvalue`)
pub const REAL: f64 = 1e-9; // an eigenvalue whose imaginary part is under this of its size is real (overdamped)
const SIGN_TIE: f64 = 1e-9; // `modal.SIGN_TIE`: parts within this of the largest tie for it

/// A 4 × 4 real matrix (the state's), rows first.
pub type M4 = [[f64; 4]; 4];
/// A pair of a basis's columns: 4 rows of (first, second).
pub type Pair = [[f64; 2]; 4];

/// One mode of the state: a pair of A's eigenvalues and the two real columns of the basis they give.
#[derive(Clone, Debug, PartialEq)]
pub struct StateMode {
    pub eigenvalues: [c64; 2], // (λ, λ̄) for a mode that swings; two real decay rates (slower first) if not
    pub shape: [c64; 2],       // ψ, unit length, as real as it turns; overdamped: the slower's
    pub columns: Pair,         // Re y and Im y (overdamped: the two real eigenvectors, slower first)
}

impl StateMode {
    pub fn swings(&self) -> bool {
        self.eigenvalues[0].im.abs() > 0.0
    }

    /// The decay rate σ (1/s, negative): the pair's real part; overdamped, the slower one's.
    pub fn sigma(&self) -> f64 {
        self.eigenvalues[0].re
    }

    /// The damped frequency ω (rad/s): 0 if it doesn't swing.
    pub fn omega(&self) -> f64 {
        self.eigenvalues[0].im.abs()
    }

    /// |λ| (rad/s): √(λa λb) for an overdamped pair.
    pub fn natural(&self) -> f64 {
        let [a, b] = self.eigenvalues;
        (a * b).re.abs().sqrt()
    }

    /// The damping ratio −(λa + λb)/2|λ|: −σ/|λ| for a pair that swings, above 1 for an overdamped one.
    pub fn zeta(&self) -> f64 {
        let [a, b] = self.eigenvalues;
        -(a + b).re / (2.0 * self.natural())
    }

    /// The angle (°, in (−180, 180]) by which m₂ leads m₁: 0 or 180 for a real shape.
    pub fn phase(&self) -> f64 {
        if self.shape[0] == c64::new(0.0, 0.0) {
            return 0.0;
        }
        let a = (self.shape[1] / self.shape[0]).arg().to_degrees();
        if a <= -180.0 + 1e-9 { 180.0 } else { a }
    }
}

fn norm2(p: &[c64; 2]) -> f64 {
    p[0].norm().hypot(p[1].norm())
}

/// The factor that scales `p` to unit length and turns it as real as it goes: pᵀp real and positive, the larger of
/// the real parts positive (the first, if they tie).
pub fn as_real(p: &[c64; 2]) -> c64 {
    let n = norm2(p);
    let pp = p[0] * p[0] + p[1] * p[1];
    let turn = c64::new(0.0, -0.5 * pp.arg()).exp() / n;
    let q = [p[0] * turn, p[1] * turn];
    let size = [q[0].re.abs(), q[1].re.abs()];
    let big = size[0].max(size[1]);
    let lead = if size[0] >= (1.0 - SIGN_TIE) * big { 0 } else { 1 };
    if q[lead].re > 0.0 { turn } else { -turn }
}

/// A real eigenvector scaled so its displacements have unit length, signed as `bases::unit`.
fn real_shape(y: [f64; 4]) -> [f64; 4] {
    let d = [y[0], y[1]];
    let s = unit(d);
    let n = d[0].hypot(d[1]);
    let f = if d[0].abs() > 1e-12 * n {
        s[0] / d[0]
    } else {
        s[1] / d[1]
    };
    y.map(|v| v * f)
}

fn to_mat(a: &M2) -> Mat {
    Mat::from_rows(2, 2, vec![a[0][0], a[0][1], a[1][0], a[1][1]])
}

fn to_m4(a: &Mat) -> M4 {
    std::array::from_fn(|i| std::array::from_fn(|j| a.at(i, j)))
}

fn from_m4(a: &M4) -> Mat {
    Mat::from_rows(4, 4, a.iter().flatten().copied().collect())
}

/// A, the state matrix (4 × 4).
pub fn a_matrix(m: &M2, c: &M2, k: &M2) -> M4 {
    to_m4(&state_matrix(&to_mat(m), &to_mat(c), &to_mat(k)))
}

/// A's modes, slowest first (by |λ|), each a pair of eigenvalues and the basis's two columns.
pub fn state_modes(m: &M2, c: &M2, k: &M2) -> Vec<StateMode> {
    let a = a_matrix(m, c, k);
    let f = FMat::from_fn(4, 4, |i, j| a[i][j]);
    let e = f.eigen().expect("the state matrix's eigenvectors");
    let (s, u) = (e.S(), e.U());
    let mut swinging = Vec::new();
    let mut real: Vec<(f64, [f64; 4])> = Vec::new();
    for i in 0..4 {
        let value = s[i];
        let y: [c64; 4] = std::array::from_fn(|r| u[(r, i)]);
        if value.im.abs() > REAL * value.norm() {
            if value.im > 0.0 {
                swinging.push((value, y));
            }
        } else {
            // a real eigenvalue's vector, turned real whatever phase the solver gave it
            let big = (0..4).max_by(|&p, &q| y[p].norm().total_cmp(&y[q].norm())).unwrap_or(0);
            let turn = y[big].conj() / y[big].norm().max(1e-300);
            real.push((value.re, y.map(|v| (v * turn).re)));
        }
    }
    let mut modes = Vec::new();
    for (value, y) in swinging {
        let t = as_real(&[y[0], y[1]]);
        let y = y.map(|v| v * t);
        let value = c64::new(value.re, value.im.abs());
        modes.push(StateMode {
            eigenvalues: [value, value.conj()],
            shape: [y[0], y[1]],
            columns: std::array::from_fn(|r| [y[r].re, y[r].im]),
        });
    }
    real.sort_by(|p, q| p.0.abs().total_cmp(&q.0.abs()));
    for [(a, ya), (b, yb)] in real.as_chunks::<2>().0.iter().copied() {
        let (ya, yb) = (real_shape(ya), real_shape(yb));
        modes.push(StateMode {
            eigenvalues: [c64::new(a, 0.0), c64::new(b, 0.0)],
            shape: [c64::new(ya[0], 0.0), c64::new(ya[1], 0.0)],
            columns: std::array::from_fn(|r| [ya[r], yb[r]]),
        });
    }
    modes.sort_by(|p, q| p.natural().total_cmp(&q.natural()));
    modes
}

/// B from two pairs of columns, side by side.
pub fn from_pairs(pairs: &[Pair; 2]) -> M4 {
    std::array::from_fn(|r| [pairs[0][r][0], pairs[0][r][1], pairs[1][r][0], pairs[1][r][1]])
}

/// B whose pairs of columns are A's modes.
pub fn state_basis(m: &M2, c: &M2, k: &M2) -> M4 {
    let modes = state_modes(m, c, k);
    from_pairs(&[modes[0].columns, modes[1].columns])
}

/// The λ (imaginary part ≥ 0) a guessed shape ψ asks for: the root of λ²ψᴴMψ + λψᴴCψ + ψᴴKψ = 0. A shape whose root
/// is real is given a swing of `LEAST_SWING` of |λ|, so its two columns stay apart.
pub fn fitted_eigenvalue(m: &M2, c: &M2, k: &M2, shape: &[c64; 2]) -> c64 {
    let quad = |x: &M2| -> f64 {
        let mut s = c64::new(0.0, 0.0);
        for i in 0..2 {
            for j in 0..2 {
                s += shape[i].conj() * x[i][j] * shape[j];
            }
        }
        s.re
    };
    let (mm, cc, kk) = (quad(m), quad(c), quad(k));
    let sigma = -cc / (2.0 * mm);
    let natural = (kk / mm).max(0.0).sqrt();
    let omega = (4.0 * mm * kk - cc * cc).max(0.0).sqrt() / (2.0 * mm);
    c64::new(sigma, omega.max(LEAST_SWING * natural))
}

/// A guessed shape ψ ∝ (1, `ratio`), scaled and turned as A's own, and the λ it asks for.
pub fn guessed_mode(m: &M2, c: &M2, k: &M2, ratio: c64) -> ([c64; 2], c64) {
    let psi = [c64::new(1.0, 0.0), ratio];
    let t = as_real(&psi);
    let psi = psi.map(|v| v * t);
    (psi, fitted_eigenvalue(m, c, k, &psi))
}

/// The pair Re y and Im y of y = [ψ; λψ].
pub fn pair_columns(psi: &[c64; 2], lam: c64) -> Pair {
    let y = [psi[0], psi[1], lam * psi[0], lam * psi[1]];
    y.map(|v| [v.re, v.im])
}

/// The pair a guessed shape ψ ∝ (1, `ratio`) makes.
pub fn shape_columns(m: &M2, c: &M2, k: &M2, ratio: c64) -> Pair {
    let (psi, lam) = guessed_mode(m, c, k, ratio);
    pair_columns(&psi, lam)
}

/// B whose pairs are made from the guessed shapes, ψ₂/ψ₁ = `ratios`, mode 1's first.
pub fn shape_basis(m: &M2, c: &M2, k: &M2, ratios: [c64; 2]) -> M4 {
    from_pairs(&ratios.map(|r| shape_columns(m, c, k, r)))
}

/// A mode's ψ₂/ψ₁: m₂'s part over m₁'s.
pub fn ratio(mode: &StateMode) -> c64 {
    mode.shape[1] / mode.shape[0]
}

fn largest(ab: &M4) -> f64 {
    ab.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300)
}

/// How much pair `pair` passes to the other in a paired basis: the largest entry in its columns off its own block,
/// over the matrix's largest entry (0 for A's own mode).
pub fn passed(ab: &M4, pair: usize) -> f64 {
    let mut off = 0.0f64;
    for (s, rows) in [0..2, 2..4].into_iter().enumerate() {
        if s == pair {
            continue;
        }
        for r in rows {
            for v in &ab[r][2 * pair..2 * pair + 2] {
                off = off.max(v.abs());
            }
        }
    }
    off / largest(ab)
}

/// ω̂ᵢ = √(Kᵢᵢ/Mᵢᵢ): mass i's frequency with the other held (rad/s).
pub fn own_frequency(m: &M2, k: &M2, i: usize) -> f64 {
    (k[i][i] / m[i][i]).max(0.0).sqrt()
}

/// B whose pairs are each mass's x and ẋ/ω̂.
pub fn mass_basis(m: &M2, k: &M2) -> M4 {
    let mut b = [[0.0; 4]; 4];
    for i in 0..2 {
        b[i][2 * i] = 1.0;
        b[2 + i][2 * i + 1] = own_frequency(m, k, i);
    }
    b
}

/// The modes of M and K: ω (rad/s, ascending) and the unit shapes φ as columns (`bases::unit`), as
/// `scipy.linalg.eigh` and `unit` make them: diagonal matrices give the axes, the slower first.
pub fn undamped_modes(m: &M2, k: &M2) -> ([f64; 2], M2) {
    if m[0][1] == 0.0 && m[1][0] == 0.0 && k[0][1] == 0.0 && k[1][0] == 0.0 {
        let alone = [k[0][0] / m[0][0], k[1][1] / m[1][1]];
        let (first, second) = if alone[0] <= alone[1] { (0, 1) } else { (1, 0) };
        let mut v = [[0.0; 2]; 2];
        v[first][0] = 1.0;
        v[second][1] = 1.0;
        return ([alone[first], alone[second]].map(|l| l.max(0.0).sqrt()), v);
    }
    let (w2, shapes) = crate::disc_block::eigh2(*k, *m);
    let cols = [0, 1].map(|j| unit([shapes[0][j], shapes[1][j]]));
    (
        w2.map(|l| l.max(0.0).sqrt()),
        [[cols[0][0], cols[1][0]], [cols[0][1], cols[1][1]]],
    )
}

/// B whose pairs are each undamped mode's q and q̇/ω.
pub fn undamped_basis(m: &M2, k: &M2) -> M4 {
    let (omega, v) = undamped_modes(m, k);
    let mut b = [[0.0; 4]; 4];
    for r in 0..2 {
        for i in 0..2 {
            b[i][2 * r] = v[i][r];
            b[2 + i][2 * r + 1] = omega[r] * v[i][r];
        }
    }
    b
}

/// The basis `name` (one of `BASES`).
pub fn basis(name: &str, m: &M2, c: &M2, k: &M2) -> M4 {
    match name {
        "mass" => mass_basis(m, k),
        "undamped" => undamped_basis(m, k),
        "state" => state_basis(m, c, k),
        _ => panic!("no basis {name:?}: one of {BASES:?}"),
    }
}

/// B⁻¹AB: A in the basis whose columns are B's.
pub fn in_basis(b: &M4, a: &M4) -> M4 {
    let ab = from_m4(a).matmul(&from_m4(b));
    to_m4(&solve(from_m4(b), ab))
}

/// Y: a paired real basis written complex, as an eigensolver gives A's modes. Each swinging pair's columns
/// (Re y, Im y) become (y, ȳ); a pair that doesn't swing is kept.
pub fn complex_columns(b: &M4, swinging: [bool; 2]) -> [[c64; 4]; 4] {
    let mut y: [[c64; 4]; 4] = b.map(|row| row.map(|v| c64::new(v, 0.0)));
    for (r, swings) in swinging.into_iter().enumerate() {
        if swings {
            for row in 0..4 {
                let (re, im) = (b[row][2 * r], b[row][2 * r + 1]);
                y[row][2 * r] = c64::new(re, im);
                y[row][2 * r + 1] = c64::new(re, -im);
            }
        }
    }
    y
}

/// w = B⁻¹z, for each state.
pub fn coordinates(b: &M4, z: &[[f64; 4]]) -> Vec<[f64; 4]> {
    if z.is_empty() {
        return Vec::new();
    }
    let rhs = Mat::from_rows(4, z.len(), (0..4).flat_map(|i| z.iter().map(move |s| s[i])).collect());
    let w = solve(from_m4(b), rhs);
    (0..z.len()).map(|j| std::array::from_fn(|i| w.at(i, j))).collect()
}

/// The largest entry of the off-diagonal 2 × 2 blocks of a matrix in a paired basis, over its largest entry.
pub fn coupling(ab: &M4) -> f64 {
    let mut off = 0.0f64;
    for (i, row) in ab.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            if i / 2 != j / 2 {
                off = off.max(v.abs());
            }
        }
    }
    off / largest(ab)
}

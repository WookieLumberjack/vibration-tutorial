//! Vibration isolation: a machine with a rotating unbalance on mounts, and what reaches the floor.
//! `core/isolation.py`, which this mirrors, the parts the page uses (its docstring has the physics).
//!
//! The mounts are sized by their static deflection δ under the machine's weight (k = Mg/δ, so f_n = √(g/δ)/2π
//! whatever M is) and a damping ratio, as one of three kinds (`Mount`): a spring and a damper side by side; the
//! damper in series with a spring N k (relaxation); or two stages, the machine on mounts on an intermediate mass.
//! The transmissibility is worked out exactly from each kind's dynamic stiffness (`Isolator::response`). Live, the
//! isolator is a state space driven by u = [f, g, ġ], the unbalance's force and the floor's motion and velocity
//! (`live_system`); a change while it runs carries the state by `carry`'s rules, and a hand holds it with the rest
//! settled round it (`held`).
//!
//! Not ported: `start_up`, `let_go` and `state_space`, which only the Python's tests use.

use faer::c64;
use vib_kernels::linalg::Mat;

use crate::chain::change_masses;
use crate::numeric::fminbound;
use crate::oscillator::{TWO_PI, geomspace};

pub const G: f64 = 9.80665; // m/s²

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mount {
    Viscous,
    Relaxation,
    TwoStage,
}

impl Mount {
    pub const ALL: [Mount; 3] = [Mount::Viscous, Mount::Relaxation, Mount::TwoStage];

    /// Its name on the page (the Python enum's value).
    pub fn label(self) -> &'static str {
        match self {
            Mount::Viscous => "Spring + damper",
            Mount::Relaxation => "Relaxation",
            Mount::TwoStage => "Two stages",
        }
    }

    /// The Python enum's member name.
    pub fn name(self) -> &'static str {
        match self {
            Mount::Viscous => "VISCOUS",
            Mount::Relaxation => "RELAXATION",
            Mount::TwoStage => "TWO_STAGE",
        }
    }

    pub fn from_name(name: &str) -> Option<Mount> {
        Mount::ALL.into_iter().find(|m| m.name() == name)
    }
}

crate::plain_by_name!(Mount, Mount::from_name);

/// A machine of mass M (kg) with an unbalance mₑe (kg·m), running at `rpm`, on mounts (`Isolator`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Isolator {
    pub mass: f64,
    pub rpm: f64,
    pub unbalance: f64,  // kg·m
    pub deflection: f64, // m, the mounts' static deflection under the machine (each stage's, for two)
    pub zeta: f64,
    pub mount: Mount,
    pub stiffness_ratio: f64, // N: the relaxation damper's spring over the mount's
    pub stage_mass: f64,      // the intermediate mass over the machine's
    pub block: f64,           // kg of inertia block bolted to the machine (the mounts keep their deflection)
}

impl Default for Isolator {
    fn default() -> Self {
        Self {
            mass: 100.0,
            rpm: 1500.0,
            unbalance: 0.01,
            deflection: 0.005,
            zeta: 0.05,
            mount: Mount::Viscous,
            stiffness_ratio: 3.0,
            stage_mass: 0.5,
            block: 0.0,
        }
    }
}

/// [[a, b], [c, d]] in a 2 × 2 array.
type M2 = [[f64; 2]; 2];

impl Isolator {
    /// Whether the Python would build it: the mass and the deflection positive, the rest not negative, the kind's
    /// own part positive.
    pub fn valid(&self) -> bool {
        let base = self.mass > 0.0 && self.deflection > 0.0 && self.zeta >= 0.0 && self.rpm >= 0.0 && self.block >= 0.0;
        base && match self.mount {
            Mount::Relaxation => self.stiffness_ratio > 0.0,
            Mount::TwoStage => self.stage_mass > 0.0,
            Mount::Viscous => true,
        }
    }

    /// The mass on the mounts: the machine and its inertia block.
    pub fn total(&self) -> f64 {
        self.mass + self.block
    }

    /// k = Mg/δ: the mounts under the machine (and block).
    pub fn stiffness(&self) -> f64 {
        self.total() * G / self.deflection
    }

    pub fn damping(&self) -> f64 {
        2.0 * self.zeta * (self.stiffness() * self.total()).sqrt()
    }

    /// √(g/δ)/2π: the single-stage mount's natural frequency.
    pub fn natural_hz(&self) -> f64 {
        (G / self.deflection).sqrt() / TWO_PI
    }

    pub fn speed_hz(&self) -> f64 {
        self.rpm / 60.0
    }

    /// The unbalance's force amplitude mₑe Ω² at a steady speed.
    pub fn force_at(&self, freq_hz: f64) -> f64 {
        self.unbalance * (TWO_PI * freq_hz).powi(2)
    }

    /// (M, C, K) of [machine, intermediate]: the lower mounts carry both, at the same deflection.
    pub fn two_stage(&self) -> (M2, M2, M2) {
        let (m1, m2) = (self.total(), self.stage_mass * self.total());
        let (k1, c1) = (self.stiffness(), self.damping());
        let k2 = (m1 + m2) * G / self.deflection;
        let c2 = 2.0 * self.zeta * (k2 * (m1 + m2)).sqrt();
        (
            [[m1, 0.0], [0.0, m2]],
            [[c1, -c1], [-c1, c1 + c2]],
            [[k1, -k1], [-k1, k1 + k2]],
        )
    }

    /// Where the intermediate mass settles while the machine is held at x (m): zero but on two stages.
    pub fn held_stage(&self, x: f64) -> f64 {
        if self.mount != Mount::TwoStage {
            return 0.0;
        }
        let k = self.two_stage().2;
        -k[1][0] * x / k[1][1]
    }

    /// A single stage's dynamic stiffness K*(ω): the force on the floor per meter of the machine's motion.
    pub fn mount_stiffness(&self, w: f64) -> c64 {
        let (k, c) = (self.stiffness(), self.damping());
        let iwc = c64::new(0.0, w * c);
        if self.mount == Mount::Relaxation {
            let k1 = self.stiffness_ratio * k;
            return c64::new(k, 0.0) + k1 * iwc / (c64::new(k1, 0.0) + iwc);
        }
        c64::new(k, 0.0) + iwc
    }

    /// (the machine's receptance X/F, the transmissibility F_floor/F) under a harmonic force F on the machine, at
    /// each frequency.
    pub fn response(&self, freqs_hz: &[f64]) -> Vec<(c64, c64)> {
        freqs_hz
            .iter()
            .map(|f| {
                let w = TWO_PI * f;
                if self.mount == Mount::TwoStage {
                    let (m, c, k) = self.two_stage();
                    let z = |i: usize, j: usize| c64::new(k[i][j] - w * w * m[i][j], w * c[i][j]);
                    // Z H = [1, 0]: H = adj(Z) [1, 0] / det Z.
                    let det = z(0, 0) * z(1, 1) - z(0, 1) * z(1, 0);
                    let (h0, h1) = (z(1, 1) / det, -z(1, 0) / det);
                    let lower = c64::new(k[1][1] - k[0][0], w * (c[1][1] - c[0][0])); // k₂ + iωc₂
                    return (h0, lower * h1);
                }
                let ks = self.mount_stiffness(w);
                let h = 1.0 / (ks - w * w * self.total());
                (h, ks * h)
            })
            .collect()
    }

    pub fn transmissibility(&self, freqs_hz: &[f64]) -> Vec<f64> {
        self.response(freqs_hz).iter().map(|(_, t)| t.norm()).collect()
    }

    /// The transmissibility's largest value at any speed (its resonance's, or 1 if it has none), refined by a
    /// bounded search round the largest on a grid.
    pub fn peak_transmissibility(&self) -> f64 {
        let f: Vec<f64> = geomspace(0.05, 20.0, 2000)
            .iter()
            .map(|r| self.natural_hz() * r)
            .collect();
        let t = self.transmissibility(&f);
        let i = t
            .iter()
            .enumerate()
            .fold(0, |best, (j, v)| if *v > t[best] { j } else { best });
        if i == 0 {
            return t[0].max(1.0);
        }
        let (lo, hi) = (f[i - 1], f[(i + 1).min(f.len() - 1)]);
        let (_, least) = fminbound(|x| -self.transmissibility(&[x])[0], lo, hi);
        (-least).max(t[i])
    }

    /// (the machine's amplitude, the force on the floor, the transmissibility) at its running speed.
    pub fn at_speed(&self) -> (f64, f64, f64) {
        let (h, t) = self.response(&[self.speed_hz()])[0];
        let f = self.force_at(self.speed_hz());
        (h.norm() * f, t.norm() * f, t.norm())
    }
}

/// The static deflection (m) undamped mounts need for a fraction `isolation` (0.9 = 90 %) at a speed:
/// T = 1/(r² − 1) = 1 − isolation, so r² = 1 + 1/T, f_n = f/r and δ = g/ω_n². None outside (0, 1).
pub fn deflection_for(speed_hz: f64, isolation: f64) -> Option<f64> {
    let t = 1.0 - isolation;
    if !(0.0 < t && t < 1.0) {
        return None;
    }
    let fn_ = speed_hz / (1.0 + 1.0 / t).sqrt();
    Some(G / (TWO_PI * fn_).powi(2))
}

// ------------------------------------------------------------------ live: stepped as it runs

/// z' = A z + B u with u = [f, g, ġ]; the force the mounts put on the floor is D z + E u (N, + along x, the
/// machine's up). The machine's displacement is z[0] and its velocity z[`velocity`]; on two stages the
/// intermediate mass's is z[1] (`LiveSystem`).
#[derive(Clone)]
pub struct LiveSystem {
    pub a: Mat,
    pub b: Mat,
    pub d: Vec<f64>,
    pub e: [f64; 3],
    pub velocity: usize,
}

fn mat(rows: &[&[f64]]) -> Mat {
    let cols = rows[0].len();
    Mat::from_rows(rows.len(), cols, rows.iter().flat_map(|r| r.iter().copied()).collect())
}

/// The isolator as a state space driven by its unbalance and its floor (`LiveSystem`): z = [x, v] (spring +
/// damper), [x, v, y] (relaxation: y the damper's end on its spring Nk) or [x₁, x₂, v₁, v₂] (two stages).
pub fn live_system(iso: &Isolator) -> LiveSystem {
    let (k, c, m) = (iso.stiffness(), iso.damping(), iso.total());
    match iso.mount {
        Mount::Viscous => LiveSystem {
            // m ẍ = −k(x − g) − c(ẋ − ġ) + f; on the floor k(x − g) + c(ẋ − ġ)
            a: mat(&[&[0.0, 1.0], &[-k / m, -c / m]]),
            b: mat(&[&[0.0, 0.0, 0.0], &[1.0 / m, k / m, c / m]]),
            d: vec![k, c],
            e: [0.0, -k, -c],
            velocity: 1,
        },
        Mount::Relaxation => {
            let k1 = iso.stiffness_ratio * k;
            if c == 0.0 {
                // no damper: the spring Nk hangs free and passes nothing
                return LiveSystem {
                    a: mat(&[&[0.0, 1.0, 0.0], &[-k / m, 0.0, 0.0], &[0.0, 0.0, 0.0]]),
                    b: mat(&[&[0.0, 0.0, 0.0], &[1.0 / m, k / m, 0.0], &[0.0, 0.0, 0.0]]),
                    d: vec![k, 0.0, 0.0],
                    e: [0.0, -k, 0.0],
                    velocity: 1,
                };
            }
            // m ẍ = −k(x − g) − k₁(x − y) + f; c(ẏ − ġ) = k₁(x − y); on the floor k(x − g) + k₁(x − y)
            LiveSystem {
                a: mat(&[&[0.0, 1.0, 0.0], &[-(k + k1) / m, 0.0, k1 / m], &[k1 / c, 0.0, -k1 / c]]),
                b: mat(&[&[0.0, 0.0, 0.0], &[1.0 / m, k / m, 0.0], &[0.0, 0.0, 1.0]]),
                d: vec![k + k1, 0.0, -k1],
                e: [0.0, -k, 0.0],
                velocity: 1,
            }
        }
        Mount::TwoStage => {
            let (mm, cc, kk) = iso.two_stage();
            let (k2, c2) = (kk[1][1] - kk[0][0], cc[1][1] - cc[0][0]);
            // second_order with the force on each mass from f, g and ġ: [[1, 0, 0], [0, k₂, c₂]]; M diagonal.
            let inputs = [[1.0, 0.0, 0.0], [0.0, k2, c2]];
            let mut a = Mat::zeros(4, 4);
            let mut b = Mat::zeros(4, 3);
            for i in 0..2 {
                a.set(i, i + 2, 1.0);
                for j in 0..2 {
                    a.set(i + 2, j, -kk[i][j] / mm[i][i]);
                    a.set(i + 2, j + 2, -cc[i][j] / mm[i][i]);
                }
                for (j, v) in inputs[i].iter().enumerate() {
                    b.set(i + 2, j, v / mm[i][i]);
                }
            }
            LiveSystem {
                a,
                b,
                d: vec![0.0, k2, 0.0, c2],
                e: [0.0, -k2, -c2],
                velocity: 2,
            }
        }
    }
}

/// Where the intermediate mass's springs balance, the machine at x and the floor at g.
fn settled_stage(iso: &Isolator, x: f64, g: f64) -> f64 {
    let k = iso.two_stage().2;
    let k2 = k[1][1] + k[1][0];
    (k2 * g - k[1][0] * x) / k[1][1]
}

/// The state with the machine held still at x over the floor at g, long enough for the rest to settle: the
/// relaxation damper relaxed (y = x), the intermediate mass where its springs balance.
pub fn held(iso: &Isolator, x: f64, g: f64) -> Vec<f64> {
    match iso.mount {
        Mount::Viscous => vec![x, 0.0],
        Mount::Relaxation => vec![x, 0.0, x],
        Mount::TwoStage => vec![x, settled_stage(iso, x, g), 0.0, 0.0],
    }
}

/// The state after a change from `old` to `new` while it runs, at a step's boundary (`carry`): the machine keeps
/// its place; a heavier machine (or block) captures its extra at rest, keeping the momentum, and a lighter one drops
/// a piece at its speed. A relaxation damper kept keeps its spring's stretch; one put in starts unstretched. An
/// intermediate mass kept keeps its place, and its momentum as the machine's; one put in starts at rest where its
/// springs balance.
pub fn carry(old: &Isolator, new: &Isolator, z: &[f64], g: f64) -> Vec<f64> {
    let (lo, hi) = (live_system(old).velocity, live_system(new).velocity);
    let x = z[0];
    let v = change_masses(&[old.total()], &[new.total()], &[z[lo]]).rates[0];
    match new.mount {
        Mount::Viscous => vec![x, v],
        Mount::Relaxation => {
            let y = if old.mount == Mount::Relaxation { z[2] } else { x };
            vec![x, v, y]
        }
        Mount::TwoStage if old.mount == Mount::TwoStage => {
            let (x2, v2) = (z[1], z[hi + 1]);
            let v2 = change_masses(&[old.stage_mass * old.total()], &[new.stage_mass * new.total()], &[v2]).rates[0];
            vec![x, x2, v, v2]
        }
        Mount::TwoStage => vec![x, settled_stage(new, x, g), v, 0.0],
    }
}

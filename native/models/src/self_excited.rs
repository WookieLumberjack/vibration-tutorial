//! Self-excited vibration's closed forms, `core/self_excited.py`, which this mirrors where the page uses it: the block
//! on a moving belt (`Belt`), galloping's quasi-steady square section (`Galloping`, its averaged amplitudes
//! `galloping_branches`), the wing's typical section (`Flutter`: its poles, modes by continuity, flutter and divergence
//! speeds), van der Pol's averaged amplitude and the cylinder's lock-in (`Viv::lock_in_at`).
//!
//! The Python's fixed-step sweeps (`VanDerPol.sweep`, `Viv.sweep`) feed only its notes' figures, so they stay there.
//!
//! Checked against `tests/golden/self_excited.json` (`tests/self_excited.rs`).

use faer::Mat as FMat;
use faer::c64;

pub const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
pub const G: f64 = 9.81; // m/s²

/// The van der Pol oscillator ẍ + ω²x = ω(ε − x²/x_r²)ẋ, for its averaged amplitude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VanDerPol {
    pub freq_hz: f64,
    pub eps: f64,
    pub x_ref: f64,
}

impl VanDerPol {
    /// Averaging, for small ε: 2x_r√ε above the Hopf point, 0 below.
    pub fn theory_amplitude(&self, eps: f64) -> f64 {
        2.0 * self.x_ref * eps.max(0.0).sqrt()
    }
}

/// A block on a spring and a damper riding a belt at V, its friction N μ(v_r) falling from μ_s to μ_k over the
/// Stribeck speed: μ(v_r) = μ_k + (μ_s − μ_k) e^{−|v_r|/v_s}.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Belt {
    pub mass: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub speed: f64,
    pub static_mu: f64,
    pub kinetic: f64,
    pub stribeck: f64,
}

impl Default for Belt {
    fn default() -> Self {
        Self {
            mass: 1.0,
            stiffness: 400.0,
            damping: 0.5,
            speed: 0.1,
            static_mu: 0.4,
            kinetic: 0.25,
            stribeck: 0.05,
        }
    }
}

impl Belt {
    pub fn normal(&self) -> f64 {
        self.mass * G
    }

    /// The friction coefficient at the sliding speed `slip` (its size).
    pub fn mu(&self, slip: f64) -> f64 {
        self.kinetic + (self.static_mu - self.kinetic) * (-slip.abs() / self.stribeck).exp()
    }

    /// The belt's friction on the block (N), along the slip (0 at none).
    pub fn friction(&self, slip: f64) -> f64 {
        if slip != 0.0 {
            (self.normal() * self.mu(slip)).copysign(slip)
        } else {
            0.0
        }
    }

    /// Steady sliding: the spring's stretch that balances the friction at the belt's speed (m).
    pub fn rest(&self) -> f64 {
        self.friction(self.speed) / self.stiffness
    }

    /// N dμ/dv_r at the belt's speed (N·s/m): negative.
    pub fn slope(&self) -> f64 {
        -self.normal() * (self.static_mu - self.kinetic) / self.stribeck * (-self.speed.abs() / self.stribeck).exp()
    }

    /// ζ = (c + N dμ/dv_r)/2√(km): negative below the onset speed.
    pub fn zeta(&self) -> f64 {
        (self.damping + self.slope()) / (2.0 * (self.stiffness * self.mass).sqrt())
    }

    /// The belt speed where c + N dμ/dv_r = 0 (m/s); 0 if the damper wins at any speed.
    pub fn onset(&self) -> f64 {
        let drop = self.normal() * (self.static_mu - self.kinetic) / self.stribeck;
        if self.damping > 0.0 && drop > self.damping {
            self.stribeck * (drop / self.damping).ln()
        } else {
            0.0
        }
    }
}

/// Parkinson and Smith (1964): a square section's C_Fy(α) = A₁α − A₃α³ + A₅α⁵ − A₇α⁷.
pub const PARKINSON: [f64; 4] = [2.69, 168.0, 6270.0, 59900.0];

pub fn force_coefficient(a: f64) -> f64 {
    let [a1, a3, a5, a7] = PARKINSON;
    a1 * a - a3 * a.powi(3) + a5 * a.powi(5) - a7 * a.powi(7)
}

/// A square section of side D, mass m per meter, on a spring (f_n, ζ), across a wind U.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Galloping {
    pub side: f64,
    pub mass: f64,
    pub freq_hz: f64,
    pub zeta: f64,
    pub speed: f64,
    pub rho: f64,
}

impl Default for Galloping {
    fn default() -> Self {
        Self {
            side: 0.1,
            mass: 5.0,
            freq_hz: 2.0,
            zeta: 0.005,
            speed: 6.0,
            rho: 1.225,
        }
    }
}

impl Galloping {
    pub fn omega(&self) -> f64 {
        TWO_PI * self.freq_hz
    }

    /// U_g = 4mζω/(ρDA₁).
    pub fn onset(&self) -> f64 {
        4.0 * self.mass * self.zeta * self.omega() / (self.rho * self.side * PARKINSON[0])
    }

    /// The wind's work per cycle less the damper's, for y = a cos ωt (averaging; J per m per cycle).
    pub fn net_power(&self, a: f64, speed: f64) -> f64 {
        let w = self.omega();
        let damper = std::f64::consts::PI * 2.0 * self.mass * self.zeta * w * w * a * a;
        if speed <= 0.0 {
            return -damper;
        }
        let beta = a * w / speed;
        let [a1, a3, a5, a7] = PARKINSON;
        let avg = 0.5 * a1 * beta - 3.0 / 8.0 * a3 * beta.powi(3) + 5.0 / 16.0 * a5 * beta.powi(5)
            - 35.0 / 128.0 * a7 * beta.powi(7);
        let wind = TWO_PI / w * 0.5 * self.rho * speed * speed * self.side * a * w * avg;
        wind - damper
    }
}

/// Steady galloping amplitudes against the wind speed (NaN where there's none).
#[derive(Clone, Debug, PartialEq)]
pub struct Branch {
    pub speed: Vec<f64>,
    pub amplitude: Vec<f64>,
    pub stable: bool,
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![a];
    }
    let step = (b - a) / (n - 1) as f64;
    (0..n)
        .map(|i| if i == n - 1 { b } else { a + i as f64 * step })
        .collect()
}

/// Every root of `net_power` / a² in a > 0 at each speed, joined into branches by their order.
pub fn galloping_branches(model: &Galloping, speeds: &[f64], top: Option<f64>) -> Vec<Branch> {
    let top = top.unwrap_or_else(|| 0.45 * speeds.iter().copied().fold(f64::NEG_INFINITY, f64::max) / model.omega());
    let a = linspace(1e-6 * model.side, top, 3000);
    let roots: Vec<Vec<(f64, bool)>> = speeds
        .iter()
        .map(|&u| {
            let g: Vec<f64> = a.iter().map(|&ai| model.net_power(ai, u) / (ai * ai)).collect();
            let sign = |x: f64| {
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            };
            (0..a.len() - 1)
                .filter(|&i| sign(g[i]) * sign(g[i + 1]) < 0.0)
                .map(|i| (a[i] - g[i] * (a[i + 1] - a[i]) / (g[i + 1] - g[i]), g[i] > 0.0))
                .collect()
        })
        .collect();
    let most = roots.iter().map(|r| r.len()).max().unwrap_or(0);
    let mut branches = Vec::new();
    for j in 0..most {
        for want in [true, false] {
            let amp: Vec<f64> = roots
                .iter()
                .map(|r| {
                    if r.len() > j && r[j].1 == want {
                        r[j].0
                    } else {
                        f64::NAN
                    }
                })
                .collect();
            if amp.iter().any(|x| x.is_finite()) {
                branches.push(Branch {
                    speed: speeds.to_vec(),
                    amplitude: amp,
                    stable: want,
                });
            }
        }
    }
    branches
}

/// A cylinder in a current, for its lock-in (the reduced velocity where St U/D meets f_n) and its added mass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viv {
    pub diameter: f64,
    pub freq_hz: f64,
    pub strouhal: f64,
}

impl Viv {
    pub fn new(diameter: f64, freq_hz: f64) -> Self {
        Self {
            diameter,
            freq_hz,
            strouhal: 0.2,
        }
    }

    pub fn lock_in_at(&self) -> f64 {
        1.0 / self.strouhal
    }

    /// The water it carries, C_M ρπD²/4 (C_M = 1, in water).
    pub fn added_mass(&self) -> f64 {
        1000.0 * std::f64::consts::PI * self.diameter.powi(2) / 4.0
    }
}

/// A typical section in plunge h and pitch θ, lift at the quarter chord (steady, or quasi-steady with ḣ/U).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flutter {
    pub semichord: f64,
    pub mass: f64,
    pub x_cg: f64,
    pub radius: f64,
    pub e: f64,
    pub plunge_hz: f64,
    pub pitch_hz: f64,
    pub zeta: f64,
    pub rho: f64,
    pub quasi_steady: bool,
    pub pitch_zeta: Option<f64>,
}

impl Default for Flutter {
    fn default() -> Self {
        Self {
            semichord: 0.15,
            mass: 10.0,
            x_cg: 0.2,
            radius: 0.5,
            e: 0.3,
            plunge_hz: 3.0,
            pitch_hz: 6.0,
            zeta: 0.01,
            rho: 1.225,
            quasi_steady: false,
            pitch_zeta: None,
        }
    }
}

type M2 = [[f64; 2]; 2];

impl Flutter {
    /// (M, C, K) at this airspeed.
    pub fn matrices(&self, speed: f64) -> (M2, M2, M2) {
        let (b, m) = (self.semichord, self.mass);
        let s = m * self.x_cg * b;
        let i = m * (self.radius * b).powi(2);
        let kh = m * (TWO_PI * self.plunge_hz).powi(2);
        let kt = i * (TWO_PI * self.pitch_hz).powi(2);
        let zt = self.pitch_zeta.unwrap_or(self.zeta);
        let (ch, ct) = (2.0 * self.zeta * (kh * m).sqrt(), 2.0 * zt * (kt * i).sqrt());
        let q = 0.5 * self.rho * speed * speed;
        let lift = q * 2.0 * b * TWO_PI;
        let arm = self.e * b;
        let k = [[kh, lift], [0.0, kt - lift * arm]];
        let mut c = [[ch, 0.0], [0.0, ct]];
        if self.quasi_steady {
            let u = speed.max(1e-9);
            c[0][0] += lift / u;
            c[1][0] += -lift * arm / u;
        }
        ([[m, s], [s, i]], c, k)
    }

    /// The four eigenvalues at this speed, by Im descending.
    pub fn poles(&self, speed: f64) -> Vec<c64> {
        let (m, c, k) = self.matrices(speed);
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        let inv = [[m[1][1] / det, -m[0][1] / det], [-m[1][0] / det, m[0][0] / det]];
        let mul = |a: &M2, b: &M2| -> M2 {
            std::array::from_fn(|r| std::array::from_fn(|col| a[r][0] * b[0][col] + a[r][1] * b[1][col]))
        };
        let (mk, mc) = (mul(&inv, &k), mul(&inv, &c));
        let a = FMat::<f64>::from_fn(4, 4, |r, col| match (r, col) {
            (0, 2) | (1, 3) => 1.0,
            (0..=1, _) => 0.0,
            (_, 0..=1) => -mk[r - 2][col],
            _ => -mc[r - 2][col - 2],
        });
        let mut lam = a.eigenvalues().expect("a 4 × 4 matrix's eigenvalues");
        lam.sort_by(|x, y| y.im.total_cmp(&x.im));
        lam
    }

    /// (f, ζ) at each speed, each [mode 1, mode 2]: the two oscillating modes by frequency (NaN once a mode stops
    /// oscillating), followed by continuity.
    pub fn modes(&self, speeds: &[f64]) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
        let mut f = vec![[f64::NAN; 2]; speeds.len()];
        let mut z = vec![[f64::NAN; 2]; speeds.len()];
        let mut prev: Option<[c64; 2]> = None;
        for (i, &u) in speeds.iter().enumerate() {
            let mut up: Vec<c64> = self.poles(u).into_iter().filter(|p| p.im > 1e-9).collect();
            up.sort_by(|x, y| x.im.total_cmp(&y.im));
            if let Some(pv) = prev
                && up.len() == 2
                && (up[0] - pv[1]).norm() + (up[1] - pv[0]).norm() < (up[0] - pv[0]).norm() + (up[1] - pv[1]).norm()
            {
                up.reverse();
            }
            for (j, p) in up.iter().take(2).enumerate() {
                f[i][j] = p.norm() / TWO_PI;
                z[i][j] = -p.re / p.norm();
            }
            if up.len() == 2 {
                prev = Some([up[0], up[1]]);
            }
        }
        (f, z)
    }

    /// The lowest speed at which an oscillating pole crosses into the right half plane (bisection), NaN if none
    /// before divergence or `top`.
    pub fn flutter_speed(&self, top: f64) -> f64 {
        let growing = |u: f64| {
            self.poles(u)
                .iter()
                .filter(|l| l.im.abs() > 1e-6)
                .any(|l| l.re > 1e-9 * l.norm())
        };
        let u = linspace(0.0, top.min(self.divergence_speed()), 801);
        for w in u.windows(2) {
            let (mut lo, mut hi) = (w[0], w[1]);
            if growing(hi) {
                for _ in 0..60 {
                    let mid = 0.5 * (lo + hi);
                    if growing(mid) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                return hi;
            }
        }
        f64::NAN
    }

    /// Where the pitch spring is used up by the lift's moment: k_θ = q 2b 2π e b.
    pub fn divergence_speed(&self) -> f64 {
        if self.e <= 0.0 {
            return f64::INFINITY;
        }
        let b = self.semichord;
        let i = self.mass * (self.radius * b).powi(2);
        let kt = i * (TWO_PI * self.pitch_hz).powi(2);
        (kt / (0.5 * self.rho * 2.0 * b * TWO_PI * self.e * b)).sqrt()
    }
}

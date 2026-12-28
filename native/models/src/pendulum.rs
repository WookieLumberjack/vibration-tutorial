//! Pendulums and other rotational oscillators: `core/pendulum.py`, which this mirrors (the parts the page uses).
//!
//! A `Pendulum` turns about a pivot with moment of inertia J, a torsion spring kₜ and a weight m g at an arm d from
//! the pivot, below it (hanging) or above it (inverted): J θ'' + c θ' + kₜ θ ± m g d sin θ = 0. Linearized it is the
//! single oscillator with J for m and kₜ ± m g d for k. `period` is the exact undamped period by quadrature of the
//! energy, `duffing_period` the cubic's harmonic balance, `orbit` the curves of constant energy, and `rk4` the live
//! page's step: the whole equation and its linearized ghost side by side, with the damper's work, at `step_size`.
//! (`swing`, the elliptic period, `measured_period` and `rod_period` stay Python: only tests and notes use them.)

use crate::numeric::brentq;
use crate::ode::{quad, rk4_step};

pub const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
pub const G: f64 = 9.81;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Simple,
    Rod,
    Torsion,
    Inverted,
}

crate::plain_by_name!(Kind, all Kind::ALL);

impl Kind {
    pub const ALL: [Kind; 4] = [Kind::Simple, Kind::Rod, Kind::Torsion, Kind::Inverted];

    /// Its name, as the Kind box shows it (the Python enum's value).
    pub fn name(self) -> &'static str {
        match self {
            Kind::Simple => "Simple pendulum",
            Kind::Rod => "Rod on a pivot",
            Kind::Torsion => "Disk on a wire",
            Kind::Inverted => "Inverted, on a spring",
        }
    }

    pub fn from_name(name: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.name() == name)
    }
}

/// `length` is the string (simple), the rod (rod), the disk's radius (torsion) or the arm to the mass (inverted);
/// `pivot` the rod's pivot's distance from its center; `spring` kₜ (N·m/rad) acts on the disk and the inverted
/// pendulum; `zeta` the linearized oscillator's damping ratio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pendulum {
    pub kind: Kind,
    pub mass: f64,
    pub length: f64,
    pub pivot: f64,
    pub spring: f64,
    pub zeta: f64,
    pub gravity: f64,
}

impl Default for Pendulum {
    fn default() -> Self {
        Self {
            kind: Kind::Simple,
            mass: 1.0,
            length: 1.0,
            pivot: 0.5,
            spring: 15.0,
            zeta: 0.0,
            gravity: G,
        }
    }
}

impl Pendulum {
    /// J about the pivot.
    pub fn inertia(&self) -> f64 {
        let (m, l) = (self.mass, self.length);
        match self.kind {
            Kind::Rod => m * l * l / 12.0 + m * self.pivot * self.pivot,
            Kind::Torsion => m * l * l / 2.0,
            _ => m * l * l,
        }
    }

    /// d: from the pivot to the center of mass.
    pub fn arm(&self) -> f64 {
        match self.kind {
            Kind::Rod => self.pivot,
            Kind::Torsion => 0.0,
            _ => self.length,
        }
    }

    /// ± m g d: the gravity term's coefficient (sin θ), negative for the inverted pendulum.
    pub fn weight_moment(&self) -> f64 {
        let w = self.mass * self.gravity * self.arm();
        if self.kind == Kind::Inverted { -w } else { w }
    }

    pub fn torsion(&self) -> f64 {
        if matches!(self.kind, Kind::Torsion | Kind::Inverted) {
            self.spring
        } else {
            0.0
        }
    }

    /// The linearized kₜ ± m g d.
    pub fn stiffness(&self) -> f64 {
        self.torsion() + self.weight_moment()
    }

    /// γ in k θ + γ θ³: sin θ ≈ θ − θ³/6.
    pub fn cubic(&self) -> f64 {
        -self.weight_moment() / 6.0
    }

    pub fn stable(&self) -> bool {
        self.stiffness() > 0.0
    }

    /// The linearized natural frequency (rad/s); NaN when it isn't stable.
    pub fn omega0(&self) -> f64 {
        if self.stable() {
            (self.stiffness() / self.inertia()).sqrt()
        } else {
            f64::NAN
        }
    }

    pub fn natural_hz(&self) -> f64 {
        self.omega0() / TWO_PI
    }

    pub fn period0(&self) -> f64 {
        TWO_PI / self.omega0()
    }

    /// c = 2ζ√(|k| J).
    pub fn damping(&self) -> f64 {
        2.0 * self.zeta * (self.stiffness().abs() * self.inertia()).sqrt()
    }

    /// The simple pendulum with the same linear period: J / m d.
    pub fn equivalent_length(&self) -> f64 {
        if self.arm() > 0.0 {
            self.inertia() / (self.mass * self.arm())
        } else {
            f64::INFINITY
        }
    }

    /// The restoring moment kₜ θ ± m g d sin θ.
    pub fn moment(&self, theta: f64) -> f64 {
        self.torsion() * theta + self.weight_moment() * theta.sin()
    }

    /// V(θ) = kₜ θ²/2 ± m g d (1 − cos θ).
    pub fn potential(&self, theta: f64) -> f64 {
        0.5 * self.torsion() * theta * theta + self.weight_moment() * (1.0 - theta.cos())
    }

    /// The inverted pendulum's tilted rest angle when the spring is too weak (kₜ θ = m g d sin θ); 0 otherwise.
    pub fn leaning(&self) -> f64 {
        if self.stable() || self.kind != Kind::Inverted || self.torsion() <= 0.0 {
            return 0.0;
        }
        brentq(|t| self.moment(t), 1e-9, std::f64::consts::PI).unwrap_or(0.0)
    }
}

/// The exact undamped period of a swing to ±`amplitude` (rad), by quadrature of the energy, the drop factored out
/// so the integrand √(A J (1 + sin φ) / 2Q) is smooth to the turning point (see the Python's). NaN if the motion
/// doesn't turn at A. Asked only of a stable pendulum, as the page asks it.
pub fn period(p: &Pendulum, amplitude: f64) -> f64 {
    let a = amplitude.abs();
    if a == 0.0 {
        return p.period0();
    }
    if p.moment(a).is_nan() || p.moment(a) <= 0.0 {
        return f64::NAN;
    }
    let (j, kt, w) = (p.inertia(), p.torsion(), p.weight_moment());
    let integrand = |phi: f64| {
        let theta = a * phi.sin();
        let u = 0.5 * (a - theta);
        let sinc = if u > 1e-12 { u.sin() / u } else { 1.0 };
        let q = 0.5 * kt * (a + theta) + w * (0.5 * (a + theta)).sin() * sinc;
        (a * j * (1.0 + phi.sin()) / (2.0 * q)).sqrt()
    };
    4.0 * quad(integrand, 0.0, std::f64::consts::FRAC_PI_2, 1e-11, 200)
}

/// The cubic's first harmonic balance: ω² = ω₀² (1 + 3γA²/4k), so the swing softens if γ < 0.
pub fn duffing_period(p: &Pendulum, amplitude: f64) -> f64 {
    let r = 1.0 + 0.75 * p.cubic() * amplitude * amplitude / p.stiffness();
    if r > 0.0 { p.period0() / r.sqrt() } else { f64::NAN }
}

/// θ' ≥ 0 on the undamped orbit of the given energy (NaN where V(θ) > E).
pub fn phase_curve(p: &Pendulum, energy: f64, theta: &[f64]) -> Vec<f64> {
    theta
        .iter()
        .map(|t| {
            let drop = energy - p.potential(*t);
            if drop >= 0.0 {
                (2.0 * drop / p.inertia()).sqrt()
            } else {
                f64::NAN
            }
        })
        .collect()
}

/// The closed curves of constant energy over the grid `theta`, as (θ, θ') with NaN between pieces: the upper
/// half, then the lower half back, the turning points (V = E) found exactly so each piece closes.
pub fn orbit(p: &Pendulum, energy: f64, theta: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let drop: Vec<f64> = theta.iter().map(|t| energy - p.potential(*t)).collect();
    let sign = |v: f64| {
        if v > 0.0 {
            1.0
        } else if v < 0.0 {
            -1.0
        } else {
            0.0
        }
    };
    let turns: Vec<f64> = (0..theta.len().saturating_sub(1))
        .filter(|&i| sign(drop[i]) * sign(drop[i + 1]) < 0.0)
        .filter_map(|i| brentq(|t| energy - p.potential(t), theta[i], theta[i + 1]))
        .collect();
    let mut x: Vec<f64> = theta.iter().copied().chain(turns.iter().copied()).collect();
    x.sort_by(|a, b| a.total_cmp(b));
    let mut y = phase_curve(p, energy, &x);
    for (xi, yi) in x.iter().zip(y.iter_mut()) {
        if turns.contains(xi) {
            *yi = 0.0;
        }
    }
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < x.len() {
        if !y[i].is_finite() {
            i += 1;
            continue;
        }
        let start = i;
        while i < x.len() && y[i].is_finite() {
            i += 1;
        }
        let (px, py) = (&x[start..i], &y[start..i]);
        xs.extend_from_slice(px);
        xs.extend(px.iter().rev());
        xs.push(f64::NAN);
        ys.extend_from_slice(py);
        ys.extend(py.iter().rev().map(|v| -v));
        ys.push(f64::NAN);
    }
    (xs, ys)
}

/// The other distance on the same side with the same period (Kater): k_G² / d.
pub fn conjugate_pivot(length: f64, pivot: f64) -> f64 {
    length * length / 12.0 / pivot
}

pub const STEPS_A_PERIOD: f64 = 300.0; // `rk4` steps in a period of the fastest swing
pub const MAX_STEP: f64 = 0.005; // s
pub const GHOST_LIMIT: f64 = 1e3; // rad: past this the linearized ghost has run away (unstable), and stops

/// `rk4`'s step for `p`: `STEPS_A_PERIOD` a period at the largest |moment| a radian the swing can meet.
pub fn step_size(p: &Pendulum) -> f64 {
    let j = p.inertia();
    let omega = if j > 0.0 {
        ((p.torsion().abs() + p.weight_moment().abs()) / j).sqrt()
    } else {
        0.0
    };
    if omega > 0.0 {
        MAX_STEP.min(TWO_PI / omega / STEPS_A_PERIOD)
    } else {
        MAX_STEP
    }
}

/// `n` steps of `h` from (θ, θ', θ_lin, θ'_lin): the whole equation and the linearized one by the classical
/// Runge–Kutta step. Each step's row is (θ, θ', θ_lin, θ'_lin, W), W the damper's work c∫θ'² dt over the steps. A
/// ghost that runs away (past `GHOST_LIMIT`) is NaN from there on.
pub fn rk4(p: &Pendulum, state: [f64; 4], h: f64, n: usize) -> Vec<[f64; 5]> {
    let (j, c, kt, w, k) = (p.inertia(), p.damping(), p.torsion(), p.weight_moment(), p.stiffness());
    let whole = |y: &[f64; 3]| {
        let (th, om) = (y[0], y[1]);
        [om, -(c * om + kt * th + w * th.sin()) / j, c * om * om]
    };
    let linear = |y: &[f64; 2]| [y[1], -(c * y[1] + k * y[0]) / j];
    let mut y = [state[0], state[1], 0.0];
    let mut ghost = [state[2], state[3]];
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        y = rk4_step(whole, &y, h);
        if !ghost[0].is_nan() {
            ghost = rk4_step(linear, &ghost, h);
            if ghost[0].abs() > GHOST_LIMIT {
                ghost = [f64::NAN, f64::NAN];
            }
        }
        out.push([y[0], y[1], ghost[0], ghost[1], y[2]]);
    }
    out
}

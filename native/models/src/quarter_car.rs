//! A quarter-car on a rough road (`core/quarter_car.py`): ride comfort, road holding and suspension travel from the
//! road's PSD, half a car (a bicycle model), and the road laid knot by knot as a car drives.
//!
//! The body (sprung m_s) rides on the suspension (k_s, c_s) over the wheel (unsprung m_u), which rides on the tire
//! (k_t) over the road. The road is an ISO 8608 class: G_d(n) = G_d(n₀)(n/n₀)⁻², so at speed v its height's PSD in
//! time is G_d(n₀) n₀² v / f² (`Road::psd`). Each output's PSD is |H(f)|² G_z(f) (`response`), its RMS the square
//! root of the area on a grid packed round the two modes; `tradeoff` sweeps the spring and the damper. `HalfCar` is
//! the body in bounce and pitch over two wheels (`live_car` drives it). `LaidRoad` lays the road: knots `DS` apart, a
//! first-order process in distance whose slope is white, its draws the app's generator (`practice::Rng`, as the
//! Python's `core/xoshiro.py`), so both apps lay the same road for a seed; `road_psd` is its PSD in time.
//!
//! Working on it: `tests/quarter_car.rs` checks it against the Python's golden fixture (`quarter_car`).

use std::collections::VecDeque;

use vib_kernels::linalg::Mat;

use crate::Result;
use crate::modal::normal_modes;
use crate::numeric::{erfc, trapezoid};
use crate::practice::Rng;
use crate::seismic::geomspace;

pub const TWO_PI: f64 = std::f64::consts::TAU;
pub const G: f64 = 9.80665;
pub const N0: f64 = 0.1; // cycles/m, ISO 8608's reference spatial frequency
pub const CLASS_NAMES: [&str; 8] = ["A", "B", "C", "D", "E", "F", "G", "H"];
pub const BAND: (f64, f64) = (0.05, 60.0); // Hz, the band the RMS values are integrated over
pub const GRID: usize = 3000;
pub const DS: f64 = 0.05; // m between a laid road's knots
pub const LOW_N: f64 = 0.01; // cycles/m: a laid road's long waves cut below this (100 m)

/// ISO 8608's G_d(n₀) for a class, the geometric mean of its range (m³): 16e-6 × 4^i (`CLASSES`).
pub fn class_gd0(grade: &str) -> Result<f64> {
    let i = CLASS_NAMES
        .iter()
        .position(|c| *c == grade)
        .ok_or_else(|| format!("no road class {grade}"))?;
    Ok(16e-6 * 4f64.powi(i as i32))
}

/// What's asked of the car (`Output`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Output {
    Body,
    Travel,
    Tyre,
}

pub const OUTPUTS: [Output; 3] = [Output::Body, Output::Travel, Output::Tyre];

impl Output {
    pub fn name(self) -> &'static str {
        match self {
            Output::Body => "Body acceleration",
            Output::Travel => "Suspension travel",
            Output::Tyre => "Dynamic tire load",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        OUTPUTS.into_iter().find(|o| o.name() == name)
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// A quarter of a car (`Car`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Car {
    pub sprung: f64,   // kg, a quarter of the body
    pub unsprung: f64, // kg, wheel, brake, half the axle
    pub spring: f64,   // N/m
    pub damper: f64,   // N·s/m
    pub tyre: f64,     // N/m
}

impl Default for Car {
    fn default() -> Self {
        Self {
            sprung: 300.0,
            unsprung: 40.0,
            spring: 20e3,
            damper: 1.5e3,
            tyre: 200e3,
        }
    }
}

impl Car {
    /// The tire's static load (N).
    pub fn weight(&self) -> f64 {
        (self.sprung + self.unsprung) * G
    }

    /// M, C, K for q = [x_body, x_wheel] (up, from rest).
    pub fn matrices(&self) -> (Mat, Mat, Mat) {
        let (k, c, kt) = (self.spring, self.damper, self.tyre);
        (
            Mat::from_rows(2, 2, vec![self.sprung, 0.0, 0.0, self.unsprung]),
            Mat::from_rows(2, 2, vec![c, -c, -c, c]),
            Mat::from_rows(2, 2, vec![k, -k, -k, k + kt]),
        )
    }

    /// The undamped body-bounce and wheel-hop frequencies (Hz): M⁻¹K's eigenvalues in closed form.
    pub fn modes(&self) -> (f64, f64) {
        let (a, b) = (self.spring / self.sprung, -self.spring / self.sprung);
        let (c, d) = (-self.spring / self.unsprung, (self.spring + self.tyre) / self.unsprung);
        let (half, det) = (0.5 * (a + d), a * d - b * c);
        let root = (half * half - det).max(0.0).sqrt();
        ((half - root).sqrt() / TWO_PI, (half + root).sqrt() / TWO_PI)
    }

    /// The body's damping ratio on the suspension alone (wheel held): c / 2√(k_s m_s).
    pub fn body_zeta(&self) -> f64 {
        self.damper / (2.0 * (self.spring * self.sprung).sqrt())
    }
}

/// Half a car, a bicycle model (`HalfCar`): the body (mass m, pitch inertia J = m r² about G) on a front suspension
/// a ahead of G and a rear one b behind it, each over its wheel and tire; q = [x_G, θ, x_f, x_r].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HalfCar {
    pub mass: f64,  // kg: half the body
    pub front: f64, // m, a: G to the front axle
    pub rear: f64,  // m, b: G to the rear axle
    pub index: f64, // the dynamic index r²/ab
    pub spring_f: f64,
    pub spring_r: f64,
    pub damper_f: f64,
    pub damper_r: f64,
    pub wheel: f64, // kg, each unsprung mass
    pub tyre: f64,  // N/m, each tire
}

impl Default for HalfCar {
    fn default() -> Self {
        Self {
            mass: 600.0,
            front: 1.2,
            rear: 1.4,
            index: 1.0,
            spring_f: 18e3,
            spring_r: 22e3,
            damper_f: 1.5e3,
            damper_r: 1.5e3,
            wheel: 40.0,
            tyre: 200e3,
        }
    }
}

impl HalfCar {
    pub fn wheelbase(&self) -> f64 {
        self.front + self.rear
    }

    /// J = m r², r² = index × a b (kg·m²).
    pub fn inertia(&self) -> f64 {
        self.mass * self.index * self.front * self.rear
    }

    /// Each tire's static load (N): its share of the body by the lever rule, and its wheel.
    pub fn weights(&self) -> (f64, f64) {
        let l = self.wheelbase();
        (
            (self.mass * self.rear / l + self.wheel) * G,
            (self.mass * self.front / l + self.wheel) * G,
        )
    }

    /// Each suspension's stretch, body above the axle minus the wheel: s = E q (2 × 4).
    pub fn pieces(&self) -> [[f64; 4]; 2] {
        [[1.0, self.front, -1.0, 0.0], [1.0, -self.rear, 0.0, -1.0]]
    }

    /// M, C, K and the inputs' columns (the tires pressed by the road under the front and rear wheels).
    pub fn matrices(&self) -> (Mat, Mat, Mat, [Vec<f64>; 2]) {
        let e = self.pieces();
        let both = |kf: f64, kr: f64| {
            let mut out = Mat::zeros(4, 4);
            for i in 0..4 {
                for j in 0..4 {
                    out.set(i, j, kf * e[0][i] * e[0][j] + kr * e[1][i] * e[1][j]);
                }
            }
            out
        };
        let mut m = Mat::zeros(4, 4);
        for (i, v) in [self.mass, self.inertia(), self.wheel, self.wheel]
            .into_iter()
            .enumerate()
        {
            m.set(i, i, v);
        }
        let c = both(self.damper_f, self.damper_r);
        let mut k = both(self.spring_f, self.spring_r);
        k.set(2, 2, k.at(2, 2) + self.tyre);
        k.set(3, 3, k.at(3, 3) + self.tyre);
        let inputs = [vec![0.0, 0.0, self.tyre, 0.0], vec![0.0, 0.0, 0.0, self.tyre]];
        (m, c, k, inputs)
    }

    /// The four undamped frequencies (Hz), lowest first.
    pub fn modes(&self) -> Result<Vec<f64>> {
        let (m, _, k, _) = self.matrices();
        let (w2, _) = normal_modes(&k, &m, None, false)?;
        Ok(w2.iter().map(|w| w.max(0.0).sqrt() / TWO_PI).collect())
    }

    /// Each end's frequency on its own spring, over a rigid tire (Hz), the springs in series with the tires.
    pub fn ends(&self) -> (f64, f64) {
        let l = self.wheelbase();
        let rate_f = self.spring_f * self.tyre / (self.spring_f + self.tyre);
        let rate_r = self.spring_r * self.tyre / (self.spring_r + self.tyre);
        (
            (rate_f / (self.mass * self.rear / l)).sqrt() / TWO_PI,
            (rate_r / (self.mass * self.front / l)).sqrt() / TWO_PI,
        )
    }
}

/// A road of a class at a speed (`Road`).
#[derive(Clone, Debug, PartialEq)]
pub struct Road {
    pub grade: String,
    pub speed: f64, // m/s
}

impl Default for Road {
    fn default() -> Self {
        Self {
            grade: "C".into(),
            speed: 20.0,
        }
    }
}

impl Road {
    pub fn gd0(&self) -> Result<f64> {
        class_gd0(&self.grade)
    }

    /// The road height's one-sided PSD in time (m²/Hz) at f: G_d(n₀) n₀² v / f².
    pub fn psd(&self, f: &[f64]) -> Result<Vec<f64>> {
        let g = self.gd0()?;
        Ok(f.iter().map(|f| g * N0 * N0 * self.speed / (f * f)).collect())
    }
}

/// A complex number as (re, im), enough for the 2 × 2 transfer.
#[derive(Clone, Copy, Debug)]
struct C(f64, f64);

impl C {
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn sub(self, o: C) -> C {
        C(self.0 - o.0, self.1 - o.1)
    }
    fn div(self, o: C) -> C {
        let d = o.0 * o.0 + o.1 * o.1;
        C((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
    }
    fn scale(self, s: f64) -> C {
        C(self.0 * s, self.1 * s)
    }
    fn norm_sqr(self) -> f64 {
        self.0 * self.0 + self.1 * self.1
    }
}

/// |H|² of each output per unit road height at f (`transfer`): body acceleration, travel x_b − x_w and the tire's
/// dynamic load k_t (z_r − x_w), the 2 × 2 solve in closed form; [output][line].
pub fn transfer_squared(car: &Car, f: &[f64]) -> [Vec<f64>; 3] {
    let mut out = [vec![], vec![], vec![]];
    for f in f {
        let w = TWO_PI * f;
        let a11 = C(car.spring - w * w * car.sprung, w * car.damper);
        let a12 = C(-car.spring, -w * car.damper);
        let a22 = C(car.spring + car.tyre - w * w * car.unsprung, w * car.damper);
        let det = a11.mul(a22).sub(a12.mul(a12));
        let xb = a12.scale(-car.tyre).div(det);
        let xw = a11.scale(car.tyre).div(det);
        out[0].push(xb.scale(-w * w).norm_sqr());
        out[1].push(xb.sub(xw).norm_sqr());
        out[2].push(C(1.0, 0.0).sub(xw).scale(car.tyre).norm_sqr());
    }
    out
}

/// Sorted, each value once, as `np.unique`.
fn unique(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(f64::total_cmp);
    v.dedup();
    v
}

/// Frequencies over BAND, packed round the two modes (`grid`).
pub fn grid(car: &Car) -> Vec<f64> {
    let (f1, f2) = car.modes();
    let mut f = geomspace(BAND.0, BAND.1, GRID);
    for fn_ in [f1, f2] {
        f.extend(geomspace(0.5, 2.0, 400).iter().map(|x| fn_ * x));
    }
    unique(f).into_iter().filter(|g| *g >= BAND.0 && *g <= BAND.1).collect()
}

/// The outputs' PSDs on the grid and their RMS (`Response`).
#[derive(Clone, Debug, PartialEq)]
pub struct Response {
    pub f: Vec<f64>,
    pub psd: [Vec<f64>; 3], // `OUTPUTS`' order
    pub rms: [f64; 3],
    pub weight: f64,
}

impl Response {
    pub fn rms_of(&self, o: Output) -> f64 {
        self.rms[o.index()]
    }

    pub fn psd_of(&self, o: Output) -> &[f64] {
        &self.psd[o.index()]
    }

    /// σ of the dynamic tire load over the static load.
    pub fn load_ratio(&self) -> f64 {
        self.rms[2] / self.weight
    }

    /// P(dynamic load < −static load): the tire leaving the road, Gaussian.
    pub fn lift_probability(&self) -> f64 {
        0.5 * erfc(1.0 / (std::f64::consts::SQRT_2 * self.load_ratio()))
    }
}

pub fn response(car: &Car, road: &Road) -> Result<Response> {
    let f = grid(car);
    let gz = road.psd(&f)?;
    let h = transfer_squared(car, &f);
    let psd = h.map(|h| h.iter().zip(&gz).map(|(h, g)| h * g).collect::<Vec<f64>>());
    let rms = [0, 1, 2].map(|i| trapezoid(&psd[i], &f).sqrt());
    Ok(Response {
        f,
        psd,
        rms,
        weight: car.weight(),
    })
}

/// For each spring (rows) and damper (columns): the RMS body acceleration, tire load ratio and travel (`Tradeoff`).
#[derive(Clone, Debug, PartialEq)]
pub struct Tradeoff {
    pub springs: Vec<f64>,
    pub dampers: Vec<f64>,
    pub body: Vec<Vec<f64>>,
    pub tyre: Vec<Vec<f64>>,
    pub travel: Vec<Vec<f64>>,
}

pub fn tradeoff(car: &Car, road: &Road, springs: &[f64], dampers: &[f64]) -> Result<Tradeoff> {
    let base = geomspace(BAND.0, BAND.1, 1200);
    let around = geomspace(0.6, 1.6, 120);
    let (mut body, mut tyre, mut travel) = (vec![], vec![], vec![]);
    for k in springs {
        let (mut b, mut t, mut s) = (vec![], vec![], vec![]);
        for c in dampers {
            let variant = Car {
                spring: *k,
                damper: *c,
                ..*car
            };
            let (f1, f2) = variant.modes();
            let mut f = base.clone();
            for fn_ in [f1, f2] {
                f.extend(around.iter().map(|x| fn_ * x));
            }
            let fg = unique(f);
            let h = transfer_squared(&variant, &fg);
            let g = road.psd(&fg)?;
            let area = |h: &[f64]| {
                let y: Vec<f64> = h.iter().zip(&g).map(|(h, g)| h * g).collect();
                trapezoid(&y, &fg).sqrt()
            };
            b.push(area(&h[0]));
            t.push(area(&h[2]) / variant.weight());
            s.push(area(&h[1]));
        }
        body.push(b);
        tyre.push(t);
        travel.push(s);
    }
    Ok(Tradeoff {
        springs: springs.to_vec(),
        dampers: dampers.to_vec(),
        body,
        tyre,
        travel,
    })
}

/// The damper (on the grid) that minimizes the output's RMS (the first, on a tie, as `np.argmin`).
pub fn best_damper(car: &Car, road: &Road, output: Output, dampers: &[f64]) -> Result<f64> {
    let t = tradeoff(car, road, &[car.spring], dampers)?;
    let values = match output {
        Output::Body => &t.body[0],
        Output::Tyre => &t.tyre[0],
        Output::Travel => &t.travel[0],
    };
    let mut best = 0;
    for (i, v) in values.iter().enumerate() {
        if *v < values[best] {
            best = i;
        }
    }
    Ok(dampers[best])
}

// ------------------------------------------------------------------ a road laid as a car drives

/// The knots' innovation: the slope's one-sided PSD 4π² G_d(n₀) n₀² (per cycle/m), over DS: σ² = S DS / 2.
pub fn road_sigma(grade: &str) -> Result<f64> {
    Ok((4.0 * std::f64::consts::PI.powi(2) * class_gd0(grade)? * N0 * N0 * DS / 2.0).sqrt())
}

/// The knots' memory, knot to knot: e^{−2π LOW_N DS}.
pub fn rho() -> f64 {
    (-TWO_PI * LOW_N * DS).exp()
}

/// sin(πx)/(πx), as `np.sinc`.
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let y = std::f64::consts::PI * x;
        y.sin() / y
    }
}

/// The road height's one-sided PSD in time (m²/Hz) under a wheel at `speed`, as the run lays it: the knots'
/// first-order process 2h σ² / |1 − ρ e^{−iωh}|², h = DS/v, times its linear interpolation's sinc⁴(f h).
pub fn road_psd(grade: &str, speed: f64, f: &[f64]) -> Result<Vec<f64>> {
    let h = DS / speed;
    let s = road_sigma(grade)?;
    let r = rho();
    Ok(f.iter()
        .map(|f| {
            let a = TWO_PI * f * h;
            let den = (1.0 - r * a.cos()).powi(2) + (r * a.sin()).powi(2);
            2.0 * h * s * s / den * sinc(f * h).powi(4)
        })
        .collect())
}

/// The road laid down as a car drives (`LaidRoad`): `take(count)` gives the next knots' heights.
pub struct LaidRoad {
    pub grade: String,
    pub seed: u64,
    rng: Rng,
    pub z: f64,
    extra: VecDeque<f64>, // a bump's heights, knot by knot, still to lay
}

impl LaidRoad {
    pub fn new(grade: &str, seed: u64) -> Result<Self> {
        class_gd0(grade)?;
        Ok(Self {
            grade: grade.into(),
            seed,
            rng: Rng::new(seed),
            z: 0.0,
            extra: VecDeque::new(),
        })
    }

    /// The next `count` knots: z_k = ρ z_{k−1} + σ e_k, a bump's heights added.
    pub fn take(&mut self, count: usize) -> Vec<f64> {
        let sigma = road_sigma(&self.grade).expect("a class checked when set");
        let r = rho();
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let e = sigma * self.rng.normal();
            self.z = r * self.z + e;
            out.push(self.z);
        }
        for o in out.iter_mut().take(count.min(self.extra.len())) {
            *o += self.extra.pop_front().unwrap_or(0.0);
        }
        out
    }

    /// Another class from the next knot on.
    pub fn set_grade(&mut self, grade: &str) -> Result<()> {
        class_gd0(grade)?;
        self.grade = grade.into();
        Ok(())
    }

    /// A 1 − cos bump `height` high over `length` m, starting `ahead` knots on.
    pub fn lay_bump(&mut self, height: f64, length: f64, ahead: usize) {
        let knots = ((length / DS).round_ties_even() as usize).max(2);
        let lay = (0..ahead)
            .map(|_| 0.0)
            .chain((0..=knots).map(|k| 0.5 * height * (1.0 - (TWO_PI * k as f64 / knots as f64).cos())));
        for (k, v) in lay.enumerate() {
            if k < self.extra.len() {
                self.extra[k] += v;
            } else {
                self.extra.push_back(v);
            }
        }
    }
}

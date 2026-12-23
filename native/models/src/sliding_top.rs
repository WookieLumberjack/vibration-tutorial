//! A top on a table, mirroring `core/sliding_top.py` (the Gyroscope page's *On a table*): a `RoundTop` (the disk on
//! a round tip, or a tippe top, a ball weighted low) whose tip slides with smoothed Coulomb friction, N in closed
//! form from G's height; Jellett's J and the least energy E_J it sinks onto, where it goes (`least_tilt`) and where
//! its tip would roll (`rolling_tilt`); and `SlidingSimulator`, RK4 on q, ω, v_G, G and the works, stopping at an
//! `Event` (a hop, the rim touching) rather than model it. `reference` (`solve_ivp`) stays Python: only its tests use
//! it. Checked against `tests/golden/sliding_top.json`.

use std::f64::consts::PI;

use crate::gyroscope::Top;
use crate::numeric::fminbound;
use crate::ode::rk4_step;
use crate::stepping::StepClock;
use crate::transient::linspace;

pub const SMOOTHING: f64 = 0.005; // m/s: friction is smoothed below this slip, μN v/√(v² + ε²)
pub const BALL: f64 = 0.4; // a tippe top's I₃ over mR²: a uniform ball's
pub const PER_PERIOD: usize = 64; // steps a period of the fastest turning
pub const FRICTION_STEP: f64 = 1.0; // the step over the smoothed friction's time constant
pub const MAX_STEP: f64 = 1e-3; // s
pub const RECORD_DT: f64 = 1e-3; // s between the samples kept
pub const MAX_STEPS_PER_ADVANCE: usize = 200_000;
pub const COLUMNS: usize = 23; // a sample's: see `row`

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Hops,
    Rim,
}

impl Event {
    pub fn name(self) -> &'static str {
        match self {
            Event::Hops => "it leaves the table, which this model can't follow: its tip stays on the table",
            Event::Rim => "its disk's rim touches the table: it falls over",
        }
    }
}

/// A symmetric body on a table, its underside a sphere of radius R whose center is a below G on the axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundTop {
    pub mass: f64,
    pub polar: f64,    // I₃, about the axis
    pub central: f64,  // I₁, across the axis through G
    pub offset: f64,   // a (m): G above the sphere's center; negative below
    pub radius: f64,   // R (m), the sphere's
    pub friction: f64, // μ
    pub gravity: f64,
    pub rim: f64, // a disk's radius, to see when it touches the table (0: a ball)
}

impl RoundTop {
    /// The cup's disk (or square) on a stem, its tip rounded to radius R.
    pub fn disc(top: &Top, tip_radius: f64, friction: f64) -> Self {
        Self {
            mass: top.mass,
            polar: top.polar(),
            central: top.plate(),
            offset: top.height - tip_radius,
            radius: tip_radius,
            friction,
            gravity: top.gravity,
            rim: top.corner(),
        }
    }

    /// A tippe top: a ball of radius R, its weight `low` below its center, I₃ = 0.4mR² and I₁ = ratio × I₃.
    pub fn tippe(mass: f64, radius: f64, low: f64, ratio: f64, friction: f64, gravity: f64) -> Self {
        let polar = BALL * mass * radius * radius;
        Self {
            mass,
            polar,
            central: ratio * polar,
            offset: -low,
            radius,
            friction,
            gravity,
            rim: 0.0,
        }
    }

    pub fn weight(&self) -> f64 {
        self.mass * self.gravity
    }

    /// α = −a/R.
    pub fn alpha(&self) -> f64 {
        -self.offset / self.radius
    }

    /// I₁/I₃.
    pub fn ratio(&self) -> f64 {
        self.central / self.polar
    }

    /// A ball turns over (spun fast enough) if 1 − α < I₁/I₃ < 1 + α.
    pub fn inverts(&self) -> bool {
        self.offset < 0.0 && 1.0 - self.alpha() < self.ratio() && self.ratio() < 1.0 + self.alpha()
    }

    /// G's height above the table (m).
    pub fn height(&self, tilt: f64) -> f64 {
        self.radius + self.offset * tilt.cos()
    }

    /// The tilt (rad) at which a disk's rim touches the table (π for a ball).
    pub fn rim_tilt(&self) -> f64 {
        if self.rim <= 0.0 {
            return PI;
        }
        let (a, r_big, r) = (self.offset, self.radius, self.rim);
        (r_big / r.hypot(a)).min(1.0).asin() + a.atan2(r)
    }

    /// J (kg·m²/s) let go at tilt θ spinning at ω₃: I₃ω₃(a + R cos θ).
    pub fn jellett(&self, spin: f64, tilt: f64) -> f64 {
        self.polar * spin * (self.offset + self.radius * tilt.cos())
    }

    /// E_J(θ) (J): the least energy at tilt θ with Jellett's J.
    pub fn least_energy(&self, j: f64, tilt: f64) -> f64 {
        let (a, r, i1, i3) = (self.offset, self.radius, self.central, self.polar);
        let c = tilt.cos();
        let d = i1 * (a * a + r * r + 2.0 * a * r * c) + (i3 - i1) * (a + r * c).powi(2);
        j * j / (2.0 * d) + self.weight() * (r + a * c)
    }

    /// The spin (rad/s, about the vertical) it would have with J ending upright or turned over.
    pub fn end_spin(&self, j: f64, upright: bool) -> f64 {
        let arm = self.radius + if upright { self.offset } else { -self.offset };
        if arm != 0.0 { j / (self.polar * arm) } else { f64::NAN }
    }

    /// The spin (rad/s, upright) at which upright stops or starts being E_J's minimum; NaN where there is none.
    pub fn turning_spin(&self) -> f64 {
        let (a, r) = (self.offset, self.radius);
        let lever = r * (self.polar * (a + r) - self.central * r);
        if lever == 0.0 || self.weight() * a / lever <= 0.0 {
            return f64::NAN;
        }
        (self.weight() * a * (a + r).powi(2) / lever).sqrt()
    }

    /// The tilt (rad) where E_J is least, between upright and the rim's tilt (or turned over).
    pub fn least_tilt(&self, j: f64) -> f64 {
        let theta = linspace(0.0, self.rim_tilt(), 721);
        let mut i = 0;
        let mut least = f64::INFINITY;
        for (k, th) in theta.iter().enumerate() {
            let e = self.least_energy(j, *th);
            if e < least {
                (least, i) = (e, k);
            }
        }
        if 0 < i && i < theta.len() - 1 {
            return fminbound(|th| self.least_energy(j, th), theta[i - 1], theta[i + 1]).0;
        }
        theta[i]
    }

    /// A disk's tilt (rad) below which friction can make its tip roll instead of slide: sin θ = μI₃/maR. π/2 at
    /// any tilt; NaN for a ball weighted low.
    pub fn rolling_tilt(&self) -> f64 {
        if self.offset <= 0.0 {
            return f64::NAN;
        }
        let x = self.friction * self.polar / (self.mass * self.offset * self.radius);
        if x < 1.0 { x.asin() } else { 0.5 * PI }
    }

    /// Smoothed friction's rate (1/s): μg over ε, times the contact's mass ratio 1 + m(R + |a|)²/I₁.
    pub fn contact_rate(&self) -> f64 {
        self.friction * self.gravity * (1.0 + self.mass * (self.radius + self.offset.abs()).powi(2) / self.central)
            / SMOOTHING
    }
}

/// The state: q (w, x, y, z), ω, v_G (x, y), G (x, y), the work friction has taken out, and the hand's.
pub type State = [f64; 13];

/// Let go at rest at tilt θ, leaning toward −y, spinning at ω₃ about its axis; G over the origin.
pub fn launch_state(spin: f64, tilt: f64) -> State {
    let (s, c) = tilt.sin_cos();
    [
        (0.5 * tilt).cos(),
        (0.5 * tilt).sin(),
        0.0,
        0.0,
        0.0,
        -spin * s,
        spin * c,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
}

/// The state's rate, with N and the friction (Fx, Fy): `core/sliding_top.py`'s `_field`, the hand's couple
/// (τx, τy, τz in space and a torque about the axis) given.
pub fn rates(top: &RoundTop, hand: &[f64; 4], s: &State) -> (State, f64, f64, f64) {
    let (m, i1, i3, a, r_big, mu, g) = (
        top.mass,
        top.central,
        top.polar,
        top.offset,
        top.radius,
        top.friction,
        top.gravity,
    );
    let eps2 = SMOOTHING * SMOOTHING;
    let k = (i3 - i1) / i1;
    let j = (i3 - i1) / i3;
    let [w, x, y, z, ox, oy, oz, vx, vy, ..] = *s;
    let (ex, ey, ez) = (
        2.0 * (x * z + w * y),
        2.0 * (y * z - w * x),
        1.0 - 2.0 * (x * x + y * y),
    );
    let (rx, ry, rz) = (-a * ex, -a * ey, -a * ez - r_big); // P − G
    let (dex, dey, dez) = (oy * ez - oz * ey, oz * ex - ox * ez, ox * ey - oy * ex); // e₃' = ω × e₃
    let (sx, sy) = (vx + oy * rz - oz * ry, vy + oz * rx - ox * rz); // the slip
    let size = (sx * sx + sy * sy + eps2).sqrt();
    let (fx, fy) = (-mu * sx / size, -mu * sy / size); // the contact force per N: (fx, fy, 1)
    let (tx, ty, tz) = (ry - rz * fy, rz * fx - rx, rx * fy - ry * fx); // its moment about G, per N
    let w3 = ox * ex + oy * ey + oz * ez;
    let t3 = j * (tx * ex + ty * ey + tz * ez);
    let (ax, ay, az) = ((tx - t3 * ex) / i1, (ty - t3 * ey) / i1, (tz - t3 * ez) / i1);
    let (mut bx, mut by, mut bz) = (-k * w3 * dex, -k * w3 * dey, -k * w3 * dez);
    let [mut hx, mut hy, mut hz, axial] = *hand;
    let power = if hx != 0.0 || hy != 0.0 || hz != 0.0 || axial != 0.0 {
        (hx, hy, hz) = (hx + axial * ex, hy + axial * ey, hz + axial * ez);
        let h3 = j * (hx * ex + hy * ey + hz * ez);
        (bx, by, bz) = (
            bx + (hx - h3 * ex) / i1,
            by + (hy - h3 * ey) / i1,
            bz + (hz - h3 * ez) / i1,
        );
        hx * ox + hy * oy + hz * oz
    } else {
        0.0
    };
    let n = m * (g + a * (bx * ey - by * ex + ox * dey - oy * dex)) / (1.0 - m * a * (ax * ey - ay * ex));
    (
        [
            0.5 * (-ox * x - oy * y - oz * z),
            0.5 * (ox * w + oy * z - oz * y),
            0.5 * (-ox * z + oy * w + oz * x),
            0.5 * (ox * y - oy * x + oz * w),
            n * ax + bx,
            n * ay + by,
            n * az + bz,
            n * fx / m,
            n * fy / m,
            vx,
            vy,
            -n * (fx * sx + fy * sy),
            power,
        ],
        n,
        n * fx,
        n * fy,
    )
}

/// A sample: t, e₃, the mark, G (x, y, z), P (x, y), E, the work, J, N, F (x, y), L, the slip's speed, the hand's
/// work.
pub fn row(top: &RoundTop, t: f64, s: &State, n: f64, fx: f64, fy: f64) -> [f64; COLUMNS] {
    let (m, i1, i3, a, r_big) = (top.mass, top.central, top.polar, top.offset, top.radius);
    let [w, x, y, z, ox, oy, oz, vx, vy, gx, gy, work, hand] = *s;
    let (ex, ey, ez) = (
        2.0 * (x * z + w * y),
        2.0 * (y * z - w * x),
        1.0 - 2.0 * (x * x + y * y),
    );
    let w3 = ox * ex + oy * ey + oz * ez;
    let (lx, ly, lz) = (
        i1 * ox + (i3 - i1) * w3 * ex,
        i1 * oy + (i3 - i1) * w3 * ey,
        i1 * oz + (i3 - i1) * w3 * ez,
    );
    let dez = ox * ey - oy * ex;
    let mut energy = 0.5 * m * (vx * vx + vy * vy + (a * dez).powi(2)) + 0.5 * (lx * ox + ly * oy + lz * oz);
    energy += m * top.gravity * (r_big + a * ez);
    let (rx, ry, rz) = (-a * ex, -a * ey, -a * ez - r_big);
    let (sx, sy) = (vx + oy * rz - oz * ry, vy + oz * rx - ox * rz);
    [
        t,
        ex,
        ey,
        ez,
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + w * z),
        2.0 * (x * z - w * y),
        gx,
        gy,
        r_big + a * ez,
        gx + rx,
        gy + ry,
        energy,
        work,
        lx * a * ex + ly * a * ey + lz * (a * ez + r_big),
        n,
        fx,
        fy,
        lx,
        ly,
        lz,
        sx.hypot(sy),
        hand,
    ]
}

/// The samples kept, a row each (`row`'s columns): time, the axis and the mark, G, the contact P, the energy and
/// friction's work, Jellett's J, N and the friction, L about G, the slip and the hand's work.
#[derive(Clone, Debug, Default)]
pub struct SlideSamples {
    pub rows: Vec<[f64; COLUMNS]>,
}

impl SlideSamples {
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn t(&self, k: usize) -> f64 {
        self.rows[k][0]
    }

    pub fn axis(&self, k: usize) -> [f64; 3] {
        let r = &self.rows[k];
        [r[1], r[2], r[3]]
    }

    pub fn mark(&self, k: usize) -> [f64; 3] {
        let r = &self.rows[k];
        [r[4], r[5], r[6]]
    }

    pub fn centre(&self, k: usize) -> [f64; 3] {
        let r = &self.rows[k];
        [r[7], r[8], r[9]]
    }

    pub fn contact(&self, k: usize) -> [f64; 2] {
        [self.rows[k][10], self.rows[k][11]]
    }

    pub fn energy(&self, k: usize) -> f64 {
        self.rows[k][12]
    }

    pub fn work(&self, k: usize) -> f64 {
        self.rows[k][13]
    }

    pub fn jellett(&self, k: usize) -> f64 {
        self.rows[k][14]
    }

    pub fn normal(&self, k: usize) -> f64 {
        self.rows[k][15]
    }

    pub fn friction(&self, k: usize) -> [f64; 2] {
        [self.rows[k][16], self.rows[k][17]]
    }

    pub fn momentum(&self, k: usize) -> [f64; 3] {
        let r = &self.rows[k];
        [r[18], r[19], r[20]]
    }

    pub fn slip(&self, k: usize) -> f64 {
        self.rows[k][21]
    }

    pub fn hand(&self, k: usize) -> f64 {
        self.rows[k][22]
    }
}

/// The table's moment about G: the normal force and friction at the contact P, (P − G) × F.
pub fn contact_torque(centre: &[f64; 3], contact: &[f64; 2], normal: f64, friction: &[f64; 2]) -> [f64; 3] {
    let lever = [contact[0] - centre[0], contact[1] - centre[1], -centre[2]];
    let force = [friction[0], friction[1], normal];
    [
        lever[1] * force[2] - lever[2] * force[1],
        lever[2] * force[0] - lever[0] * force[2],
        lever[0] * force[1] - lever[1] * force[0],
    ]
}

/// The top on the table, stepped by RK4 from let go at rest. The hand acts as on the cup's top: `push` a couple in
/// space for a time, `axial` a couple about the axis while set, their work integrated with the motion. `set_top`
/// changes its mass, friction or gravity as it turns (L about G and G's momentum kept).
#[derive(Clone, Debug)]
pub struct SlidingSimulator {
    pub top: RoundTop,
    pub per_period: usize,
    pub state: State,
    pub t: f64,
    pub event: Option<Event>,
    pub hand: [f64; 4],
    pub push_left: f64,
    pub h: f64,
    pub stride: usize,
    rim: f64,
    clock: StepClock,
    count: usize,
}

impl SlidingSimulator {
    pub fn new(top: RoundTop, spin: f64, tilt: f64) -> Self {
        Self::with_steps(top, spin, tilt, PER_PERIOD)
    }

    pub fn with_steps(top: RoundTop, spin: f64, tilt: f64, per_period: usize) -> Self {
        let mut sim = Self {
            top,
            per_period,
            state: launch_state(spin, tilt),
            t: 0.0,
            event: None,
            hand: [0.0; 4],
            push_left: 0.0,
            h: 0.0,
            stride: 1,
            rim: PI,
            clock: StepClock::default(),
            count: 0,
        };
        sim.sized(spin);
        sim
    }

    fn sized(&mut self, spin: f64) {
        let top = &self.top;
        let turning = spin.abs().max(spin.abs() * top.polar / top.central).max(1.0);
        self.h = (2.0 * PI / turning / self.per_period as f64)
            .min(FRICTION_STEP / top.contact_rate().max(1e-9))
            .min(MAX_STEP);
        self.stride = ((RECORD_DT / self.h).round() as usize).max(1);
        self.rim = top.rim_tilt();
    }

    pub fn axial(&self) -> f64 {
        self.hand[3]
    }

    pub fn set_axial(&mut self, torque: f64) {
        self.hand[3] = torque;
    }

    /// ω₃, the spin about the axis now (rad/s).
    pub fn spin(&self) -> f64 {
        let [w, x, y, z, ox, oy, oz, ..] = self.state;
        ox * 2.0 * (x * z + w * y) + oy * 2.0 * (y * z - w * x) + oz * (1.0 - 2.0 * (x * x + y * y))
    }

    /// The hand's couple (N·m, in space) for `duration` s from now.
    pub fn push(&mut self, torque: [f64; 3], duration: f64) {
        self.hand[..3].copy_from_slice(&torque);
        self.push_left = duration;
    }

    /// A live change of its mass, friction or gravity: L about G and G's horizontal momentum kept; the energy's
    /// jump (J). Its shape can't change as it runs: Err.
    pub fn set_top(&mut self, top: RoundTop) -> Result<f64, &'static str> {
        if (top.offset, top.radius, top.rim) != (self.top.offset, self.top.radius, self.top.rim) {
            return Err("a top's shape can't change as it runs: let it go again");
        }
        let before = self.sample().energy(0);
        let s = &mut self.state;
        let [w, x, y, z, ox, oy, oz, ..] = *s;
        let e = [
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ];
        let old = self.top;
        let o = [ox, oy, oz];
        let w3 = o[0] * e[0] + o[1] * e[1] + o[2] * e[2];
        let l: [f64; 3] = std::array::from_fn(|i| old.central * o[i] + (old.polar - old.central) * w3 * e[i]);
        let along = l[0] * e[0] + l[1] * e[1] + l[2] * e[2];
        let gain = (1.0 / top.polar - 1.0 / top.central) * along;
        for i in 0..3 {
            s[4 + i] = l[i] / top.central + gain * e[i];
        }
        s[7] *= old.mass / top.mass;
        s[8] *= old.mass / top.mass;
        self.top = top;
        let spin = self.spin();
        self.sized(spin);
        Ok(self.sample().energy(0) - before)
    }

    /// The state now, as one sample.
    pub fn sample(&self) -> SlideSamples {
        let (_, n, fx, fy) = rates(&self.top, &self.hand, &self.state);
        SlideSamples {
            rows: vec![row(&self.top, self.t, &self.state, n, fx, fy)],
        }
    }

    /// What the last advance dropped past its most steps (s).
    pub fn dropped(&self) -> f64 {
        self.clock.dropped
    }

    /// Step on by `duration` (whole steps, the part of one left over carried), keeping every `stride`-th step;
    /// stops at an `Event`. A push ends at the step that passes its time.
    pub fn advance(&mut self, duration: f64) -> SlideSamples {
        if self.axial() != 0.0 || self.push_left > 0.0 {
            let spin = self.spin();
            self.sized(spin);
        }
        let n = self.clock.steps(duration, self.h, MAX_STEPS_PER_ADVANCE);
        let mut out = SlideSamples::default();
        if self.event.is_some() {
            return out;
        }
        let (h, top, stride) = (self.h, self.top, self.stride);
        let rim_cos = self.rim.cos();
        let (mut s, mut t) = (self.state, self.t);
        for _ in 0..n {
            let (_, normal, _, _) = rates(&top, &self.hand, &s);
            if normal < 0.0 {
                self.event = Some(Event::Hops);
                break;
            }
            let hand = self.hand;
            s = rk4_step(|z| rates(&top, &hand, z).0, &s, h);
            let norm = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + s[3] * s[3]).sqrt();
            for v in &mut s[..4] {
                *v /= norm;
            }
            t += h;
            self.count += 1;
            if self.push_left > 0.0 {
                self.push_left -= h;
                if self.push_left <= 0.0 {
                    self.hand[..3].copy_from_slice(&[0.0; 3]);
                }
            }
            let ez = 1.0 - 2.0 * (s[1] * s[1] + s[2] * s[2]);
            if ez < rim_cos {
                self.event = Some(Event::Rim);
            }
            if self.count.is_multiple_of(stride) || self.event.is_some() {
                let (_, nn, fx, fy) = rates(&top, &self.hand, &s);
                out.rows.push(row(&top, t, &s, nn, fx, fy));
            }
            if self.event.is_some() {
                break;
            }
        }
        (self.state, self.t) = (s, t);
        out
    }
}

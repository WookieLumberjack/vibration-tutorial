//! The Gyroscope page's state and views, mirroring `course/gyroscope_trials.py`'s `GyroTrial` (the page's state:
//! Defaults, trials and problems share it, here `GyroState`) and `view_models/gyroscope.py`'s panels: the hand (a
//! push's torque, the rim's), the texts (the top's moments, a table's, the launch, the readout), the path from above,
//! the effective potential (or a table's E_λ), the precession built by hand (`PrecessionLog`) against the steady
//! rates, and the free-body diagram (the cup's push on the tip, or a table's N and friction).
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/gyroscope_views.rs` holds them to
//! `tests/golden/gyroscope_views.json`.

use crate::free_body::{Arrow, ArrowScale, FreeBody, Outline, arrow, arrow_in, force};
use crate::frf_views::unwrap;
use crate::gyroscope::{
    Launch, Motion, RPM, Shape, Top, effective_potential, least_spin, steady_precession, turning_points,
};
use crate::live_top::{AXIS, CENTRE, CONTACT, LiveTop, MOMENTUM, N_COLUMNS, Sim, col};
use crate::sliding_top::RoundTop;
use crate::stepping::Stepper;
use crate::text::{fmt, number};

pub const TAB_PATH: usize = 0;
pub const TAB_PRECESSION: usize = 1;
pub const TAB_POTENTIAL: usize = 2;
pub const TAB_THEORY: usize = 3;
pub const TABS: [&str; 4] = ["Path", "Precession", "Potential", "Theory"];
pub const PLAYBACK: [f64; 7] = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0];
pub const REAL_TIME: usize = 5; // PLAYBACK's 1.0
pub const DWELL: f64 = 3.0; // s a stretch runs before its precession lands as a point
pub const PUSH_GAIN: f64 = 1.0; // a push's force over mg, for a drag the length of the drawn axis
pub const SPIN_RATE: f64 = 500.0; // rpm a second the hand on the rim spins it up or down
pub const G_HAND: f64 = 9.81; // m/s²: the push's scale (its weight on Earth, whatever g is set to)
pub const PATH_SECONDS: f64 = 20.0; // s of the path from above, at most
pub const BODY: f64 = 1.2; // the top's length in the free-body diagram (its units)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Setting {
    Cup,
    Table,
    Tippe,
}

crate::plain_by_name!(Setting, [Setting::Cup, Setting::Table, Setting::Tippe]);

pub const SETTINGS: [Setting; 3] = [Setting::Cup, Setting::Table, Setting::Tippe];

impl Setting {
    pub fn name(self) -> &'static str {
        match self {
            Setting::Cup => "Its tip in a cup",
            Setting::Table => "On a round tip, on a table",
            Setting::Tippe => "A tippe top, on a table",
        }
    }
}

/// The page's state (`GyroTrial`, its prediction left to the trial box).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default))]
pub struct GyroState {
    pub name: String,
    pub note: String,
    pub mass: f64,
    pub radius: f64,
    pub height: f64,
    pub gravity: f64,
    pub spin_rpm: f64,
    pub tilt: f64, // degrees from the vertical
    pub launch: Launch,
    pub precession: f64, // rad/s, with Launch::Set
    pub playback: usize, // index into PLAYBACK
    pub tab: usize,
    pub setting: Setting,
    pub tip_radius: f64, // m, on a table
    pub friction: f64,   // μ, on a table
    pub low: f64,        // m, a tippe top's weight below its center
    pub ratio: f64,      // a tippe top's I₁/I₃
    pub shape: Shape,
    pub breadth: f64, // m, a rectangle's other side b
}

impl Default for GyroState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            mass: 0.5,
            radius: 0.04,
            height: 0.03,
            gravity: 9.81,
            spin_rpm: 1500.0,
            tilt: 30.0,
            launch: Launch::Rest,
            precession: 0.0,
            playback: REAL_TIME,
            tab: TAB_PATH,
            setting: Setting::Cup,
            tip_radius: 0.01,
            friction: 0.3,
            low: 0.0045,
            ratio: 0.8,
            shape: Shape::Disc,
            breadth: 0.04,
        }
    }
}

impl GyroState {
    /// The disk on its stem (a tippe top's ball: its mass and radius).
    pub fn top(&self) -> Top {
        Top {
            mass: self.mass,
            radius: self.radius,
            height: self.height,
            gravity: self.gravity,
            shape: self.shape,
            breadth: self.breadth,
        }
    }

    /// The top on a table, or None in the cup.
    pub fn round_top(&self) -> Option<RoundTop> {
        match self.setting {
            Setting::Table => Some(RoundTop::disc(&self.top(), self.tip_radius, self.friction)),
            Setting::Tippe => Some(RoundTop::tippe(
                self.mass,
                self.radius,
                self.low,
                self.ratio,
                self.friction,
                self.gravity,
            )),
            Setting::Cup => None,
        }
    }

    /// Let go as set; an asymmetric top has no steady precession to start at, so it starts at rest.
    pub fn motion(&self) -> Motion {
        let top = self.top();
        let launch = if top.symmetric() || self.launch == Launch::Set {
            self.launch
        } else {
            Launch::Rest
        };
        Motion::launched(
            top,
            self.spin_rpm * RPM,
            self.tilt.to_radians(),
            launch,
            self.precession,
        )
    }
}

// ----------------------------------------------------------------- vectors
type V3 = [f64; 3];

fn dot(a: &V3, b: &V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: &V3, b: &V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn add(a: &V3, b: &V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scaled(a: &V3, k: f64) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn three(row: &[f64; N_COLUMNS], at: usize) -> V3 {
    [row[at], row[at + 1], row[at + 2]]
}

// ----------------------------------------------------------------- the hand
/// A drag from the axis's end as the hand's push (N·m, in space, held `live_top::PUSH_TIME`): a force
/// PUSH_GAIN × mg × drag/reach at `at`, its moment about the tip (or about G, `about`, on a table).
pub fn push_torque(mass: f64, reach: f64, at: V3, drag: V3, about: Option<V3>) -> V3 {
    let arm = match about {
        Some(g) => [at[0] - g[0], at[1] - g[1], at[2] - g[2]],
        None => at,
    };
    scaled(&cross(&arm, &drag), PUSH_GAIN * mass * G_HAND / reach)
}

/// The hand on the rim (N·m about the axis): SPIN_RATE's worth, +1 `way` with the spin (up), −1 against it.
pub fn rim_torque(polar: f64, spin: f64, way: i32) -> f64 {
    way as f64 * if spin >= 0.0 { 1.0 } else { -1.0 } * polar * SPIN_RATE * RPM
}

// ----------------------------------------------------------------- the texts
/// The top's moments and gravity's moment, and the spin it sleeps above.
pub fn info(top: &Top) -> String {
    let moments = format!(
        "I₁ = {} kg·cm², I₃ = {} kg·cm²",
        number(top.transverse() * 1e4, 4),
        number(top.polar() * 1e4, 4)
    );
    let mut text = if top.weight_moment() > 0.0 {
        format!(
            "{moments}, mgl = {}. It sleeps above {} rpm.",
            fmt(top.weight_moment(), "N·m"),
            number(top.sleeping_spin() / RPM, 4)
        )
    } else {
        format!("{moments}; no gravity: a free top.")
    };
    if top.shape == Shape::Square {
        text += &format!(
            " A disk of radius s/√3 = {} mm would move the same.",
            number(top.radius * 1000.0 / 3f64.sqrt(), 4)
        );
    }
    text
}

pub fn table_info(table: &RoundTop) -> String {
    let place = if table.offset >= 0.0 {
        format!("{} mm above the round tip's center.", number(table.offset * 1000.0, 3))
    } else {
        format!(
            "{} mm below the ball's center: α = {}.",
            number(-table.offset * 1000.0, 3),
            number(table.alpha(), 3)
        )
    };
    format!(
        "I₁ = {} kg·cm² (about G), I₃ = {} kg·cm²; its center of mass {place}",
        number(table.central * 1e4, 4),
        number(table.polar * 1e4, 4)
    )
}

/// The precession it's let go with, and the steady rates at its tilt.
pub fn launch_info(motion: &Motion, launch: Launch) -> String {
    let top = &motion.top;
    let (slow, fast) = steady_precession(top, motion.spin, motion.tilt);
    if matches!(launch, Launch::Slow | Launch::Fast) && !(if launch == Launch::Slow { slow } else { fast }).is_finite()
    {
        let least = least_spin(top, motion.tilt) / RPM;
        return format!(
            "No such steady precession at this tilt under {} rpm: let go at rest instead.",
            number(least, 4)
        );
    }
    let rates: Vec<String> = [slow, fast]
        .iter()
        .filter(|r| r.is_finite())
        .map(|r| number(*r, 4))
        .collect();
    format!(
        "φ̇₀ = {} rad/s. Steady rates at this tilt: {}",
        number(motion.precession, 4),
        if rates.is_empty() {
            "none.".to_string()
        } else {
            format!("{} rad/s.", rates.join(", "))
        }
    )
}

/// What it's doing now: in the cup the turning points it has now and its precession since the last change; on a
/// table Jellett's λ and where it takes the top; then the energy's books.
pub fn readout(live: &LiveTop) -> String {
    let row = live.last();
    let (e3, l) = (three(row, AXIS), three(row, MOMENTUM));
    let mut parts = Vec::new();
    if live.on_table() {
        let table = live.table.expect("on a table");
        let j = row[col("jellett")];
        let least = table.least_tilt(j).to_degrees();
        parts.push(format!(
            "Jellett's λ = {} kg·cm³/s stays put while friction takes energy out, so it heads for E<sub>λ</sub>'s \
             least, at {}°.",
            number(j * 1e6, 3),
            number(least, 3)
        ));
        if !live.stopped().is_empty() {
            parts.push(format!(
                "<b>Stopped at {} s: {}.</b>",
                number(live.t(), 3),
                live.stopped()
            ));
        }
    } else {
        let top = live.motion.top;
        let (hi, lo) = potential_view(&top, l, e3, row[col("energy")]).turns;
        if hi.is_finite() && lo.is_finite() {
            parts.push(if lo - hi < 0.01 {
                format!("It holds at {}°.", number(hi, 4))
            } else {
                format!("It nods between {}° and {}°.", number(hi, 4), number(lo, 4))
            });
        }
        let from = live.since_change();
        let t: Vec<f64> = live.record.t.range(from..).copied().collect();
        let rate = if !t.is_empty() && t[t.len() - 1] - t[0] >= 1.0 {
            let axes: Vec<V3> = live.record.rows.range(from..).map(|r| three(r, AXIS)).collect();
            measured_precession(&t, &axes)
        } else {
            f64::NAN
        };
        if rate.is_finite() {
            parts.push(format!(
                "Since the last change it has precessed at {} rad/s on average.",
                number(rate, 3)
            ));
        }
    }
    if let Some(books) = live.energy_view()
        && live.t() > 0.0
    {
        parts.push(books.text);
    }
    parts.join(" ")
}

// ----------------------------------------------------------------- the path from above
#[derive(Clone, Debug, PartialEq)]
pub struct PathView {
    pub x: Vec<f64>, // the axis's tip from above (e₃'s x and y), or the contact's track (m)
    pub y: Vec<f64>,
    pub now: (f64, f64),
    pub track: bool, // on a table: the contact's track, not the axis
}

/// The path since the last change (the last PATH_SECONDS of it).
pub fn path_view(live: &LiveTop) -> PathView {
    let from = live.after(live.changed_at.max(live.t() - PATH_SECONDS) - 1e-12);
    let c = if live.on_table() { CONTACT } else { AXIS };
    let (mut x, mut y): (Vec<f64>, Vec<f64>) = live.record.rows.range(from..).map(|r| (r[c], r[c + 1])).unzip();
    if x.is_empty() {
        let r = live.last();
        (x, y) = (vec![r[c]], vec![r[c + 1]]);
    }
    let now = (x[x.len() - 1], y[y.len() - 1]);
    PathView {
        x,
        y,
        now,
        track: live.on_table(),
    }
}

// ----------------------------------------------------------------- the effective potential
#[derive(Clone, Debug, PartialEq)]
pub struct PotentialView {
    pub theta: Vec<f64>,   // degrees
    pub u: Vec<f64>,       // J: the effective potential (cup), or E_λ (table)
    pub level: f64,        // J: the energy it has for the tilt
    pub now: f64,          // degrees: the tilt now
    pub turns: (f64, f64), // degrees: where U meets the level either side of now; NaN: none
}

/// The cup's effective potential with the momenta the top has now, and the energy E′ = E − p_ψ²/2I₃ it moves in.
pub fn potential_view(top: &Top, l: V3, e3: V3, energy: f64) -> PotentialView {
    let (p_psi, p_phi) = (dot(&l, &e3), l[2]);
    let degrees: Vec<f64> = (0..359).map(|i| 0.5 + i as f64 * (179.0 / 358.0)).collect();
    let theta: Vec<f64> = degrees.iter().map(|d| d.to_radians()).collect();
    let u = effective_potential(top, p_psi, p_phi, &theta);
    let level = energy - p_psi * p_psi / (2.0 * top.polar());
    let now = e3[2].clamp(-1.0, 1.0).acos();
    let (lo, hi) = turning_points(top, p_psi, p_phi, level);
    PotentialView {
        theta: theta.iter().map(|t| t.to_degrees()).collect(),
        u,
        level,
        now: now.to_degrees(),
        turns: (lo.to_degrees(), hi.to_degrees()),
    }
}

/// On a table: E_λ(θ), the least energy Jellett's λ allows at each tilt, and the energy now.
pub fn table_potential_view(table: &RoundTop, jellett: f64, e3: V3, energy: f64) -> PotentialView {
    let hi = table.rim_tilt();
    let theta: Vec<f64> = (0..361).map(|i| hi * i as f64 / 360.0).collect();
    let u = theta.iter().map(|t| table.least_energy(jellett, *t)).collect();
    let now = e3[2].clamp(-1.0, 1.0).acos();
    PotentialView {
        theta: theta.iter().map(|t| t.to_degrees()).collect(),
        u,
        level: energy,
        now: now.to_degrees(),
        turns: (f64::NAN, f64::NAN),
    }
}

// ----------------------------------------------------------------- the precession, built by hand
/// The mean precession rate (rad/s) over the stretch: the slope of the axis's azimuth, unwrapped (NaN if the axis
/// stands too near upright to have one).
pub fn measured_precession(t: &[f64], e3: &[V3]) -> f64 {
    if t.len() < 2 || e3.iter().map(|e| e[0].hypot(e[1])).fold(f64::INFINITY, f64::min) < 1e-3 {
        return f64::NAN;
    }
    let phi = unwrap(&e3.iter().map(|e| e[1].atan2(e[0])).collect::<Vec<_>>());
    // a line's least-squares slope (np.polyfit(t − t₀, φ, 1)[0])
    let n = t.len() as f64;
    let x: Vec<f64> = t.iter().map(|v| v - t[0]).collect();
    let (mx, my) = (x.iter().sum::<f64>() / n, phi.iter().sum::<f64>() / n);
    let sxy: f64 = x.iter().zip(&phi).map(|(a, b)| (a - mx) * (b - my)).sum();
    let sxx: f64 = x.iter().map(|a| (a - mx).powi(2)).sum();
    sxy / sxx
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrecessionPoint {
    pub since: f64, // s: the stretch's start (its change's time): one point a stretch
    pub spin: f64,  // rpm: ω₃
    pub rate: f64,  // rad/s: the mean precession measured
    pub tilt: f64,  // degrees: the mean tilt
}

/// The points the reader has made: each stretch that has run DWELL s, its latest measure.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PrecessionLog {
    pub points: Vec<PrecessionPoint>,
}

impl PrecessionLog {
    pub fn clear(&mut self) {
        self.points.clear();
    }

    /// The stretch now as a point, once it has run DWELL s (it replaces the stretch's last measure).
    pub fn offer(&mut self, live: &LiveTop, polar: f64) -> Option<PrecessionPoint> {
        if live.on_table() || live.held() || live.t() - live.changed_at < DWELL {
            return None;
        }
        let from = live.since_change();
        let t: Vec<f64> = live.record.t.range(from..).copied().collect();
        if t.len() < 2 {
            return None;
        }
        let rows: Vec<&[f64; N_COLUMNS]> = live.record.rows.range(from..).collect();
        let e3: Vec<V3> = rows.iter().map(|r| three(r, AXIS)).collect();
        let rate = measured_precession(&t, &e3);
        if !rate.is_finite() {
            return None;
        }
        let n = rows.len() as f64;
        let spin = rows
            .iter()
            .map(|r| dot(&three(r, MOMENTUM), &three(r, AXIS)))
            .sum::<f64>()
            / n
            / polar
            / RPM;
        let tilt = (e3.iter().map(|e| e[2].clamp(-1.0, 1.0).acos()).sum::<f64>() / n).to_degrees();
        let point = PrecessionPoint {
            since: live.changed_at,
            spin,
            rate,
            tilt,
        };
        match self.points.last_mut() {
            Some(last) if last.since == point.since => *last = point,
            _ => self.points.push(point),
        }
        Some(point)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PrecessionView {
    pub spin: Vec<f64>, // rpm: the curves' axis
    pub slow: Vec<f64>, // rad/s: the slow steady rate at the tilt now (NaN where there is none)
    pub fast: Vec<f64>, // rad/s: the fast one
    pub points: Vec<PrecessionPoint>,
    pub tilt: f64, // degrees: the curves'
}

/// The steady rates against the spin at tilt `tilt_deg`, up to `most_rpm`, beside the reader's points.
pub fn precession_view(top: &Top, tilt_deg: f64, points: &[PrecessionPoint], most_rpm: f64) -> PrecessionView {
    let hi = most_rpm.max(10.0);
    let (a, b) = ((hi / 100.0).log10(), hi.log10());
    let spin: Vec<f64> = (0..200).map(|i| 10f64.powf(a + (b - a) * i as f64 / 199.0)).collect();
    let rates: Vec<(f64, f64)> = spin
        .iter()
        .map(|s| steady_precession(top, s * RPM, tilt_deg.to_radians()))
        .collect();
    PrecessionView {
        spin,
        slow: rates.iter().map(|r| r.0.abs()).collect(),
        fast: rates.iter().map(|r| r.1.abs()).collect(),
        points: points.to_vec(),
        tilt: tilt_deg,
    }
}

// ----------------------------------------------------------------- the free-body diagram
/// The vertical plane through the axis: its horizontal unit h (the way the axis leans) and n = ẑ × h.
fn plane(e3: &V3) -> (V3, V3) {
    let size = e3[0].hypot(e3[1]);
    let h = if size > 1e-9 {
        [e3[0] / size, e3[1] / size, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    (h, [-h[1], h[0], 0.0])
}

fn omega(top: &Top, l: &V3, e3: &V3) -> V3 {
    add(
        &scaled(l, 1.0 / top.transverse()),
        &scaled(e3, (1.0 / top.polar() - 1.0 / top.transverse()) * dot(l, e3)),
    )
}

/// The cup's push on the tip (N, in space): R = m a_G + mg ẑ, a_G = l(ω' × e₃ + ω × (ω × e₃)), ω' from L' = τ.
pub fn cup_reaction(top: &Top, l: V3, e3: V3, hand: V3) -> V3 {
    let (m, h, g) = (top.mass, top.height, top.gravity);
    let tau = add(&scaled(&[-e3[1], e3[0], 0.0], m * g * h), &hand);
    let w = omega(top, &l, &e3);
    let de3 = cross(&w, &e3);
    let c = 1.0 / top.polar() - 1.0 / top.transverse();
    let dw = add(
        &scaled(&tau, 1.0 / top.transverse()),
        &scaled(
            &add(
                &scaled(&e3, dot(&tau, &e3) + dot(&l, &de3)),
                &scaled(&de3, dot(&l, &e3)),
            ),
            c,
        ),
    );
    let a_g = scaled(&add(&cross(&dw, &e3), &cross(&w, &de3)), h);
    add(&scaled(&a_g, m), &[0.0, 0.0, m * g])
}

fn in_plane(v: &V3, h: &V3) -> (f64, f64) {
    (dot(v, h), v[2])
}

pub fn live_mass(live: &LiveTop) -> f64 {
    match (live.on_table(), live.table) {
        (true, Some(t)) => t.mass,
        _ => live.motion.top.mass,
    }
}

pub fn live_gravity(live: &LiveTop) -> f64 {
    match (live.on_table(), live.table) {
        (true, Some(t)) => t.gravity,
        _ => live.motion.top.gravity,
    }
}

/// The top cut free, seen side on: in the cup its weight and the cup's push R at the tip; on a table its weight, N
/// and friction F at the contact. Under them, out of the plane: gravity's moment about the tip (cup), the hand's
/// couple, and each force's part across the plane.
pub fn free_body(live: &LiveTop, scale: Option<&mut ArrowScale>, turn: Option<&mut ArrowScale>) -> FreeBody {
    let row = live.last();
    let (e3, l) = (three(row, AXIS), three(row, MOMENTUM));
    let (h, n) = plane(&e3);
    let t = live.t();
    let top = live.motion.top;
    let (pushing, push_left, axial) = match &live.sim {
        Sim::Cup(s) => (s.torque, s.push_left, s.axial),
        Sim::Table(s) => ([s.hand[0], s.hand[1], s.hand[2]], s.push_left, s.axial()),
    };
    let hand = add(&if push_left > 0.0 { pushing } else { [0.0; 3] }, &scaled(&e3, axial));
    let weight = [0.0, 0.0, -live_mass(live) * live_gravity(live)];
    let (outline, forces, net_v, mut aside): (Outline, Vec<Arrow>, V3, Vec<Arrow>) = if live.on_table() {
        let table = live.table.expect("on a table");
        let g = three(row, CENTRE);
        let p = [row[CONTACT], row[CONTACT + 1], 0.0];
        let c = add(&g, &scaled(&e3, -table.offset)); // the round tip's (or ball's) center
        let (normal, f) = (row[col("normal")], [row[col("fx")], row[col("fy")], 0.0]);
        let k = BODY / (2.0 * table.radius + table.offset.abs() + table.rim).max(1e-9);
        let place = |q: &V3| {
            let d = [q[0] - g[0], q[1] - g[1], q[2] - g[2]];
            (dot(&d, &h) * k, d[2] * k)
        };
        let g0 = place(&g);
        let (mut bars, mut lines) = (vec![], vec![]);
        if table.rim != 0.0 {
            let r = table.rim * k;
            let (ex, ez) = (dot(&e3, &h), e3[2]);
            bars.push([g0.0 - r * ez, g0.1 + r * ex, g0.0 + r * ez, g0.1 - r * ex]);
            let c0 = place(&c);
            lines.push([c0.0, c0.1, g0.0, g0.1]);
        }
        let c0 = place(&c);
        let outline = Outline {
            lines,
            bars,
            circles: vec![[c0.0, c0.1, table.radius * k]],
            role: "mass.0".into(),
            ..Outline::default()
        };
        let forces = vec![
            force("weight", "mg", in_plane(&weight, &h), place(&g), "energy.potential"),
            force("normal", "N", (0.0, normal), place(&p), "structure"),
            force("friction", "F", in_plane(&f, &h), place(&p), "energy.dissipated"),
        ];
        let net_v = add(&add(&weight, &[0.0, 0.0, normal]), &f);
        let aside = vec![arrow(
            "friction across",
            "F across",
            dot(&f, &n),
            "energy.dissipated",
            None,
        )];
        (outline, forces, net_v, aside)
    } else {
        let r_cup = cup_reaction(&top, l, e3, hand);
        let k = BODY / (top.height + top.corner());
        let g = scaled(&e3, top.height);
        let place = |q: &V3| {
            let d = [q[0] - 0.5 * g[0], q[1] - 0.5 * g[1], q[2] - 0.5 * g[2]];
            (dot(&d, &h) * k, d[2] * k)
        };
        let (g0, tip) = (place(&g), place(&[0.0; 3]));
        let r = top.corner() * k;
        let (ex, ez) = (dot(&e3, &h), e3[2]);
        let outline = Outline {
            lines: vec![[tip.0, tip.1, g0.0, g0.1]],
            bars: vec![[g0.0 - r * ez, g0.1 + r * ex, g0.0 + r * ez, g0.1 - r * ex]],
            pins: vec![tip],
            role: "mass.0".into(),
            ..Outline::default()
        };
        let forces = vec![
            force("weight", "mg", in_plane(&weight, &h), g0, "energy.potential"),
            force("pivot", "R", in_plane(&r_cup, &h), tip, "structure"),
        ];
        let net_v = add(&weight, &r_cup);
        let gravity_moment = dot(&cross(&g, &weight), &n);
        let mut moment = arrow_in(
            "gravity's moment",
            "mgl sin θ",
            gravity_moment,
            "energy.potential",
            "N·m",
        );
        moment.symbol = "τ".into();
        let aside = vec![
            moment,
            arrow("pivot across", "R across", dot(&r_cup, &n), "structure", None),
        ];
        (outline, forces, net_v, aside)
    };
    let size = dot(&hand, &hand).sqrt();
    aside.push(arrow_in("hand", "hand", size, "muted", "N·m"));
    let net = force(
        "net",
        "ma",
        in_plane(&net_v, &h),
        forces[0].at.unwrap_or((0.0, 0.0)),
        "strong",
    );
    let largest = forces
        .iter()
        .chain([&net])
        .map(|a| a.value)
        .fold(f64::NEG_INFINITY, f64::max);
    let s = match scale {
        Some(sc) => sc.update(t, largest),
        None => {
            if largest > 0.0 {
                1.0 / largest
            } else {
                0.0
            }
        }
    };
    let aside_largest = aside.iter().map(|a| a.value.abs()).fold(0.0, f64::max);
    let a_s = match turn {
        Some(sc) => sc.update(t, aside_largest),
        None => {
            if aside_largest > 0.0 {
                1.0 / aside_largest
            } else {
                0.0
            }
        }
    };
    FreeBody {
        arrows: forces,
        net,
        scale: s,
        aside,
        aside_scale: a_s,
        outline: Some(outline),
        turn: 0.0,
    }
}

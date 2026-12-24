//! What each panel of the Vibro-acoustics page shows, `view_models/acoustics.py`'s, which this mirrors: a pure
//! function each.
//!
//! - `panel_drawing(run)`: the panel from the room, its deflection, the shaker where it pushes.
//! - `slice_drawing(run, field, field_hz)`: a slice across its middle, out into the room: the panel's section moving,
//!   and the sound field that landed with the last point, Re(p e^{iθ}) at the drive's phase now.
//! - `free_body(run, scale, clock)`: the forces on the whole panel along its normal: the drive, the edges' hold, the
//!   damping, and the net, the panel's mass times its mean acceleration.
//! - `Envelope` and `trace(run, envelope)`: the velocity it's measured by as an amplitude a drive period.
//! - `readout(run)`: what's being measured, and what landed.
//! - `radiation_view(run)`, `transmission_view(run)`, `sea_view(run)`: the three tabs, the landed points against
//!   the theory's curves.
//!
//! Working on it: `tests/acoustics_views.rs` checks each against the Python's (`tests/golden/acoustics_views.json`).

use std::collections::VecDeque;
use std::f64::consts::PI;

use faer::c64;

use crate::acoustics_trials::{
    CURVE_POINTS, ENVELOPE_KEPT, ENVELOPE_SAMPLES, F_LOW, F_TOP, SHAKER_FORCE, TRACE_SETTLES, critical, landed_now,
};
use crate::continuum_bodies::Body;
use crate::free_body::{ArrowScale, FreeBody, arrow, fsum};
use crate::live_acoustics::{DriveKey, Kind, LiveAcoustics, PERIODS, Panel, Point};
use crate::plot::Curve as Line;
use crate::radiation::{self as rad, AIR, FIELD_LIMIT};
use crate::seismic::geomspace;
use crate::text::{fmt_with, number};

fn sig(x: f64) -> String {
    number(x, 3)
}

fn hz(f: f64) -> String {
    fmt_with(f, "Hz", 3, "k", "", false)
}

fn isclose(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs())
}

/// The tabs' frequencies: `CURVE_POINTS` from `F_LOW` to `F_TOP`, evenly in log.
pub fn curve_freqs() -> Vec<f64> {
    geomspace(F_LOW, F_TOP, CURVE_POINTS)
}

// ------------------------------------------------------------------ the panel drawn

#[derive(Clone, Debug, PartialEq)]
pub struct PanelDrawing {
    pub x: Vec<f64>, // m, along a
    pub y: Vec<f64>, // m, along b
    pub u: Vec<f64>, // the deflection (m), a row a y, flattened
    pub peak: f64,
    pub a: f64,
    pub b: f64,
    pub shaker: Option<(f64, f64)>, // where it pushes (m); None under sound
    pub kind: Kind,
}

pub fn panel_drawing(run: &LiveAcoustics) -> PanelDrawing {
    let u = run.shape();
    let peak = u.iter().map(|v| v.abs()).fold(0.0, f64::max);
    PanelDrawing {
        x: run.grid.x.clone(),
        y: run.grid.y.clone(),
        u,
        peak,
        a: run.plate.a,
        b: run.plate.b,
        shaker: (run.drive.kind == Kind::Shaker).then(|| run.drive_point()),
        kind: run.drive.kind,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SliceDrawing {
    pub x: Vec<f64>,              // m, along a (beyond each edge: the wall)
    pub z: Vec<f64>,              // m, out into the room
    pub p: Option<Vec<Vec<f64>>>, // Pa, a row a z: the last field that landed, at the drive's phase now
    pub peak: f64,                // the field's largest |p|
    pub section: Line,            // the panel's middle line (x, its deflection (m))
    pub section_peak: f64,
    pub a: f64,
    pub incoming: Option<f64>, // the sound's angle (rad) from behind, under sound
    pub caption: String,       // which point's sound it is
}

/// The slice, with `field` (the last landed point's, `run.slice(None)`, at `field_hz`) if it's in.
pub fn slice_drawing(run: &LiveAcoustics, field: Option<&[Vec<c64>]>, field_hz: f64) -> SliceDrawing {
    let (xs, zs) = run.slice_axes(if field_hz != 0.0 { field_hz } else { run.drive.freq_hz });
    let u = run.shape();
    let cols = run.grid.x.len();
    let half = 0.5 * run.plate.b;
    let row_i = (0..run.grid.y.len())
        .min_by(|i, j| (run.grid.y[*i] - half).abs().total_cmp(&(run.grid.y[*j] - half).abs()))
        .unwrap_or(0);
    let row = u[row_i * cols..(row_i + 1) * cols].to_vec();
    let theta = run.theta(run.t);
    let turn = c64::new(theta.cos(), theta.sin());
    let p = field.map(|f| f.iter().map(|r| r.iter().map(|z| (z * turn).re).collect()).collect());
    let peak = field.map_or(0.0, |f| f.iter().flatten().map(|z| z.norm()).fold(0.0, f64::max));
    let caption = match field {
        None => "The sound lands with the first point.".to_string(),
        Some(_) if run.landed && isclose(field_hz, run.drive.freq_hz, 1e-9) => format!("The sound at {}", hz(field_hz)),
        Some(_) => format!("The sound at {}, the last point's", hz(field_hz)),
    };
    SliceDrawing {
        x: xs,
        z: zs,
        p,
        peak,
        section: Line::new(run.grid.x.clone(), row),
        section_peak: u.iter().map(|v| v.abs()).fold(0.0, f64::max),
        a: run.plate.a,
        incoming: (run.drive.kind == Kind::Sound).then(|| run.drive.angle.to_radians()),
        caption,
    }
}

// ------------------------------------------------------------------ the forces on the panel

/// The forces on the whole panel along its normal (+ toward the room), each the modes' sum of its share,
/// g_n = ∫ρhφ_n dA times each mode's force: the drive's, the edges' (−ω_n²q_n), the damping's (−2ζω_n q̇_n); their
/// sum is M times the mean acceleration.
pub fn free_body(run: &LiveAcoustics, scale: Option<&mut ArrowScale>, clock: Option<f64>) -> FreeBody {
    let body = &run.body;
    let (q, qd) = body.coords(run.t);
    let mass = run.plate.surface_mass() * run.plate.a * run.plate.b;
    let g: Vec<f64> = run.mean_shapes().iter().map(|s| s * mass).collect();
    let f = &body.forcing;
    let theta = run.theta(run.t);
    let turn = c64::new(theta.cos(), theta.sin());
    let drive: f64 = match (&f.p, f.on()) {
        (Some(p), true) => p.iter().zip(&g).map(|(p, g)| (p * f.amplitude * turn).im * g).sum(),
        _ => 0.0,
    };
    let edges: f64 = (0..q.len())
        .map(|i| -(body.omega[i] * body.omega[i]) * q[i] * g[i])
        .sum();
    let damping: f64 = (0..q.len())
        .map(|i| -2.0 * body.zeta[i] * body.omega[i] * qd[i] * g[i])
        .sum();
    let sound = run.drive.kind == Kind::Sound;
    let arrows = vec![
        arrow(if sound { "sound" } else { "shaker" }, "F", drive, "force", None),
        arrow("edges", "R", edges, "energy.potential", None),
        arrow("damping", "C", damping, "energy.dissipated", None),
    ];
    let total = fsum(arrows.iter().map(|a| a.value));
    let net = arrow("net", "Mẅ", total, "strong", None);
    let largest = arrows.iter().chain([&net]).map(|a| a.value.abs()).fold(0.0, f64::max);
    let t = clock.unwrap_or(run.t);
    let scale = match scale {
        Some(s) => s.update(t, largest),
        None if largest > 0.0 => 1.0 / largest,
        None => 0.0,
    };
    FreeBody {
        arrows,
        net,
        scale,
        ..FreeBody::default()
    }
}

// ------------------------------------------------------------------ the trace and the readout

/// The probe's velocity amplitude a drive period, sampled as the run goes (the trace's).
#[derive(Clone, Debug, Default)]
pub struct Envelope {
    pub t: VecDeque<f64>,
    pub v: VecDeque<f64>,
}

impl Envelope {
    /// The largest |v| over the last drive period, now (nothing while the drive's off, or at t = 0).
    pub fn sample(&mut self, run: &LiveAcoustics) {
        if !run.drive.on() || run.t <= 0.0 || self.t.back().is_some_and(|last| run.t <= *last) {
            return;
        }
        let period = 1.0 / run.drive.freq_hz;
        let times: Vec<f64> = (0..ENVELOPE_SAMPLES)
            .map(|i| run.t - period * i as f64 / ENVELOPE_SAMPLES as f64)
            .filter(|t| *t >= 0.0)
            .collect();
        let (_, qd) = run.body.coords_many(&times);
        let w = run.probe_weights();
        let top = qd
            .iter()
            .map(|row| row.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>().abs())
            .fold(0.0, f64::max);
        if self.t.len() == ENVELOPE_KEPT {
            self.t.pop_front();
            self.v.pop_front();
        }
        self.t.push_back(run.t);
        self.v.push_back(top);
    }

    pub fn clear(&mut self) {
        self.t.clear();
        self.v.clear();
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TraceView {
    pub amplitude: Line, // mm/s against the run's (simulated) seconds
    pub span: (f64, f64),
    pub marks: Vec<f64>,
    pub settled_at: Option<f64>, // where the latest change may land a point
}

pub fn trace(run: &LiveAcoustics, envelope: &Envelope) -> TraceView {
    let settle = run.settle_time();
    let shown = if settle.is_finite() {
        TRACE_SETTLES * settle
    } else {
        1.0
    };
    let end = run.t.max(shown);
    let span = (end - shown, end);
    let (mut t, mut v) = (Vec::new(), Vec::new());
    for (ti, vi) in envelope.t.iter().zip(&envelope.v) {
        if *ti >= span.0 {
            t.push(*ti);
            v.push(1e3 * vi);
        }
    }
    TraceView {
        amplitude: Line::new(t, v),
        span,
        marks: run
            .edits
            .iter()
            .copied()
            .filter(|e| span.0 <= *e && *e <= span.1)
            .collect(),
        settled_at: settle.is_finite().then_some(run.changed_at + settle),
    }
}

/// What's being measured, and what landed.
pub fn readout(run: &LiveAcoustics) -> String {
    let d = &run.drive;
    let f = hz(d.freq_hz);
    let Some(p) = landed_now(run) else {
        let settle = run.settle_time();
        let share = if run.t > 0.0 {
            ((run.t - run.changed_at) / settle).min(1.0)
        } else {
            0.0
        };
        let periods = settle * d.freq_hz;
        return format!(
            "Settling at {f}: a point lands once the start-up has died away and two windows of {} periods agree (at \
             least {} periods, {} % there).",
            PERIODS as i64,
            sig(periods),
            number(100.0 * share, 2)
        );
    };
    let mut text = format!(
        "Landed at {f}: the panel's RMS velocity {}, its sound power {} dB re 1 pW, σ = {}, η<sub>rad</sub> = {} (η = \
         {}).",
        fmt_with(p.v2.sqrt(), "m/s", 3, "k", "µ", false),
        sig(p.level()),
        sig(p.sigma),
        sig(p.eta_rad),
        sig(run.panel.loss)
    );
    if d.kind == Kind::Sound {
        let mass = rad::mass_law(&run.plate, d.freq_hz, &AIR);
        text += &format!(
            " TL = {} dB; the mass law's (normal incidence) {} dB.",
            sig(p.tl),
            sig(mass)
        );
    }
    text
}

// ------------------------------------------------------------------ the curves (a panel's)

/// Maidanik's σ and the infinite plate's free wave (NaN up to f_c), at `curve_freqs`.
pub fn radiation_curves(p: &Panel) -> (Vec<f64>, Vec<f64>) {
    let plate = p.plate();
    let fc = rad::critical_frequency(&plate, &AIR);
    let freqs = curve_freqs();
    (
        freqs.iter().map(|f| rad::maidanik(&plate, *f, &AIR)).collect(),
        freqs
            .iter()
            .map(|f| {
                if *f > fc {
                    rad::wave_efficiency(*f, fc)
                } else {
                    f64::NAN
                }
            })
            .collect(),
    )
}

/// The mass law, the infinite panel at `angle` (degrees) and field incidence, at `curve_freqs`.
pub fn transmission_curves(p: &Panel, angle: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let plate = p.plate();
    let freqs = curve_freqs();
    let th = angle.to_radians();
    (
        freqs.iter().map(|f| rad::mass_law(&plate, *f, &AIR)).collect(),
        freqs
            .iter()
            .map(|f| -10.0 * rad::oblique_transmission(&plate, p.loss, *f, th, &AIR).log10())
            .collect(),
        freqs
            .iter()
            .map(|f| rad::transmission_loss(&plate, p.loss, *f, &AIR, FIELD_LIMIT))
            .collect(),
    )
}

/// ρcσ/ωm″, the infinite plate's input power, and SEA's sound out P∞ η_rad/(η + η_rad), at `curve_freqs`.
pub fn sea_curves(p: &Panel) -> (Vec<f64>, f64, Vec<f64>) {
    let plate = p.plate();
    let eta_rad: Vec<f64> = curve_freqs()
        .iter()
        .map(|f| rad::radiation_loss_factor(&plate, *f, &AIR))
        .collect();
    let p_inf = SHAKER_FORCE * SHAKER_FORCE / (16.0 * (plate.rigidity() * plate.surface_mass()).sqrt());
    let w = eta_rad.iter().map(|e| p_inf * e / (p.loss + e)).collect();
    (eta_rad, p_inf, w)
}

fn kind(p: &Point) -> Kind {
    match p.key.drive {
        DriveKey::Shaker(..) => Kind::Shaker,
        DriveKey::Sound(..) => Kind::Sound,
    }
}

fn points(points: &[&Point], value: impl Fn(&Point) -> f64) -> Line {
    Line::new(
        points.iter().map(|p| p.freq_hz).collect(),
        points.iter().map(|p| value(p)).collect(),
    )
}

/// `np.interp`: linear between the knots, held at the ends.
fn interp(at: f64, x: &[f64], y: &[f64]) -> f64 {
    if at <= x[0] {
        return y[0];
    }
    if at >= x[x.len() - 1] {
        return y[y.len() - 1];
    }
    let i = x.partition_point(|v| *v <= at) - 1;
    y[i] + (y[i + 1] - y[i]) * (at - x[i]) / (x[i + 1] - x[i])
}

// ------------------------------------------------------------------ the Radiation tab

#[derive(Clone, Debug, PartialEq)]
pub struct RadiationView {
    pub current: Line, // σ landed under what's set now
    pub earlier: Line, // under anything else
    pub maidanik: Line,
    pub infinite: Line, // the infinite plate's free wave, above f_c
    pub fc: f64,
    pub drive: f64,      // Hz
    pub k_bending: Line, // rad/m against Hz
    pub k_sound: Line,
    pub note: String,
}

pub fn radiation_view(run: &LiveAcoustics) -> RadiationView {
    let (maid, wave) = radiation_curves(&run.panel);
    let fc = critical(run);
    let key = run.key();
    let f = run.drive.freq_hz;
    let told = match landed_now(run) {
        Some(p) => format!(
            "At {} σ = {}, Maidanik's band average {}: {}",
            hz(f),
            sig(p.sigma),
            sig(rad::maidanik(&run.plate, f, &AIR)),
            if f < fc {
                "below f<sub>c</sub> only the panel's edges and corners radiate, and a single frequency's σ scatters \
                 about the average."
            } else {
                "above f<sub>c</sub> the bending waves outrun sound and the whole panel radiates."
            }
        ),
        None => "Each frequency's σ lands as its point does.".into(),
    };
    let freqs = curve_freqs();
    RadiationView {
        current: points(&run.recorder.current(&key), |q| q.sigma),
        earlier: points(&run.recorder.earlier(&key), |q| q.sigma),
        maidanik: Line::new(freqs.clone(), maid),
        infinite: Line::new(freqs.clone(), wave),
        fc,
        drive: f,
        k_bending: Line::new(
            freqs.clone(),
            freqs.iter().map(|f| rad::bending_wavenumber(&run.plate, *f)).collect(),
        ),
        k_sound: Line::new(freqs.clone(), freqs.iter().map(|f| 2.0 * PI * f / AIR.c).collect()),
        note: format!(
            "f<sub>c</sub> = {}, where the bending waves travel at the speed of sound. {told}",
            hz(fc)
        ),
    }
}

// ------------------------------------------------------------------ the Transmission tab

#[derive(Clone, Debug, PartialEq)]
pub struct TransmissionView {
    pub current: Line,            // TL landed under sound at this angle, on this panel
    pub earlier: Line,            // under sound at other angles or on other panels
    pub mass_law: Line,           // normal incidence
    pub infinite: Line,           // the infinite panel at this angle
    pub field: Line,              // field incidence, to 78°
    pub coincidence: Option<f64>, // Hz: f_c/sin²θ, the angle's, when on the axis
    pub drive: f64,
    pub note: String,
}

pub fn transmission_view(run: &LiveAcoustics) -> TransmissionView {
    let s = &run.drive;
    let (mass, oblique, field) = transmission_curves(&run.panel, s.angle);
    let key = run.key();
    let sound: Vec<&Point> = run.recorder.points.iter().filter(|p| kind(p) == Kind::Sound).collect();
    let now: Vec<&Point> = if s.kind == Kind::Sound {
        sound.iter().copied().filter(|p| p.key == key).collect()
    } else {
        Vec::new()
    };
    let earlier: Vec<&Point> = sound.iter().copied().filter(|p| !now.contains(p)).collect();
    let fc = critical(run);
    let hit = (s.angle > 0.0).then(|| fc / s.angle.to_radians().sin().powi(2));
    let freqs = curve_freqs();
    let mut note = if s.kind != Kind::Sound {
        "Drive the panel with sound for its transmission loss: the shaker's points aren't on this tab.".to_string()
    } else if let Some(p) = landed_now(run) {
        let m = rad::mass_law(&run.plate, s.freq_hz, &AIR);
        let logs: Vec<f64> = freqs.iter().map(|f| f.ln()).collect();
        let inf = interp(s.freq_hz.ln(), &logs, &oblique);
        format!(
            "At {} and {}° the panel lets through 1 part in {}: TL = {} dB, against the mass law's {} dB and the \
             infinite panel's {} dB at this angle.",
            hz(s.freq_hz),
            sig(s.angle),
            sig(10f64.powf(p.tl / 10.0)),
            sig(p.tl),
            sig(m),
            sig(inf)
        )
    } else {
        "Each frequency's transmission loss lands as its point does.".to_string()
    };
    let shown = hit.filter(|h| *h < F_TOP);
    if let Some(h) = shown {
        note += &format!(
            " At {}° the sound's trace matches the bending wave at f<sub>c</sub>/sin²θ = {}.",
            sig(s.angle),
            hz(h)
        );
    }
    TransmissionView {
        current: points(&now, |q| q.tl),
        earlier: points(&earlier, |q| q.tl),
        mass_law: Line::new(freqs.clone(), mass),
        infinite: Line::new(freqs.clone(), oblique),
        field: Line::new(freqs, field),
        coincidence: shown,
        drive: s.freq_hz,
        note,
    }
}

// ------------------------------------------------------------------ the SEA tab

#[derive(Clone, Debug, PartialEq)]
pub struct SeaView {
    pub eta_current: Line, // η_rad landed under what's set now
    pub eta_earlier: Line,
    pub eta_rad: Line,      // ρcσ/ωm″, Maidanik's σ
    pub eta: f64,           // the panel's own loss factor
    pub power_in: Line,     // the shaker's, landed (W), what's set now
    pub radiated: Line,     // the sound out (W), the same points
    pub p_infinite: f64,    // the infinite plate's input power, the band average
    pub radiated_sea: Line, // SEA's: P∞ η_rad/(η + η_rad)
    pub note: String,
}

pub fn sea_view(run: &LiveAcoustics) -> SeaView {
    let (eta_rad, p_inf, w_sea) = sea_curves(&run.panel);
    let key = run.key();
    let now = run.recorder.current(&key);
    let shaker: Vec<&Point> = now.iter().copied().filter(|p| kind(p) == Kind::Shaker).collect();
    let note = match landed_now(run) {
        Some(p) => {
            let mut note = format!(
                "At {} the panel loses {} of its energy a radian to sound, a {}th of what its damping takes (η = {}): \
                 the sound is a small leak.",
                hz(p.freq_hz),
                sig(p.eta_rad),
                sig(run.panel.loss / p.eta_rad),
                sig(run.panel.loss)
            );
            if p.power_in > 0.0 {
                note += &format!(
                    " The shaker puts in {}, the infinite plate's {} on average over a band; {} % of it comes out as \
                     sound.",
                    fmt_with(p.power_in, "W", 3, "k", "n", false),
                    fmt_with(p_inf, "W", 3, "k", "n", false),
                    number(100.0 * p.radiated / p.power_in, 2)
                );
            }
            note
        }
        None => "Each frequency's loss factors and powers land as its point does.".into(),
    };
    let freqs = curve_freqs();
    SeaView {
        eta_current: points(&now, |q| q.eta_rad),
        eta_earlier: points(&run.recorder.earlier(&key), |q| q.eta_rad),
        eta_rad: Line::new(freqs.clone(), eta_rad),
        eta: run.panel.loss,
        power_in: points(&shaker, |q| q.power_in),
        radiated: points(&shaker, |q| q.radiated),
        p_infinite: p_inf,
        radiated_sea: Line::new(freqs, w_sea),
        note,
    }
}

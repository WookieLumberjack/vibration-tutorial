//! What the Rotor measurements page shows, `view_models/rotor_measurements.py`: one function per panel, worked out
//! from the state (`rotor_measurements_trials::MeasureState`) and the live run (`live_measurement::LiveMeasurement`).
//!
//! - `compatibility_text`: whether the rotor can be measured here, and why not, in words.
//! - `end_view`: the bearing shown, seen end on: the orbit its two probes draw (their readings solved for x and y,
//!   runout and noise and all), the probes at their angles, the keyphasor mark turning, the heavy spot and the bow.
//! - `waves`: the bearing's raw signals against time, each keyphasor pulse ticked.
//! - `bode`, `polar`: each checked sensor's 1X vectors against the speed, both legs, beside the steady curve.
//! - `band`: the fit's band, as set or round the run's peaks.
//! - `fit_from` (`fit_view` on the run's copied `FitData`, for a worker thread): the fit on the chosen leg(s)
//!   (`rotor_fits`, or the swept fit `rotor_swept_fit`, its progress reported as `Progress`), its curve, what a
//!   single-sensor method read (`Mark`, `MethodView`), the stabilization diagram and its pole table, a row against
//!   the exact critical for each leg and their mean; `keep` and `setup_text` for kept fits.
//! - `mac_view`: the measured vectors' MAC with each exact whirl mode against the speed, each found shape's, the
//!   modes' AutoMAC; `keep_mac`.
//! - `readout`: the run in words.
//!
//! Working on it: each item mirrors its Python; `tests/rotor_measurements_views.rs` holds them to
//! `tests/golden/rotor_measurements_views.json` (the opening and every trial, run on the app's own draws).

use faer::c64;

use crate::identification::{MATCH_FREQ, Stability};
use crate::live_measurement::{LiveMeasurement, Stage};
use crate::rotor_builder::{Rotor, TWO_PI, assemble};
use crate::rotor_builder_sweep::Critical;
use crate::rotor_fits::{self as rf, ExactGrid, Found, Method, Prepared, SpeedFit, Weight};
use crate::rotor_measurements::{self as rm, Compatibility, Kind, Sensor};
use crate::rotor_measurements_trials::{Layout, Legs, MeasureState, System, Tracking};
use crate::rotor_sweep::lag_degrees;
use crate::rotor_swept_fit::{self as sf, Forcing, Step, Stopped, SweptFit, SweptLeg};
use crate::text::number;

/// The steady curve's speeds.
pub const EXACT_POINTS: usize = 400;
/// The share of a curve's largest amplitude below which its lag isn't drawn.
pub const LAG_FLOOR: f64 = 0.1;
/// Revolutions the end view's orbit trails over.
pub const ORBIT_TURNS: f64 = 3.0;
/// The fit's automatic band: this share below the lowest measured peak and above the highest.
pub const BAND: f64 = 0.12;
/// The keyphasor's pickup (degrees from top, + right): the mark passes it at φ = 0, on +x.
pub const KEYPHASOR: f64 = 90.0;
/// The forward 1X's radius, at least this share of the orbit's reach, for the high spot to show.
pub const HIGH_CLEAR: f64 = 0.5;
/// Degrees: `lag_cut`'s bins.
pub const LAG_BIN: usize = 10;
/// Degrees between the polar rim's lag labels.
pub const POLAR_TICK: usize = 30;
/// About this many rings of amplitude.
pub const POLAR_RINGS: f64 = 4.0;

/// NumPy's `linspace`.
fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![a];
    }
    let step = (b - a) / (n - 1) as f64;
    let mut out: Vec<f64> = (0..n).map(|k| k as f64 * step + a).collect();
    if let Some(last) = out.last_mut() {
        *last = b;
    }
    out
}

/// Why the rotor can't be measured here, and what to do; or what the run will pass through.
pub fn compatibility_text(c: &Compatibility) -> String {
    if c.ok() {
        let crit: Vec<String> = c.criticals.iter().map(|x| number(x.rpm, 4)).collect();
        let speeds = if c.criticals.len() > 1 {
            "critical speeds"
        } else {
            "critical speed"
        };
        return format!(
            "Up to {} rpm and back, through its {speeds} at {} rpm, from slow roll at {} rpm.",
            number(c.top, 4),
            crit.join(", "),
            number(c.slow_roll, 3)
        );
    }
    let why = if let Some(e) = &c.error {
        e.clone()
    } else if !c.bearings {
        "It has no bearing, and the probes sit at the bearings.".to_string()
    } else if let Some(onset) = c.onset {
        format!(
            "It turns unstable at {} rpm: a whirl would grow by itself and swamp the 1X.",
            number(onset, 4)
        )
    } else {
        format!(
            "It has no critical speed below {} rpm for a run to pass through.",
            number(c.top, 4)
        )
    };
    format!(
        "This rotor can't be measured here. {why} Change it on the Rotor builder, or pick a Thing to try, which loads \
         one that can."
    )
}

/// The sensor last checked or clicked, within the rotor's.
pub fn picked(run: &LiveMeasurement, state: &MeasureState) -> usize {
    state.sensor.min(run.sensors.len().saturating_sub(1))
}

/// The checked sensors the rotor has, in order (never none: the one last picked, if none is).
pub fn checked(run: &LiveMeasurement, state: &MeasureState) -> Vec<usize> {
    let mut out: Vec<usize> = state
        .checked
        .iter()
        .copied()
        .filter(|k| *k < run.sensors.len())
        .collect();
    out.sort_unstable();
    out.dedup();
    if out.is_empty() {
        out.push(picked(run, state));
    }
    out
}

/// Sensor k's color, the same on every plot: each sensor its own (eight, then round again).
pub fn sensor_role(k: usize) -> String {
    format!("mass.{}", k % 8)
}

/// The bearing shown: the picked sensor's.
pub fn shown_bearing(run: &LiveMeasurement, state: &MeasureState) -> usize {
    run.sensors[picked(run, state)].bearing
}

/// The sensors at a bearing: its two probes, then its pedestal's H and V if it has one.
pub fn bearing_sensors(run: &LiveMeasurement, bearing: usize) -> Vec<usize> {
    (0..run.sensors.len())
        .filter(|k| run.sensors[*k].bearing == bearing)
        .collect()
}

/// A sensor's 1X unit and its scale from SI: µm, or mm/s for a velocity left as measured.
pub fn unit(sensor: &Sensor, integrate: bool) -> (&'static str, f64) {
    if sensor.kind == Kind::Velocity && !integrate {
        ("mm/s", 1e3)
    } else {
        ("µm", 1e6)
    }
}

// ------------------------------------------------------------------ the body

#[derive(Clone, Debug, PartialEq)]
pub struct EndView {
    /// Each probe's angle (degrees from top, + right).
    pub probes: Vec<f64>,
    pub labels: Vec<String>,
    /// µm: the shaft's center relative to the housing, as the probes read it.
    pub orbit: Vec<[f64; 2]>,
    /// µm: the view's half-width.
    pub reach: f64,
    /// rad: the keyphasor mark's angle now (from +x, counterclockwise).
    pub mark: f64,
    /// rad: the heavy spot's angle now (None: no unbalance).
    pub heavy: Option<f64>,
    /// rad: the bow's high side now (None: no bow).
    pub bow: Option<f64>,
    pub pedestal: bool,
    /// Which bearing, seen from where.
    pub title: String,
    /// rad: the high spot's angle now, from the orbit's forward 1X (None: lost in noise).
    pub high: Option<f64>,
}

/// The raw samples' window over the last `seconds` (`SampleBuffer.window`): the rows from.
fn window(run: &LiveMeasurement, seconds: f64) -> usize {
    run.raw.window_start(seconds)
}

/// The bearing end on: the orbit from its two probes over the last revolutions, solved for x and y; at time `at` if
/// given (paused, scrubbing back over the last `span` s of the record).
pub fn end_view(run: &LiveMeasurement, bearing: usize, at: Option<f64>, span: f64) -> EndView {
    let ks: Vec<usize> = bearing_sensors(run, bearing)
        .into_iter()
        .filter(|k| run.sensors[*k].kind == Kind::Probe)
        .collect();
    let probes: Vec<f64> = ks.iter().map(|k| run.sensors[*k].angle).collect();
    let mut turn = TWO_PI / run.live.omega.max(1e-6);
    let mut phase = run.live.phase;
    let raw = &run.raw;
    let rows: Vec<usize> = match at {
        None => (window(run, ORBIT_TURNS * turn)..raw.len()).collect(),
        Some(at) => {
            let from = window(run, span + ORBIT_TURNS * turn);
            let kept: Vec<usize> = (from..raw.len()).filter(|i| raw.t[*i] <= at + 1e-9).collect();
            if let Some(&last) = kept.last() {
                let row = raw.row(last);
                phase = row[1];
                turn = TWO_PI / (row[0] * TWO_PI / 60.0).max(1e-6);
                let end = raw.t[last];
                kept.into_iter()
                    .filter(|i| raw.t[*i] >= end - ORBIT_TURNS * turn)
                    .collect()
            } else {
                kept
            }
        }
    };
    let mut orbit = Vec::new();
    let mut high = None;
    if !rows.is_empty() && ks.len() == 2 {
        let (a, b) = (run.sensors[ks[0]].direction(), run.sensors[ks[1]].direction());
        let det = a.0 * b.1 - a.1 * b.0;
        if det.abs() > 1e-6 {
            // n [x, y] = the readings, n's rows each probe's (nx, ny)
            for i in &rows {
                let row = raw.row(*i);
                let (ra, rb) = (row[2 + ks[0]], row[2 + ks[1]]);
                let x = (ra * b.1 - a.1 * rb) / det;
                let y = (a.0 * rb - ra * b.0) / det;
                orbit.push([x * 1e6, y * 1e6]);
            }
            // the orbit's forward 1X, A: x + iy = A e^{iφ} + B e^{-iφ} + noise, so the mean of (x + iy) e^{-iφ}
            // over whole turns is A; the high spot now is where it points, arg A + φ
            let sum: c64 = rows
                .iter()
                .zip(&orbit)
                .map(|(i, p)| c64::new(p[0], p[1]) * c64::from_polar(1.0, -raw.row(*i)[1]))
                .sum();
            let forward = sum / rows.len() as f64;
            let radius = orbit.iter().fold(0.0_f64, |m, p| m.max(p[0].hypot(p[1])));
            if radius > 0.0 && forward.norm() >= HIGH_CLEAR * radius {
                high = Some((forward.arg() + phase).rem_euclid(TWO_PI));
            }
        }
    }
    let biggest = orbit.iter().fold(0.0_f64, |m, p| m.max(p[0].abs()).max(p[1].abs()));
    let reach = biggest.max(1.0) * 1.25;
    let rotor = &run.live.rotor;
    let u = rm::heavy_spot(rotor);
    let unbalanced = rotor.discs.iter().any(|d| d.unbalance != 0.0);
    EndView {
        labels: probes.iter().map(|a| rm::angle_label(*a)).collect(),
        probes,
        orbit,
        reach,
        mark: phase.rem_euclid(TWO_PI),
        heavy: unbalanced.then(|| (phase + u).rem_euclid(TWO_PI)),
        bow: (run.setup.bow.size != 0.0).then(|| (phase + u + run.setup.bow.angle).rem_euclid(TWO_PI)),
        pedestal: rotor.pedestal_dof(bearing).is_some(),
        title: format!("Bearing {}, seen from the far end", bearing + 1),
        high,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Trace {
    pub label: String,
    /// The theme's color role.
    pub role: String,
    pub unit: &'static str,
    pub values: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Waves {
    pub t: Vec<f64>,
    pub traces: Vec<Trace>,
    /// The keyphasor's pulses (s).
    pub ticks: Vec<f64>,
}

/// The time trace's axis: its signal and units, both when probes (µm) and pedestals (mm/s) share it.
pub fn waves_unit(w: &Waves) -> String {
    let mut units: Vec<&str> = Vec::new();
    for t in &w.traces {
        if !units.contains(&t.unit) {
            units.push(t.unit);
        }
    }
    if units.len() == 1 {
        return format!("Signal ({})", units[0]);
    }
    if units.len() == 2 && units.contains(&"µm") && units.contains(&"mm/s") {
        "Probes (µm), pedestals (mm/s)".to_string()
    } else {
        format!("Signal ({})", units.join(", "))
    }
}

/// The bearing's raw signals over the last `seconds`: probes in µm, a pedestal's velocity in mm/s.
pub fn waves(run: &LiveMeasurement, bearing: usize, seconds: f64) -> Waves {
    let raw = &run.raw;
    let from = window(run, seconds);
    let t: Vec<f64> = raw.t[from..].to_vec();
    let traces = bearing_sensors(run, bearing)
        .into_iter()
        .map(|k| {
            let s = &run.sensors[k];
            let (u, scale) = unit(s, false);
            Trace {
                label: s.label(),
                role: sensor_role(k),
                unit: u,
                values: (from..raw.len()).map(|i| raw.row(i)[2 + k] * scale).collect(),
            }
        })
        .collect();
    let mut ticks = Vec::new();
    if t.len() > 1 {
        let turns: Vec<f64> = (from..raw.len()).map(|i| (raw.row(i)[1] / TWO_PI).floor()).collect();
        for j in 1..t.len() {
            if turns[j] > turns[j - 1] {
                ticks.push(t[j]);
            }
        }
    }
    Waves { t, traces, ticks }
}

// ------------------------------------------------------------------ the vectors

pub fn legs(state: &MeasureState) -> &'static [Stage] {
    match state.legs {
        Legs::Both => &[Stage::Up, Stage::Down],
        Legs::Up => &[Stage::Up],
        Legs::Down => &[Stage::Down],
    }
}

/// (rpm, vectors [speed][sensor]) of a leg by the tracker chosen, as measured: none yet, empty.
pub fn arrays(run: &LiveMeasurement, state: &MeasureState, stage: Stage) -> (Vec<f64>, Vec<Vec<c64>>) {
    match run.leg(stage) {
        Some(leg) => {
            let (rpm, v) = leg.arrays(state.tracking == Tracking::Band);
            (rpm.to_vec(), v.to_vec())
        }
        None => (vec![], vec![]),
    }
}

/// (rpm, vectors [speed][sensor]) of a leg by the tracker chosen, compensated if asked (as measured, not
/// integrated).
pub fn measured(run: &LiveMeasurement, state: &MeasureState, stage: Stage) -> (Vec<f64>, Vec<Vec<c64>>) {
    let (rpm, v) = arrays(run, state, stage);
    if state.compensate && !v.is_empty() {
        let slow = run.slow_roll();
        return (rpm, rm::compensate(&v, &slow));
    }
    (rpm, v)
}

/// A sensor's vectors as shown: a velocity integrated if asked, in the unit's scale.
fn shown(v: &[Vec<c64>], rpm: &[f64], sensor: &Sensor, k: usize, integrate: bool) -> Vec<c64> {
    let column: Vec<Vec<c64>> = v.iter().map(|row| vec![row[k]]).collect();
    let column = if sensor.kind == Kind::Velocity && integrate {
        rm::integrate(&column, rpm)
    } else {
        column
    };
    let scale = unit(sensor, integrate).1;
    column.iter().map(|x| x[0] * scale).collect()
}

/// The steady 1X vectors from slow roll to the top speed: the curve a slow enough run follows (rpm, [speed][sensor]),
/// worked out once a run (a Campbell sweep and a solve a speed: far too slow for a frame, #911).
pub fn exact(run: &LiveMeasurement) -> &(Vec<f64>, Vec<Vec<c64>>) {
    run.steady.get_or_init(|| {
        let rotor = &run.live.rotor;
        let (top, slow) = (run.top, run.slow);
        let mut rpm = linspace(slow, top, EXACT_POINTS);
        for c in &run.compatibility().criticals {
            rpm.extend(linspace(0.9 * c.rpm, 1.1 * c.rpm, EXACT_POINTS / 2));
        }
        let mut rpm: Vec<f64> = rpm.into_iter().map(|x| x.clamp(slow, top)).collect();
        rpm.sort_by(f64::total_cmp);
        rpm.dedup();
        let sensors = rm::sensors(rotor, &run.setup.angles, run.setup.distance);
        let assembly = assemble(rotor).expect("a rotor the run was made from");
        let v = rm::steady_vectors(&assembly, &sensors, &rpm, run.setup.bow, run.setup.push);
        (rpm, v)
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    pub label: String,
    pub role: String,
    /// The coast-down's, or the steady curve's (dotted).
    pub dashed: bool,
    pub rpm: Vec<f64>,
    /// Complex, in the view's unit (a polar's: each point x + iy).
    pub values: Vec<c64>,
    pub steady: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BodeView {
    pub curves: Vec<Curve>,
    /// The probes'; a velocity left as measured is in mm/s.
    pub unit: &'static str,
    pub note: String,
}

/// A stage's label as a curve names it: "run-up", "coast-down".
fn leg_word(stage: Stage) -> String {
    stage.label().to_lowercase()
}

/// Each checked sensor's steady curve, then its legs' as shown, `place`d (Bode: as they are; polar: `on_polar`).
fn curves(
    run: &LiveMeasurement,
    state: &MeasureState,
    exact: &(Vec<f64>, Vec<Vec<c64>>),
    place: impl Fn(Vec<c64>, &Sensor) -> Vec<c64>,
) -> Vec<Curve> {
    let (er, ev) = exact;
    let mut out = Vec::new();
    for k in checked(run, state) {
        let s = &run.sensors[k];
        let role = sensor_role(k);
        out.push(Curve {
            label: format!("{} steady", s.label()),
            role: role.clone(),
            dashed: false,
            rpm: er.clone(),
            values: place(shown(ev, er, s, k, state.integrate), s),
            steady: true,
        });
        for stage in legs(state) {
            let (rpm, v) = measured(run, state, *stage);
            if !rpm.is_empty() {
                let values = place(shown(&v, &rpm, s, k, state.integrate), s);
                out.push(Curve {
                    label: format!("{} {}", s.label(), leg_word(*stage)),
                    role: role.clone(),
                    dashed: *stage == Stage::Down,
                    rpm,
                    values,
                    steady: false,
                });
            }
        }
    }
    out
}

/// The checked sensors' 1X amplitude and lag against the speed, each leg, beside the steady curve.
pub fn bode(run: &LiveMeasurement, state: &MeasureState) -> BodeView {
    let ex = exact(run);
    let curves = curves(run, state, ex, |v, _| v);
    let revolutions: usize = run
        .legs
        .iter()
        .filter(|g| matches!(g.stage, Stage::Up | Stage::Down))
        .map(|g| g.dft.len())
        .sum();
    let mut note = format!(
        "Measured: {revolutions} revolutions. The dotted curves are the steady response, which a slow enough run \
         follows."
    );
    if checked(run, state)
        .iter()
        .any(|k| unit(&run.sensors[*k], state.integrate).0 == "mm/s")
    {
        note += " The pedestals' velocities are in mm/s; integrate them to compare with the probes.";
    }
    BodeView {
        curves,
        unit: "µm",
        note,
    }
}

/// The phase lag (degrees), the field's convention: wrapped, as an instrument plots it, into the 360° from `cut`, a
/// NaN where it wraps so no line crosses the plot, and where the amplitude is under LAG_FLOOR of the curve's largest.
pub fn lag(values: &[c64], cut: f64) -> Vec<f64> {
    let mut out: Vec<f64> = values
        .iter()
        .map(|v| cut + (-v.arg().to_degrees() - cut).rem_euclid(360.0))
        .collect();
    if !out.is_empty() {
        let biggest = values.iter().fold(0.0_f64, |m, v| m.max(v.norm()));
        for (o, v) in out.iter_mut().zip(values) {
            if v.norm() < LAG_FLOOR * biggest {
                *o = f64::NAN; // too small to have a phase but noise's
            }
        }
    }
    if out.len() > 1 {
        let jumps: Vec<bool> = out.windows(2).map(|w| (w[1] - w[0]).abs() > 180.0).collect();
        for (j, jump) in jumps.into_iter().enumerate() {
            if jump {
                out[j + 1] = f64::NAN;
            }
        }
    }
    out
}

/// Where to wrap the lag plot's 360° so no curve jumps across it: the middle of the widest run of LAG_BIN° bins
/// none of the curves' lags (above LAG_FLOOR) falls in, rounded to the bin; 0 when every bin is used.
pub fn lag_cut(curves: &[&[c64]]) -> f64 {
    let n = 360 / LAG_BIN;
    let mut used = vec![false; n];
    for values in curves {
        if values.is_empty() {
            continue;
        }
        let biggest = values.iter().fold(0.0_f64, |m, v| m.max(v.norm()));
        for v in values.iter().filter(|v| v.norm() >= LAG_FLOOR * biggest) {
            let deg = (-v.arg().to_degrees()).rem_euclid(360.0);
            used[(deg / LAG_BIN as f64).floor() as usize % n] = true;
        }
    }
    if used.iter().all(|u| *u) || !used.iter().any(|u| *u) {
        return 0.0;
    }
    let (mut best, mut best_len) = (0, 0);
    for start in 0..n {
        if used[start] || !used[(start + n - 1) % n] {
            continue;
        }
        let mut length = 0;
        while length < n && !used[(start + length) % n] {
            length += 1;
        }
        if length > best_len {
            (best, best_len) = (start, length);
        }
    }
    (((best + best_len / 2) % n) * LAG_BIN) as f64
}

/// A polar plot's frame, in the end view's (degrees from top, + clockwise, seen from the far end).
#[derive(Clone, Debug, PartialEq)]
pub struct PolarGrid {
    /// Each ring's amplitude, outward; the last the rim.
    pub rings: Vec<f64>,
    pub ring_labels: Vec<String>,
    /// (angle, the first sensor's lag there: "90°").
    pub ticks: Vec<(f64, String)>,
    /// Each sensor's zero: (its angle, its name, its color role).
    pub zeros: Vec<(f64, String, String)>,
    /// +1: the shaft turns counterclockwise, as seen here (the lag runs clockwise).
    pub rotation: i32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PolarView {
    /// Values: each point x + iy in the plot, as `on_polar` puts it.
    pub curves: Vec<Curve>,
    pub label: String,
    pub unit: &'static str,
    /// None: nothing to scale it to yet.
    pub grid: Option<PolarGrid>,
}

/// 1X vectors of a sensor mounted at `angle` (degrees from top, + right) as points x + iy on a polar plot in the
/// end view's frame: the amplitude out from the center, at the sensor's angle plus its lag, clockwise.
pub fn on_polar(values: &[c64], angle: f64) -> Vec<c64> {
    values
        .iter()
        .map(|v| {
            let theta = angle.to_radians() - v.arg(); // the lag is -arg V
            let r = v.norm();
            c64::new(r * theta.sin(), r * theta.cos())
        })
        .collect()
}

/// Rings out to `reach` (round steps of 1, 2 or 5), the first sensor's lag round the rim every POLAR_TICK°, and
/// each sensor's zero: `sensors` (angle, name, role), the first's lag labeling the rim.
pub fn polar_grid(reach: f64, sensors: Vec<(f64, String, String)>) -> PolarGrid {
    let e = 10f64.powf((reach.max(1e-12) / POLAR_RINGS).log10().floor());
    let mut step = e;
    let mut best = f64::INFINITY;
    for m in [1.0, 2.0, 2.5, 5.0, 10.0] {
        let v = m * e;
        let miss = (reach / v - POLAR_RINGS).abs();
        if miss < best {
            (step, best) = (v, miss);
        }
    }
    let count = ((reach / step - 1e-9).ceil() as usize).max(1);
    let rings: Vec<f64> = (0..count).map(|i| step * (i + 1) as f64).collect();
    let zero = sensors.first().map_or(0.0, |s| s.0);
    let ticks = (0..360)
        .step_by(POLAR_TICK)
        .map(|lag| ((zero + lag as f64).rem_euclid(360.0), format!("{lag}°")))
        .collect();
    PolarGrid {
        ring_labels: rings.iter().map(|x| number(*x, 3)).collect(),
        rings,
        ticks,
        zeros: sensors,
        rotation: 1,
    }
}

/// The checked sensors' 1X vectors on a polar plot (`on_polar`), each leg and the steady curve, each sensor in its
/// Bode color, its zero where it's mounted, on rings scaled to the largest (`polar_grid`).
pub fn polar(run: &LiveMeasurement, state: &MeasureState) -> PolarView {
    let ex = exact(run);
    let ks = checked(run, state);
    let curves = curves(run, state, ex, |v, s| on_polar(&v, s.angle));
    let label = if ks.len() == 1 {
        run.sensors[ks[0]].label()
    } else {
        "1X".to_string()
    };
    let mut units: Vec<&'static str> = ks.iter().map(|k| unit(&run.sensors[*k], state.integrate).0).collect();
    units.dedup();
    let unit = if units.iter().all(|u| *u == units[0]) {
        units[0]
    } else {
        "µm"
    };
    // NumPy's nanmax over each curve, the largest of them
    let reach = curves
        .iter()
        .flat_map(|c| c.values.iter().map(|v| v.norm()))
        .filter(|x| !x.is_nan())
        .fold(0.0_f64, f64::max);
    let grid = (reach > 0.0).then(|| {
        polar_grid(
            reach,
            ks.iter()
                .map(|k| (run.sensors[*k].angle, run.sensors[*k].label(), sensor_role(*k)))
                .collect(),
        )
    });
    PolarView {
        curves,
        label,
        unit,
        grid,
    }
}

// ------------------------------------------------------------------ the fit's band

/// The fit's band: as set (from 0 up), or, its top left at 0 ("Auto"), round where the run peaks: BAND below the
/// lowest of the checked sensors' peaks on the legs shown and above the highest; before anything's measured, round
/// the first critical.
pub fn band(run: &LiveMeasurement, state: &MeasureState) -> (f64, f64) {
    if state.band_hi > state.band_lo && state.band_lo >= 0.0 {
        return (state.band_lo, state.band_hi);
    }
    let mut peaks = Vec::new();
    for stage in legs(state) {
        let (rpm, v) = measured(run, state, *stage);
        if rpm.len() > 2 {
            for k in checked(run, state) {
                // NumPy's argmax: the first of the largest
                let mut best = 0;
                for i in 1..v.len() {
                    if v[i][k].norm() > v[best][k].norm() {
                        best = i;
                    }
                }
                peaks.push(rpm[best]);
            }
        }
    }
    if !peaks.is_empty() {
        let lo = peaks.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = peaks.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        return ((1.0 - BAND) * lo, (1.0 + BAND) * hi);
    }
    let c = run.compatibility();
    let first = c.criticals.first().map_or(0.5 * run.top, |x| x.rpm);
    ((1.0 - BAND) * first, (1.0 + BAND) * first)
}

// ------------------------------------------------------------------ in words

/// The stage, the speed, and the bearing's sensors' latest 1X.
pub fn readout(run: &LiveMeasurement, state: &MeasureState) -> String {
    let mut text = format!("{}: {} rpm.", run.stage.label(), number(run.live.rpm(), 4));
    if let Some(v) = run.legs.last().and_then(|g| g.dft.last()) {
        let parts: Vec<String> = bearing_sensors(run, shown_bearing(run, state))
            .into_iter()
            .map(|k| {
                let s = &run.sensors[k];
                let (u, scale) = unit(s, false);
                format!(
                    "{} {} {} ∠{}°",
                    s.label(),
                    number(v[k].norm() * scale, 3),
                    u,
                    number((-v[k].arg().to_degrees()).rem_euclid(360.0), 3)
                )
            })
            .collect();
        text += &format!(" 1X now: {}.", parts.join(", "));
    }
    if run.finished() {
        text += " The run is done: Reset to run it again.";
    }
    text
}

// ------------------------------------------------------------------ the fit

/// A leg's vectors ready to fit: compensated and integrated as asked, then weighted.
pub fn prepared(run: &LiveMeasurement, state: &MeasureState, stage: Stage) -> Prepared {
    let (rpm, v) = arrays(run, state, stage);
    let slow = run.slow_roll();
    let slow = state.compensate.then_some(slow.as_slice());
    rf::prepare(&rpm, &v, &run.sensors, slow, run.slow, state.integrate, state.weight)
}

#[derive(Clone, Debug, PartialEq)]
pub struct FitRow {
    /// The sensors fitted: "4 together", one sensor's name, or "" (the exact row).
    pub who: String,
    /// "Run-up", "Coast-down", "Mean" (the swept fit: "Both legs") or "Exact".
    pub leg: String,
    /// NaN: not found.
    pub rpm: f64,
    pub zeta: f64,
    /// Share, NaN for the exact row or a miss.
    pub rpm_error: f64,
    pub zeta_error: f64,
    /// LSCF: how many orders its pole held its frequency over (0: not LSCF's).
    pub orders: usize,
    /// LSCF: how many of its column's poles held their damping too.
    pub damped: usize,
}

/// A pole picked on the stabilization diagram: its leg, order, index.
pub type Pick = (Stage, usize, usize);
/// The pole table lists columns of this many orders or more.
pub const POLE_ROW_ORDERS: usize = 3;

/// One column of the stabilization diagram's poles stable in frequency, as the pole table shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct PoleColumn {
    pub leg: Stage,
    /// Its middle pole's.
    pub rpm: f64,
    pub zeta: f64,
    /// How many orders it holds its frequency over.
    pub orders: usize,
    /// How many of its poles hold their damping too.
    pub damped: usize,
    /// (order, index, status) of its poles, by order.
    pub cells: Vec<(usize, usize, &'static str)>,
    /// (order, index): the pole a click on the column picks, as the fit's choice would.
    pub middle: (usize, usize),
    /// The fit used one of its poles.
    pub used: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StabPoint {
    pub rpm: f64,
    pub order: usize,
    /// "new", "frequency" (stable in frequency against the order below) or "stable" (and in damping).
    pub status: &'static str,
    pub zeta: f64,
    /// The leg whose fit it's from.
    pub leg: Stage,
    /// Its index among its order's poles: a pick is (leg, order, index).
    pub index: usize,
    /// One of the poles the fit used.
    pub used: bool,
}

impl StabPoint {
    pub fn key(&self) -> Pick {
        (self.leg, self.order, self.index)
    }
}

/// A method's input drawn on a plot: a line through (x, y), or dots, in a sensor's color, dashed on the coast-down.
#[derive(Clone, Debug, PartialEq)]
pub struct Mark {
    pub label: String,
    pub role: String,
    pub dashed: bool,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub dots: bool,
}

/// The plot beside the amplitude that shows what a method read: "lag" (phase slope) or "polar" (the circle fit).
#[derive(Clone, Debug, PartialEq)]
pub struct MethodView {
    pub kind: &'static str,
    /// Lag: values the lag (degrees, real); polar: points x + iy (`on_polar`).
    pub curves: Vec<Curve>,
    pub marks: Vec<Mark>,
    pub grid: Option<PolarGrid>,
    pub title: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FitView {
    /// The sensors fitted and drawn.
    pub sensors: Vec<usize>,
    /// The prepared vectors of each sensor drawn, each leg, the whole leg, scaled by the largest in the band.
    pub data: Vec<Curve>,
    /// LSCF's curve or the swept fit's modeled run, each leg, on the same scale (role "fit").
    pub fits: Vec<Curve>,
    pub rows: Vec<FitRow>,
    pub stabilization: Vec<StabPoint>,
    pub band: (f64, f64),
    /// Each leg's mode nearest the critical (the swept fit: both legs' modes).
    pub found: Vec<Found>,
    pub note: String,
    pub misfit: f64,
    pub pole_table: Vec<PoleColumn>,
    pub marks: Vec<Mark>,
    pub method: Option<MethodView>,
    /// Each found shape's leg and sensors ("Run-up, Bearing 1 45°R").
    pub found_names: Vec<String>,
}

/// The swept fit's dotted curve (its legend row).
pub const STEADY_FIT: &str = "steady at the fit's speed and ζ";

/// A fit's note in words.
pub fn note_words(n: &str) -> &str {
    match n {
        "few" => "too few revolutions in the band",
        "edge" => "the peak at the band's edge",
        "no climb" => "the phase doesn't climb here",
        "flat" => "the phase barely climbs: no critical this sensor sees",
        "no circle" => "no circle to fit: the half-power values kept",
        "unstable" => "no pole held its frequency over enough orders: pick poles on the diagram",
        "no start" => "nothing to start from: no fit found a mode in the band",
        "failed" => "the search didn't settle",
        _ => n,
    }
}

/// The swept fit's note in words.
pub fn swept_note_words(n: &str) -> &str {
    match n {
        "edge" => "a mode ran to its bound: one the run doesn't drive, or a start too far off",
        _ => note_words(n),
    }
}

/// What a fit needs, copied from the run: plain arrays, so a fit can run off the GUI thread while the run goes on.
/// Each leg: its stage, its prepared vectors, its ramp (rpm/s, + up, - down).
#[derive(Clone, Debug, PartialEq)]
pub struct FitData {
    pub legs: Vec<(Stage, Prepared, f64)>,
    pub band: (f64, f64),
    /// The sensors checked: fitted, and drawn.
    pub sensors: Vec<usize>,
    pub criticals: Vec<Critical>,
    /// The band filter's (s); 0: the DFT's vectors.
    pub settling: f64,
    /// Every sensor's name.
    pub labels: Vec<String>,
    /// Every sensor's angle (degrees from top, + right), for the circle's polar plot.
    pub angles: Vec<f64>,
}

pub fn fit_data(run: &LiveMeasurement, state: &MeasureState) -> FitData {
    let rate = |stage: Stage| {
        if stage == Stage::Up {
            run.setup.accel
        } else {
            -run.setup.decel
        }
    };
    FitData {
        legs: legs(state)
            .iter()
            .map(|stage| (*stage, prepared(run, state, *stage), rate(*stage)))
            .filter(|g| !g.1.rpm.is_empty())
            .collect(),
        band: band(run, state),
        sensors: checked(run, state),
        criticals: run.compatibility().criticals.clone(),
        settling: if state.tracking == Tracking::Band {
            run.setup.settling
        } else {
            0.0
        },
        labels: run.sensors.iter().map(|x| x.label()).collect(),
        angles: run.sensors.iter().map(|x| x.angle).collect(),
    }
}

/// Where the swept fit starts, reported before its first step: "picks" (the reader's), "lscf" (LSCF's modes) or
/// "half-power" (LSCF found none); and the modes, (rpm, ζ) each.
#[derive(Clone, Debug, PartialEq)]
pub struct SweptStart {
    pub source: &'static str,
    pub modes: Vec<(f64, f64)>,
}

/// What a fit reports as it goes (the Python's `worker.report`): where the swept fit starts, then its steps.
#[derive(Clone, Debug)]
pub enum Progress {
    Start(SweptStart),
    Step(Step),
}

fn nearest(found: &[Found], rpm: f64) -> &Found {
    let mut best = &found[0];
    for x in found {
        if (x.rpm - rpm).abs() < (best.rpm - rpm).abs() {
            best = x;
        }
    }
    best
}

/// Where the swept fit starts: the modes LSCF finds in the band (the reader's picks, or its own), each leg's paired
/// with the other's nearest and averaged; failing that, half-power on the sensor drawn, averaged over the legs. Also
/// each leg's LSCF fit, for the stabilization diagram.
#[allow(clippy::type_complexity)]
pub fn starts(
    data: &FitData,
    picks: Option<&[Pick]>,
    report: &mut dyn FnMut(Progress) -> bool,
) -> Result<(Vec<(f64, f64)>, Vec<(Stage, SpeedFit)>), Stopped> {
    let (lo, hi) = data.band;
    let mut found: Vec<Vec<Found>> = Vec::new();
    let mut fits = Vec::new();
    for (stage, p, _) in &data.legs {
        let mine = leg_picks(picks, *stage);
        let f = rf::lscf(p, &data.sensors, lo, hi, mine.as_deref(), rf::MAX_ORDER, Method::Lscf);
        found.push(
            f.found
                .iter()
                .filter(|x| lo <= x.rpm && x.rpm <= hi && 0.0 < x.zeta && x.zeta < sf::ZETA.1)
                .cloned()
                .collect(),
        );
        fits.push((*stage, f));
    }
    let mut source = if picks.is_some_and(|p| !p.is_empty()) {
        "picks"
    } else {
        "lscf"
    };
    if found.iter().all(Vec::is_empty) {
        source = "half-power";
        found = data
            .legs
            .iter()
            .map(|(_, p, _)| rf::half_power(p, data.sensors[0], lo, hi).found)
            .collect();
    }
    // the first of the longest
    let mut base = None;
    for (i, g) in found.iter().enumerate() {
        if base.is_none_or(|b: usize| g.len() > found[b].len()) {
            base = Some(i);
        }
    }
    let mut out: Vec<(f64, f64)> = Vec::new();
    if let Some(b) = base {
        for mode in &found[b] {
            let mut group = vec![mode];
            for (i, g) in found.iter().enumerate() {
                if i != b && !g.is_empty() {
                    let x = nearest(g, mode.rpm);
                    if (x.rpm / mode.rpm - 1.0).abs() < sf::SPAN {
                        group.push(x);
                    }
                }
            }
            let k = group.len() as f64;
            out.push((
                group.iter().map(|x| x.rpm).sum::<f64>() / k,
                group.iter().map(|x| x.zeta).sum::<f64>() / k,
            ));
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (rpm, zeta) in out {
        // two starts within 2 % are one mode
        if merged.last().is_some_and(|m| rpm / m.0 - 1.0 < 0.02) {
            continue;
        }
        merged.push((rpm, zeta));
    }
    if !report(Progress::Start(SweptStart {
        source,
        modes: merged.clone(),
    })) {
        return Err(Stopped);
    }
    Ok((merged, fits))
}

fn leg_words(leg: &str) -> &'static str {
    match leg {
        "up" => "the run-up",
        "down" => "the coast-down",
        _ => "the steady run",
    }
}

fn start_words(source: &str) -> &'static str {
    match source {
        "picks" => "your picks",
        "lscf" => "LSCF's modes",
        _ => "half-power's peak (LSCF found none)",
    }
}

fn speeds(modes: &[(f64, f64)]) -> String {
    let parts: Vec<String> = modes.iter().map(|(rpm, _)| number(*rpm, 4)).collect();
    format!("{} rpm", parts.join(", "))
}

/// What the swept fit is doing, in words, as it goes.
pub fn step_text(progress: &Progress) -> String {
    let step = match progress {
        Progress::Start(s) => {
            return if s.modes.is_empty() {
                "No mode to start from.".to_string()
            } else {
                format!("Starting from {}: {}.", start_words(s.source), speeds(&s.modes))
            };
        }
        Progress::Step(step) => step,
    };
    let legs: Vec<&str> = step.legs.iter().map(|x| leg_words(x)).collect();
    let legs = legs.join(" and ");
    let together = if step.legs.len() > 1 { "together" } else { "alone" };
    match step.kind {
        "legs" => format!(
            "Modeling {legs} {together}: each mode stepped through the measured ramp and read by the tracker, from {}.",
            speeds(&step.modes)
        ),
        "misfit" => {
            let modes: Vec<String> = step
                .modes
                .iter()
                .map(|(rpm, z)| format!("{} rpm, ζ {} %", number(*rpm, 4), number(100.0 * z, 2)))
                .collect();
            format!(
                "Adjusting each mode's speed, damping and force to {legs}: {}. Misfit {} %.",
                modes.join("; "),
                number(100.0 * step.misfit, 2)
            )
        }
        "trying" => format!(
            "Trying a mode more at {} rpm, where the model misses {legs} most.",
            number(step.at, 4)
        ),
        "added" => format!(
            "Added the mode at {} rpm: misfit {} %.",
            number(step.at, 4),
            number(100.0 * step.misfit, 2)
        ),
        "refused" => {
            let why = if step.why == "gain" {
                "it barely cut the misfit"
            } else {
                "a mode's damping ran to its bound"
            };
            format!("Not added at {} rpm: {why}.", number(step.at, 4))
        }
        "dropped" => format!(
            "Dropped {}: its damping ran to a bound, which the band doesn't hold.",
            speeds(&step.modes)
        ),
        _ => String::new(),
    }
}

/// A misfit step's model of each leg, each sensor, scaled as the Fit plot draws the vectors (the band's largest is
/// 1): the fit's running model, drawn while it searches.
pub fn step_curves(step: &Step, ks: &[usize], labels: &[String]) -> Vec<Curve> {
    let mut out = Vec::new();
    for (leg, (r, model)) in step.legs.iter().zip(&step.curves) {
        for (j, k) in ks.iter().enumerate() {
            out.push(Curve {
                label: format!("{}, {}, modeled so far", labels[*k], leg_words(leg)),
                role: "fit".into(),
                dashed: *leg == "down",
                rpm: r.clone(),
                values: model.iter().map(|row| row[j]).collect(),
                steady: false,
            });
        }
    }
    out
}

/// The reader's picks on one leg's diagram, as `rotor_fits` takes them (None: none, the fit chooses).
pub fn leg_picks(picks: Option<&[Pick]>, stage: Stage) -> Option<Vec<(usize, usize)>> {
    let mine: Vec<(usize, usize)> = picks
        .unwrap_or_default()
        .iter()
        .filter(|(leg, _, _)| *leg == stage)
        .map(|(_, o, i)| (*o, *i))
        .collect();
    (!mine.is_empty()).then_some(mine)
}

/// The swept fit on the data's legs (all at once), from `starts`; and each leg's LSCF it started from.
pub fn swept_fit(
    data: &FitData,
    forcing: Forcing,
    picks: Option<&[Pick]>,
    report: &mut dyn FnMut(Progress) -> bool,
) -> Result<(SweptFit, Vec<(Stage, SpeedFit)>), Stopped> {
    let (begin, lscf) = starts(data, picks, report)?;
    let legs: Vec<SweptLeg> = data
        .legs
        .iter()
        .map(|(_, p, rate)| SweptLeg {
            rpm: p.rpm.clone(),
            vectors: p.vectors.clone(),
            rate: *rate,
            settling: data.settling,
            weighted: p.weight == Weight::Unbalance,
        })
        .collect();
    let mut steps = |s: Step| report(Progress::Step(s));
    let fit = sf::grow(
        &legs,
        &data.sensors,
        data.band.0,
        data.band.1,
        &begin,
        forcing,
        sf::GROW_MOST,
        &mut steps,
    )?;
    Ok((fit, lscf))
}

/// `fit_view`'s methods that draw a curve.
fn fit_name(method: Method) -> &'static str {
    match method {
        Method::Lsrf => "LSRF fit",
        _ => "LSCF fit",
    }
}

fn column(curve: &(Vec<f64>, Vec<Vec<c64>>), k: usize) -> (Vec<f64>, Vec<c64>) {
    (curve.0.clone(), curve.1.iter().map(|row| row[k]).collect())
}

fn row(who: &str, leg: &str, f: Option<&Found>, target: Option<&Critical>, orders: usize) -> FitRow {
    let (rpm, zeta) = f.map_or((f64::NAN, f64::NAN), |f| (f.rpm, f.zeta));
    let (rpm_error, zeta_error) = match (f, target) {
        (Some(f), Some(t)) => (f.rpm / t.rpm - 1.0, f.zeta / t.zeta - 1.0),
        _ => (f64::NAN, f64::NAN),
    };
    FitRow {
        who: who.into(),
        leg: leg.into(),
        rpm,
        zeta,
        rpm_error,
        zeta_error,
        orders,
        damped: 0,
    }
}

/// The exact critical nearest a found mode, within `identification::MATCH_FREQ` of it (None: a computational one).
fn matched<'a>(f: &Found, criticals: &'a [Critical]) -> Option<&'a Critical> {
    let mut near: Option<&Critical> = None;
    for c in criticals {
        if near.is_none_or(|n| (c.rpm - f.rpm).abs() < (n.rpm - f.rpm).abs()) {
            near = Some(c);
        }
    }
    near.filter(|n| (n.rpm / f.rpm - 1.0).abs() <= MATCH_FREQ)
}

/// A row for each mode found, by speed, each against the exact critical it matches; a row with nothing if none.
fn every(who: &str, leg: &str, found: &[Found], criticals: &[Critical]) -> Vec<FitRow> {
    if found.is_empty() {
        return vec![row(who, leg, None, None, 0)];
    }
    let mut sorted: Vec<&Found> = found.iter().collect();
    sorted.sort_by(|a, b| a.rpm.total_cmp(&b.rpm));
    sorted
        .into_iter()
        .map(|x| row(who, leg, Some(x), matched(x, criticals), 0))
        .collect()
}

/// Python's `str.capitalize`: the first letter up, the rest down.
fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) => c.to_uppercase().chain(chars.as_str().to_lowercase().chars()).collect(),
        None => String::new(),
    }
}

fn status_word(s: Stability) -> &'static str {
    match s {
        Stability::New => "new",
        Stability::Frequency => "frequency",
        Stability::Stable => "stable",
    }
}

/// Phase slope's tangent drawn this many of its fitted spans wide.
pub const TANGENT_REACH: f64 = 3.0;

/// What a single-sensor method read off one sensor's leg, as marks: on the amplitude plot (half-power's peak, its
/// peak/√2 line and half-power speeds), and the side plot's curve and marks (phase slope's lag, its steepest point and
/// tangent; the circle fit's vectors on a polar plot, the points it used, its circle, center and Ω_n).
#[allow(clippy::too_many_arguments)]
fn read(
    got: &rf::Inputs,
    name: &str,
    role: &str,
    dashed: bool,
    p: &Prepared,
    k: usize,
    lo: f64,
    hi: f64,
    angle: f64,
) -> (Vec<Mark>, Vec<Curve>, Vec<Mark>) {
    let mark = |label: String, x: Vec<f64>, y: Vec<f64>, dots: bool| Mark {
        label,
        role: role.into(),
        dashed,
        x,
        y,
        dots,
    };
    let (mut amp, mut curves, mut side) = (Vec::new(), Vec::new(), Vec::new());
    if let Some((r0, m0)) = got.peak {
        let level = m0 / 2f64.sqrt();
        let (n1, n2) = got.half;
        amp.push(mark(format!("{name}: the peak"), vec![r0], vec![m0], true));
        amp.push(mark(
            format!("{name}: peak/√2"),
            vec![n1.unwrap_or(r0), n2.unwrap_or(r0)],
            vec![level, level],
            false,
        ));
        for n in [n1, n2].into_iter().flatten() {
            amp.push(mark(
                format!("{name}: a half-power speed"),
                vec![n, n],
                vec![0.0, level],
                false,
            ));
        }
    }
    let inside: Vec<usize> = (0..p.rpm.len()).filter(|i| p.band(lo, hi)[*i]).collect();
    let r: Vec<f64> = inside.iter().map(|i| p.rpm[*i]).collect();
    let values: Vec<c64> = inside.iter().map(|i| p.vectors[*i][k]).collect();
    if let (Some((r0, lag0, slope)), Some(window)) = (got.steep, got.window) {
        let lag = lag_degrees(&values, None);
        curves.push(Curve {
            label: format!("{name}, lag"),
            role: role.into(),
            dashed,
            rpm: r.clone(),
            values: lag.iter().map(|x| c64::new(*x, 0.0)).collect(),
            steady: false,
        });
        let half = 0.5 * TANGENT_REACH * (window.1 - window.0);
        side.push(mark(format!("{name}: the steepest climb"), vec![r0], vec![lag0], true));
        side.push(mark(
            format!("{name}: its slope"),
            vec![r0 - half, r0 + half],
            vec![lag0 - slope * half, lag0 + slope * half],
            false,
        ));
        let ends = vec![window.0, window.1];
        let y = ends.iter().map(|e| lag0 + slope * (e - r0)).collect();
        side.push(mark(format!("{name}: the span fitted"), ends, y, true));
    }
    if let (Some(points), Some((center, radius))) = (&got.points, got.circle) {
        curves.push(Curve {
            label: format!("{name}, vectors"),
            role: role.into(),
            dashed,
            rpm: r,
            values: on_polar(&values, angle),
            steady: false,
        });
        let pts = on_polar(points, angle);
        side.push(mark(
            format!("{name}: the points fitted"),
            pts.iter().map(|z| z.re).collect(),
            pts.iter().map(|z| z.im).collect(),
            true,
        ));
        let ring: Vec<c64> = linspace(0.0, 2.0 * std::f64::consts::PI, 97)
            .iter()
            .map(|t| center + c64::from_polar(radius, *t))
            .collect();
        let ring = on_polar(&ring, angle);
        side.push(mark(
            format!("{name}: its circle"),
            ring.iter().map(|z| z.re).collect(),
            ring.iter().map(|z| z.im).collect(),
            false,
        ));
        let c = on_polar(&[center], angle)[0];
        side.push(mark(format!("{name}: its center"), vec![c.re], vec![c.im], true));
        if let Some(q) = got.resonance {
            let q = on_polar(&[q], angle)[0];
            side.push(mark(format!("{name}: at its Ω_n"), vec![q.re], vec![q.im], true));
        }
    }
    (amp, curves, side)
}

/// `fit_view` on the run's copied data: a pure function, for a worker thread. LSCF and the swept fit fit the checked
/// sensors together (the stabilization diagram and the curves are that fit's); LSCF then, with more than one checked,
/// each alone, as a reference; the single-sensor methods fit each alone. `report` hears the swept fit's progress, and
/// stops it by answering false.
pub fn fit_from(
    data: &FitData,
    state: &MeasureState,
    picks: Option<&[Pick]>,
    report: &mut dyn FnMut(Progress) -> bool,
) -> Result<FitView, Stopped> {
    let (lo, hi) = data.band;
    let ks = &data.sensors;
    let mid = 0.5 * (lo + hi);
    let inside: Vec<&Critical> = data.criticals.iter().filter(|x| lo <= x.rpm && x.rpm <= hi).collect();
    let mut target: Option<&Critical> = None;
    for c in &inside {
        if target.is_none_or(|t| (c.rpm - mid).abs() < (t.rpm - mid).abs()) {
            target = Some(c);
        }
    }
    let aim = target.map_or(mid, |t| t.rpm);
    let labels: Vec<String> = if data.labels.is_empty() {
        (0..=ks.iter().copied().max().unwrap_or(0))
            .map(|k| format!("Sensor {}", k + 1))
            .collect()
    } else {
        data.labels.clone()
    };
    let mut data_curves: Vec<Curve> = Vec::new();
    let mut fits: Vec<Curve> = Vec::new();
    let mut rows: Vec<FitRow> = Vec::new();
    let mut found: Vec<Found> = Vec::new();
    let mut found_names: Vec<String> = Vec::new();
    let mut stab: Vec<StabPoint> = Vec::new();
    let mut table: Vec<PoleColumn> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let mut misfit = f64::NAN;
    let mut amp_marks: Vec<Mark> = Vec::new();
    let mut side_curves: Vec<Curve> = Vec::new();
    let mut side_marks: Vec<Mark> = Vec::new();

    let add_stab = |stage: Stage, f: &SpeedFit, stab: &mut Vec<StabPoint>, table: &mut Vec<PoleColumn>| {
        let Some(s) = &f.stabilization else {
            return;
        };
        let used = |o: usize, i: usize| f.chosen.contains(&(o, i));
        for ((order, poles), status) in s.orders.iter().zip(&s.poles).zip(&s.status) {
            for (i, (lam, st)) in poles.iter().zip(status).enumerate() {
                let zeta = if lam.norm() != 0.0 {
                    -lam.re / lam.norm()
                } else {
                    f64::NAN
                };
                stab.push(StabPoint {
                    rpm: lam.im / TWO_PI * 60.0,
                    order: *order,
                    status: status_word(*st),
                    zeta,
                    leg: stage,
                    index: i,
                    used: used(*order, i),
                });
            }
        }
        for col in rf::columns(s) {
            let mut orders: Vec<usize> = col.iter().map(|(_, o, _)| *o).collect();
            orders.sort_unstable();
            orders.dedup();
            if orders.len() < POLE_ROW_ORDERS {
                continue; // shorter: picked on the diagram
            }
            let (mo, mi) = rf::middle(s, &col);
            let lam = s.pole(mo, mi);
            let (span, damped) = rf::column_span(s, mo, mi);
            let mut cells: Vec<(usize, usize, &'static str)> = col
                .iter()
                .map(|(_, o, i)| {
                    let k = s.orders.iter().position(|x| x == o).expect("an order fitted");
                    (*o, *i, status_word(s.status[k][*i]))
                })
                .collect();
            cells.sort();
            table.push(PoleColumn {
                leg: stage,
                rpm: lam.im / TWO_PI * 60.0,
                zeta: -lam.re / lam.norm(),
                orders: span,
                damped,
                used: cells.iter().any(|(o, i, _)| used(*o, *i)),
                cells,
                middle: (mo, mi),
            });
        }
    };
    let best = |f: &[Found]| -> Option<Found> {
        let mut out: Option<&Found> = None;
        for x in f {
            if out.is_none_or(|b| (x.rpm - aim).abs() < (b.rpm - aim).abs()) {
                out = Some(x);
            }
        }
        out.cloned()
    };

    let mut inband = 0.0_f64;
    for k in ks {
        for (stage, p, _) in &data.legs {
            let mask = p.band(lo, hi);
            for (i, m) in mask.iter().enumerate() {
                if *m {
                    inband = inband.max(p.vectors[i][*k].norm());
                }
            }
            data_curves.push(Curve {
                label: format!("{}, {}, measured", labels[*k], leg_word(*stage)),
                role: sensor_role(*k),
                dashed: *stage == Stage::Down,
                rpm: p.rpm.clone(),
                values: p.vectors.iter().map(|row| row[*k]).collect(),
                steady: false,
            });
        }
    }
    let together = state.method.poles() || state.method == Method::Swept;
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    if together {
        let who = if ks.len() == 1 {
            labels[ks[0]].clone()
        } else {
            format!("{} together", ks.len())
        };
        groups.push((who, ks.clone()));
    }
    if !together || (ks.len() > 1 && state.method.poles()) {
        groups.extend(ks.iter().map(|k| (labels[*k].clone(), vec![*k])));
    }
    for (g, (who, group)) in groups.iter().enumerate() {
        let first = g == 0;
        if state.method == Method::Swept {
            if data.legs.is_empty() {
                continue;
            }
            let one = FitData {
                sensors: group.clone(),
                ..data.clone()
            };
            let (sw, lscf) = swept_fit(&one, state.forcing, if first { picks } else { None }, report)?;
            let alone: Vec<&SweptFit> = if data.legs.len() > 1 {
                sw.alone.iter().collect()
            } else {
                vec![&sw]
            };
            for ((stage, _, _), one) in data.legs.iter().zip(alone) {
                rows.extend(every(who, stage.label(), &one.found, &data.criticals));
            }
            if data.legs.len() > 1 {
                rows.extend(every(who, "Both legs", &sw.found, &data.criticals));
            }
            if first {
                for (stage, f) in &lscf {
                    add_stab(*stage, f, &mut stab, &mut table);
                }
                notes.extend(sw.notes.iter().map(|n| swept_note_words(n).to_string()));
                misfit = sw.misfit;
                for ((stage, _, _), (r, model)) in data.legs.iter().zip(&sw.curves) {
                    for k in ks {
                        fits.push(Curve {
                            label: format!("{}, {}, modeled run", labels[*k], leg_word(*stage)),
                            role: "fit".into(),
                            dashed: *stage == Stage::Down,
                            rpm: r.clone(),
                            values: model.iter().map(|row| row[*k]).collect(),
                            steady: false,
                        });
                    }
                }
                if let Some((r, model)) = &sw.steady {
                    // the found speed and ζ with no ramp, dotted beside the run's model
                    for k in ks {
                        fits.push(Curve {
                            label: format!("{}, steady, {STEADY_FIT}", labels[*k]),
                            role: "fit".into(),
                            dashed: false,
                            rpm: r.clone(),
                            values: model.iter().map(|row| row[*k]).collect(),
                            steady: true,
                        });
                    }
                }
                found = sw.found.clone();
                found_names = vec![format!("Both legs, {who}"); found.len()];
            }
            continue;
        }
        let mut legs_found: Vec<Found> = Vec::new();
        let mut legs_named: Vec<String> = Vec::new();
        for (stage, p, _) in &data.legs {
            let mine = if first { leg_picks(picks, *stage) } else { None };
            let f = rf::fit(p, state.method, group, lo, hi, mine.as_deref());
            if state.method.poles() {
                // every mode used, the steadiest first: the leg's reading
                if first {
                    add_stab(*stage, &f, &mut stab, &mut table);
                }
                if let Some(curve) = &f.curve {
                    for k in if first { ks } else { group } {
                        let (r, values) = column(curve, *k);
                        fits.push(Curve {
                            label: format!("{}, {}, {}", labels[*k], leg_word(*stage), fit_name(state.method)),
                            role: "fit".into(),
                            dashed: *stage == Stage::Down,
                            rpm: r,
                            values,
                            steady: false,
                        });
                    }
                }
                notes.extend(f.notes.iter().map(|n| note_words(n).to_string()));
                let mut used: Vec<(&Found, usize, usize)> = f
                    .found
                    .iter()
                    .zip(&f.spans)
                    .zip(&f.damped)
                    .map(|((x, s), d)| (x, *s, *d))
                    .collect();
                used.sort_by(|a, b| b.2.cmp(&a.2).then(b.1.cmp(&a.1))); // stable, as Python's sorted
                if let Some(u) = used.first() {
                    legs_found.push(u.0.clone());
                    legs_named.push(format!("{}, {who}", stage.label()));
                }
                let shown = if first { used.len() } else { used.len().min(1) };
                for (j, (x, span, damped)) in used.iter().take(shown).enumerate() {
                    let target = if j == 0 { matched(x, &data.criticals) } else { None };
                    let mut r = row(who, stage.label(), Some(x), target, *span);
                    r.damped = *damped;
                    rows.push(r);
                }
                if used.is_empty() {
                    rows.push(row(who, stage.label(), None, target, 0));
                }
                continue;
            }
            notes.extend(f.notes.iter().map(|n| note_words(n).to_string()));
            if let Some(inputs) = &f.inputs {
                // what the method read, to draw
                let k = group[0];
                let angle = data.angles.get(k).copied().unwrap_or(0.0);
                let (on_amp, on_side, side) = read(
                    inputs,
                    &format!("{}, {}", labels[k], leg_word(*stage)),
                    &sensor_role(k),
                    *stage == Stage::Down,
                    p,
                    k,
                    lo,
                    hi,
                    angle,
                );
                amp_marks.extend(on_amp);
                side_curves.extend(on_side);
                side_marks.extend(side);
            }
            if let Some(curve) = &f.curve
                && (first || !together)
            {
                for k in if together { ks } else { group } {
                    let (r, values) = column(curve, *k);
                    fits.push(Curve {
                        label: format!("{}, {}, {}", labels[*k], leg_word(*stage), fit_name(state.method)),
                        role: "fit".into(),
                        dashed: *stage == Stage::Down,
                        rpm: r,
                        values,
                        steady: false,
                    });
                }
            }
            if first {
                add_stab(*stage, &f, &mut stab, &mut table);
            }
            let b = best(&f.found);
            if let Some(b) = &b {
                legs_found.push(b.clone());
                legs_named.push(format!("{}, {who}", stage.label()));
            }
            rows.push(row(who, stage.label(), b.as_ref(), target, 0));
        }
        if legs_found.len() == 2 && data.legs.len() == 2 {
            let (a, b) = (&legs_found[0], &legs_found[1]);
            let mean = Found {
                rpm: 0.5 * (a.rpm + b.rpm),
                zeta: 0.5 * (a.zeta + b.zeta),
                shape: a.shape.clone(),
                sensor: None,
            };
            rows.push(row(who, "Mean", Some(&mean), target, 0));
        }
        if first {
            found = legs_found;
            found_names = legs_named;
        }
    }
    if let Some(t) = target {
        // every critical in the band, the one it centers on first
        let mut rest: Vec<&Critical> = inside.iter().copied().filter(|c| !std::ptr::eq(*c, t)).collect();
        rest.sort_by(|a, b| a.rpm.total_cmp(&b.rpm));
        for e in std::iter::once(t).chain(rest) {
            rows.push(FitRow {
                who: String::new(),
                leg: "Exact".into(),
                rpm: e.rpm,
                zeta: e.zeta,
                rpm_error: f64::NAN,
                zeta_error: f64::NAN,
                orders: 0,
                damped: 0,
            });
        }
    }
    // the band's largest is 1: outside it, a weighted slow roll may stand far higher
    let top = if inband != 0.0 { inband } else { 1.0 };
    for c in data_curves.iter_mut().chain(fits.iter_mut()) {
        c.values.iter_mut().for_each(|v| *v /= top);
    }
    for m in amp_marks.iter_mut() {
        m.y.iter_mut().for_each(|y| *y /= top);
    }
    let mut method_view = None;
    if state.method == Method::PhaseSlope && !side_curves.is_empty() {
        method_view = Some(MethodView {
            kind: "lag",
            curves: side_curves,
            marks: side_marks,
            grid: None,
            title: "Phase lag over the band".into(),
        });
    } else if state.method == Method::Circle && !side_curves.is_empty() {
        for c in side_curves.iter_mut() {
            c.values.iter_mut().for_each(|v| *v /= top);
        }
        for m in side_marks.iter_mut() {
            m.x.iter_mut().for_each(|x| *x /= top);
            m.y.iter_mut().for_each(|y| *y /= top);
        }
        let reach = side_curves
            .iter()
            .filter(|c| !c.values.is_empty())
            .map(|c| c.values.iter().fold(0.0_f64, |m, v| m.max(v.norm())))
            .fold(f64::NEG_INFINITY, f64::max);
        let zeros = ks
            .iter()
            .filter(|k| **k < data.angles.len())
            .map(|k| (data.angles[*k], labels[*k].clone(), sensor_role(*k)))
            .collect();
        method_view = Some(MethodView {
            kind: "polar",
            curves: side_curves,
            marks: side_marks,
            grid: Some(polar_grid(reach, zeros)),
            title: "The band's vectors, and each circle fitted".into(),
        });
    }
    let mut note = if target.is_some() {
        String::new()
    } else {
        "No critical speed in the band: widen it.".to_string()
    };
    let add = |note: &mut String, s: &str| {
        if !note.is_empty() {
            note.push(' ');
        }
        note.push_str(s);
    };
    if misfit.is_finite() {
        add(
            &mut note,
            &format!("The model misses the vectors by {} %.", number(100.0 * misfit, 2)),
        );
    }
    if !notes.is_empty() {
        let mut unique: Vec<&str> = Vec::new();
        for n in &notes {
            if !unique.contains(&n.as_str()) {
                unique.push(n);
            }
        }
        add(&mut note, &format!("{}.", capitalize(&unique.join("; "))));
    }
    Ok(FitView {
        sensors: ks.clone(),
        data: data_curves,
        fits,
        rows,
        stabilization: stab,
        band: (lo, hi),
        found,
        note,
        misfit,
        pole_table: table,
        marks: amp_marks,
        method: method_view,
        found_names,
    })
}

/// The fit on each leg shown over the band, against the critical in it nearest the band's middle.
pub fn fit_view(
    run: &LiveMeasurement,
    state: &MeasureState,
    picks: Option<&[Pick]>,
    report: &mut dyn FnMut(Progress) -> bool,
) -> Result<FitView, Stopped> {
    fit_from(&fit_data(run, state), state, picks, report)
}

/// The band filter's bandwidth beside its settling time: how far from 1X it still passes half the power.
pub fn band_text(settling: f64) -> String {
    format!("±{} rpm", number(60.0 * rm::band_width(settling), 2))
}

/// The Fit plot's axis, saying what was done to the 1X vectors before fitting.
pub fn fit_axis(state: &MeasureState) -> String {
    let mut done = vec![if state.weight == Weight::Unbalance {
        "1X ÷ Ω²"
    } else {
        "1X"
    }];
    if state.compensate {
        done.push("slow roll off");
    }
    format!("{} (the band's largest 1)", done.join(", "))
}

/// A fit kept to compare with later ones: what it was measured and fitted with, and its rows.
#[derive(Clone, Debug, PartialEq)]
pub struct KeptFit {
    /// "Kept 1".
    pub label: String,
    pub setup: String,
    pub rows: Vec<FitRow>,
}

/// What a fit was measured and fitted with, in words, to tell kept fits apart.
pub fn setup_text(run: &LiveMeasurement, state: &MeasureState, fv: &FitView) -> String {
    let s = &run.setup;
    let system = if state.system == System::Single {
        format!(
            "single mode at {} rpm, ζ {} %, {}",
            number(state.fn_, 4),
            number(state.zeta, 3),
            state.drive.name().to_lowercase()
        )
    } else {
        format!("rotor to {} rpm, probes {}", number(run.top, 5), state.layout.name())
    };
    let tracker = if state.tracking == Tracking::Band {
        format!("{} ({} s)", state.tracking.name(), number(s.settling, 3))
    } else {
        state.tracking.name().to_string()
    };
    let names: Vec<String> = fv.sensors.iter().map(|k| run.sensors[*k].label()).collect();
    let sensors = if names.len() == 1 {
        names[0].clone()
    } else {
        format!("{} sensors ({})", names.len(), names.join(", "))
    };
    let method = if state.method == Method::Swept {
        format!("{}, {}", state.method.name(), state.forcing.name().to_lowercase())
    } else {
        state.method.name().to_string()
    };
    let mut first = system.chars();
    let system: String = first
        .next()
        .map_or(String::new(), |c| c.to_uppercase().chain(first).collect());
    let mut parts = vec![
        system,
        format!("up {} rpm/s, down {} rpm/s", number(s.accel, 4), number(s.decel, 4)),
        format!("noise {} µm", number(state.noise, 3)),
        tracker,
        method,
        format!("weight {}", state.weight.name()),
        sensors,
        format!("band {} to {} rpm", number(fv.band.0, 4), number(fv.band.1, 4)),
    ];
    if state.compensate {
        parts.push("compensated".into());
    }
    if state.integrate {
        parts.push("integrated".into());
    }
    format!("{}.", parts.join("; "))
}

/// The fit as it stands, kept as `Kept n`: its first sensors' rows (the global fit, or the first sensor's).
pub fn keep(run: &LiveMeasurement, state: &MeasureState, fv: &FitView, n: usize) -> KeptFit {
    let first = fv
        .rows
        .iter()
        .find(|r| r.leg != "Exact")
        .map_or(String::new(), |r| r.who.clone());
    KeptFit {
        label: format!("Kept {n}"),
        setup: setup_text(run, state, fv),
        rows: fv
            .rows
            .iter()
            .filter(|r| r.who == first && r.leg != "Exact")
            .cloned()
            .collect(),
    }
}

/// Said when a fit is kept.
pub fn kept_text(k: &KeptFit) -> String {
    format!(
        "Kept as {}: {}. Its rows sit at the top of the table, muted; change the method, the tracker, the band or the \
         run and set the next fit beside it.",
        k.label, k.setup
    )
}

// ------------------------------------------------------------------ the MAC

#[derive(Clone, Debug, PartialEq)]
pub struct MacView {
    /// Each exact mode's MAC against the speed (real values), each leg.
    pub curves: Vec<Curve>,
    /// Each found shape's MAC with each exact mode at its critical.
    pub shapes: Vec<(String, Vec<f64>)>,
    /// The exact modes' names: every mode with a critical in the run.
    pub modes: Vec<String>,
    pub note: String,
    /// Each found shape's speed (rpm) and name, marked on the chart.
    pub found_at: Vec<(f64, String)>,
    /// The modes' AutoMAC at the checked sensors; None: under two sensors.
    pub auto: Option<Vec<Vec<f64>>>,
    /// The sensors every MAC here is read at, in words.
    pub sensors: String,
}

/// A mode whirls forward above this whirl ratio, backward below its negative, else on a straight line.
pub const WHIRL: f64 = 0.3;

fn mode_name(j: usize, hz: f64, whirl: f64) -> String {
    let kind = if whirl > WHIRL {
        "forward"
    } else if whirl < -WHIRL {
        "backward"
    } else {
        "straight-line"
    };
    if hz != 0.0 {
        format!("Mode {} ({kind}, {} rpm at the critical)", j + 1, number(hz * 60.0, 4))
    } else {
        format!("Mode {}", j + 1)
    }
}

/// The exact modes on the run's speed grid, solved once a rotor, sensors and top speed.
pub fn exact_grid(rotor: &Rotor, sensors: &[Sensor], top_rpm: f64) -> ExactGrid {
    let c = rm::compatibility(rotor, top_rpm);
    let crit: Vec<f64> = c.criticals.iter().map(|x| x.rpm).collect();
    let grid = rf::grid_speeds(top_rpm, &crit);
    let assembly = assemble(rotor).expect("a rotor the run was made from");
    rf::exact_grid(&assembly, sensors, &grid, rf::MAC_BRANCHES)
}

/// The criticals the run passes through, by speed: the modes the MAC tab compares with.
fn in_run(run: &LiveMeasurement) -> Vec<Critical> {
    let mut out: Vec<Critical> = run
        .compatibility()
        .criticals
        .iter()
        .cloned()
        .filter(|x| x.rpm <= run.top && x.branch < rf::MAC_BRANCHES)
        .collect();
    out.sort_by(|a, b| a.rpm.total_cmp(&b.rpm));
    out
}

fn sensors_text(names: &[String]) -> String {
    match names {
        [one] => one.clone(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
        [] => String::new(),
    }
}

/// The measured vectors' MAC with each exact mode the run passes against the speed, each found shape's at its
/// critical (`names`: each one's leg), and the modes' AutoMAC: all at the checked sensors. The exact modes are read
/// off `grid` (`exact_grid`), solved once.
pub fn mac_view(
    run: &LiveMeasurement,
    state: &MeasureState,
    grid: &ExactGrid,
    found: &[Found],
    names: &[String],
) -> MacView {
    let ks = checked(run, state);
    let words = sensors_text(&ks.iter().map(|k| run.sensors[*k].label()).collect::<Vec<_>>());
    let crit = in_run(run);
    let branches = crit.iter().map(|x| x.branch).max().map_or(1, |b| b + 1);
    let by_branch = |j: usize| crit.iter().rev().find(|x| x.branch == j); // a dict keeps the last
    let modes: Vec<String> = (0..branches)
        .map(|j| match by_branch(j) {
            Some(c) => mode_name(j, c.hz(), c.whirl),
            None => mode_name(j, 0.0, 0.0),
        })
        .collect();
    let integrated = MeasureState {
        integrate: true,
        ..state.clone()
    };
    let mut curves = Vec::new();
    for stage in legs(state) {
        let p = prepared(run, &integrated, *stage);
        if p.rpm.is_empty() {
            continue;
        }
        let m = rf::mac_on_grid(grid, &p, &ks);
        for (j, mode) in modes.iter().enumerate() {
            curves.push(Curve {
                label: format!("{mode}, {}", leg_word(*stage)),
                role: format!("mass.{}", j % 4),
                dashed: *stage == Stage::Down,
                rpm: m.rpm.clone(),
                values: m.mac.iter().map(|row| c64::new(row[j], 0.0)).collect(),
                steady: false,
            });
        }
    }
    let a = assemble(&run.live.rotor).expect("a rotor the run was made from");
    let mut shapes = Vec::new();
    let mut found_at = Vec::new();
    for (i, f) in found.iter().enumerate() {
        let name = format!(
            "{}, at {} rpm",
            names.get(i).map_or("Found", String::as_str),
            number(f.rpm, 4)
        );
        shapes.push((name.clone(), rf::shape_mac(&a, &run.sensors, f, branches)));
        found_at.push((f.rpm, name));
    }
    let mut keys: Vec<usize> = crit.iter().map(|x| x.branch).collect();
    keys.sort_unstable();
    keys.dedup();
    let auto = (ks.len() > 1).then(|| {
        let modes: Vec<Critical> = keys.iter().map(|j| *by_branch(*j).expect("a branch")).collect();
        rf::auto_mac(&a, &run.sensors, &modes, &ks)
    });
    let note = if ks.len() < 2 {
        format!(
            "One sensor checked ({words}): any shape matches any mode at one sensor, every MAC is 1 or nothing. Check \
             two or more to compare shapes."
        )
    } else {
        format!(
            "Every MAC here is read at the checked sensors ({words}): 1, the same shape there; 0, nothing alike. The \
             curves: the measured vectors at each speed against each exact mode at that speed, a curve a leg. The \
             first table: each shape a fit found (its leg, at its speed: the marks on the chart) against each exact \
             mode at its critical. The second: the exact modes against each other, how far these sensors tell them \
             apart (off the diagonal near 1, two modes they can't). Forward and backward: the shaft whirls round with \
             the rotation or against it; straight-line: its orbit is a line, the mode moving it to and fro along one \
             direction, as on supports stiffer one way than the other."
        )
    };
    MacView {
        curves,
        shapes,
        modes,
        note,
        found_at,
        auto,
        sensors: words,
    }
}

/// A MAC against the speed kept to compare with another probe layout's.
#[derive(Clone, Debug, PartialEq)]
pub struct KeptMac {
    /// Its probes, in words.
    pub layout: String,
    /// Each exact mode's MAC, the first leg shown.
    pub curves: Vec<Curve>,
}

/// The probes' layout in words: a custom pair by its first bearing's angles.
pub fn layout_name(state: &MeasureState) -> String {
    if state.layout == Layout::Custom {
        let (a, b) = state.angles.first().copied().unwrap_or(rm::DIAGONAL);
        return format!("Probes at {}° and {}°", number(a, 3), number(b, 3));
    }
    state.layout.name().to_string()
}

/// The MAC shown, kept under its layout's name: the first leg's curves (the coast-down's when only it's shown).
pub fn keep_mac(mv: &MacView, state: &MeasureState) -> KeptMac {
    let solid: Vec<&Curve> = mv.curves.iter().filter(|c| !c.dashed).collect();
    let first = if solid.is_empty() {
        mv.curves.iter().collect()
    } else {
        solid
    };
    let name = layout_name(state);
    KeptMac {
        curves: first
            .into_iter()
            .map(|c| {
                let head = c.label.rsplit_once(',').map_or(c.label.as_str(), |(h, _)| h);
                Curve {
                    label: format!("{head}, {name} (kept)"),
                    ..c.clone()
                }
            })
            .collect(),
        layout: name,
    }
}

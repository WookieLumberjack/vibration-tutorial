//! What the Rotor measurements page shows, `view_models/rotor_measurements.py`: one function per panel, worked out
//! from the state (`rotor_measurements_trials::MeasureState`) and the live run (`live_measurement::LiveMeasurement`).
//!
//! - `compatibility_text`: whether the rotor can be measured here, and why not, in words.
//! - `end_view`: the bearing shown, seen end on: the orbit its two probes draw (their readings solved for x and y,
//!   runout and noise and all), the probes at their angles, the keyphasor mark turning, the heavy spot and the bow.
//! - `waves`: the bearing's raw signals against time, each keyphasor pulse ticked.
//! - `bode`, `polar`: each checked sensor's 1X vectors against the speed, both legs, beside the steady curve.
//! - `band`: the fit's band, as set or round the run's peaks.
//! - `readout`: the run in words.
//!
//! The fit's and the MAC's views come with the next part of the port.
//!
//! Working on it: each item mirrors its Python; `tests/rotor_measurements_views.rs` holds them to
//! `tests/golden/rotor_measurements_views.json` (the opening and every trial, run on the app's own draws).

use faer::c64;

use crate::live_measurement::{LiveMeasurement, Stage};
use crate::rotor_builder::{TWO_PI, assemble};
use crate::rotor_measurements::{self as rm, Compatibility, Kind, Sensor};
use crate::rotor_measurements_trials::{Legs, MeasureState, Tracking};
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

/// The steady 1X vectors from slow roll to the top speed: the curve a slow enough run follows (rpm, [speed][sensor]).
pub fn exact(run: &LiveMeasurement) -> (Vec<f64>, Vec<Vec<c64>>) {
    let rotor = &run.live.rotor;
    let (top, slow) = (run.top, run.slow);
    let mut rpm = linspace(slow, top, EXACT_POINTS);
    for c in rm::compatibility(rotor, top).criticals {
        rpm.extend(linspace(0.9 * c.rpm, 1.1 * c.rpm, EXACT_POINTS / 2));
    }
    let mut rpm: Vec<f64> = rpm.into_iter().map(|x| x.clamp(slow, top)).collect();
    rpm.sort_by(f64::total_cmp);
    rpm.dedup();
    let sensors = rm::sensors(rotor, &run.setup.angles, run.setup.distance);
    let assembly = assemble(rotor).expect("a rotor the run was made from");
    let v = rm::steady_vectors(&assembly, &sensors, &rpm, run.setup.bow, run.setup.push);
    (rpm, v)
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
    let curves = curves(run, state, &ex, |v, _| v);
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
    let curves = curves(run, state, &ex, |v, s| on_polar(&v, s.angle));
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
    let c = rm::compatibility(&run.live.rotor, run.top);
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

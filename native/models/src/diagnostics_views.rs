//! What the Machinery diagnostics page shows, `view_models/diagnostics.py`: one function per panel, worked out from
//! the live machine (`live_machine::LiveMachine`).
//!
//! - `body`: the machine now, or at a scrubbed time: the pinion's and the wheel's angles, the bearing's cage and
//!   balls, where its defect is and how lately a ball struck it, the accelerometer's reading, a knock's ring, the
//!   disk's whirl (magnified), a crack's opening and a hot journal's bow.
//! - `strip`: the accelerometer's record over the last `STRIP_S`.
//! - `run_up`: the Run-up tab's frequency and order maps (dB below their peak, on a grid of speeds), and the 1X and
//!   2X tracked against their steady curves.
//! - `gear_bearing`: the Gear & bearing tab: the casing's spectrum (whole, round the mesh with its sidebands, or the
//!   cepstrum), the envelope's spectrum with the defect's lines and sidebands, and the kurtosis.
//! - `shaft`: the Shaft tab: the probes' orbit, the 1X vector's polar trend and the 1X, 2X and 3X against the speed.
//! - `readout`: what the run is doing, in words.

use std::f64::consts::{PI, TAU};

use crate::diagnostics::{self as dg, BLOCK, BearingFault, Casing, FS, GearFault};
use crate::live_machine::{DISK, LiveMachine, ShaftFault};
use crate::live_rotor::col;
use crate::rotor_simulator::RPM;
use crate::text::{fixed, fmt, number};

/// s of the accelerometer's record the strip shows.
pub const STRIP_S: f64 = 0.2;
/// s a strike's flash takes to fade.
pub const FLASH_S: f64 = 0.005;
/// s a knock's ring is drawn for.
pub const KNOCK_S: f64 = 0.15;
/// m: the disk's whirl drawn a whole unit.
pub const WHIRL: f64 = 100e-6;
/// The wheel's teeth to the pinion's.
pub const WHEEL_RATIO: f64 = 1.5;
/// The whole spectrum's reach (Hz).
pub const TOP_HZ: f64 = 5000.0;
/// Each side of the mesh.
pub const SIDEBANDS: i32 = 6;
pub const ENVELOPE_TOP_HZ: f64 = 500.0;
pub const CEPSTRUM_TOP_S: f64 = 0.1;
/// The maps' color range below their peak (dB).
pub const MAP_DB: f64 = 50.0;
pub const MAP_TOP_HZ: f64 = 300.0;
pub const MAP_TOP_ORDER: f64 = 6.0;
/// The maps' grid of speeds.
pub const MAP_SPEEDS: usize = 160;
/// s of the probes' record the orbit shows, at least: more at a slow speed, so it holds `ORBIT_REVS` turns
/// (`orbit_seconds`).
pub const ORBIT_S: f64 = 0.2;
/// The turns the orbit holds at least (at 60 rpm a fixed 0.2 s showed a fifth of one).
pub const ORBIT_REVS: f64 = 2.0;
/// s of the record the orbit shows at most (stopped, or turning very slowly).
pub const ORBIT_MAX_S: f64 = 4.0;

/// s of the probes' record the orbit shows at `rpm`: `ORBIT_REVS` turns, between `ORBIT_S` and `ORBIT_MAX_S`.
pub fn orbit_seconds(rpm: f64) -> f64 {
    if rpm <= 0.0 {
        ORBIT_MAX_S
    } else {
        (ORBIT_REVS * 60.0 / rpm).clamp(ORBIT_S, ORBIT_MAX_S)
    }
}
/// Revolutions of a run-up before its maps are drawn.
pub const MIN_REVS: f64 = 16.0;

// ----------------------------------------------------------------- the body
#[derive(Debug, Clone, PartialEq)]
pub struct BodyView {
    /// rad: the pinion's angle (the shaft's), counterclockwise.
    pub pinion: f64,
    /// rad: the wheel's, turning the other way, slower by the teeth's ratio.
    pub wheel: f64,
    pub teeth: u32,
    pub wheel_teeth: u32,
    pub gear: GearFault,
    /// rad: the bearing's cage, and its balls on it.
    pub cage: f64,
    pub balls: u32,
    /// rad: where the bearing's defect is, from the bottom (the load zone); None without one.
    pub defect: Option<f64>,
    pub bearing: BearingFault,
    /// 1 as a ball strikes it, fading to 0 over FLASH_S.
    pub flash: f64,
    /// 1 as the casing is knocked, fading over KNOCK_S.
    pub knock: f64,
    /// m/s²: the accelerometer, now.
    pub acceleration: f64,
    /// The disk's x, y about where it hangs, in WHIRL.
    pub whirl: (f64, f64),
    pub shaft: ShaftFault,
    /// 0 to 1: a crack's opening (its mouth at the bottom, the shaft's weight opening it).
    pub crack_open: f64,
    /// 0 to 1: a hot journal's bow, against WHIRL.
    pub hot: f64,
}

fn last_before(t: &[f64], at: f64) -> usize {
    t.partition_point(|s| *s <= at).saturating_sub(1)
}

/// The machine now, or as recorded at time `at` (a scrub's).
pub fn body(live: &LiveMachine, at: Option<f64>) -> BodyView {
    let now = at.unwrap_or(live.t());
    let sig = live.signal();
    let (mut theta, mut accel) = (live.live.sim.phase, 0.0);
    if !sig.t.is_empty() {
        let i = at.map_or(sig.t.len() - 1, |a| last_before(&sig.t, a));
        accel = sig.rows[i][0];
        if at.is_some() {
            theta = sig.rows[i][1];
        }
    }
    let r = &live.live.record;
    let row = match at {
        Some(a) if !r.t.is_empty() => r.rows[last_before(&r.t, a)],
        _ => live.live.last(),
    };
    let c = &live.casing;
    let teeth = c.teeth;
    let wheel_teeth = (WHEEL_RATIO * f64::from(teeth)).round_ties_even() as u32;
    let since = live
        .impacts()
        .iter()
        .rev()
        .find(|s| **s <= now)
        .map_or(f64::INFINITY, |s| now - s);
    let knock = live
        .knocks
        .iter()
        .rev()
        .find(|k| **k <= now)
        .map_or(0.0, |k| (1.0 - (now - k) / KNOCK_S).max(0.0));
    let crack_open = if live.fault == ShaftFault::Crack {
        0.5 * (1.0 - theta.cos())
    } else {
        0.0
    };
    let hot = if live.fault == ShaftFault::Morton {
        (live.live.sim.film_bow.norm() / WHIRL).min(1.0)
    } else {
        0.0
    };
    BodyView {
        pinion: theta,
        wheel: -theta * f64::from(teeth) / f64::from(wheel_teeth) + PI / f64::from(wheel_teeth),
        teeth,
        wheel_teeth,
        gear: c.gear,
        cage: live.cage_angle(Some(theta)),
        balls: c.bearing.balls,
        defect: live.defect_angle(Some(theta)),
        bearing: c.bearing_fault,
        flash: (1.0 - since / FLASH_S).max(0.0),
        knock,
        acceleration: accel,
        whirl: (row[col("xD")] / WHIRL, row[col("yD")] / WHIRL),
        shaft: live.fault,
        crack_open,
        hot,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StripView {
    pub t: Vec<f64>,
    /// m/s²: the accelerometer.
    pub x: Vec<f64>,
}

pub fn strip(live: &LiveMachine, seconds: f64) -> StripView {
    let sig = live.signal();
    let i = sig.window_start(seconds);
    StripView {
        t: sig.t[i..].to_vec(),
        x: sig.rows[i..].iter().map(|r| r[0]).collect(),
    }
}

// ----------------------------------------------------------------- the Run-up tab
#[derive(Debug, Clone, PartialEq)]
pub struct MapImage {
    /// The image's speed range (its columns, MAP_SPEEDS of them), rpm.
    pub rpm: (f64, f64),
    /// Its rows' range: Hz, or orders.
    pub axis: (f64, f64),
    /// A row a line, a column a speed: dB below the map's peak, clipped at -MAP_DB.
    pub db: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RunUpView {
    /// None until the run-up has MIN_REVS.
    pub frequency: Option<MapImage>,
    pub order: Option<MapImage>,
    /// The tracked orders' speeds (rpm).
    pub rpm: Vec<f64>,
    /// m/s²: the 1X and 2X tracked.
    pub one: Vec<f64>,
    pub two: Vec<f64>,
    pub steady_rpm: Vec<f64>,
    /// And their steady curves.
    pub steady_one: Vec<f64>,
    pub steady_two: Vec<f64>,
    /// Hz: the casing's low mode.
    pub mode_hz: f64,
    pub note: String,
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let step = (b - a) / (n - 1) as f64;
    (0..n)
        .map(|k| if k == n - 1 { b } else { a + k as f64 * step })
        .collect()
}

/// The blocks' spectra on a grid of MAP_SPEEDS speeds (rpm), each the block nearest it in speed, up to `top`.
fn gridded(speed: &[f64], axis: &[f64], amp: &[Vec<f64>], top: f64) -> MapImage {
    let rpm: Vec<f64> = speed.iter().map(|s| s * 60.0).collect();
    let lo = rpm.iter().copied().fold(f64::INFINITY, f64::min);
    let mut hi = rpm.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if hi - lo < 1.0 {
        hi = lo + 1.0;
    }
    let grid = linspace(lo, hi, MAP_SPEEDS);
    let mut order: Vec<usize> = (0..rpm.len()).collect();
    order.sort_by(|&a, &b| rpm[a].total_cmp(&rpm[b]));
    let sorted: Vec<f64> = order.iter().map(|&i| rpm[i]).collect();
    let columns: Vec<usize> = grid
        .iter()
        .map(|g| order[sorted.partition_point(|r| r < g).min(rpm.len() - 1)])
        .collect();
    let rows: Vec<usize> = (0..axis.len()).filter(|&j| axis[j] <= top).collect();
    let a: Vec<Vec<f64>> = rows
        .iter()
        .map(|&j| columns.iter().map(|&b| amp[b][j]).collect())
        .collect();
    let peak = a.iter().flatten().copied().fold(0.0, f64::max);
    let db = a
        .iter()
        .map(|row| {
            row.iter()
                .map(|v| {
                    if peak > 0.0 {
                        (20.0 * (v.max(1e-12) / peak).log10()).max(-MAP_DB)
                    } else {
                        -MAP_DB
                    }
                })
                .collect()
        })
        .collect();
    MapImage {
        rpm: (lo, hi),
        axis: (axis[rows[0]], axis[rows[rows.len() - 1]]),
        db,
    }
}

fn argmax(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .fold(
            (0, f64::NEG_INFINITY),
            |(bi, bv), (i, &x)| if x > bv { (i, x) } else { (bi, bv) },
        )
        .0
}

pub fn run_up(live: &LiveMachine) -> RunUpView {
    let rec = live.run_record();
    let c = &live.casing;
    let revs = if rec.t.len() > 1 {
        (rec.theta[rec.theta.len() - 1] - rec.theta[0]) / TAU
    } else {
        0.0
    };
    let top_speed = rec.speed.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if revs < MIN_REVS || top_speed <= 0.0 {
        let note = if live.run_from() == 0.0 {
            "Press Run up: the maps build as the shaft runs up."
        } else {
            "Running up: the maps start once the shaft has turned a few times."
        };
        return RunUpView {
            frequency: None,
            order: None,
            rpm: Vec::new(),
            one: Vec::new(),
            two: Vec::new(),
            steady_rpm: Vec::new(),
            steady_one: Vec::new(),
            steady_two: Vec::new(),
            mode_hz: c.mode,
            note: note.into(),
        };
    }
    let fm = dg::frequency_map(&rec, 512);
    let om = dg::order_map(&rec, dg::PER_REV, dg::REVS);
    let (one, two) = (dg::order_track(&om, 1.0), dg::order_track(&om, 2.0));
    let lo = rec.speed.iter().copied().fold(f64::INFINITY, f64::min);
    let fine = linspace(lo, top_speed.max(lo + 1e-3), 400);
    let s1: Vec<f64> = fine.iter().map(|&f| c.steady(1, f)).collect();
    let s2: Vec<f64> = fine.iter().map(|&f| c.steady(2, f)).collect();
    let i = argmax(&one);
    let j = argmax(&s1);
    let note = format!(
        "From {} to {} rpm. Tracked, the 1X peaks at {} m/s² at {} rpm, crossing the casing's {} Hz mode; its steady \
         curve peaks at {} at {} rpm.",
        number((lo * 60.0).round(), 4), // the start to the whole rpm, not "0.04883" (#950 A11)
        number(top_speed * 60.0, 4),
        number(one[i], 3),
        number(om.speed[i] * 60.0, 4),
        number(c.mode, 3),
        number(s1[j], 3),
        number(fine[j] * 60.0, 4)
    );
    RunUpView {
        frequency: Some(gridded(&fm.speed, &fm.axis, &fm.amplitude, MAP_TOP_HZ)),
        order: Some(gridded(&om.speed, &om.axis, &om.amplitude, MAP_TOP_ORDER)),
        rpm: om.speed.iter().map(|s| s * 60.0).collect(),
        one,
        two,
        steady_rpm: fine.iter().map(|f| f * 60.0).collect(),
        steady_one: s1,
        steady_two: s2,
        mode_hz: c.mode,
        note,
    }
}

// ----------------------------------------------------------------- the Gear & bearing tab
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GearView {
    /// A block's worth of record since the last change.
    pub ready: bool,
    /// The spectrum (whole, or round the mesh), m/s².
    pub freqs: Vec<f64>,
    pub amplitude: Vec<f64>,
    /// Hz: the mesh's harmonics.
    pub mesh: [f64; 3],
    /// Round the mesh: its sidebands' frequencies and amplitudes.
    pub side_f: Vec<f64>,
    pub side_a: Vec<f64>,
    /// The cepstrum (s), empty unless asked.
    pub quefrency: Vec<f64>,
    pub cepstrum: Vec<f64>,
    /// s: 1/the shaft's speed and its multiples.
    pub rahmonics: Vec<f64>,
    /// s: 1/the mesh.
    pub mesh_period: f64,
    /// The envelope's spectrum, m/s².
    pub env_f: Vec<f64>,
    pub env_a: Vec<f64>,
    /// Hz: the defect's frequency and its harmonics (none without one).
    pub defect_lines: Vec<f64>,
    /// And its sidebands.
    pub env_side_f: Vec<f64>,
    pub env_side_a: Vec<f64>,
    pub kurtosis: f64,
    pub note: String,
}

/// The pairs of (f, a) with `keep(f)`.
fn kept(f: &[f64], a: &[f64], keep: impl Fn(f64) -> bool) -> (Vec<f64>, Vec<f64>) {
    f.iter()
        .zip(a)
        .filter(|(f, _)| keep(**f))
        .map(|(f, a)| (*f, *a))
        .unzip()
}

/// The tab's panels from the record since the last change: `view` 0 the whole spectrum, 1 round the mesh, 2 the
/// cepstrum (`diagnostics_trials::VIEWS`).
pub fn gear_bearing(live: &LiveMachine, band: (f64, f64), view: usize) -> GearView {
    let (_, x) = live.recent(crate::live_machine::SIGNAL_S);
    gear_bearing_of(&x, live.rpm() / 60.0, &live.casing, band, view)
}

/// `gear_bearing` from what it reads of the machine, moved in: the casing's record since the last change (its last
/// `SIGNAL_S`), the speed (Hz) and the casing. About 8 ms over a full record, so the page works it out off the frame
/// (`jobs::Worker`).
pub fn gear_bearing_of(x: &[f64], speed: f64, c: &Casing, band: (f64, f64), view: usize) -> GearView {
    let mesh = [1.0, 2.0, 3.0].map(|h| h * f64::from(c.teeth) * speed);
    if x.len() < BLOCK || speed <= 0.0 {
        let note = if speed <= 0.0 {
            "Start it: the spectra build from the accelerometer's record.".to_string()
        } else {
            format!(
                "Filling: {} of {} s since the last change.",
                fixed(x.len() as f64 / FS, 2),
                fixed(BLOCK as f64 / FS, 2)
            )
        };
        return GearView {
            mesh,
            kurtosis: f64::NAN,
            note,
            ..GearView::default()
        };
    }
    let sp = dg::amplitude_spectrum(x, FS, BLOCK).expect("a block");
    let (mut freqs, mut amp) = kept(&sp.freqs, &sp.amplitude, |f| f <= TOP_HZ);
    let (mut side_f, mut side_a) = (Vec::new(), Vec::new());
    if view == 1 {
        let (k, a) = dg::sidebands(&sp.freqs, &sp.amplitude, mesh[0], speed, SIDEBANDS);
        side_f = k.iter().map(|&k| mesh[0] + f64::from(k) * speed).collect();
        side_a = a;
        let reach = (f64::from(SIDEBANDS) + 1.5) * speed;
        (freqs, amp) = kept(&freqs, &amp, |f| (f - mesh[0]).abs() <= reach);
    }
    let (mut q, mut cep, mut rahmonics) = (Vec::new(), Vec::new(), Vec::new());
    if view == 2 {
        let (qq, cc) = dg::cepstrum(x, FS, BLOCK).expect("a block");
        (q, cep) = kept(&qq, &cc, |q| q > 1e-3 && q <= CEPSTRUM_TOP_S);
        rahmonics = (1..4)
            .map(|k| f64::from(k) / speed)
            .filter(|r| *r <= CEPSTRUM_TOP_S)
            .collect();
    }
    let env = dg::envelope_spectrum(x, FS, band, BLOCK).expect("a block");
    let (env_f, env_a) = kept(&env.freqs, &env.amplitude, |f| f > 0.0 && f <= ENVELOPE_TOP_HZ);
    let defect = c.defect_ratio() * speed;
    let lines: Vec<f64> = if defect != 0.0 {
        (1..5)
            .map(|h| f64::from(h) * defect)
            .filter(|f| *f <= ENVELOPE_TOP_HZ)
            .collect()
    } else {
        Vec::new()
    };
    let (mut es_f, mut es_a) = (Vec::new(), Vec::new());
    let fm = c.modulation_ratio() * speed;
    if defect != 0.0 && fm != 0.0 {
        let (k, a) = dg::sidebands(&env.freqs, &env.amplitude, defect, fm, 1);
        es_f = k.iter().map(|&k| defect + f64::from(k) * fm).collect();
        es_a = a;
    }
    // as `LiveMachine::kurtosis` reads them: the whole record, and the record band-passed
    let (kurt, band_kurt) = (dg::kurtosis(x), dg::kurtosis(&dg::band_pass(x, FS, band)));
    let mut note = format!(
        "From the last {} s. Kurtosis {} over the whole record and {} in the band (3 for noise). The mesh at {} Hz.",
        fixed(x.len() as f64 / FS, 1),
        fixed(kurt, 1),
        fixed(band_kurt, 1),
        number(mesh[0], 5)
    );
    if defect != 0.0 {
        let name = match c.bearing_fault {
            BearingFault::Outer => "BPFO",
            BearingFault::Inner => "BPFI",
            _ => "2 × BSF",
        };
        let found = dg::line_amplitude(&env.freqs, &env.amplitude, defect);
        note += &format!(
            " {name} = {} Hz: the envelope reads {} m/s² there.",
            number(defect, 4),
            number(found, 2)
        );
    }
    GearView {
        ready: true,
        freqs,
        amplitude: amp,
        mesh,
        side_f,
        side_a,
        quefrency: q,
        cepstrum: cep,
        rahmonics,
        mesh_period: 1.0 / mesh[0],
        env_f,
        env_a,
        defect_lines: lines,
        env_side_f: es_f,
        env_side_a: es_a,
        kurtosis: kurt,
        note,
    }
}

// ----------------------------------------------------------------- the Shaft tab
#[derive(Debug, Clone, PartialEq)]
pub struct ShaftView {
    /// µm: the probes at the disk over the last `orbit_seconds`, about where it hangs.
    pub orbit_x: Vec<f64>,
    pub orbit_y: Vec<f64>,
    /// The 1X vector (µm, its x probe's), a revolution a point.
    pub trend_re: Vec<f64>,
    pub trend_im: Vec<f64>,
    /// The 1X, 2X and 3X (µm, the y probe's) against the speed (rpm), since the shaft last changed.
    pub rpm: Vec<f64>,
    pub orders: [Vec<f64>; 3],
    pub note: String,
}

pub fn shaft(live: &LiveMachine) -> ShaftView {
    let (_, x, y) = live.orbit(orbit_seconds(live.rpm()));
    let (_, _, v) = live.trend("x");
    let sweep = &live.live.sweeps.last().expect("a sweep from the start").sweep;
    let order = |k: usize| -> Vec<f64> { sweep.trace(DISK, "y", k).1.iter().map(|z| z.norm() * 1e6).collect() };
    let note = match v.last() {
        None => "Start it: the probes read the shaft as it turns.".to_string(),
        Some(last) => format!(
            "1X at the disk {} µm, lagging the mark by {}°, over {} revolutions since the shaft last changed.",
            number(last.norm() * 1e6, 3),
            fixed((-last.arg().to_degrees()).rem_euclid(360.0), 0),
            v.len()
        ),
    };
    ShaftView {
        orbit_x: x.iter().map(|v| v * 1e6).collect(),
        orbit_y: y.iter().map(|v| v * 1e6).collect(),
        trend_re: v.iter().map(|z| z.re * 1e6).collect(),
        trend_im: v.iter().map(|z| z.im * 1e6).collect(),
        rpm: sweep.speed.iter().map(|w| w * RPM).collect(),
        orders: [order(1), order(2), order(3)],
        note,
    }
}

/// The speed, a run-up under way, and a trip.
pub fn readout(live: &LiveMachine) -> String {
    let rpm = live.rpm();
    if live.live.tripped {
        return format!(
            "Tripped at {} rpm: the disk's whirl grew past {}, and the protection stopped the run. Start runs it again \
             from rest.",
            number(rpm, 4),
            fmt(live.live.trip.unwrap_or(0.0), "m")
        );
    }
    let mut speed = format!("{} rpm ({} Hz)", number(rpm, 4), number(rpm / 60.0, 4));
    let set = live.live.set_rpm();
    if (set - rpm).abs() > 0.5 {
        let verb = if live.run_from() > 0.0 && live.t() > live.run_from() {
            "running up"
        } else {
            "heading"
        };
        speed += &format!(", {verb} to {}", number(set, 4));
    }
    speed + "."
}

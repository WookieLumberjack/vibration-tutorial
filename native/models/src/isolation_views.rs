//! What each of Vibration isolation's panels shows: `view_models/isolation.py`, which this mirrors (its docstring
//! has the rules). `mount_info` under the boxes; the Transmissibility tab, built by hand from the dwells (`t_view`,
//! a sweep's speeds `sweep_speeds`); the Floor force tab, built as the speed runs up and down (`force_view`); the
//! readout once a speed's T has landed (`steady_note`); and the Design chart (`design_note`, `chart`).

use crate::isolation::{G, Isolator, Mount, deflection_for};
use crate::isolation_trials::IsolationTrial;
use crate::live_isolation::{FLOOR_AMPLITUDE, Shaking};
use crate::oscillator::{TWO_PI, geomspace};
use crate::plot::Curve;
use crate::recorder::Point;
use crate::text::{db, fmt, number, number_with};

/// The damping ratios drawn behind the isolator's own curve.
pub const FAMILY: [f64; 4] = [0.0, 0.1, 0.3, 0.7];
pub const RATIOS: (f64, f64, usize) = (0.1, 20.0, 1500); // the Transmissibility tab's f/f_n, log-spaced
pub const CHART_SPEEDS: (f64, f64, usize) = (5.0, 200.0, 200); // Hz on the design chart, log-spaced
pub const CHART_LEVELS: [f64; 5] = [0.5, 0.8, 0.9, 0.95, 0.99];
/// The transmissibility plot's y range, as log₁₀.
pub const T_RANGE: (f64, f64) = (-4.0, 1.477_121_254_719_662_4);
/// × f_n: a sweep's speeds.
pub const SWEEP_SPAN: (f64, f64) = (0.4, 5.0);
pub const SWEEP_POINTS: usize = 12;

/// What a measured point belongs to: the isolator (its speed and unbalance aside) and what shook.
pub type Key = (Isolator, Shaking);

fn ratios() -> Vec<f64> {
    geomspace(RATIOS.0, RATIOS.1, RATIOS.2)
}

/// The mounts' k, c and f<sub>n</sub>, under their boxes (rich text).
pub fn mount_info(iso: &Isolator) -> String {
    let f_n = iso.natural_hz();
    format!(
        "k = {}, c = {}, f<sub>n</sub> = {} Hz ({:.0} rpm); running at r = {}.",
        crate::text::fmt_with(iso.stiffness(), "N/m", 4, "k", "n", false),
        crate::text::fmt_with(iso.damping(), "N·s/m", 4, "k", "n", false),
        number(f_n, 4),
        60.0 * f_n,
        number(iso.speed_hz() / f_n, 3)
    )
}

fn verdict(t: f64) -> String {
    if t < 1.0 {
        format!("isolation {} % ({} dB)", number(100.0 * (1.0 - t), 3), number(db(t), 3))
    } else {
        format!(
            "amplified {} times ({} dB)",
            number(t, 3),
            number_with(db(t), 3, false, true)
        )
    }
}

/// The readout at a steady speed whose T was measured.
pub fn steady_note(iso: &Isolator, t: f64, shaking: Shaking) -> String {
    if shaking == Shaking::Floor {
        return format!(
            "Steady at {:.0} rpm: the floor moves ±{} and the machine ±{}: T = {}, {}.",
            iso.rpm,
            fmt(FLOOR_AMPLITUDE, "m"),
            fmt(t * FLOOR_AMPLITUDE, "m"),
            number(t, 3),
            verdict(t)
        );
    }
    let f = iso.force_at(iso.speed_hz());
    let x = iso.response(&[iso.speed_hz()])[0].0.norm() * f;
    format!(
        "At {:.0} rpm the unbalance pulls with {}; {} reaches the floor: T = {}, {}. The machine moves ±{}.",
        iso.rpm,
        fmt(f, "N"),
        fmt(t * f, "N"),
        number(t, 3),
        verdict(t),
        fmt(x, "m")
    )
}

// ------------------------------------------------------------------ the Transmissibility tab

#[derive(Clone, Debug, PartialEq)]
pub struct TView {
    pub machine: Curve,     // the points measured with the machine shaking: T against f/f_n
    pub floor: Curve,       // with the floor shaking
    pub earlier: Curve,     // points from before a change, against their own f/f_n
    pub isolator: Curve,    // this isolator's theory (empty unless shown)
    pub family: Vec<Curve>, // plain mounts at FAMILY's ζ (empty unless shown)
    pub speed: f64,         // the running speed over f_n (the drag line's)
    pub note: String,
}

fn finite(t: Vec<f64>) -> Vec<f64> {
    t.into_iter()
        .map(|v| if v.is_finite() { v } else { f64::NAN })
        .collect()
}

/// The Transmissibility tab: `points` are every measured point, each keyed (isolator, what shook).
pub fn t_view(state: &IsolationTrial, points: &[Point<Key>], theory: bool) -> TView {
    let iso = state.isolator();
    let f_n = iso.natural_hz();
    let now = state.key();
    let mut machine: Vec<&Point<Key>> = Vec::new();
    let mut floor: Vec<&Point<Key>> = Vec::new();
    let mut earlier: Vec<(f64, f64)> = Vec::new();
    for p in points {
        let (k, shaking) = p.key;
        if k == now {
            match shaking {
                Shaking::Machine => machine.push(p),
                Shaking::Floor => floor.push(p),
            }
        } else {
            earlier.push((p.freq_hz / k.natural_hz(), p.response.norm()));
        }
    }
    let curve = |ps: &mut Vec<&Point<Key>>| {
        ps.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));
        Curve::new(
            ps.iter().map(|p| p.freq_hz / f_n).collect(),
            ps.iter().map(|p| p.response.norm()).collect(),
        )
    };
    let (mut family, mut own) = (Vec::new(), Curve::empty());
    if theory {
        let r = ratios();
        let mut f: Vec<f64> = r.iter().map(|r| r * f_n).collect();
        if iso.zeta == 0.0 {
            f.retain(|f| (f / f_n - 1.0).abs() > 1e-9);
        }
        own = Curve::new(f.iter().map(|f| f / f_n).collect(), iso.transmissibility(&f));
        let fr: Vec<f64> = r.iter().map(|r| r * f_n).collect();
        family = FAMILY
            .iter()
            .map(|z| {
                let plain = Isolator {
                    zeta: *z,
                    mount: Mount::Viscous,
                    block: 0.0,
                    ..iso
                };
                Curve::new(r.clone(), finite(plain.transmissibility(&fr)))
            })
            .collect();
    }
    let n = machine.len() + floor.len();
    let mut note = if n == 0 {
        "Run the machine at a steady speed: once the mounts' own ring has died away, its T lands here. Sweep steps \
         the speed across the resonance and dwells at each."
            .to_string()
    } else {
        let both = !machine.is_empty() && !floor.is_empty();
        format!(
            "{n} speed{} measured on these mounts{}",
            if n > 1 { "s" } else { "" },
            if both {
                ": the machine's (●) and the floor's (◆) fall on one curve."
            } else {
                "."
            }
        )
    };
    if theory {
        note += " The theory: bold, this isolator; thin, plain mounts at ζ = 0, 0.1, 0.3 and 0.7.";
    }
    earlier.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    TView {
        machine: curve(&mut machine),
        floor: curve(&mut floor),
        earlier: Curve::new(
            earlier.iter().map(|e| e.0).collect(),
            earlier.iter().map(|e| e.1).collect(),
        ),
        isolator: own,
        family,
        speed: iso.speed_hz() / f_n,
        note,
    }
}

/// A sweep's speeds (rpm), from SWEEP_SPAN's first to its second × f<sub>n</sub>, log-spaced.
pub fn sweep_speeds(state: &IsolationTrial) -> Vec<f64> {
    let f_n = state.isolator().natural_hz();
    geomspace(SWEEP_SPAN.0 * f_n, SWEEP_SPAN.1 * f_n, SWEEP_POINTS)
        .iter()
        .map(|f| 60.0 * f)
        .collect()
}

// ------------------------------------------------------------------ the Floor force tab

#[derive(Clone, Debug, PartialEq)]
pub struct ForceView {
    pub built: Curve, // each whole turn's largest force on the floor (N) against its speed (rpm), or the motion
    pub rigid: Curve, // what a rigid mount would pass (the unbalance's own force), or the floor's motion
    pub theory: Curve, // the steady amplitude through these mounts (empty unless shown)
    pub rpm_range: (f64, f64),
    pub title: String, // the y axis
    pub unit: String,
    pub names: (String, String), // the built curve's and the rigid's, for the legend
    pub note: String,
}

/// The Floor force tab: `rpm` and `peaks`, each turn's, from `live_isolation::by_speed`.
pub fn force_view(state: &IsolationTrial, rpm: &[f64], peaks: &[f64], theory: bool) -> ForceView {
    let iso = state.isolator();
    let most = rpm.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let built_top = if rpm.is_empty() { 0.0 } else { most * 1.05 };
    let top = (1.25 * iso.rpm).max(built_top).max(2.5 * 60.0 * iso.natural_hz());
    let (start, step) = (top / 400.0, (top - top / 400.0) / 399.0); // np.linspace(top / 400, top, 400)
    let mut grid: Vec<f64> = (0..400).map(|i| i as f64 * step + start).collect();
    grid[399] = top;
    if iso.zeta == 0.0 {
        grid.retain(|g| (g / 60.0 / iso.natural_hz() - 1.0).abs() > 1e-6);
    }
    let fr: Vec<f64> = grid.iter().map(|g| g / 60.0).collect();
    let floor = state.shaking == Shaking::Floor;
    let rigid: Vec<f64> = if floor {
        vec![FLOOR_AMPLITUDE; grid.len()]
    } else {
        fr.iter().map(|f| iso.force_at(*f)).collect()
    };
    let steady = if theory {
        let t = iso.transmissibility(&fr);
        Curve::new(grid.clone(), t.iter().zip(&rigid).map(|(t, r)| t * r).collect())
    } else {
        Curve::empty()
    };
    let unit = if floor { "m" } else { "N" };
    let note = if rpm.is_empty() {
        "Run the machine up (or down) through its mounts' resonance: each turn's largest swing lands here.".to_string()
    } else {
        let i = peaks
            .iter()
            .enumerate()
            .fold(0, |best, (j, v)| if *v > peaks[best] { j } else { best });
        format!(
            "Largest so far: {} at {:.0} rpm (f<sub>n</sub> is at {:.0} rpm).",
            fmt(peaks[i], unit),
            rpm[i],
            60.0 * iso.natural_hz()
        )
    };
    let (title, names) = if floor {
        ("Machine's motion", ("the machine", "the floor's motion"))
    } else {
        ("Force on the floor", ("on these mounts", "rigid mount (mₑeΩ²)"))
    };
    ForceView {
        built: Curve::new(rpm.to_vec(), peaks.to_vec()),
        rigid: Curve::new(grid, rigid),
        theory: steady,
        rpm_range: (0.0, top),
        title: title.into(),
        unit: unit.into(),
        names: (names.0.into(), names.1.into()),
        note,
    }
}

// ------------------------------------------------------------------ the Design chart tab

#[derive(Clone, Debug, PartialEq)]
pub struct Chart {
    pub levels: Vec<Curve>, // the sag each of CHART_LEVELS needs against the speed (rpm)
    pub now: Curve,         // this machine
    pub rpm_range: (f64, f64),
    pub note: String,
}

/// The sag undamped one-stage mounts need to isolate `target` (a fraction) at the machine's speed ("" if no sag
/// can).
pub fn design_note(iso: &Isolator, target: f64) -> String {
    let Some(d) = deflection_for(iso.speed_hz(), target) else {
        return String::new();
    };
    format!(
        "{} % at {:.0} rpm needs f<sub>n</sub> ≤ {} Hz: a sag of {} mm or more (undamped, one stage).",
        number(100.0 * target, 4),
        iso.rpm,
        number((G / d).sqrt() / TWO_PI, 3),
        number(1e3 * d, 3)
    )
}

pub fn chart(iso: &Isolator) -> Chart {
    let speeds = geomspace(CHART_SPEEDS.0, CHART_SPEEDS.1, CHART_SPEEDS.2);
    let rpm: Vec<f64> = speeds.iter().map(|f| 60.0 * f).collect();
    let t = iso.at_speed().2;
    let levels = CHART_LEVELS
        .iter()
        .map(|level| {
            Curve::new(
                rpm.clone(),
                speeds
                    .iter()
                    .map(|f| 1e3 * deflection_for(*f, *level).expect("a level in (0, 1)"))
                    .collect(),
            )
        })
        .collect();
    let how = if t < 1.0 {
        format!("isolating {} %", number(100.0 * (1.0 - t), 3))
    } else {
        format!("amplified {} times", number(t, 3))
    };
    Chart {
        levels,
        now: Curve::point(iso.rpm, 1e3 * iso.deflection),
        rpm_range: (rpm[0], rpm[rpm.len() - 1]),
        note: format!(
            "This machine: {:.0} rpm on {} mm mounts, {how} with its damping and kind. Above a line, better \
             isolated than it.",
            iso.rpm,
            number(1e3 * iso.deflection, 3)
        ),
    }
}

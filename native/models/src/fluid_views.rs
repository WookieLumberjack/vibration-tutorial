//! The Fluid–structure page's panels, `view_models/fluid.py`'s, which this mirrors: from the state and the points
//! the run has landed, the Added mass, Sloshing and Damper tabs and the texts (`info`, `readout`, `strip_label`).
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/fluid_views.rs` holds them to
//! `tests/golden/fluid_views.json`, made from scripted runs of the live model.

use std::f64::consts::PI;

use crate::added_mass::{AIR, WATER};
use crate::duffing::linspace;
use crate::fluid_trials::{BREADTH, DAMPER_SPAN, FluidState, Point, RADIUS, STRUCTURE_ZETA};
use crate::live_fluid::{AddedPoint, DwellPoint, Key, Kind, Mode, SloshPoint};
use crate::plot::Curve;
use crate::seismic::geomspace;
use crate::sloshing::{G, damper_response, den_hartog, loaded_frequency, mass_ratio};
use crate::text::{fmt, fmt_with, number};

/// The Damper plot's legend entries, by key: the page maps each to its item.
pub const LEGEND: [(&str, &str); 5] = [
    ("points", "Landed by dwelling"),
    ("earlier", "Before a change"),
    ("with", "With the tank sloshing"),
    ("bare", "Without its water"),
    ("hartog", "Den Hartog's best peak"),
];

fn sig(x: f64) -> String {
    number(x, 3)
}

/// R/R_o across the Added mass tab.
pub fn gaps() -> Vec<f64> {
    linspace(0.0, 0.97, 200)
}

/// ρ_s/ρ_f across it.
pub fn density_ratios() -> Vec<f64> {
    geomspace(0.1, 1e4, 200)
}

/// The Sloshing tab's depths, m.
pub fn depths() -> Vec<f64> {
    geomspace(0.01, 3.0, 200)
}

/// A frequency in Hz, never mHz.
pub fn hz(f: f64) -> String {
    fmt_with(f, "Hz", 3, "k", "", false)
}

/// A mass in kg, or g under 1 kg (never "mkg").
pub fn mass(kg: f64) -> String {
    fmt(1000.0 * kg, "g")
}

pub fn fluid_name(fluid: f64) -> String {
    if fluid == AIR {
        "air".into()
    } else if fluid == WATER {
        "water".into()
    } else {
        format!("a fluid of {} kg/m³", sig(fluid))
    }
}

/// The line under the body's boxes: what it is, without what it will do.
pub fn info(state: &FluidState) -> String {
    let p = state.params();
    if state.body == Kind::Cylinder {
        let mut place = if state.walled {
            format!("in a pipe {} times its radius", sig(state.ratio))
        } else {
            format!("in open {}", fluid_name(state.fluid))
        };
        if state.walled {
            place += &format!(", full of {}", fluid_name(state.fluid));
        }
        return format!(
            "A cylinder {} mm in radius, {} kg a meter, {place}. In vacuum its spring would ring it at {}.",
            sig(1000.0 * RADIUS),
            sig(p.mass()),
            hz(p.dry_hz())
        );
    }
    let tank = p.tank();
    let water = if state.depth > 0.0 {
        format!(
            "{} kg of water, {} m long and {} m across, {} m deep",
            sig(tank.liquid_mass()),
            sig(state.length),
            sig(BREADTH),
            sig(state.depth)
        )
    } else {
        "an empty tank".into()
    };
    if state.body == Kind::TankHeld {
        return format!("The tank holds {water}.");
    }
    format!(
        "The structure, {} t at {} (ζ = {} %), carries {water}.",
        sig(state.structure_mass),
        hz(state.structure_hz),
        sig(100.0 * STRUCTURE_ZETA)
    )
}

/// What the strip plots: the body's displacement, or the surface at the far wall.
pub fn strip_label(state: &FluidState) -> &'static str {
    match state.body {
        Kind::TankHeld => "Surface at the far wall η",
        Kind::Cylinder => "Displacement x",
        Kind::TankOn => "Structure's displacement x",
    }
}

// ------------------------------------------------------------------ the Added mass tab

/// R/R_o: 0 in open fluid.
fn gap(ratio: f64) -> f64 {
    if ratio.is_infinite() { 0.0 } else { 1.0 / ratio }
}

/// C_a against R/R_o: (R_o² + R²)/(R_o² − R²).
pub fn fritz(gap: f64) -> f64 {
    (1.0 + gap * gap) / (1.0 - gap * gap)
}

#[derive(Clone, Debug, PartialEq)]
pub struct AddedView {
    pub coefficient: Curve, // each pluck's C_a against R/R_o
    pub ratio: Curve,       // its frequency over the dry one against ρ_s/ρ_f, at the gap now
    pub ratio_other: Curve, // at other gaps
    pub fritz: Option<Curve>,
    pub open_line: Option<Curve>,
    pub ratio_curve: Option<Curve>,
    pub gap_now: f64,
    pub density_now: f64,
    pub note: String,
}

pub fn added_view(state: &FluidState, points: &[AddedPoint]) -> AddedView {
    let p = state.params();
    let (same, other): (Vec<&AddedPoint>, Vec<&AddedPoint>) = points.iter().partition(|q| q.gap_ratio == p.gap_ratio);
    let theory = state.theory;
    let note = match points.last() {
        None => "Pluck the cylinder: drag it sideways and let go. Once it has rung four times its point lands.".into(),
        Some(q) => {
            let place = if q.gap_ratio.is_infinite() {
                format!("open {}", fluid_name(q.fluid))
            } else {
                format!("R<sub>o</sub>/R = {}", sig(q.gap_ratio))
            };
            format!(
                "Last: in {place}, it rang at {}, {} of its {} in vacuum: m<sub>a</sub> = k/ω² − m = {} a meter, \
                 C<sub>a</sub> = {}.",
                hz(q.natural_hz),
                number(q.frequency_ratio(), 4),
                hz(q.dry_hz),
                mass(q.added),
                number(q.coefficient, 4)
            )
        }
    };
    let gaps = gaps();
    let ratios = density_ratios();
    let c = p.coefficient();
    AddedView {
        coefficient: Curve::new(
            points.iter().map(|q| gap(q.gap_ratio)).collect(),
            points.iter().map(|q| q.coefficient).collect(),
        ),
        ratio: Curve::new(
            same.iter().map(|q| q.density_ratio()).collect(),
            same.iter().map(|q| q.frequency_ratio()).collect(),
        ),
        ratio_other: Curve::new(
            other.iter().map(|q| q.density_ratio()).collect(),
            other.iter().map(|q| q.frequency_ratio()).collect(),
        ),
        fritz: theory.then(|| Curve::new(gaps.clone(), gaps.iter().map(|g| fritz(*g)).collect())),
        open_line: theory.then(|| Curve::new(vec![0.0, 1.0], vec![1.0, 1.0])),
        ratio_curve: theory.then(|| {
            Curve::new(
                ratios.clone(),
                ratios.iter().map(|r| 1.0 / (1.0 + c / r).sqrt()).collect(),
            )
        }),
        gap_now: gap(p.gap_ratio),
        density_now: state.density / state.fluid,
        note,
    }
}

// ------------------------------------------------------------------ the Sloshing tab

/// The first mode's frequency: ω² = gκ tanh κd, κ = π/L.
pub fn slosh_hz(length: f64, depth: f64) -> f64 {
    let k = PI / length;
    (G * k * (k * depth).tanh()).sqrt() / (2.0 * PI)
}

#[derive(Clone, Debug, PartialEq)]
pub struct SloshView {
    pub points: Curve, // each tap's slosh frequency against the depth, at the length now
    pub other: Curve,  // at other lengths
    pub exact: Option<Curve>,
    pub shallow: Option<Curve>, // √(gd)/2L
    pub deep: Option<Curve>,    // √(gπ/L)/2π
    pub depth_now: f64,
    pub note: String,
}

pub fn slosh_view(state: &FluidState, points: &[SloshPoint]) -> SloshView {
    let l = state.length;
    let (same, other): (Vec<&SloshPoint>, Vec<&SloshPoint>) = points.iter().partition(|q| q.length == l);
    let theory = state.theory;
    let note = match points.last() {
        None => {
            "Tap the surface: drag the water at the far wall up or down and let go. After four swings, its point lands."
                .into()
        }
        Some(q) => format!(
            "Last: {} m deep in the {} m tank (d/L = {}), it sloshed at {}.",
            sig(q.depth),
            sig(q.length),
            sig(q.ratio()),
            hz(q.natural_hz)
        ),
    };
    let deep = (G * PI / l).sqrt() / (2.0 * PI);
    let d = depths();
    let curve = |pts: &[&SloshPoint]| {
        Curve::new(
            pts.iter().map(|q| q.depth).collect(),
            pts.iter().map(|q| q.natural_hz).collect(),
        )
    };
    SloshView {
        points: curve(&same),
        other: curve(&other),
        exact: theory.then(|| Curve::new(d.clone(), d.iter().map(|x| slosh_hz(l, *x)).collect())),
        shallow: theory.then(|| Curve::new(d.clone(), d.iter().map(|x| (G * x).sqrt() / (2.0 * l)).collect())),
        deep: theory.then(|| Curve::new(vec![d[0], d[d.len() - 1]], vec![deep, deep])),
        depth_now: state.depth,
        note,
    }
}

// ------------------------------------------------------------------ the Damper tab

/// The frequencies shown: about the structure's, widened to take in the drive and the points.
pub fn damper_span(state: &FluidState, points: &[DwellPoint]) -> (f64, f64) {
    let (lo, hi) = (DAMPER_SPAN.0 * state.structure_hz, DAMPER_SPAN.1 * state.structure_hz);
    let fs = std::iter::once(state.freq_hz).chain(points.iter().map(|q| q.freq_hz));
    let (fmin, fmax) = fs.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), f| (a.min(f), b.max(f)));
    (lo.min(0.95 * fmin), hi.max(1.05 * fmax))
}

#[derive(Clone, Debug, PartialEq)]
pub struct DamperView {
    pub points: Curve,  // the swings landed on this structure and tank, over F/k_s
    pub earlier: Curve, // before a change
    pub with_tank: Option<Curve>,
    pub bare: Option<Curve>,
    pub hartog: Option<Curve>, // Den Hartog's peak √(1 + 2/μ), across
    pub freq_now: f64,
    pub x_span: (f64, f64),
    pub legend: Vec<&'static str>,
    pub note: String,
}

pub fn damper_view(state: &FluidState, points: &[DwellPoint], key: &Key) -> DamperView {
    let p = state.params();
    let (current, earlier): (Vec<&DwellPoint>, Vec<&DwellPoint>) = points.iter().partition(|q| &q.key == key);
    let span = damper_span(state, points);
    let f = linspace(span.0, span.1, 600);
    let theory = state.theory;
    let (structure, damper) = (p.structure(), p.damper());
    let abs = |z: Vec<faer::c64>| z.iter().map(|z| z.norm()).collect::<Vec<f64>>();
    let with_tank = theory.then(|| Curve::new(f.clone(), abs(damper_response(&structure, damper.as_ref(), &f))));
    let bare = theory.then(|| Curve::new(f.clone(), abs(damper_response(&structure, None, &f))));
    let hartog = match (&damper, theory) {
        (Some(d), true) => {
            let top = den_hartog(mass_ratio(&structure, d)).2;
            Some(Curve::new(vec![span.0, span.1], vec![top, top]))
        }
        _ => None,
    };
    let legend = [
        ("points", !current.is_empty()),
        ("earlier", !earlier.is_empty()),
        ("with", with_tank.is_some() && damper.is_some()),
        ("bare", bare.is_some()),
        ("hartog", hartog.is_some()),
    ]
    .into_iter()
    .filter(|(_, shown)| *shown)
    .map(|(name, _)| name)
    .collect();
    let mut note = if state.mode != Mode::Drive {
        "Drive the structure, and hold a frequency until the swing settles: its point lands.".to_string()
    } else if let Some(q) = current.last() {
        format!(
            "Last: steady at {}, the structure swings {} times F/k<sub>s</sub>.",
            hz(q.freq_hz),
            number(q.ratio, 3)
        )
    } else {
        "Hold the frequency until the swing settles (speed the run up): its point lands.".into()
    };
    if let (true, Some(d)) = (theory, &damper) {
        let mu = mass_ratio(&structure, d);
        let (tune, _, _) = den_hartog(mu);
        note += &format!(
            " Its first sloshing mass is μ = {} of the rest; Den Hartog would tune it to {}.",
            number(mu, 3),
            hz(tune * loaded_frequency(&structure, d))
        );
    }
    let curve = |pts: &[&DwellPoint]| {
        Curve::new(
            pts.iter().map(|q| q.freq_hz).collect(),
            pts.iter().map(|q| q.ratio).collect(),
        )
    };
    DamperView {
        points: curve(&current),
        earlier: curve(&earlier),
        with_tank: if damper.is_some() { with_tank } else { None },
        bare,
        hartog,
        freq_now: state.freq_hz,
        x_span: span,
        legend,
        note,
    }
}

// ------------------------------------------------------------------ the readout

/// The line under the strip: the time, and what the last landed point says, or what to do next.
pub fn readout(state: &FluidState, t: f64, held: bool, moving: bool, last: Option<&Point>) -> String {
    let head = format!("t = {} s. ", number(t, 4));
    if held {
        return head + "Held: let go to set it ringing.";
    }
    match state.body {
        Kind::Cylinder => {
            if let Some(Point::Added(q)) = last {
                return head
                    + &format!(
                        "It rang at {}: m + m<sub>a</sub> = k/ω² = {} a meter, so m<sub>a</sub> = {}, C<sub>a</sub> = {}.",
                        hz(q.natural_hz),
                        mass(q.added + state.density * PI * RADIUS.powi(2)),
                        mass(q.added),
                        number(q.coefficient, 4)
                    );
            }
            head + if moving {
                "Ringing: its point lands after four swings."
            } else {
                "At rest: pluck it."
            }
        }
        Kind::TankHeld => {
            if state.depth <= 0.0 {
                return head + "The tank is empty.";
            }
            if let Some(Point::Slosh(q)) = last {
                return head + &format!("It sloshed at {}.", hz(q.natural_hz));
            }
            head + if moving {
                "Sloshing: its point lands after four swings."
            } else {
                "At rest: tap the surface."
            }
        }
        Kind::TankOn => {
            if state.mode == Mode::Drive {
                if let Some(Point::Dwell(q)) = last
                    && q.freq_hz == state.freq_hz
                {
                    return head
                        + &format!(
                            "Steady at {}: the structure swings {} times F/k<sub>s</sub>.",
                            hz(q.freq_hz),
                            number(q.ratio, 3)
                        );
                }
                return head + &format!("Driven at {}: settling.", hz(state.freq_hz));
            }
            head + if moving {
                "Swinging."
            } else {
                "At rest: pluck the structure, or tap the water."
            }
        }
    }
}

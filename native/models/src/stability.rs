//! What the Rotor stability page shows, `view_models/stability.py`'s, worked out from the live rotor: one function
//! a panel. Its body, free-body diagram and strip are the Jeffcott page's (`jeffcott`).
//!
//! - `stability`: the Stability tab, built by hand: each ring's least damped whirl's ζ against the speed it rang
//!   at, the current rotor's and those on a rotor since changed apart; asked for, every lightly damped mode's ζ
//!   against the speed, ranked by ζ at each speed so each curve is unbroken, and the onset.
//! - `waterfall`: the disk's full spectra from the run, a line a block, forward at + Hz and backward at −.
//! - `readout`: what the run is doing, in words.
//! - `element_names`, `element_boxes`, `edited`: the picked part's boxes.

use crate::Result;
use crate::jeffcott::{Box, recent_whirl};
use crate::live_rotor::LiveRotor;
use crate::rotor_modes::{campbell, stability_onset};
use crate::rotor_simulator::RPM;
use crate::rotor_system::RotorSystem;
use crate::text::{fmt, number};

pub const BRANCHES: usize = 8; // the whirl modes the theory follows
pub const MODE_HZ: f64 = 150.0; // the theory shows modes below this
pub const SHOWN_ZETA: f64 = 0.5; // nor those damped past this
pub const ELEMENTS: [&str; 5] = ["Disk", "Shaft", "Bearings", "Seal", "Ring"];
pub const WATERFALL_LINES: usize = 120; // the waterfall's latest blocks, a line each
pub const DECADES: f64 = 3.0; // the log scale's range: 60 dB below the tallest line
pub const MIN_REACH: f64 = 20.0; // Hz: the waterfall shows at least ± this
const THEORY_SPEEDS: usize = 81;
const ONSET_SPEEDS: usize = 121;

pub const TIP_MASS: &str = "<p>The disk's mass m. Changed as it runs, its momentum is kept.</p>";
pub const TIP_UNBALANCE: &str = "<p>The disk's mass unbalance U = m e (g·mm). It drives the 1X whirl, not the whirl \
     that grows by itself.</p>";
pub const TIP_DIAMETER: &str = "<p>The shaft's diameter d. Its bending stiffness goes as d⁴.</p>";
pub const TIP_INTERNAL: &str = "<p>The shaft's internal damping c<sub>i</sub>, as a damper at the disk: its \
     material's and its fits'. It turns with the shaft, so it damps the whirl only while the shaft turns slower than \
     it whirls; above the critical it pushes the whirl along.</p>";
pub const TIP_K: &str = "<p>The supports' stiffness, both bearings alike, both ways.</p>";
pub const TIP_C: &str = "<p>The supports' damping, both bearings alike: it damps the whirl through the shaft.</p>";
pub const TIP_SWIRL: &str = "<p>The swirl ratio λ: how fast the oil in the bearings goes round, as a share of the \
     shaft's speed. It adds a cross-coupled stiffness λcΩ, growing with the speed.</p>";
pub const TIP_SEAL_C: &str = "<p>The seal's damping c<sub>s</sub>: the fluid in its gap squeezed as the disk \
     moves.</p>";
pub const TIP_SEAL_SWIRL: &str = "<p>The seal's swirl ratio λ: how fast its fluid goes round, as a share of the \
     shaft's speed. Its cross-coupling is λc<sub>s</sub>Ω, growing with the speed; a swirl brake at the seal's inlet \
     cuts λ.</p>";
pub const TIP_SEAL_KXY: &str = "<p>A fixed cross-coupled stiffness k<sub>xy</sub> at the disk: a push at right \
     angles to its displacement, along its forward whirl, as a turbine wheel's steam gives.</p>";
pub const TIP_CLEARANCE: &str = "<p>The ring's radial clearance round the disk.</p>";
pub const TIP_FRICTION: &str = "<p>The friction coefficient μ of the disk's rim on the ring.</p>";

/// The parts that can be picked: the ring only when there is one.
pub fn element_names(system: &RotorSystem) -> Vec<&'static str> {
    ELEMENTS[..if system.stator.is_some() { 5 } else { 4 }].to_vec()
}

#[allow(clippy::too_many_arguments)]
fn b(
    label: &'static str,
    unit: &'static str,
    value: f64,
    scale: f64,
    low: f64,
    high: f64,
    decimals: usize,
    tip: &'static str,
) -> Box {
    Box {
        label,
        unit,
        value,
        scale,
        low,
        high,
        decimals,
        tip,
    }
}

/// The picked part's boxes: the disk's m and U; the shaft's d and c_i; the bearings' k, c and λ (none for an oil
/// film); the seal's c_s, λ and k_xy; the ring's clearance and μ.
pub fn element_boxes(system: &RotorSystem, element: usize) -> Vec<Box> {
    match element {
        0 => vec![
            b("Mass m:", " kg", system.disc_mass, 1.0, 0.05, 100.0, 2, TIP_MASS),
            b(
                "Unbalance U:",
                " g·mm",
                system.unbalance * 1e6,
                1e-6,
                0.0,
                1e4,
                1,
                TIP_UNBALANCE,
            ),
        ],
        1 => vec![
            b(
                "Diameter d:",
                " mm",
                system.diameter * 1e3,
                1e-3,
                2.0,
                200.0,
                1,
                TIP_DIAMETER,
            ),
            b(
                "Internal damping cᵢ:",
                " N·s/m",
                system.internal_damping,
                1.0,
                0.0,
                1e4,
                1,
                TIP_INTERNAL,
            ),
        ],
        2 => {
            let br = system.bearing_a;
            if br.film.is_some() {
                return Vec::new();
            }
            vec![
                b("Stiffness k:", " kN/m", br.kx / 1e3, 1e3, 0.1, 1e6, 1, TIP_K),
                b("Damping c:", " N·s/m", br.cx, 1.0, 0.0, 1e5, 1, TIP_C),
                b("Swirl λ:", "", br.swirl, 1.0, 0.0, 1.0, 2, TIP_SWIRL),
            ]
        }
        3 => {
            let seal = system.seal.unwrap_or_default();
            vec![
                b("Damping cₛ:", " N·s/m", seal.c, 1.0, 0.0, 1e4, 1, TIP_SEAL_C),
                b("Swirl λ:", "", seal.swirl, 1.0, 0.0, 1.0, 2, TIP_SEAL_SWIRL),
                b("Cross k_xy:", " kN/m", seal.kxy / 1e3, 1e3, -1e3, 1e3, 2, TIP_SEAL_KXY),
            ]
        }
        _ => {
            let st = system.stator.expect("the ring is listed only when there is one");
            vec![
                b(
                    "Clearance:",
                    " µm",
                    st.clearance * 1e6,
                    1e-6,
                    1.0,
                    1e4,
                    0,
                    TIP_CLEARANCE,
                ),
                b("Friction μ:", "", st.friction, 1.0, 0.0, 1.0, 2, TIP_FRICTION),
            ]
        }
    }
}

/// `system` with the picked part's box `which` set to `shown` (in the box's units).
pub fn edited(system: &RotorSystem, element: usize, which: usize, shown: f64) -> RotorSystem {
    let value = shown * element_boxes(system, element)[which].scale;
    let mut s = system.clone();
    match (element, which) {
        (0, 0) => s.disc_mass = value,
        (0, _) => s.unbalance = value,
        (1, 0) => s.diameter = value,
        (1, _) => s.internal_damping = value,
        (2, _) => {
            for br in [&mut s.bearing_a, &mut s.bearing_b] {
                match which {
                    0 => (br.kx, br.ky) = (value, value),
                    1 => (br.cx, br.cy) = (value, value),
                    _ => br.swirl = value,
                }
            }
        }
        (3, _) => {
            let mut seal = s.seal.unwrap_or_default();
            match which {
                0 => seal.c = value,
                1 => seal.swirl = value,
                _ => seal.kxy = value,
            }
            s.seal = Some(seal);
        }
        _ => {
            let st = s.stator.as_mut().expect("the ring is listed only when there is one");
            if which == 0 {
                st.clearance = value;
            } else {
                st.friction = value;
            }
        }
    }
    s
}

/// The Stability tab (`StabilityView`).
#[derive(Clone, Debug, PartialEq)]
pub struct StabilityView {
    /// The rings' points: the speed each rang at, its least damped whirl's ζ (negative: it grew) and frequency
    /// (+ forward, − backward), and whether it was measured on a rotor since changed.
    pub rpm: Vec<f64>,
    pub zeta: Vec<f64>,
    pub hz: Vec<f64>,
    pub stale: Vec<bool>,
    pub top_rpm: f64,
    /// Asked for: the speeds, and the k-th least damped forward and backward whirls' ζ at each ([speed][curve],
    /// NaN where there are fewer), forward curves first.
    pub theory_rpm: Vec<f64>,
    pub theory_zeta: Vec<Vec<f64>>,
    pub theory_forward: Vec<bool>,
    /// rpm, where the first mode's ζ goes negative, and where it's stable again below the top speed.
    pub onset: Option<f64>,
    pub stable_again: Option<f64>,
}

/// The rings' decay points; asked for, the modes' ζ against the speed and the onset (`stability`).
pub fn stability(live: &LiveRotor, top_rpm: f64, show_theory: bool) -> Result<StabilityView> {
    let pts = &live.decays;
    let mut view = StabilityView {
        rpm: pts.iter().map(|p| p.rpm).collect(),
        zeta: pts.iter().map(|p| p.zeta).collect(),
        hz: pts.iter().map(|p| p.hz).collect(),
        stale: pts
            .iter()
            .map(|p| p.rotor >= live.sweeps.len() || live.sweeps[p.rotor].stale)
            .collect(),
        top_rpm,
        theory_rpm: Vec::new(),
        theory_zeta: Vec::new(),
        theory_forward: Vec::new(),
        onset: None,
        stable_again: None,
    };
    if !show_theory {
        return Ok(view);
    }
    let s = live.system();
    let mut c = campbell(s, top_rpm / RPM, THEORY_SPEEDS, BRANCHES)?;
    if (s.periodic() || s.films()) && c.whirl.len() > 1 {
        // An asymmetric shaft's whirl at standstill is arbitrary, and oil films' pairs at rest split by round-off:
        // the way each branch whirls at rest is taken as just above it (the branches come sorted by frequency).
        c.whirl[0] = c.whirl[1].clone();
    }
    // Ranked by ζ at each speed, forward and backward apart: the k-th least damped forward whirl is one unbroken
    // curve, where the branches as they come (sorted by frequency) would swap where a damped mode crosses.
    let ranked: Vec<Vec<f64>> = (0..c.omega.len())
        .map(|i| {
            let mut row = vec![f64::NAN; 2 * BRANCHES];
            for (side, forward) in [(0, true), (BRANCHES, false)] {
                let mut z: Vec<f64> = (0..BRANCHES)
                    .filter(|&j| {
                        c.freq_hz[i][j].abs() < MODE_HZ
                            && c.zeta[i][j] < SHOWN_ZETA
                            && (c.whirl[i][j] >= 0.0) == forward
                    })
                    .map(|j| c.zeta[i][j])
                    .collect();
                z.sort_by(f64::total_cmp);
                row[side..side + z.len()].copy_from_slice(&z);
            }
            row
        })
        .collect();
    let used: Vec<usize> = (0..2 * BRANCHES)
        .filter(|&k| ranked.iter().any(|r| r[k].is_finite()))
        .collect();
    view.theory_rpm = c.omega.iter().map(|w| w * RPM).collect();
    view.theory_zeta = ranked.iter().map(|r| used.iter().map(|&k| r[k]).collect()).collect();
    view.theory_forward = used.iter().map(|&k| k < BRANCHES).collect();
    if let Some(o) = stability_onset(s, top_rpm / RPM, ONSET_SPEEDS)? {
        view.onset = Some(o.omega * RPM);
        view.stable_again = o.end.is_finite().then_some(o.end * RPM);
    }
    Ok(view)
}

/// The Waterfall tab (`WaterfallView`).
#[derive(Clone, Debug, PartialEq)]
pub struct WaterfallView {
    pub hz: Vec<f64>,                // the spectra's frequencies shown: + forward, − backward
    pub rpm: Vec<f64>,               // the speed each block was taken at
    pub t: Vec<f64>,                 // its middle (s): each line's baseline
    pub amps: Vec<Vec<f64>>,         // [block][f], µm
    pub heights: Vec<Vec<f64>>,      // each line's rise, 0 to 1: log over DECADES below the tallest, or linear
    pub one_x: Vec<f64>,             // Hz: the speed at each block, where the unbalance drives
    pub reach: f64,                  // Hz: the frequencies shown, ± this
    pub tallest: Option<(f64, f64)>, // the tallest line's (Hz, µm)
    pub top_rpm: f64,
}

/// The disk's full spectra from the run, the latest `WATERFALL_LINES` blocks a line each: out to 1.25 times the
/// top speed, or past the tallest line if it's further (`waterfall`).
pub fn waterfall(live: &LiveRotor, top_rpm: f64, log: bool) -> WaterfallView {
    let empty = WaterfallView {
        hz: Vec::new(),
        rpm: Vec::new(),
        t: Vec::new(),
        amps: Vec::new(),
        heights: Vec::new(),
        one_x: Vec::new(),
        reach: 1.25 * top_rpm / 60.0,
        tallest: None,
        top_rpm,
    };
    let Some(wf) = live.waterfall.as_ref() else {
        return empty;
    };
    let blocks = &wf.blocks[wf.blocks.len().saturating_sub(WATERFALL_LINES)..];
    if blocks.is_empty() {
        return empty;
    }
    let amps: Vec<Vec<f64>> = blocks
        .iter()
        .map(|b| b.amps.iter().map(|a| f64::from(*a) * 1e6).collect())
        .collect();
    let (mut k, mut j, mut peak) = (0, 0, f64::NEG_INFINITY);
    for (bi, row) in amps.iter().enumerate() {
        for (fi, a) in row.iter().enumerate() {
            if *a > peak {
                (k, j, peak) = (bi, fi, *a);
            }
        }
    }
    let _ = k;
    let peak_hz = wf.freqs[j];
    let widest = wf.freqs.iter().map(|f| f.abs()).fold(0.0, f64::max);
    let reach = widest.min((1.25 * top_rpm / 60.0).max(1.2 * peak_hz.abs()).max(MIN_REACH));
    let inside: Vec<usize> = (0..wf.freqs.len()).filter(|&i| wf.freqs[i].abs() <= reach).collect();
    let amps: Vec<Vec<f64>> = amps.iter().map(|r| inside.iter().map(|&i| r[i]).collect()).collect();
    let heights = amps
        .iter()
        .map(|r| {
            r.iter()
                .map(|a| {
                    if peak <= 0.0 {
                        0.0
                    } else if log {
                        let floor = peak * 10f64.powf(-DECADES);
                        (a.max(floor) / floor).log10() / DECADES
                    } else {
                        a / peak
                    }
                })
                .collect()
        })
        .collect();
    let rpm: Vec<f64> = blocks.iter().map(|b| b.omega * RPM).collect();
    WaterfallView {
        hz: inside.iter().map(|&i| wf.freqs[i]).collect(),
        one_x: rpm.iter().map(|r| r / 60.0).collect(),
        rpm,
        t: blocks.iter().map(|b| b.t).collect(),
        amps,
        heights,
        reach,
        tallest: (peak > 0.0).then_some((peak_hz, peak)),
        top_rpm,
    }
}

/// The speed (and where it's heading), the disk's whirl and what it whirls at (the latest spectrum's largest line,
/// forward or backward, as a share of the speed), and a trip (`readout`).
pub fn readout(live: &LiveRotor) -> String {
    if live.tripped {
        return format!(
            "Tripped at {} rpm: the disk's whirl passed {}, and the run stopped, as a machine's protection would \
             stop it. Start runs it again from rest: change the rotor first if you like.",
            number(live.rpm(), 4),
            fmt(live.trip.unwrap_or(0.0), "m")
        );
    }
    let mut first = format!("The rotor turns at {} rpm", number(live.rpm(), 4));
    if (live.set_rpm() - live.rpm()).abs() > 0.5 {
        first += &format!(", heading for {}", number(live.set_rpm(), 4));
    }
    first.push('.');
    let mut parts = vec![first];
    if live.record.window_start(0.5) < live.record.t.len() {
        let r = recent_whirl(live, 0.5);
        let mut text = format!("The disk whirls {}", fmt(r, "m"));
        if let Some(wf) = live.waterfall.as_ref()
            && let Some(b) = wf.blocks.last()
            && r > 0.0
        {
            let i = b
                .amps
                .iter()
                .enumerate()
                .fold(0, |best, (i, a)| if *a > b.amps[best] { i } else { best });
            let f = wf.freqs[i];
            text += &format!(
                ", most at {} Hz, {}",
                number(f.abs(), 3),
                if f >= 0.0 { "forward" } else { "backward" }
            );
            if live.rpm() > 0.0 {
                text += &format!(" ({}X)", number(f.abs() * 60.0 / live.rpm(), 2));
            }
        }
        parts.push(text + ".");
    }
    parts.join(" ")
}

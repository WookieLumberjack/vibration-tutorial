//! Rotor measurements' practice problems, as `course/rotor_measurements_trials.py`'s `PROBLEMS`: each question's
//! numbers printed round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/rotor_measurements_problems.json`, made from the Python's draws. A problem's title and hint are the
//! export's (`native/data/rotor_measurements_page.json`).

use std::f64::consts::PI;

use faer::c64;

use crate::practice::{Draw, Problem, Question, pick};
use crate::rotor_fits::Method;
use crate::rotor_measurements_trials::{Layout, MeasureState, TAB_BODE, TAB_FIT};
use crate::text::number as sig;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<MeasureState>; 4] = [
    Problem { key: "af", make: af },
    Problem {
        key: "phase-slope",
        make: phase_slope,
    },
    Problem {
        key: "sweep",
        make: sweep,
    },
    Problem {
        key: "rotate",
        make: rotate,
    },
];

fn with_setup(mut q: Question<MeasureState>, setup: MeasureState) -> Question<MeasureState> {
    q.setup = Some(setup);
    q
}

fn af(draw: &mut dyn Draw) -> Question<MeasureState> {
    let nc = pick(draw, &[2400.0, 3000.0, 3600.0, 4800.0]);
    let zeta = pick(draw, &[0.01, 0.02, 0.04, 0.08]);
    let width = (2.0 * zeta * nc / 10.0).round() * 10.0;
    let (n1, n2) = (nc - width / 2.0, nc + width / 2.0);
    let af = nc / (n2 - n1);
    let q = Question::number(
        format!(
            "A run-up's 1X peaks at {} rpm and falls to 1/√2 of the peak at {} and {} rpm. What is the critical's \
             amplification factor, as API 684 works it out?",
            sig(nc, 6),
            sig(n1, 6),
            sig(n2, 6)
        ),
        af,
        format!(
            "AF = N<sub>c</sub>/(N<sub>2</sub> − N<sub>1</sub>) = {}/{} = {}: ζ ≈ 1/(2 AF) = {}. API 684 asks for a \
             separation margin from the running speed when AF is over 2.5.",
            sig(nc, 6),
            sig(n2 - n1, 6),
            sig(af, 4),
            sig(1.0 / (2.0 * af), 3)
        ),
        "",
    );
    with_setup(
        q,
        MeasureState {
            tab: TAB_FIT,
            method: Method::HalfPower,
            ..MeasureState::default()
        },
    )
}

fn phase_slope(draw: &mut dyn Draw) -> Question<MeasureState> {
    let nc = pick(draw, &[2000.0, 2900.0, 4200.0]);
    let dphi = pick(draw, &[20.0, 30.0, 45.0]);
    let dn = pick(draw, &[20.0, 40.0, 60.0]);
    let zeta = 1.0 / (nc * dphi.to_radians() / dn);
    let q = Question::number(
        format!(
            "Through a critical at {} rpm the 1X lag climbs fastest, {}° over {} rpm. What is the damping ratio ζ, \
             in %?",
            sig(nc, 6),
            sig(dphi, 6),
            sig(dn, 6)
        ),
        100.0 * zeta,
        format!(
            "dφ/dΩ = 1/(ζΩ<sub>n</sub>) at the critical: ζ = 1/(Ω<sub>n</sub> dφ/dΩ) = 1/({} × {}/{}) = {} % (the \
             angle in radians, both speeds in rpm).",
            sig(nc, 6),
            sig(dphi.to_radians(), 4),
            sig(dn, 6),
            sig(100.0 * zeta, 3)
        ),
        "%",
    );
    with_setup(
        q,
        MeasureState {
            tab: TAB_FIT,
            method: Method::PhaseSlope,
            ..MeasureState::default()
        },
    )
}

fn sweep(draw: &mut dyn Draw) -> Question<MeasureState> {
    let nc = pick(draw, &[2500.0, 3000.0, 4000.0]);
    let zeta = pick(draw, &[0.005, 0.01, 0.02]);
    let rate = pick(draw, &[50.0, 200.0, 1000.0]);
    let crossing = 2.0 * zeta * nc / rate;
    let q = Question::number(
        format!(
            "A critical at {} rpm has ζ = {} %. Run up at {} rpm/s, how long (s) does the speed take to cross its \
             half-power band?",
            sig(nc, 6),
            sig(100.0 * zeta, 3),
            sig(rate, 6)
        ),
        crossing,
        format!(
            "The band is 2ζN<sub>c</sub> = {} rpm wide: {}/{} = {} s. The response builds up over about \
             1/(ζω<sub>n</sub>) = {} s: crossing in less, it never reaches the steady peak.",
            sig(2.0 * zeta * nc, 4),
            sig(2.0 * zeta * nc, 4),
            sig(rate, 6),
            sig(crossing, 3),
            sig(1.0 / (zeta * nc * 2.0 * PI / 60.0), 3)
        ),
        "s",
    );
    with_setup(
        q,
        MeasureState {
            tab: TAB_BODE,
            ..MeasureState::default()
        },
    )
}

fn rotate(draw: &mut dyn Draw) -> Question<MeasureState> {
    let a = pick(draw, &[20.0, 40.0, 60.0]);
    let b = pick(draw, &[10.0, 30.0, 50.0]);
    let lag_a = pick(draw, &[30.0, 90.0, 150.0]);
    let lag_b = pick(draw, &[60.0, 120.0, 210.0]);
    let va = c64::from_polar(a, -lag_a.to_radians());
    let vb = c64::from_polar(b, -lag_b.to_radians());
    let vertical = (va + vb).norm() / 2f64.sqrt();
    let q = Question::number(
        format!(
            "Probes at 45°L and 45°R read 1X vectors of {} µm ∠{}° and {} µm ∠{}° (lags). What would a vertical probe \
             at the same place read, in µm?",
            sig(a, 6),
            sig(lag_a, 6),
            sig(b, 6),
            sig(lag_b, 6)
        ),
        vertical,
        format!(
            "A probe reads the motion along it. Vertical is halfway between the two: n<sub>V</sub> = (n<sub>L</sub> + \
             n<sub>R</sub>)/√2, so V<sub>V</sub> = (V<sub>L</sub> + V<sub>R</sub>)/√2, added as vectors: {} µm. Two \
             probes at right angles read the whole orbit: any other direction follows from them.",
            sig(vertical, 3)
        ),
        "µm",
    );
    with_setup(
        q,
        MeasureState {
            layout: Layout::Diagonal,
            ..MeasureState::default()
        },
    )
}

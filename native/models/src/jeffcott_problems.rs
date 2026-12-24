//! The Jeffcott rotor page's practice problems, as `course/jeffcott_trials.py`'s `PROBLEMS` (the eleven it keeps
//! of `course/rotor_practice.py`'s, `STAYS`): each question's numbers printed round, its answer worked from them
//! as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/jeffcott_problems.json`, made from the Python's draws. A problem's title, hint and figure are the
//! export's (`native/data/rotor_page.json`).

use std::f64::consts::PI;

use faer::c64;

use crate::jeffcott_trials::JeffcottTrial;
use crate::practice::{Draw, Problem, Question, Requirement, at_least, at_most, kept, number, pick, rounded};
use crate::rotor_modes::{ANISOTROPIC, OVERHUNG, whirl_modes};
use crate::rotor_simulator::RPM;
use crate::rotor_system::RotorSystem;
use crate::text;

/// Pa, the page's default Young's modulus.
pub const E_STEEL: f64 = 200e9;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<JeffcottTrial>; 11] = [
    Problem {
        key: "critical",
        make: critical,
    },
    Problem {
        key: "whirl-radius",
        make: whirl_radius,
    },
    Problem {
        key: "phase-lag",
        make: phase_lag,
    },
    Problem {
        key: "conical",
        make: conical,
    },
    Problem {
        key: "balance",
        make: balance,
    },
    Problem {
        key: "high-spot",
        make: high_spot,
    },
    Problem {
        key: "overhung",
        make: overhung,
    },
    Problem {
        key: "anisotropic",
        make: anisotropic,
    },
    Problem {
        key: "stiff-shaft",
        make: stiff_shaft,
    },
    Problem {
        key: "gyro-matrix",
        make: gyro_matrix,
    },
    Problem {
        key: "ramp-rate",
        make: ramp_rate,
    },
];

fn sig(x: f64) -> String {
    text::number(x, 6)
}

fn n3(x: f64) -> String {
    number(x, 3)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// A disk at midspan on identical, isotropic bearings: its critical speed is its first natural frequency, whatever
/// the speed (the gyroscopic moment never enters the first mode) (`critical_rpm`).
pub fn critical_rpm(system: &RotorSystem) -> f64 {
    whirl_modes(system, 0.0).expect("a rotor the page builds").freq_hz[0] * 60.0
}

/// The state a problem sets: the shaft, the disk's mass and the supports' stiffness.
fn rotor_setup(length: f64, diameter: f64, disc_mass: f64, kx: f64) -> JeffcottTrial {
    JeffcottTrial {
        length: Some(length),
        diameter: Some(diameter),
        disc_mass: Some(disc_mass),
        kx: Some(kx),
        ..JeffcottTrial::default()
    }
}

/// a / b as CPython divides complex numbers (Smith's algorithm), so a tie prints as the Python's.
fn quot(a: c64, b: c64) -> c64 {
    if b.re.abs() >= b.im.abs() {
        let ratio = b.im / b.re;
        let denom = b.re + b.im * ratio;
        c64::new((a.re + a.im * ratio) / denom, (a.im - a.re * ratio) / denom)
    } else {
        let ratio = b.re / b.im;
        let denom = b.re * ratio + b.im;
        c64::new((a.re * ratio + a.im) / denom, (a.im * ratio - a.re) / denom)
    }
}

/// Python's `round(degrees) % 360`: the nearest whole degree (ties to even), 0..359.
fn whole_degrees(radians: f64) -> i64 {
    (radians.to_degrees().round_ties_even() as i64).rem_euclid(360)
}

fn critical(draw: &mut dyn Draw) -> Question<JeffcottTrial> {
    let d = pick(draw, &[8.0, 10.0, 12.0]);
    let length = pick(draw, &[0.4, 0.5, 0.6]);
    let kb = pick(draw, &[5e4, 1e5, 2e5]);
    let m = pick(draw, &[1.0, 2.0, 5.0]);
    let ei = E_STEEL * PI * (d / 1000.0).powf(4.0) / 64.0;
    let ks = 48.0 * ei / length.powf(3.0);
    let keq = 1.0 / (1.0 / ks + 1.0 / (2.0 * kb));
    let rpm = (keq / m).sqrt() * RPM;
    let setup = rotor_setup(length, d / 1000.0, m, kb);
    let model = critical_rpm(&setup.system());
    Question::number(
        format!(
            "A {} kg disk at the middle of a {} m steel shaft (E = 200 GPa) {} mm across, its bearings on supports \
             of {} N/m each. The shaft's mass and the journals' aside, what is its critical speed?",
            sig(m),
            sig(length),
            sig(d),
            n3(kb)
        ),
        rpm,
        format!(
            "EI = Eπd⁴/64 = {} N·m², so the shaft at midspan is k<sub>s</sub> = 48EI/L³ = {} N/m, in series with \
             the two supports side by side, 2k<sub>b</sub> = {} N/m: k<sub>eq</sub> = {} N/m. ω<sub>c</sub> = \
             √(k<sub>eq</sub>/m) = {} rad/s, {} rpm. (The page's model, with its 0.1 kg journals, puts it at {} rpm.)",
            n3(ei),
            n3(ks),
            n3(2.0 * kb),
            n3(keq),
            n3((keq / m).sqrt()),
            n3(rpm),
            n3(model)
        ),
        "rpm",
    )
    .setup(setup)
}

fn whirl_radius(draw: &mut dyn Draw) -> Question<JeffcottTrial> {
    let e = pick(draw, &[10.0, 20.0, 50.0]);
    let r = pick(draw, &[0.5, 0.8, 1.2, 2.0, 3.0]);
    let zeta = pick(draw, &[0.02, 0.05, 0.1]);
    let x = e * r * r / ((1.0 - r * r).powf(2.0) + (2.0 * zeta * r).powf(2.0)).sqrt();
    let tail = if r > 1.5 {
        " Well above the critical it tends to e: the disk spins about its own center of mass."
    } else {
        ""
    };
    Question::number(
        format!(
            "A disk's center of mass is {} µm off the shaft's axis, its mode's ζ = {}. Running at {} times the \
             critical speed, how far does the disk whirl?",
            sig(e),
            sig(zeta),
            sig(r)
        ),
        x,
        format!(
            "|X| = e r²/√((1 − r²)² + (2ζr)²) = {} × {}/√({} + {}) = {} µm.{tail}",
            sig(e),
            n3(r * r),
            n3((1.0 - r * r).powf(2.0)),
            n3((2.0 * zeta * r).powf(2.0)),
            n3(x)
        ),
        "µm",
    )
}

fn phase_lag(draw: &mut dyn Draw) -> Question<JeffcottTrial> {
    let r = pick(draw, &[0.5, 0.8, 0.9, 1.1, 1.5, 2.0]);
    let zeta = pick(draw, &[0.02, 0.05, 0.1, 0.2]);
    let lag = (2.0 * zeta * r).atan2(1.0 - r * r).to_degrees();
    let end = if r > 1.0 {
        ": past 90°, since it runs above the critical."
    } else {
        "."
    };
    Question::number(
        format!(
            "A rotor runs at {} times its critical speed, ζ = {}. By how many degrees does the high spot lag the \
             heavy spot?",
            sig(r),
            sig(zeta)
        ),
        lag,
        format!(
            "tan(lag) = 2ζr/(1 − r²) = {}/{}, so the lag is {}°{end}",
            n3(2.0 * zeta * r),
            n3(1.0 - r * r),
            n3(lag)
        ),
        "°",
    )
}

fn conical(draw: &mut dyn Draw) -> Question<JeffcottTrial> {
    let i_d = pick(draw, &[0.01, 0.02, 0.05]);
    let ratio = pick(draw, &[0.25, 0.5, 0.75]);
    let k_theta = pick(draw, &[1000.0, 5000.0, 20000.0]);
    let i_p = rounded(ratio * i_d, 3);
    let omega = (k_theta / (i_d - i_p)).sqrt();
    Question::number(
        format!(
            "A long rotor's tilt (I<sub>d</sub> = {} kg·m², I<sub>p</sub> = {} kg·m²) sits on a rotational \
             stiffness of {} N·m/rad. At what speed does its forward conical whirl meet the 1X line?",
            sig(i_d),
            n3(i_p),
            sig(k_theta)
        ),
        omega * RPM,
        format!(
            "The tilt whirls at I<sub>d</sub>ω² − I<sub>p</sub>Ωω − k<sub>θ</sub> = 0 forward; on the 1X line ω = Ω, \
             so (I<sub>d</sub> − I<sub>p</sub>)Ω² = k<sub>θ</sub>: Ω = √({}/{}) = {} rad/s, {} rpm. A disk \
             (I<sub>p</sub> ≥ I<sub>d</sub>) never meets it.",
            sig(k_theta),
            n3(i_d - i_p),
            n3(omega),
            n3(omega * RPM)
        ),
        "rpm",
    )
}

fn balance(draw: &mut dyn Draw) -> Question<JeffcottTrial> {
    let v0_amp = pick(draw, &[40.0, 60.0, 100.0]);
    let v0 = c64::from_polar(v0_amp, pick(draw, &[30.0, 60.0, 120.0, 200.0]).to_radians());
    let trial = pick(draw, &[100.0, 200.0]); // g·mm at 0°
    let a_amp = pick(draw, &[0.2, 0.5, 1.0]);
    let alpha = c64::from_polar(a_amp, pick(draw, &[45.0, 90.0, 135.0]).to_radians());
    let v1 = v0 + alpha * trial;
    let (v1_amp, v1_deg) = (rounded(v1.norm(), 3), whole_degrees(v1.arg()));
    let v1p = c64::from_polar(v1_amp, (v1_deg as f64).to_radians());
    let a = quot(v1p - v0, c64::new(trial, 0.0));
    let w = quot(-v0, a);
    let radius = pick(draw, &[20.0, 40.0, 50.0]);
    let grams = w.norm() / radius;
    let v0_deg = whole_degrees(v0.arg());
    Question::number(
        format!(
            "Balancing at one speed: the disk reads {} µm at {v0_deg}° as found, and {} µm at {v1_deg}° with a {} \
             g·mm trial weight at 0°. (Every angle counts counter-clockwise, the way the shaft turns: a reading's \
             phase as a lead from the keyphasor, a weight's from the mark.) With the trial off, what mass of \
             correction goes at {} mm radius?",
            n3(v0.norm()),
            n3(v1_amp),
            sig(trial),
            sig(radius)
        ),
        grams,
        format!(
            "The trial's effect is V<sub>1</sub> − V<sub>0</sub>, so the influence coefficient is α = (V<sub>1</sub> \
             − V<sub>0</sub>)/T = {} µm per g·mm at {}°. The correction is W = −V<sub>0</sub>/α = {} g·mm at {}° \
             from the mark: {} g at {} mm.",
            n3(a.norm()),
            whole_degrees(a.arg()),
            n3(w.norm()),
            whole_degrees(w.arg()),
            n3(grams),
            sig(radius)
        ),
        "g",
    )
}

fn high_spot(_: &mut dyn Draw) -> Question<JeffcottTrial> {
    Question::choice(
        "The classic Jeffcott rotor runs at 3200 rpm, about twice its 1584 rpm critical speed. Where is the disk's \
         high spot, against its heavy spot?"
            .into(),
        0,
        "Nearly opposite it: the disk lags 176° there. Above the critical the shaft deflects away from the heavy \
         spot, and the disk tends to spin about its own center of mass (self-centering)."
            .into(),
        &strings(&[
            "Nearly opposite it",
            "At it",
            "About 90° behind it",
            "About 45° behind it",
        ]),
        &[
            "",
            "That's below the critical, where the shaft bends toward the heavy spot. Above it the disk lags nearly \
             180°, turning about its own center of mass.",
            "90° is at the critical speed itself; at twice the critical the lag is nearly 180°.",
            "45° is below the critical; the lag grows through 90° at it, to nearly 180° above.",
        ],
    )
    .predict(JeffcottTrial {
        target_rpm: Some(3200.0),
        ..JeffcottTrial::default()
    })
}

fn overhung(_: &mut dyn Draw) -> Question<JeffcottTrial> {
    Question::choice(
        "The overhung rotor's first mode is at 870 rpm at rest. Spinning, where does the unbalance find its critical \
         speed?"
            .into(),
        0,
        "Above it, at 1284 rpm: the overhung disk tilts as it whirls, and the gyroscopic moment stiffens the \
         forward whirl as the speed rises. The backward branch meets 1X lower, at 664 rpm, but the unbalance doesn't \
         drive it."
            .into(),
        &strings(&["Above 870 rpm", "At 870 rpm", "Below 870 rpm"]),
        &[
            "",
            "Spinning changes the rotor's frequencies: the gyroscopic moment stiffens the forward whirl, so the \
             unbalance finds it higher.",
            "Below, at 664 rpm, is the backward branch, which the unbalance, turning forward, doesn't drive.",
        ],
    )
    .predict(JeffcottTrial {
        preset: OVERHUNG.into(),
        ..JeffcottTrial::default()
    })
}

fn anisotropic(_: &mut dyn Draw) -> Question<JeffcottTrial> {
    Question::choice(
        "A rotor's supports are four times stiffer vertically than horizontally. How many critical speeds does the \
         unbalance find in its first mode?"
            .into(),
        0,
        "Two, 1365 rpm (horizontal) and 1668 rpm (vertical), and between them the shaft whirls backward on an \
         ellipse."
            .into(),
        &strings(&[
            "Two, with backward whirl between them",
            "One, between the two stiffnesses'",
            "None: it's damped out",
        ]),
        &[
            "",
            "With different stiffnesses each direction has its own frequency, and the unbalance drives both: two \
             criticals.",
            "The supports' damping only limits the peaks; with different stiffnesses there are two of them.",
        ],
    )
    .predict(JeffcottTrial {
        preset: ANISOTROPIC.into(),
        ..JeffcottTrial::default()
    })
}

fn stiff_shaft(draw: &mut dyn Draw) -> Question<JeffcottTrial> {
    let m = pick(draw, &[1.0, 2.0, 5.0]);
    let d = pick(draw, &[10.0, 12.0, 15.0]);
    let (kb, length) = (2e5, 0.5);
    let rotor = move |diameter_mm: f64| rotor_setup(length, diameter_mm / 1000.0, m, kb).system();
    let run = 10.0 * (critical_rpm(&rotor(d)) / 1.25 / 10.0).floor();
    let lowest = rounded(1.15 * run, 3);
    let widest = rounded(1.1 * d, 2);
    let (mut lo, mut hi) = (0.5 * d, d);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if critical_rpm(&rotor(mid)) < lowest {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let goal = move |t: &JeffcottTrial| -> Vec<Requirement> {
        let s = t.system();
        let (a, b) = (s.bearing_a, s.bearing_b);
        let mut out = vec![
            kept("Span L", s.length, length, "m"),
            kept("Disk mass", s.disc_mass, m, "kg"),
            kept("Disk position a/L", s.position, 0.5, ""),
            kept("Young's modulus", s.youngs / 1e9, E_STEEL / 1e9, "GPa"),
        ];
        for (n, k, v) in [
            ("A", "k<sub>x</sub>", a.kx),
            ("A", "k<sub>y</sub>", a.ky),
            ("B", "k<sub>x</sub>", b.kx),
            ("B", "k<sub>y</sub>", b.ky),
        ] {
            out.push(kept(&format!("Bearing {n}'s {k}"), v, kb, "N/m"));
        }
        out.push(Requirement {
            wanted: "A massless shaft (the Jeffcott model)".into(),
            now: format!("ρ = {} kg/m³", n3(s.density)),
            met: s.density == 0.0,
            given: false,
        });
        out.push(at_least("Its critical speed", critical_rpm(&s), lowest, "rpm"));
        out.push(at_most("The shaft's diameter", s.diameter * 1000.0, widest, "mm"));
        out
    };
    let with_run = |diameter: f64| JeffcottTrial {
        target_rpm: Some(run),
        ..rotor_setup(length, diameter, m, kb)
    };
    Question::spec(
        format!(
            "A {} kg disk at the middle of a 0.5 m steel shaft, on supports of 200,000 N/m, is to run at {} rpm with \
             its critical speed at least 15 % above that ({} rpm), a stiff-shaft design. Choose the shaft's \
             diameter, no more than {} mm.",
            sig(m),
            sig(run),
            n3(lowest),
            n3(widest)
        ),
        format!(
            "The critical is √(k<sub>eq</sub>/m), the shaft (48EI/L³, ∝ d⁴) in series with the supports \
             (2k<sub>b</sub>), so a thicker shaft helps less and less as it outgrows the supports. From about {} mm \
             it meets the spec; {} mm gives {} rpm.",
            n3(hi),
            sig(d),
            n3(critical_rpm(&rotor(d)))
        ),
        with_run(0.8 * d / 1000.0),
        Box::new(goal),
        with_run(d / 1000.0),
    )
}

fn gyro_matrix(_: &mut dyn Draw) -> Question<JeffcottTrial> {
    Question::choice(
        "The rotor's equations are M q̈ + (C + ΩG) q̇ + (K + ΩH) q = f. Which term makes each mode's forward and \
         backward whirl frequencies split apart as the speed rises?"
            .into(),
        0,
        "ΩG, the gyroscopic term: skew-symmetric and growing with the speed, it comes from the spin's angular \
         momentum I<sub>p</sub>Ω turned by the disk's tilt, and it stiffens the forward whirl and softens the \
         backward one. At rest the two share one frequency."
            .into(),
        &strings(&[
            "ΩG, the gyroscopic term",
            "C, the damping",
            "K, the stiffness",
            "ΩH, internal damping's term",
        ]),
        &[
            "",
            "Damping sets how fast a whirl dies away; light damping hardly moves its frequency, and C doesn't grow \
             with the speed.",
            "On round supports K treats every direction alike, so it can't tell a forward whirl from a backward one, \
             and it doesn't change with the speed.",
            "ΩH is a cross-coupled stiffness that feeds or damps a whirl (it drives the forward one above the \
             critical); the frequencies' split is the gyroscopic term's.",
        ],
    )
}

fn ramp_rate(draw: &mut dyn Draw) -> Question<JeffcottTrial> {
    let zeta = pick(draw, &[0.02, 0.03, 0.046, 0.06]);
    let crit = pick(draw, &[1200.0, 1589.0, 2400.0, 3000.0]);
    let wc = crit * 2.0 * PI / 60.0;
    let rate = 2.0 * zeta.powf(2.0) * wc.powf(2.0); // rad/s²
    let rpm_s = rate * 60.0 / (2.0 * PI);
    Question::number(
        format!(
            "A rotor's critical speed is {} rpm, its damping ζ = {}. At what ramp rate does Ω̇/ω<sub>c</sub>² reach \
             2ζ², the scale past which a run-up's peak falls clearly short of the steady state's?",
            sig(crit),
            sig(zeta)
        ),
        rpm_s,
        format!(
            "ω<sub>c</sub> = {} × 2π/60 = {} rad/s, so Ω̇ = 2ζ²ω<sub>c</sub>² = {} rad/s², × 60/2π = {} rpm/s. Well \
             below it the run-up reaches the steady-state peak; the faster, the lower and later the peak.",
            sig(crit),
            n3(wc),
            n3(rate),
            n3(rpm_s)
        ),
        "rpm/s",
    )
    .tolerance(0.03)
}

//! The Machinery diagnostics page's practice problems, as `course/diagnostics_trials.py`'s `PROBLEMS`: each
//! question's numbers printed round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/diagnostics_problems.json`, made from the Python's draws. A problem's title and hint are the
//! export's (`native/data/diagnostics_page.json`).

use crate::diagnostics::{Bearing, BearingFault, GearFault};
use crate::diagnostics_trials::{DiagnosticsTrial, TAB_GEAR, TAB_RUNUP, VIEW_CEPSTRUM, VIEW_MESH};
use crate::practice::{Draw, Problem, Question, Requirement, at_least, at_most, kept, number, pick};
use crate::text::number as sig;

/// The band must hold the resonance ± this share (its strikes ring about 3ζ either side).
pub const ENVELOPE_REACH: f64 = 0.15;
/// And keep this far from each mesh harmonic (Hz).
pub const CLEAR_HZ: f64 = 20.0;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<DiagnosticsTrial>; 11] = [
    Problem {
        key: "mesh",
        make: mesh,
    },
    Problem {
        key: "sideband",
        make: sideband,
    },
    Problem {
        key: "bpfo",
        make: bpfo,
    },
    Problem {
        key: "bpfi-sideband",
        make: bpfi_sideband,
    },
    Problem {
        key: "quefrency",
        make: quefrency,
    },
    Problem {
        key: "crossing",
        make: crossing,
    },
    Problem {
        key: "envelope-shows",
        make: envelope_shows,
    },
    Problem {
        key: "inner-sidebands",
        make: inner_sidebands,
    },
    Problem {
        key: "healthy-kurtosis",
        make: healthy_kurtosis,
    },
    Problem {
        key: "fast-run",
        make: fast_run,
    },
    Problem {
        key: "band-spec",
        make: band_spec,
    },
];

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn state(f: impl FnOnce(&mut DiagnosticsTrial)) -> DiagnosticsTrial {
    let mut s = DiagnosticsTrial::default();
    f(&mut s);
    s
}

fn mesh(rng: &mut dyn Draw) -> Question<DiagnosticsTrial> {
    let rpm = pick(rng, &[900.0, 1200.0, 1500.0, 1797.0, 2400.0, 3000.0]);
    let teeth = pick(rng, &[17.0, 23.0, 27.0, 31.0, 41.0, 53.0]);
    let f = teeth * rpm / 60.0;
    Question::number(
        format!(
            "A {teeth}-tooth pinion turns at {} rpm. What is its mesh frequency?",
            sig(rpm, 6)
        ),
        f,
        format!(
            "The shaft turns at {}/60 = {} Hz, and a tooth meets its mate {teeth} times a turn: f<sub>m</sub> = \
             {teeth} × {} = {} Hz.",
            sig(rpm, 6),
            number(rpm / 60.0, 4),
            number(rpm / 60.0, 4),
            number(f, 4)
        ),
        "Hz",
    )
    .tolerance(0.01)
    .setup(state(|s| {
        s.rpm = rpm;
        s.teeth = teeth as u32;
    }))
}

fn sideband(rng: &mut dyn Draw) -> Question<DiagnosticsTrial> {
    let rpm = pick(rng, &[900.0, 1200.0, 1500.0, 1797.0, 2400.0]);
    let teeth = pick(rng, &[19.0, 27.0, 33.0, 41.0]);
    let k = pick(rng, &[1.0, 2.0]);
    let shaft = rpm / 60.0;
    let f = teeth * shaft - k * shaft;
    Question::number(
        format!(
            "An eccentric {teeth}-tooth pinion at {} rpm modulates its mesh once a turn. At what frequency is the {} \
             sideband below the mesh?",
            sig(rpm, 6),
            if k == 1.0 { "first" } else { "second" }
        ),
        f,
        format!(
            "The mesh is at {teeth} × {} = {} Hz, and the sidebands are spaced by the shaft's {} Hz: {} − {k} × {} = \
             {} Hz.",
            number(shaft, 4),
            number(teeth * shaft, 4),
            number(shaft, 4),
            number(teeth * shaft, 4),
            number(shaft, 4),
            number(f, 4)
        ),
        "Hz",
    )
    .tolerance(0.005)
    .setup(state(|s| {
        s.rpm = rpm;
        s.teeth = teeth as u32;
        s.gear = GearFault::Eccentric;
        s.view = VIEW_MESH;
    }))
}

fn bpfo(rng: &mut dyn Draw) -> Question<DiagnosticsTrial> {
    let n = pick(rng, &[8.0, 9.0, 10.0, 12.0, 16.0]);
    let d = pick(rng, &[6.0, 8.0, 10.0, 12.0]);
    let big_d = pick(rng, &[40.0, 50.0, 60.0, 80.0]);
    let rpm = pick(rng, &[900.0, 1500.0, 1800.0, 3000.0]);
    let f = Bearing {
        balls: n as u32,
        ball: d / 1e3,
        pitch: big_d / 1e3,
        contact_deg: 0.0,
    }
    .frequencies(rpm / 60.0)
    .bpfo;
    Question::number(
        format!(
            "A ball bearing has {n} balls {} mm across on a {} mm pitch circle, contact angle 0, its inner race on a \
             shaft at {} rpm. At what frequency does a ball strike a spall on its outer race (BPFO)?",
            sig(d, 6),
            sig(big_d, 6),
            sig(rpm, 6)
        ),
        f,
        format!(
            "BPFO = (n f<sub>r</sub>/2)(1 − d/D) = ({n} × {}/2)(1 − {}/{}) = {} Hz.",
            number(rpm / 60.0, 4),
            sig(d, 6),
            sig(big_d, 6),
            number(f, 4)
        ),
        "Hz",
    )
    .tolerance(0.01)
    .setup(state(|s| {
        s.rpm = rpm;
        s.bearing = BearingFault::Outer;
        s.tab = TAB_GEAR;
    }))
}

fn bpfi_sideband(rng: &mut dyn Draw) -> Question<DiagnosticsTrial> {
    let n = pick(rng, &[8.0, 9.0, 10.0, 12.0]);
    let d = pick(rng, &[6.0, 8.0, 10.0]);
    let big_d = pick(rng, &[40.0, 50.0, 60.0]);
    let angle = pick(rng, &[0.0, 15.0, 25.0]);
    let rpm = pick(rng, &[1200.0, 1797.0, 2400.0]);
    let shaft = rpm / 60.0;
    let bpfi = Bearing {
        balls: n as u32,
        ball: d / 1e3,
        pitch: big_d / 1e3,
        contact_deg: angle,
    }
    .frequencies(shaft)
    .bpfi;
    Question::number(
        format!(
            "A spall on the inner race of a bearing with {n} balls {} mm across on a {} mm pitch circle, contact angle \
             {}°, on a shaft at {} rpm. Its envelope spectrum has BPFI with a sideband below it. At what frequency is \
             that sideband?",
            sig(d, 6),
            sig(big_d, 6),
            sig(angle, 6),
            sig(rpm, 6)
        ),
        bpfi - shaft,
        format!(
            "BPFI = (n f<sub>r</sub>/2)(1 + (d/D) cos α) = ({n} × {}/2)(1 + {}/{} × {}) = {} Hz. The defect turns \
             with the shaft, through the load zone once a turn, so the sidebands are ± 1X: {} − {} = {} Hz.",
            number(shaft, 4),
            sig(d, 6),
            sig(big_d, 6),
            number(angle.to_radians().cos(), 4),
            number(bpfi, 4),
            number(bpfi, 4),
            number(shaft, 4),
            number(bpfi - shaft, 4)
        ),
        "Hz",
    )
    .tolerance(0.01)
    .setup(state(|s| {
        s.rpm = rpm;
        s.bearing = BearingFault::Inner;
        s.noise = 1.0;
        s.tab = TAB_GEAR;
    }))
}

fn quefrency(rng: &mut dyn Draw) -> Question<DiagnosticsTrial> {
    let rpm = pick(rng, &[600.0, 900.0, 1200.0, 1797.0, 2400.0, 3600.0]);
    let q = 60.0 / rpm * 1000.0;
    Question::number(
        format!(
            "A cracked tooth on a pinion at {} rpm gives a long family of sidebands round the mesh. At what quefrency \
             is the cepstrum's peak?",
            sig(rpm, 6)
        ),
        q,
        format!(
            "The sidebands are spaced by the shaft's speed, {} Hz, and a family spaced Δf becomes a peak at 1/Δf = {} \
             ms.",
            number(rpm / 60.0, 4),
            number(q, 3)
        ),
        "ms",
    )
    .tolerance(0.01)
    .setup(state(|s| {
        s.rpm = rpm;
        s.gear = GearFault::Crack;
        s.tab = TAB_GEAR;
        s.view = VIEW_CEPSTRUM;
    }))
}

fn crossing(rng: &mut dyn Draw) -> Question<DiagnosticsTrial> {
    let mode = pick(rng, &[25.0, 30.0, 40.0, 50.0, 60.0]);
    let order = pick(rng, &[1.0, 2.0, 3.0]);
    let rpm = 60.0 * mode / order;
    Question::number(
        format!(
            "A run-up passes a casing mode at {} Hz. At what shaft speed does the {order}X order cross it?",
            sig(mode, 6)
        ),
        rpm,
        format!(
            "The {order}X order is at {order} × the shaft's speed, so it meets {} Hz when the shaft turns at {}/{order} \
             = {} Hz, {} rpm.",
            sig(mode, 6),
            sig(mode, 6),
            number(mode / order, 3),
            number(rpm, 3)
        ),
        "rpm",
    )
    .tolerance(0.01)
    .setup(state(|s| {
        s.mode = mode;
        s.rpm = 60.0;
        s.run_to = 6000f64.min(2.0 * rpm);
        s.run = true;
        s.tab = TAB_RUNUP;
    }))
}

fn envelope_shows(_rng: &mut dyn Draw) -> Question<DiagnosticsTrial> {
    Question::choice(
        "A spall on a bearing's outer race in a noisy gearbox (1 m/s² RMS). Where does its strike rate, BPFO, stand \
         out clearly?"
            .into(),
        0,
        "In the envelope spectrum: the band round the 3 kHz resonance has a kurtosis of 5.5 and its envelope reads \
         0.45 m/s² at BPFO, ten times its floor. The plain spectrum reads 0.057 m/s² there, on a floor of 0.042: lost."
            .into(),
        &strings(&[
            "In the envelope spectrum",
            "In the plain spectrum",
            "In both",
            "In neither",
        ]),
        &[
            "",
            "In the plain spectrum BPFO reads 0.057 m/s² on a floor of 0.042: lost in the gearbox's noise.",
            "The plain spectrum loses it in the noise (0.057 on 0.042); only the envelope, round the 3 kHz resonance, \
             shows it.",
            "The envelope of the band round the 3 kHz resonance reads 0.45 m/s² at BPFO, ten times its floor.",
        ],
    )
    .predict(state(|s| {
        s.bearing = BearingFault::Outer;
        s.noise = 1.0;
        s.tab = TAB_GEAR;
    }))
}

fn inner_sidebands(_rng: &mut dyn Draw) -> Question<DiagnosticsTrial> {
    Question::choice(
        "A spall on the inner race, turning with the shaft. What sidebands does BPFI have in the envelope spectrum?"
            .into(),
        0,
        "± 1X: the defect passes through the load zone once a turn of the shaft, so its strikes swell and fade at the \
         shaft's speed (0.16 and 0.13 m/s² beside 0.32). A ball's defect gives ± FTF, the cage's."
            .into(),
        &strings(&["± 1X, the shaft's speed", "± FTF, the cage's speed", "± BPFO", "None"]),
        &[
            "",
            "That's a ball's defect, which turns with the cage. An inner-race defect turns with the shaft, through the \
             load zone once a turn: ± 1X.",
            "The sidebands are the rate the strikes swell and fade at: the defect's pass through the load zone, once a \
             turn of the shaft.",
            "The defect passes through the load zone once a turn of the shaft, so its strikes swell and fade at 1X: \
             sidebands at ± 1X.",
        ],
    )
    .predict(state(|s| {
        s.bearing = BearingFault::Inner;
        s.noise = 1.0;
        s.tab = TAB_GEAR;
    }))
}

fn healthy_kurtosis(_rng: &mut dyn Draw) -> Question<DiagnosticsTrial> {
    Question::choice(
        "A healthy gearbox: its shafts, its mesh and a little noise. What is the record's kurtosis, against a \
         Gaussian's 3?"
            .into(),
        0,
        "Below 3 (2.5): a sum of steady sines is flatter-topped than noise (a sine alone has 1.5). Impacts raise it."
            .into(),
        &strings(&["Below 3", "About 3", "Well above 3"]),
        &[
            "",
            "That's Gaussian noise; a sum of steady sines is flatter-topped (a sine alone has 1.5).",
            "Impacts raise it well above 3; a healthy gearbox's steady sines keep it below.",
        ],
    )
    .predict(DiagnosticsTrial::default())
}

fn fast_run(_rng: &mut dyn Draw) -> Question<DiagnosticsTrial> {
    Question::choice(
        "The run-up through the 40 Hz casing mode is made five times faster (4 s, not 20). What happens to the 1X's \
         peak as tracked?"
            .into(),
        0,
        "It peaks lower and later: 8.9 m/s² at 2531 rpm against the steady curve's 10.6 at 2407. The 1X crosses the \
         mode's half-power band in about six of its cycles, too few for the response to build up."
            .into(),
        &strings(&[
            "It peaks lower and later",
            "It peaks higher and earlier",
            "It doesn't change",
        ]),
        &[
            "",
            "A fast run gives the response too few cycles to build up: it peaks lower, and late, as the build-up lags.",
            "The 1X crosses the half-power band in about six of its cycles, too few to build up: lower and later.",
        ],
    )
    .predict(state(|s| {
        s.rpm = 600.0;
        s.run_s = 4.0;
        s.run = true;
        s.tab = TAB_RUNUP;
    }))
}

fn harmonics(rpm: f64, teeth: f64) -> [f64; 3] {
    [1.0, 2.0, 3.0].map(|h| h * teeth * rpm / 60.0)
}

fn band_spec(rng: &mut dyn Draw) -> Question<DiagnosticsTrial> {
    // A mesh harmonic just outside the band the resonance needs, so the band has a side it can't widen to.
    let (mut fr, mut teeth, mut rpm) = (0.0, 0.0, 0.0);
    let (mut lo, mut hi, mut design, mut mesh) = (0.0, 0.0, (0.0, 0.0), [0.0; 3]);
    for _ in 0..100 {
        fr = pick(rng, &[2000.0, 2500.0, 3500.0, 4000.0, 5000.0, 6000.0]);
        let h = pick(rng, &[1.0, 2.0, 3.0]);
        let side = pick(rng, &[-1.0, 1.0]);
        let gap = pick(rng, &[0.2, 0.25, 0.3]);
        teeth = pick(rng, &[17.0, 21.0, 27.0, 33.0, 41.0]);
        rpm = (60.0 * fr * (1.0 + side * gap) / (h * teeth)).round_ties_even();
        if !(600.0..=6000.0).contains(&rpm) {
            continue;
        }
        lo = fr * (1.0 - ENVELOPE_REACH);
        hi = fr * (1.0 + ENVELOPE_REACH);
        design = (lo.floor() - 5.0, hi.ceil() + 5.0);
        mesh = harmonics(rpm, teeth);
        if mesh
            .iter()
            .all(|&m| m < design.0 - 3.0 * CLEAR_HZ || m > design.1 + 3.0 * CLEAR_HZ)
        {
            break;
        }
    }
    let near = mesh
        .iter()
        .copied()
        .fold((f64::INFINITY, 0.0), |(d, best), m| {
            if (m - fr).abs() < d {
                ((m - fr).abs(), m)
            } else {
                (d, best)
            }
        })
        .1;
    let goal = move |t: &DiagnosticsTrial| -> Vec<Requirement> {
        let (low, high) = if t.low <= t.high {
            (t.low, t.high)
        } else {
            (t.high, t.low)
        };
        let inside: Vec<f64> = harmonics(t.rpm, f64::from(t.teeth))
            .into_iter()
            .filter(|&m| low - CLEAR_HZ < m && m < high + CLEAR_HZ)
            .collect();
        let now = if inside.is_empty() {
            "none".to_string()
        } else {
            inside
                .iter()
                .map(|m| format!("{} Hz", number(*m, 4)))
                .collect::<Vec<_>>()
                .join(", ")
        };
        vec![
            kept("Shaft speed", t.rpm, rpm, "rpm"),
            kept("Pinion teeth", f64::from(t.teeth), teeth, ""),
            kept("Resonance", t.resonance, fr, "Hz"),
            at_most("The band's bottom", low, lo, "Hz"),
            at_least("The band's top", high, hi, "Hz"),
            Requirement {
                wanted: format!("No mesh harmonic within {} Hz of the band", sig(CLEAR_HZ, 6)),
                now,
                met: inside.is_empty(),
                given: false,
            },
        ]
    };
    let setup = state(|s| {
        s.rpm = rpm;
        s.teeth = teeth as u32;
        s.resonance = fr;
        s.bearing = BearingFault::Outer;
        s.tab = TAB_GEAR;
    });
    let designed = DiagnosticsTrial {
        low: design.0,
        high: design.1,
        ..setup.clone()
    };
    Question::spec(
        format!(
            "A {teeth}-tooth pinion at {} rpm; the bearing's strikes ring a casing resonance at {} Hz. Choose the \
             envelope's band so that it holds the resonance ± {} % and no mesh harmonic comes within {} Hz of it.",
            sig(rpm, 6),
            sig(fr, 6),
            sig(100.0 * ENVELOPE_REACH, 6),
            sig(CLEAR_HZ, 6)
        ),
        format!(
            "The band needs {} to {} Hz. The mesh is at {} Hz, its harmonics at {} and {} Hz; the nearest, {} Hz, \
             sits {} the resonance, so the band can't stretch that way. {} to {} Hz does.",
            number(lo, 4),
            number(hi, 4),
            number(mesh[0], 4),
            number(mesh[1], 4),
            number(mesh[2], 4),
            number(near, 4),
            if near > fr { "above" } else { "below" },
            sig(design.0, 6),
            sig(design.1, 6)
        ),
        setup,
        Box::new(goal),
        designed,
    )
}

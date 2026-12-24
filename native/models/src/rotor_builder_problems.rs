//! The Rotor builder page's practice problems, as `course/rotor_builder_trials.py`'s `PROBLEMS`: each question's
//! numbers printed round, its answer worked from them as printed, with the rotor model (`first_mode`, `modes`,
//! `sweep`).
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/builder_problems.json`, made from the Python's draws. A problem's title and hint are the export's
//! (`native/data/rotor_builder_page.json`).

use crate::frame::STEEL;
use crate::practice::{Draw, Problem, Question, Requirement, at_least, kept, number, pick};
use crate::rotor_builder::{
    DISC_LIBRARY, Disc, RPM, Rotor, Seal, Section, TWO_PI, Theory, assemble, modes, pinned_ends, round_even,
    solid_disc, uniform,
};
use crate::rotor_builder_sweep::{N_BRANCHES, sweep};
use crate::rotor_builder_trials::{
    BuilderState, OPENING_PEDESTAL, Start, TAB_CAMPBELL, TAB_RESPONSE, first_mode, internal, opening_rotor, overhung,
    quarter_disc, sealed,
};
use crate::text::number as sig;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<BuilderState>; 12] = [
    Problem {
        key: "section-inertia",
        make: section_inertia,
    },
    Problem {
        key: "disc-inertia",
        make: disc_inertia,
    },
    Problem {
        key: "spin-split",
        make: spin_split,
    },
    Problem {
        key: "hollow",
        make: hollow,
    },
    Problem {
        key: "nutation",
        make: nutation,
    },
    Problem {
        key: "stiffen-spec",
        make: spec_stiffen,
    },
    Problem {
        key: "log-dec",
        make: log_dec,
    },
    Problem {
        key: "critical",
        make: critical_speed,
    },
    Problem {
        key: "backward",
        make: backward,
    },
    Problem {
        key: "pedestal-series",
        make: pedestal_series,
    },
    Problem {
        key: "internal",
        make: internal_damping,
    },
    Problem {
        key: "swirl-brake",
        make: swirl_brake_spec,
    },
];

fn s6(x: f64) -> String {
    sig(x, 6)
}

fn strings(choices: &[&str]) -> Vec<String> {
    choices.iter().map(|c| (*c).to_string()).collect()
}

fn state(rotor: Rotor) -> BuilderState {
    BuilderState {
        rotor,
        ..BuilderState::default()
    }
}

fn section_inertia(draw: &mut dyn Draw) -> Question<BuilderState> {
    let outer = pick(draw, &[40.0, 50.0, 60.0, 80.0, 100.0]);
    let inner = round_even(pick(draw, &[0.0, 0.25, 0.5, 0.6]) * outer);
    let s = Section::new(1.0, outer / 1000.0, inner / 1000.0, STEEL, 2);
    let bore = if inner != 0.0 {
        format!(" with a {} mm bore", s6(inner))
    } else {
        ", solid".into()
    };
    Question::number(
        format!(
            "A shaft section {} mm across{bore}. What is its diametral second moment of area I, the one in its \
             bending stiffness EI, in cm⁴?",
            s6(outer)
        ),
        s.inertia() * 1e8,
        format!(
            "I = π(D⁴ − d⁴)/64 = π({}⁴ − {}⁴)/64 = {} cm⁴ (D and d in cm). Its polar moment, about the spin axis, is \
             twice that.",
            s6(outer / 10.0),
            s6(inner / 10.0),
            number(s.inertia() * 1e8, 4)
        ),
        "cm⁴",
    )
}

fn disc_inertia(draw: &mut dyn Draw) -> Question<BuilderState> {
    let diameter = pick(draw, &[200.0, 250.0, 300.0, 400.0]);
    let thickness = pick(draw, &[20.0, 30.0, 40.0, 50.0]);
    let d = solid_disc(0.0, STEEL, diameter / 1000.0, thickness / 1000.0, 0.0, "Custom");
    Question::number(
        format!(
            "A solid steel disk (7850 kg/m³) {} mm across and {} mm thick. What is its polar moment of inertia \
             I<sub>p</sub>, about the spin axis?",
            s6(diameter),
            s6(thickness)
        ),
        d.ip,
        format!(
            "m = ρπR²t = {} kg, and I<sub>p</sub> = mR²/2 = {} kg·m². Its diametral I<sub>d</sub> = m(3R² + t²)/12 = \
             {} kg·m², about half: a thin disk has I<sub>p</sub> ≈ 2I<sub>d</sub>.",
            number(d.mass, 4),
            number(d.ip, 4),
            number(d.id, 4)
        ),
        "kg·m²",
    )
}

const SPLIT_WHY: &str = "The gyroscopic moment stiffens the forward whirl but softens the backward one: they split, one \
                         up and one down.";

fn spin_split(draw: &mut dyn Draw) -> Question<BuilderState> {
    let rpm = pick(draw, &[3000.0, 6000.0, 10000.0]);
    Question::choice(
        format!(
            "The disk a quarter of the way along the pinned shaft (Things to try: <i>A disk off center</i>) spins at \
             {} rpm. At rest each mode is a pair at one frequency. What does the spin do to the pair?",
            s6(rpm)
        ),
        0,
        "The disk tilts as the shaft bends, and a tilting, spinning disk has a gyroscopic moment I<sub>p</sub>Ω × \
         its tilt rate: it stiffens the forward whirl (its frequency rises) and softens the backward one (it falls). \
         The higher modes, which tilt the disk more, split more."
            .into(),
        &strings(&[
            "The forward whirl rises, the backward one falls",
            "Both rise",
            "Both fall",
            "Nothing: the spin does no work",
        ]),
        &[
            "",
            SPLIT_WHY,
            SPLIT_WHY,
            "It does no work, but it couples the tilts: the moment I<sub>p</sub>Ω × tilt rate stiffens one whirl and \
             softens the other.",
        ],
    )
    .predict(BuilderState {
        rpm,
        picked: Some(("disc", 0)),
        ..state(quarter_disc())
    })
}

fn hollow(draw: &mut dyn Draw) -> Question<BuilderState> {
    let outer = pick(draw, &[40.0, 50.0, 60.0]);
    let ratio = pick(draw, &[0.4, 0.5, 0.6, 0.7]);
    let inner = round_even(ratio * outer);
    let solid = pinned_ends(
        &Rotor {
            sections: uniform(1.0, outer / 1000.0, 4, 3, STEEL),
            theory: Theory::Rayleigh,
            ..Rotor::default()
        },
        1e12,
    );
    let mut bored = solid.clone();
    for s in &mut bored.sections {
        s.inner = inner / 1000.0;
    }
    let (f0, _) = first_mode(&solid, 0.0, None).expect("a pinned shaft");
    let (f1, _) = first_mode(&bored, 0.0, None).expect("a pinned shaft");
    Question::number(
        format!(
            "A steel shaft 1 m long and {} mm across, pinned at its ends (Euler–Bernoulli beams), has its first mode \
             at {} Hz. Bore it out to {} mm (d/D = {}). Where is its first mode now?",
            s6(outer),
            number(f0, 4),
            s6(inner),
            s6(ratio)
        ),
        f1,
        format!(
            "f ∝ √(EI/ρA), and I/A = (D² + d²)/16: so f rises by √(1 + (d/D)²) = {}, to {} Hz. Boring out loses mass \
             faster than stiffness: the material near the center bends little.",
            number(f1 / f0, 4),
            number(f1, 4)
        ),
        "Hz",
    )
    .setup(BuilderState {
        picked: Some(("section", 0)),
        ..state(bored)
    })
}

fn nutation(draw: &mut dyn Draw) -> Question<BuilderState> {
    let rpm = pick(draw, &[1500.0, 3000.0, 6000.0]);
    let length = pick(draw, &[0.5, 1.0]);
    let diameter = pick(draw, &[50.0, 80.0, 100.0]);
    let rotor = Rotor {
        sections: uniform(length, diameter / 1000.0, 4, 3, STEEL),
        ..Rotor::default()
    };
    let m = modes(&assemble(&rotor).expect("a free shaft"), rpm * RPM, None).expect("its modes");
    let f = m.hz[0];
    let ratio = 1.5 * (diameter / 1000.0).powi(2) / (length * length);
    Question::number(
        format!(
            "A free steel shaft (no bearings), {} m long and {} mm across, spins at {} rpm. Its slowest mode is a slow \
             forward whirl of the whole shaft, wobbling as a rigid body: its nutation. At what frequency?",
            s6(length),
            s6(diameter),
            s6(rpm)
        ),
        f,
        format!(
            "A free rigid body's nutation is at I<sub>p</sub>Ω/I<sub>d</sub>. For a slender shaft I<sub>p</sub> = \
             mD²/8 and I<sub>d</sub> = mL²/12, so I<sub>p</sub>/I<sub>d</sub> = 1.5D²/L² = {}: at {} rev/s that is {} \
             Hz (the model, which bends a little too: {} Hz).",
            number(ratio, 3),
            s6(rpm / 60.0),
            number(ratio * rpm / 60.0, 3),
            number(f, 4)
        ),
        "Hz",
    )
    .tolerance(0.03)
    .setup(BuilderState { rpm, ..state(rotor) })
}

fn spec_stiffen(draw: &mut dyn Draw) -> Question<BuilderState> {
    let rpm = 3000.0;
    let target = pick(draw, &[70.0, 75.0, 80.0]);
    let start = quarter_disc();
    let (length, disc_mass) = (start.length(), start.discs[0].mass);
    let goal = move |t: &BuilderState| -> Vec<Requirement> {
        let f = first_mode(&t.rotor, rpm, None).map_or(0.0, |m| m.0);
        let d = t.rotor.discs.first().cloned().unwrap_or(Disc {
            z: 0.0,
            mass: 0.0,
            ip: 0.0,
            id: 0.0,
            ..Disc::default()
        });
        vec![
            at_least("the first mode at 3000 rpm", f, target, "Hz"),
            kept("the shaft's length", t.rotor.length(), length, "m"),
            kept("the disk's mass", d.mass, disc_mass, "kg"),
            kept("the speed", t.rpm, rpm, "rpm"),
        ]
    };
    let design = Rotor {
        sections: uniform(1.0, 0.06, 4, 3, STEEL),
        ..start.clone()
    };
    let now = first_mode(&start, rpm, None).expect("the trial's rotor").0;
    let then = first_mode(&design, rpm, None).expect("a thicker shaft").0;
    Question::spec(
        format!(
            "The pinned shaft with a 300 mm disk a quarter along has its first mode at {} Hz at {} rpm. Raise it to {} \
             Hz or more without changing the shaft's length or the disk (thicken the shaft: Select a section, then \
             its diameter on the left).",
            number(now, 4),
            s6(rpm),
            s6(target)
        ),
        format!(
            "The frequency goes as √(k/m), and the shaft's k as D⁴ while its mass goes as D²: a 60 mm shaft gives {} \
             Hz.",
            number(then, 4)
        ),
        BuilderState {
            rpm,
            picked: Some(("section", 0)),
            ..state(start)
        },
        Box::new(goal),
        BuilderState {
            rpm,
            picked: Some(("section", 0)),
            ..state(design)
        },
    )
}

fn log_dec(draw: &mut dyn Draw) -> Question<BuilderState> {
    let zeta = pick(draw, &[0.5, 1.0, 2.0, 5.0, 10.0, 20.0]);
    let z = zeta / 100.0;
    let delta = TWO_PI * z / (1.0 - z * z).sqrt();
    Question::number(
        format!(
            "A rotor's least damped mode has ζ = {} %. What is its logarithmic decrement δ, the ln of the ratio of one \
             swing's peak to the next, which API 684 asks to be 0.1 or more?",
            s6(zeta)
        ),
        delta,
        format!(
            "δ = 2πζ/√(1 − ζ²) = {}, about 2πζ while ζ is small. δ = 0.1 is ζ = 1.6 %.",
            number(delta, 4)
        ),
        "",
    )
    .setup(BuilderState {
        rpm: 6000.0,
        tab: TAB_CAMPBELL,
        ..state(sealed())
    })
}

fn critical_speed(draw: &mut dyn Draw) -> Question<BuilderState> {
    let diameter = pick(draw, &[40.0, 50.0, 60.0]);
    let kind = pick(draw, &[0.0, 1.0, 2.0]) as usize;
    let rotor = pinned_ends(
        &Rotor {
            sections: uniform(1.0, diameter / 1000.0, 4, 3, STEEL),
            discs: vec![DISC_LIBRARY[kind].at(0.5)],
            ..Rotor::default()
        },
        1e12,
    );
    let a = assemble(&rotor).expect("a pinned shaft");
    let f0 = modes(&a, 0.0, None).expect("its modes").hz[0];
    let top = 1.5 * 60.0 * f0;
    let first = sweep(&a, top, 25, N_BRANCHES)
        .expect("its sweep")
        .criticals
        .into_iter()
        .find(|c| c.forward())
        .expect("a forward critical below 1.5 × the first mode");
    Question::number(
        format!(
            "A {} mm steel shaft 1 m long, pinned at its ends, carries a {} at midspan. At rest its first pair of \
             modes is at {} Hz. At what speed is its first forward critical speed, where unbalance drives it?",
            s6(diameter),
            DISC_LIBRARY[kind].name.to_lowercase(),
            number(f0, 4)
        ),
        first.rpm,
        format!(
            "At a critical the whirl's frequency is the shaft's, the rpm over 60. A disk at midspan doesn't tilt in \
             the first mode, so its gyroscopic moment hardly moves it: the critical ≈ 60 × {} = {} rpm (the Campbell \
             diagram's crossing: {} rpm, the shaft's own sections tilting a little).",
            number(f0, 4),
            number(60.0 * f0, 4),
            number(first.rpm, 4)
        ),
        "rpm",
    )
    .setup(BuilderState {
        rpm: first.rpm,
        tab: TAB_CAMPBELL,
        top_rpm: round_even(top / 100.0) * 100.0,
        ..state(rotor)
    })
}

fn pedestal_series(draw: &mut dyn Draw) -> Question<BuilderState> {
    let bearing = pick(draw, &[10.0, 20.0, 50.0]);
    let support = pick(draw, &[5.0, 10.0, 20.0, 40.0]);
    let k = 1.0 / (1.0 / bearing + 1.0 / support);
    let ped = crate::rotor_builder::Pedestal {
        kx: support * 1e6,
        ..OPENING_PEDESTAL
    };
    let mut rotor = opening_rotor();
    for b in &mut rotor.bearings {
        b.kxx = bearing * 1e6;
        b.pedestal = Some(ped);
    }
    Question::number(
        format!(
            "A bearing of {} MN/m sideways sits in a pedestal whose support to the ground is {} MN/m sideways. Leaving \
             the pedestal's mass out, how stiff is the shaft held sideways there, in MN/m?",
            s6(bearing),
            s6(support)
        ),
        k,
        format!(
            "The shaft's push goes through the bearing, then the support: two springs in series, so their \
             flexibilities add: 1/k = 1/{} + 1/{}, k = {} MN/m, softer than either. The pedestal's mass, moving with \
             it, lowers the critical further.",
            s6(bearing),
            s6(support),
            number(k, 4)
        ),
        "MN/m",
    )
    .setup(BuilderState {
        picked: Some(("pedestal", 0)),
        ..state(rotor)
    })
}

fn backward(_: &mut dyn Draw) -> Question<BuilderState> {
    Question::choice(
        "The overhung fan on round bearings has criticals at 4091 rpm (backward), 5480 rpm (forward) and 9507 rpm \
         (backward). Running up through them with its unbalance, how big is its orbit at the backward ones?"
            .into(),
        1,
        "The unbalance turns with the shaft, forward, so on round bearings it does no work on a backward whirl: 1003 \
         µm at 5480 rpm, but 12.5 and 13.7 µm at 4091 and 9507 rpm, only the forward branch's tail. On anisotropic \
         bearings the modes are ellipses, part forward and part backward, and a backward critical does respond."
            .into(),
        &strings(&[
            "As big as at the forward one",
            "Tiny: the unbalance can't drive a backward whirl",
            "Infinite: the backward branch has no damping",
            "Zero exactly, at any bearings",
        ]),
        &[
            "The unbalance turns with the shaft, forward: on round bearings it does no work on a backward whirl.",
            "",
            "The unbalance does no work on a backward whirl on round bearings, so it barely moves it: 12.5 and 13.7 µm, \
             only the forward branch's tail.",
            "On anisotropic bearings the modes are ellipses, part forward, and a backward critical does respond; on \
             round ones what's left is the forward branch's tail.",
        ],
    )
    .predict(BuilderState {
        rpm: 4091.0,
        start: Start::Speed,
        tab: TAB_RESPONSE,
        picked: Some(("disc", 0)),
        ..state(overhung())
    })
}

fn internal_damping(_: &mut dyn Draw) -> Question<BuilderState> {
    Question::choice(
        "A shaft's internal damping (its material's, or a shrink fit's slip) damps every mode of the rotor at rest. \
         What does it do to the forward whirl above the first critical speed?"
            .into(),
        2,
        "It turns with the shaft and resists the bending rate the shaft feels, the whirl's less the spin's. Below the \
         critical the whirl outruns the shaft and it damps; at the critical the whirl is synchronous and it does \
         nothing; above, the shaft outruns the whirl and it drags it on round, feeding it. With damping in the \
         bearings the onset comes a little above the critical (here 4245 rpm, 1.44 × 2947)."
            .into(),
        &strings(&[
            "Damps it more, the faster it spins",
            "Nothing: damping can't drive",
            "Drives it: past some speed above the critical the whirl grows",
            "Stiffens it, like the gyroscopic moment",
        ]),
        &[
            "It resists the bending rate the shaft feels, the whirl's less the spin's: above the critical the shaft \
             outruns the whirl, and it drags the whirl on.",
            "Damping that turns with the shaft can drive a whirl the shaft outruns: past the critical it feeds it.",
            "",
            "The gyroscopic moment stiffens; internal damping is a force on the bending rate, which feeds the whirl \
             above the critical.",
        ],
    )
    .predict(BuilderState {
        rpm: 3000.0,
        tab: TAB_CAMPBELL,
        top_rpm: 8000.0,
        ..state(internal())
    })
}

fn swirl_brake_spec(draw: &mut dyn Draw) -> Question<BuilderState> {
    let target = pick(draw, &[8000.0, 9000.0, 10000.0]);
    let start = sealed();
    let seal = start.seals[0];
    let goal = move |t: &BuilderState| -> Vec<Requirement> {
        let s = t.rotor.seals.first().copied().unwrap_or(Seal {
            z: 0.0,
            k: 0.0,
            c: 0.0,
            swirl: 0.0,
            mass: 0.0,
        });
        let onset = match assemble(&t.rotor).and_then(|a| sweep(&a, target, 41, N_BRANCHES)) {
            Ok(s) => s.onset,
            Err(_) => Some(0.0),
        };
        vec![
            at_least("the speed it stays stable to", onset.unwrap_or(target), target, "rpm"),
            kept("the seal's stiffness", s.k / 1e6, seal.k / 1e6, "MN/m"),
            kept("the seal's damping", s.c / 1e3, seal.c / 1e3, "kN·s/m"),
        ]
    };
    let design = Rotor {
        seals: vec![Seal { swirl: 0.1, ..seal }],
        ..start.clone()
    };
    let setup = |rotor| BuilderState {
        rpm: 6000.0,
        tab: TAB_CAMPBELL,
        picked: Some(("seal", 0)),
        top_rpm: target,
        ..state(rotor)
    };
    Question::spec(
        format!(
            "The rotor with a seal (Things to try: <i>A seal's swirl</i>) grows unstable at 6845 rpm, its fluid \
             swirling at half the shaft's speed. Keep it stable to {} rpm without changing the seal's stiffness or \
             damping (select the seal; the Campbell tab's lower plot shows the onset).",
            s6(target)
        ),
        "The seal drives the forward whirl through k<sub>xy</sub> = λΩc: cut the swirl and the drive goes with it. A \
         <b>swirl brake</b> (vanes at the seal's inlet) does that: at λ = 0.1 it is stable throughout. More damping \
         in the bearings works too."
            .into(),
        setup(start),
        Box::new(goal),
        setup(design),
    )
}

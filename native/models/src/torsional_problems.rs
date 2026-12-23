//! The Torsional vibration page's practice problems, as `course/torsional_trials.py`'s `PROBLEMS`: each question's
//! numbers printed round, its answer worked from them as printed, with `torsional.rs`'s functions.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/torsional_problems.json`, made from the Python's draws. A problem's title and hint are the export's
//! (`native/data/torsional_page.json`).

use std::f64::consts::PI;

use crate::practice::{Draw, Problem, Question, Requirement, at_least, at_most, kept, number, pick, rounded};
use crate::text;
use crate::torsional::{Disc, DriveTrain, Link, Shaft, TWO_PI, criticals, fan, separation, two_inertia_hz};
use crate::torsional_views::{COMPRESSOR_NAME, MARGIN, TAB_MODES, TorsionalState};

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<TorsionalState>; 11] = [
    Problem {
        key: "two-discs",
        make: two_discs,
    },
    Problem {
        key: "shaft-stiffness",
        make: shaft_stiffness,
    },
    Problem {
        key: "referred",
        make: referred,
    },
    Problem {
        key: "critical",
        make: critical,
    },
    Problem {
        key: "margin",
        make: margin,
    },
    Problem {
        key: "tooth-pass",
        make: tooth_pass,
    },
    Problem {
        key: "node",
        make: node,
    },
    Problem {
        key: "softer-coupling",
        make: softer_coupling,
    },
    Problem {
        key: "rigid-gears",
        make: rigid_gears,
    },
    Problem {
        key: "faster-running",
        make: faster_running,
    },
    Problem {
        key: "coupling-spec",
        make: coupling_spec,
    },
];

/// The practice module's `number(x)`: 3 figures.
fn n3(x: f64) -> String {
    number(x, 3)
}

/// The view's `number(x, 6)`, as the prompts print a drawn value.
fn sig(x: f64) -> String {
    text::number(x, 6)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// The fan preset's train with its inertias and coupling changed (`_fan`).
fn fan_with(j1: f64, j2: f64, k: f64) -> DriveTrain {
    let f = fan();
    let damping = f.discs[1].damping;
    let coupling = f.links[0].damping();
    f.with_disc(0, Disc::new("Motor", j1, 0.0))
        .and_then(|t| t.with_disc(1, Disc::new("Fan", j2, damping)))
        .and_then(|t| t.with_link(0, Link::Shaft(Shaft::new(k, coupling, "Coupling"))))
        .expect("a fan's train")
}

fn state(f: impl FnOnce(&mut TorsionalState)) -> TorsionalState {
    let mut s = TorsionalState::default();
    f(&mut s);
    s
}

fn two_discs(rng: &mut dyn Draw) -> Question<TorsionalState> {
    let j1 = pick(rng, &[0.5, 1.0, 2.0, 4.0]);
    let j2 = pick(rng, &[5.0, 10.0, 20.0, 50.0]);
    let k = pick(rng, &[20.0, 50.0, 100.0, 200.0, 500.0]); // kN·m/rad
    let f = two_inertia_hz(j1, j2, 1000.0 * k);
    Question::number(
        format!(
            "A {} kg·m² motor drives a {} kg·m² fan through a coupling of {} kN·m/rad. At what frequency does the \
             train twist?",
            sig(j1),
            sig(j2),
            sig(k)
        ),
        f,
        format!(
            "Two disks on one shaft: f = √(k (J₁ + J₂) / J₁J₂) / 2π = √({}×10³ × {} / {}) / 2π = {}/2π = {} Hz. (The \
             train's other mode is the whole of it turning, at 0 Hz.)",
            sig(k),
            sig(j1 + j2),
            sig(j1 * j2),
            n3(TWO_PI * f),
            n3(f)
        ),
        "Hz",
    )
    .setup(state(|s| {
        s.train = Some(fan_with(j1, j2, 1000.0 * k));
        s.tab = TAB_MODES;
        s.element = 2;
    }))
}

fn shaft_stiffness(rng: &mut dyn Draw) -> Question<TorsionalState> {
    let d = pick(rng, &[30.0, 50.0, 80.0, 100.0]);
    let length = pick(rng, &[0.5, 1.0, 2.0]);
    let j = PI * (d / 1000.0).powf(4.0) / 32.0;
    let k = 80e9 * j / length;
    Question::number(
        format!(
            "A solid steel shaft (G = 80 GPa) {} mm across and {} m long. What is its torsional stiffness?",
            sig(d),
            sig(length)
        ),
        k / 1000.0,
        format!(
            "J = πd⁴/32 = {}×10⁻⁸ m⁴, so k = GJ/L = 80×10⁹ × {}×10⁻⁸ / {} = {} kN·m/rad. It goes as d⁴: twice as \
             thick is 16 times as stiff.",
            n3(j * 1e8),
            n3(j * 1e8),
            sig(length),
            n3(k / 1000.0)
        ),
        "kN·m/rad",
    )
}

fn referred(rng: &mut dyn Draw) -> Question<TorsionalState> {
    let z_in = pick(rng, &[60.0, 90.0, 120.0]) as u32;
    let z_out = pick(rng, &[20.0, 30.0, 40.0]) as u32;
    let j = pick(rng, &[0.05, 0.1, 0.3, 0.5]);
    let ratio = z_in as f64 / z_out as f64;
    let referred = j * (ratio * ratio);
    Question::number(
        format!(
            "A compressor wheel of {} kg·m² turns on a pinion of {z_out} teeth, driven by a bull gear of {z_in} on the \
             motor's shaft. What inertia does it add, referred to the motor's shaft?",
            sig(j)
        ),
        referred,
        format!(
            "The pinion turns {z_in}/{z_out} = {} times as fast, so its kinetic energy is that of J n² on the motor's \
             shaft: {} × {}² = {} kg·m². A small wheel at high speed weighs a lot on the motor.",
            n3(ratio),
            sig(j),
            n3(ratio),
            n3(referred)
        ),
        "kg·m²",
    )
    .setup(state(|s| {
        s.preset = COMPRESSOR_NAME.into();
        s.rpm = 1490.0;
        s.tab = TAB_MODES;
        s.element = 6;
    }))
}

fn critical(rng: &mut dyn Draw) -> Question<TorsionalState> {
    let f = pick(rng, &[12.0, 20.0, 35.0, 52.3, 97.3]);
    let order = pick(rng, &[1.0, 2.0, 3.0, 6.0]);
    let rpm = 60.0 * f / order;
    Question::number(
        format!(
            "A drive train's mode is at {} Hz. At what speed does a {}× excitation meet it?",
            sig(f),
            sig(order)
        ),
        rpm,
        format!(
            "The order's frequency is {} × rpm/60; it equals {} Hz at 60 × {}/{} = {} rpm.",
            sig(order),
            sig(f),
            sig(f),
            sig(order),
            n3(rpm)
        ),
        "rpm",
    )
}

fn margin(rng: &mut dyn Draw) -> Question<TorsionalState> {
    let f = pick(rng, &[45.0, 50.0, 52.3, 55.0, 60.0]);
    // no pair puts the 2× critical (30 f rpm) on the running speed: a 0 % margin no tolerance could mark
    let rpm = pick(rng, &[1200.0, 1450.0, 1480.0, 1780.0]);
    let order = 2.0;
    let critical = 60.0 * f / order;
    let margin = 100.0 * separation(critical, rpm);
    Question::number(
        format!(
            "A misaligned coupling excites 2× the running speed of {} rpm; the train's mode is at {} Hz. How far is \
             that critical from the running speed, as a percentage of it?",
            sig(rpm),
            sig(f)
        ),
        margin,
        format!(
            "The 2× line meets {} Hz at 60 × {}/2 = {} rpm, {} % {} {} rpm. API 617 asks for 10 %.",
            sig(f),
            sig(f),
            n3(critical),
            n3(margin),
            if critical > rpm { "above" } else { "below" },
            sig(rpm)
        ),
        "%",
    )
    .tolerance(0.02)
}

fn tooth_pass(rng: &mut dyn Draw) -> Question<TorsionalState> {
    let teeth = pick(rng, &[40.0, 60.0, 90.0, 120.0]) as u32;
    let f = pick(rng, &[1500.0, 2000.0, 2688.0, 3000.0]);
    let rpm = 60.0 * f / teeth as f64;
    Question::number(
        format!(
            "A gear of {teeth} teeth turns at the motor's speed, and the mesh's own mode is at {} Hz. At what motor \
             speed does the tooth-pass meet it?",
            sig(f)
        ),
        rpm,
        format!(
            "The teeth pass at z × rpm/60 = {teeth} × rpm/60 Hz, which is {} Hz at 60 × {}/{teeth} = {} rpm.",
            sig(f),
            sig(f),
            n3(rpm)
        ),
        "rpm",
    )
    .setup(state(|s| {
        s.preset = COMPRESSOR_NAME.into();
        s.rpm = 1490.0;
        s.element = 3;
    }))
}

fn node(rng: &mut dyn Draw) -> Question<TorsionalState> {
    let j1 = pick(rng, &[1.0, 2.0, 4.0]);
    let j2 = pick(rng, &[5.0, 10.0, 20.0]);
    let share = 100.0 * j2 / (j1 + j2);
    Question::number(
        format!(
            "A {} kg·m² motor and a {} kg·m² fan on one shaft twist in their mode. How far along the shaft from the \
             motor is the node, the point that doesn't swing, as a percentage of its length?",
            sig(j1),
            sig(j2)
        ),
        share,
        format!(
            "The two swing opposite, J₁θ₁ = −J₂θ₂ (no net momentum), so θ₁/θ₂ = −{}/{}, and the twist falls linearly \
             along the shaft: the node is J₂/(J₁ + J₂) = {} % of the way, near the heavier disk.",
            sig(j2),
            sig(j1),
            n3(share)
        ),
        "%",
    )
    .tolerance(0.01)
    .setup(state(|s| {
        s.train = Some(fan_with(j1, j2, fan().links[0].stiffness()));
        s.tab = TAB_MODES;
    }))
}

fn softer_coupling(_rng: &mut dyn Draw) -> Question<TorsionalState> {
    Question::choice(
        "The motor and fan's coupling is made four times softer. What happens to the train's frequency?".into(),
        0,
        "It halves, 52.3 Hz to 26.2 Hz: f ∝ √k. The 2× critical moves from 1569 to 785 rpm, below the running speed, \
         passed on the way up."
            .into(),
        &strings(&[
            "It halves",
            "It falls to a quarter",
            "It falls by about a quarter",
            "It stays the same",
        ]),
        &[
            "",
            "f ∝ √k: a quarter of the stiffness is half the frequency, not a quarter of it.",
            "f ∝ √k, so four times softer halves it: 52.3 to 26.2 Hz.",
            "The coupling is the train's spring: softer, and its frequency falls, as √k.",
        ],
    )
    .predict(state(|s| {
        s.train = Some(fan_with(2.0, 10.0, fan().links[0].stiffness() / 4.0))
    }))
}

fn rigid_gears(_rng: &mut dyn Draw) -> Question<TorsionalState> {
    Question::choice(
        "The geared compressor's mesh is treated as rigid, the two gears merged into one inertia. What happens to its \
         two lower modes, 38.9 and 83.1 Hz?"
            .into(),
        0,
        "They barely move (0.05 % and 0.01 %): the mesh is far stiffer than the couplings, so they hardly twist it. \
         Only the 2688 Hz mode, the gears bouncing on their teeth, is lost."
            .into(),
        &strings(&[
            "They barely move",
            "They rise a lot",
            "They fall a lot",
            "They disappear",
        ]),
        &[
            "",
            "The mesh was already far stiffer than the couplings, so the lower modes hardly twist it: making it rigid \
             barely moves them.",
            "Merging the gears keeps their inertia, and the lower modes hardly twist the mesh: they barely move.",
            "Only the mode of the gears bouncing on their teeth, at 2688 Hz, is lost; the lower two hardly twist the \
             mesh.",
        ],
    )
    .predict(state(|s| {
        s.preset = COMPRESSOR_NAME.into();
        s.rpm = 1490.0;
        s.tab = TAB_MODES;
    }))
}

fn faster_running(_rng: &mut dyn Draw) -> Question<TorsionalState> {
    Question::choice(
        "The motor and fan are run 10 % faster. What happens to the torsional critical speeds?".into(),
        0,
        "Nothing: the train's frequencies don't depend on its speed, so the criticals stay where they are. Only the \
         band around the running speed moves, here onto the 2× critical at 1569 rpm."
            .into(),
        &strings(&["They stay where they are", "They rise 10 %", "They fall 10 %", "They rise as the speed squared"]),
        &[
            "",
            "The train's frequencies come from its inertias and stiffnesses, not its speed: the criticals stay, and the \
             running speed moves toward them.",
            "The train's frequencies come from its inertias and stiffnesses, not its speed: the criticals stay, and the \
             running speed moves toward them.",
            "A forcing's size can grow with the speed; the frequencies, from J and k, don't move.",
        ],
    )
    .predict(state(|s| {
        s.rpm = 1630.0;
        s.theory = true;
    }))
}

fn coupling_spec(rng: &mut dyn Draw) -> Question<TorsionalState> {
    let j1 = pick(rng, &[1.0, 2.0, 4.0]);
    let j2 = pick(rng, &[5.0, 10.0, 20.0]);
    let rpm = pick(rng, &[1000.0, 1480.0, 1780.0, 2960.0]);
    let stiff = j1 * j2 / (j1 + j2); // k = (2πf)² J₁J₂/(J₁ + J₂)
    // the coupling (N·m/rad) whose 2× critical is at `ratio` × the running speed
    let k_at = move |ratio: f64| {
        let w = TWO_PI * 2.0 * ratio * rpm / 60.0;
        w * w * stiff
    };
    let softest = rounded(k_at(0.95) / 1000.0, 3); // kN·m/rad
    let stiffest = rounded(k_at(1.35) / 1000.0, 3);
    let design = rounded(k_at(1.2) / 1000.0, 3);
    let start = rounded(k_at(1.0) / 1000.0, 3);
    let goal = move |t: &TorsionalState| {
        let train = t.drive_train();
        let running = t.running_rpm();
        let all = criticals(&train, 1e9, None);
        let band = all.iter().any(|c| separation(c.rpm, running) < MARGIN / 100.0);
        let two = train.n() == 2 && matches!(train.links[0], Link::Shaft(_));
        let k = if two {
            train.links[0].stiffness() / 1000.0
        } else {
            f64::NAN
        };
        let near = all
            .iter()
            .map(|c| separation(c.rpm, running))
            .fold(f64::INFINITY, f64::min);
        vec![
            Requirement {
                wanted: "Two disks on a coupling".into(),
                now: format!("{} disks", train.n()),
                met: two,
                given: false,
            },
            kept("The motor's inertia", train.discs[0].inertia, j1, "kg·m²"),
            kept("The fan's inertia", train.discs[train.n() - 1].inertia, j2, "kg·m²"),
            kept("The running speed", running, rpm, "rpm"),
            Requirement {
                wanted: format!("No critical within {} % of the running speed", sig(MARGIN)),
                now: format!("the nearest {} % away", n3(100.0 * near)),
                met: two && !band,
                given: false,
            },
            at_least("The coupling (it must carry the torque)", k, softest, "kN·m/rad"),
            at_most("The coupling (stiffer ones cost more)", k, stiffest, "kN·m/rad"),
        ]
    };
    let with = |k: f64| {
        state(|s| {
            s.train = Some(fan_with(j1, j2, 1000.0 * k));
            s.rpm = rpm;
            s.element = 1;
            s.theory = true;
        })
    };
    Question::spec(
        format!(
            "A {} kg·m² motor drives a {} kg·m² fan at {} rpm, and the coupling's misalignment excites 2×. Choose the \
             coupling's stiffness, between {} and {} kN·m/rad, so no torsional critical is within {} % of the running \
             speed.",
            sig(j1),
            sig(j2),
            sig(rpm),
            n3(softest),
            n3(stiffest),
            sig(MARGIN)
        ),
        format!(
            "The 2× line meets f = √(k (J₁ + J₂)/J₁J₂)/2π at 30 f rpm, so the critical goes as √k. Within {} % is from \
             {} to {} kN·m/rad; the softest coupling allowed is above the lower end, so it has to be stiffer: {} \
             kN·m/rad or more ({} puts the critical 20 % above). The 1× critical is twice as fast, far above.",
            sig(MARGIN),
            n3(k_at(0.9) / 1000.0),
            n3(k_at(1.1) / 1000.0),
            n3(k_at(1.1) / 1000.0),
            sig(design)
        ),
        with(start),
        Box::new(goal),
        with(design),
    )
}

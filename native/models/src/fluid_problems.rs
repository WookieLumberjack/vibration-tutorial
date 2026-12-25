//! Fluid–structure's practice problems, as `course/fluid_trials.py`'s `PROBLEMS`: each question's numbers printed
//! round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/fluid_problems.json`, made from the Python's draws. A problem's title and hint are the export's
//! (`native/data/fluid_page.json`).

use crate::added_mass::{Body, Shape, WATER, wet_frequency};
use crate::fluid_trials::{BREADTH, FluidState, RADIUS, STRUCTURE_ZETA, TAB_DAMPER, TAB_SLOSH, TONNE};
use crate::live_fluid::Kind;
use crate::practice::{Draw, Problem, Question, at_least, at_most, kept, number, pick, rounded};
use crate::sloshing::{Tank, den_hartog, peak, slosh_frequency, slosh_mass};
use crate::text::number as sig_with;

use std::f64::consts::PI;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<FluidState>; 14] = [
    Problem {
        key: "sphere",
        make: sphere,
    },
    Problem {
        key: "cylinder",
        make: cylinder,
    },
    Problem {
        key: "confined",
        make: confined,
    },
    Problem {
        key: "plate",
        make: plate,
    },
    Problem { key: "gap", make: gap },
    Problem {
        key: "thicker",
        make: thicker,
    },
    Problem {
        key: "pipe-spec",
        make: pipe_spec,
    },
    Problem {
        key: "slosh",
        make: slosh,
    },
    Problem {
        key: "slosh-mass",
        make: slosh_mass_problem,
    },
    Problem {
        key: "tuning",
        make: tuning,
    },
    Problem {
        key: "tanks",
        make: tanks,
    },
    Problem {
        key: "deeper",
        make: deeper,
    },
    Problem {
        key: "even",
        make: even,
    },
    Problem {
        key: "damper-spec",
        make: damper_spec,
    },
];

fn sig(x: f64) -> String {
    sig_with(x, 6)
}

fn n3(x: f64) -> String {
    number(x, 3)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// A state changed by `f` (`FluidTrial("", "", **setup)`).
fn state(f: impl FnOnce(&mut FluidState)) -> FluidState {
    let mut s = FluidState::default();
    f(&mut s);
    s
}

fn sphere(rng: &mut dyn Draw) -> Question<FluidState> {
    let r = pick(rng, &[20.0, 50.0, 100.0, 200.0]); // mm
    let rho = pick(rng, &[1000.0, 1025.0, 850.0]);
    let body = Body {
        shape: Shape::Sphere,
        radius: r / 1000.0,
        fluid: rho,
        ..Body::default()
    };
    Question::number(
        format!(
            "A sphere {} mm in radius moves through a liquid of density {} kg/m³. What is its added mass?",
            sig(r),
            sig(rho)
        ),
        body.added_mass(),
        format!(
            "m<sub>a</sub> = ½ρ<sub>f</sub>(4/3)πR³ = ½ × {} × (4/3)π × {}³ = {} kg: half the liquid it displaces.",
            sig(rho),
            sig(r / 1000.0),
            n3(body.added_mass())
        ),
        "kg",
    )
}

fn cylinder(rng: &mut dyn Draw) -> Question<FluidState> {
    let r = pick(rng, &[10.0, 20.0, 25.0, 50.0]);
    let rho_s = pick(rng, &[2700.0, 7850.0, 1500.0]);
    let f = pick(rng, &[10.0, 20.0, 50.0]);
    let body = Body {
        shape: Shape::Cylinder,
        radius: r / 1000.0,
        density: rho_s,
        fluid: WATER,
        outer: f64::INFINITY,
    };
    let wet = wet_frequency(f, body.mass(), body.added_mass());
    Question::number(
        format!(
            "A solid cylinder {} mm in radius, density {} kg/m³, vibrates across its axis on springs at {} Hz in \
             vacuum. What is its natural frequency in water (1000 kg/m³)?",
            sig(r),
            sig(rho_s),
            sig(f)
        ),
        wet,
        format!(
            "Per meter, m<sub>s</sub> = ρ<sub>s</sub>πR² = {} kg and m<sub>a</sub> = ρ<sub>f</sub>πR² = {} kg, so f = \
             {} √(m<sub>s</sub>/(m<sub>s</sub> + m<sub>a</sub>)) = {} √({}/{}) = {} Hz: only the densities matter.",
            n3(body.mass()),
            n3(body.added_mass()),
            sig(f),
            sig(f),
            sig(rho_s),
            sig(rho_s + 1000.0),
            n3(wet)
        ),
        "Hz",
    )
    .setup(state(|t| t.density = rho_s))
}

fn confined(rng: &mut dyn Draw) -> Question<FluidState> {
    let r = pick(rng, &[1.1, 1.2, 1.5, 2.0]);
    let c = Body {
        shape: Shape::Cylinder,
        radius: 1.0,
        outer: r,
        ..Body::default()
    }
    .coefficient();
    Question::number(
        format!(
            "A cylinder vibrates inside a concentric pipe whose radius is {} times its own, the gap full of water. \
             What is its added-mass coefficient C<sub>a</sub> = m<sub>a</sub>/ρπR²?",
            sig(r)
        ),
        c,
        format!(
            "C<sub>a</sub> = (R<sub>o</sub>² + R²)/(R<sub>o</sub>² − R²) = ({}² + 1)/({}² − 1) = {}.",
            sig(r),
            sig(r),
            n3(c)
        ),
        "",
    )
    .setup(state(|t| {
        t.walled = true;
        t.ratio = r;
    }))
}

fn plate(rng: &mut dyn Draw) -> Question<FluidState> {
    let f = pick(rng, &[40.0, 66.6, 120.0, 250.0]);
    let beta = pick(rng, &[0.5, 2.0, 4.0, 8.4]);
    let wet = f / (1.0 + beta).sqrt();
    Question::number(
        format!(
            "A plate mode at {} Hz in air has an AVMI factor β = {} in water. What is its frequency in water?",
            sig(f),
            sig(beta)
        ),
        wet,
        format!(
            "f<sub>wet</sub> = f<sub>dry</sub>/√(1 + β) = {}/√{} = {} Hz.",
            sig(f),
            sig(1.0 + beta),
            n3(wet)
        ),
        "Hz",
    )
}

fn gap(_rng: &mut dyn Draw) -> Question<FluidState> {
    Question::choice(
        "A tube vibrates inside a pipe full of water. The pipe is made smaller, closing the gap. What happens to the \
         tube's natural frequency?"
            .into(),
        0,
        "It falls: the water has to squeeze through the gap to get round the tube, faster the narrower it is, and the \
         added mass, (R<sub>o</sub>² + R²)/(R<sub>o</sub>² − R²) times ρπR², grows without bound as the gap closes."
            .into(),
        &strings(&["It falls", "It rises", "It stays the same", "It rises, then falls"]),
        &[
            "",
            "The wall adds no stiffness; it forces the water through the gap faster, adding mass, so the frequency \
             falls.",
            "The added mass, (R<sub>o</sub>² + R²)/(R<sub>o</sub>² − R²) times ρπR², grows as the gap closes: the \
             frequency falls.",
            "The added mass only grows as the gap closes, without bound: the frequency only falls.",
        ],
    )
    .predict(state(|t| {
        t.walled = true;
        t.ratio = 1.05;
    }))
}

fn thicker(_rng: &mut dyn Draw) -> Question<FluidState> {
    Question::choice(
        "A steel plate in water is made twice as thick. What happens to its fundamental mode's AVMI factor β?".into(),
        1,
        "It halves: the water's added mass depends on the mode's shape and the plate's size, not its thickness, while \
         the plate's modal mass ρ<sub>p</sub>hab/4 doubles."
            .into(),
        &strings(&["It doubles", "It halves", "It stays the same", "It falls by 8"]),
        &[
            "β is the water's added mass over the plate's own. The plate's doubles with its thickness while the \
             water's stays, so β halves.",
            "",
            "The water's added mass depends on the mode's shape and the plate's size, not its thickness; the plate's \
             own mass doubles.",
            "That's the stiffness, which goes as h³. β compares masses: the water's stays, the plate's doubles.",
        ],
    )
    .predict(FluidState::default()) // the page has no plate: as it is
}

fn wet_hz(t: &FluidState) -> f64 {
    t.params().wet_hz()
}

fn pipe_spec(rng: &mut dyn Draw) -> Question<FluidState> {
    let ratio = pick(rng, &[1.3, 1.5, 2.0]); // the design
    let walled = move |r: f64| {
        state(|t| {
            t.walled = true;
            t.ratio = r;
        })
    };
    let design = walled(ratio);
    let need = rounded(wet_hz(&design) * 0.995, 3);
    let dry = design.params().dry_hz();
    let goal = Box::new(move |t: &FluidState| {
        vec![
            kept("Density", t.density, 7850.0, "kg/m³"),
            kept("Stiffness", t.stiffness, 1e4, "N/m"),
            kept("Fluid", t.fluid, WATER, "kg/m³"),
            at_least("Wet frequency", wet_hz(t), need, "Hz"),
        ]
    });
    Question::spec(
        format!(
            "A steel rod {} mm in radius runs inside a water-filled pipe, on supports that give it {} Hz in vacuum. Its \
             natural frequency in the pipe must stay at or above {} Hz. How small can the pipe be? Set its radius \
             (R<sub>o</sub>/R).",
            sig_with(1000.0 * RADIUS, 3),
            n3(dry),
            n3(need)
        ),
        format!(
            "The frequency rises as the gap opens and the added mass falls toward the open water's ρπR². With \
             R<sub>o</sub>/R = {}, C<sub>a</sub> = {} and the rod runs at {} Hz.",
            sig(ratio),
            n3(design.params().coefficient()),
            n3(wet_hz(&design))
        ),
        walled(1.05),
        goal,
        design,
    )
}

fn slosh(rng: &mut dyn Draw) -> Question<FluidState> {
    let l = pick(rng, &[0.5, 1.0, 2.0, 4.0]);
    let h = pick(rng, &[0.1, 0.2, 0.5, 1.0]);
    let tank = Tank {
        length: l,
        depth: h,
        ..Tank::default()
    };
    let k = PI / l;
    let f = slosh_frequency(&tank, 1);
    Question::number(
        format!(
            "A rectangular tank {} m long is filled with water to {} m. What is the frequency of its first sloshing \
             mode, along its length?",
            sig(l),
            sig(h)
        ),
        f,
        format!(
            "κ = π/L = {} /m, ω² = gκ tanh(κd) = 9.81 × {} × tanh({}), so f = {} Hz.",
            n3(k),
            n3(k),
            n3(k * h),
            n3(f)
        ),
        "Hz",
    )
    .setup(state(|t| {
        t.body = Kind::TankHeld;
        t.length = l;
        t.depth = h;
        t.tab = TAB_SLOSH;
    }))
}

fn slosh_mass_problem(rng: &mut dyn Draw) -> Question<FluidState> {
    let l = pick(rng, &[1.0, 2.0, 3.0]);
    let h = pick(rng, &[0.2, 0.5, 1.0]);
    let b = pick(rng, &[0.5, 1.0, 2.0]);
    let tank = Tank::new(l, h, b);
    let m1 = slosh_mass(&tank, 1);
    Question::number(
        format!(
            "A tank {} m long and {} m wide is filled with water to {} m. In the spring–mass analog for a sideways \
             motion along its length, what is the first sloshing mass?",
            sig(l),
            sig(b),
            sig(h)
        ),
        m1,
        format!(
            "m<sub>L</sub> = ρLBd = {} kg, and m<sub>1</sub> = m<sub>L</sub> 8 tanh(πd/L)/(π³d/L) = {} × 8 tanh({})/\
             (π³ × {}) = {} kg.",
            n3(tank.liquid_mass()),
            n3(tank.liquid_mass()),
            n3(PI * h / l),
            n3(h / l),
            n3(m1)
        ),
        "kg",
    )
    .setup(state(|t| {
        t.body = Kind::TankHeld;
        t.length = l;
        t.depth = h;
        t.tab = TAB_SLOSH;
    }))
}

fn tuning(rng: &mut dyn Draw) -> Question<FluidState> {
    let f = pick(rng, &[0.2, 0.5, 1.0, 2.0]);
    let mu = pick(rng, &[0.01, 0.02, 0.05, 0.1]);
    let fd = f / (1.0 + mu);
    Question::number(
        format!(
            "A structure's mode at {} Hz gets a tuned liquid damper whose sloshing mass is μ = {} of the structure's. \
             By Den Hartog's rule, what should the damper's sloshing frequency be?",
            sig(f),
            sig(mu)
        ),
        fd,
        format!(
            "f<sub>d</sub> = f<sub>s</sub>/(1 + μ) = {}/{} = {} Hz, a little below the structure's.",
            sig(f),
            sig(1.0 + mu),
            n3(fd)
        ),
        "Hz",
    )
    .setup(state(|t| {
        t.body = Kind::TankOn;
        t.tab = TAB_DAMPER;
    }))
}

fn tanks(rng: &mut dyn Draw) -> Question<FluidState> {
    let count = pick(rng, &[2.0, 4.0, 6.0]) as usize;
    let m1 = pick(rng, &[500.0, 800.0, 1200.0]); // kg, each tank's first sloshing mass
    let rest = pick(rng, &[20.0, 40.0]); // t, the structure and the water that doesn't slosh
    let mu = count as f64 * m1 / (rest * TONNE);
    let top = den_hartog(mu).2;
    Question::number(
        format!(
            "A structure carries {count} identical liquid dampers, each with a first sloshing mass of {} kg; the \
             structure and the water that doesn't slosh are {} t. Tuned and damped as Den Hartog says, what is the \
             structure's peak response over its static deflection?",
            sig(m1),
            sig(rest)
        ),
        top,
        format!(
            "μ = {count} × {}/{} = {}, and the peak is √(1 + 2/μ) = {}: more tanks, a lower peak.",
            sig(m1),
            sig(rest * TONNE),
            n3(mu),
            n3(top)
        ),
        "",
    )
    .setup(state(|t| {
        t.body = Kind::TankOn;
        t.tab = TAB_DAMPER;
    }))
}

fn deeper(_rng: &mut dyn Draw) -> Question<FluidState> {
    Question::choice(
        "A tank 1 m long is filled with water to 2 m. More water is added, to 3 m. What happens to its first sloshing \
         frequency?"
            .into(),
        2,
        "It stays the same: the mode's flow dies away as e<sup>κz</sup> below the surface, within about L/π, and \
         tanh(κd) is already 1. Only the water that moves with the tank grows."
            .into(),
        &strings(&["It rises", "It falls", "It stays the same", "It falls by √(2/3)"]),
        &[
            "The first mode's flow dies away within about L/π below the surface; at 2 m deep tanh(κd) is already 1, \
             so more water below adds nothing.",
            "The frequency doesn't depend on the depth once it's deeper than about L/π: tanh(κd) is already 1.",
            "",
            "That would hold if the depth mattered all the way down; at 2 m the mode's flow never reaches the bottom.",
        ],
    )
    .predict(state(|t| {
        t.body = Kind::TankHeld;
        t.length = 1.0;
        t.depth = 2.0;
        t.tab = TAB_SLOSH;
    }))
}

fn even(_rng: &mut dyn Draw) -> Question<FluidState> {
    Question::choice(
        "A tank is shaken sideways, along its length, at the frequency of its second sloshing mode. How much does the \
         water slosh?"
            .into(),
        0,
        "Hardly at all: the second mode is symmetric (the surface rises at both walls together), and a sideways shake \
         pushes the walls the same way, so it does no work on that mode. Its analog mass is 0."
            .into(),
        &strings(&[
            "Hardly at all",
            "A lot: it's at resonance",
            "As much as at the first mode",
            "Twice as much",
        ]),
        &[
            "",
            "At resonance only if the shake does work on the mode. The second mode is symmetric, and a sideways shake \
             pushes the walls the same way: its analog mass is 0.",
            "The first mode is antisymmetric and takes the shake's work; the second, symmetric, takes none.",
            "A sideways shake does no work on the symmetric second mode: its analog mass is 0.",
        ],
    )
    .predict(state(|t| {
        t.body = Kind::TankHeld;
        t.tab = TAB_SLOSH;
    }))
}

fn peak_of(t: &FluidState) -> f64 {
    let p = t.params();
    peak(&p.structure(), p.damper().as_ref(), 3000)
}

fn damper_spec(rng: &mut dyn Draw) -> Question<FluidState> {
    let zeta = pick(rng, &[5.0, 8.0, 10.0]); // the design, %
    let with_screens = move |z: f64| {
        state(|t| {
            t.body = Kind::TankOn;
            t.screens = z;
            t.tab = TAB_DAMPER;
        })
    };
    let design = with_screens(zeta);
    let need = rounded(peak_of(&design) * 1.01, 3);
    let goal = Box::new(move |t: &FluidState| {
        vec![
            kept("Structure's mass", t.structure_mass, 20.0, "t"),
            kept("Structure's frequency", t.structure_hz, 0.5, "Hz"),
            kept("Tank length", t.length, 2.0, "m"),
            kept("Depth", t.depth, 0.4, "m"),
            at_most("Peak |X|k/F", peak_of(t), need, ""),
        ]
    });
    Question::spec(
        format!(
            "A 20 t structure at 0.5 Hz ({} % damping) carries a tank of water 2 m by {} m, filled to 0.4 m to tune its \
             sloshing. Bare, the water damps itself at 0.5 %. Screens in the tank add damping: how much is needed to \
             keep the structure's peak response at or below {} times its static deflection? Set the screens' \
             ζ<sub>d</sub>.",
            sig_with(100.0 * STRUCTURE_ZETA, 3),
            sig_with(BREADTH, 3),
            n3(need)
        ),
        format!(
            "The peak falls as ζ<sub>d</sub> rises toward Den Hartog's optimum, about 13 % here. ζ<sub>d</sub> = {} % \
             gives {}.",
            sig(zeta),
            n3(peak_of(&design))
        ),
        with_screens(0.5),
        goal,
        design,
    )
}

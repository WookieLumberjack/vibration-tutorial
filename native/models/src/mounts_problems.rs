//! Rigid body on mounts' practice problems, as `course/mounts_trials.py`'s `PROBLEMS`: each question's numbers
//! printed round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/mounts_problems.json`, made from the Python's draws. A problem's title, hint and figure are the
//! export's (`native/data/mounts_page.json`).

use crate::mounts_trials::{Against, MountsTrial, Start, TAB_CENTRE, TAB_FORCE};
use crate::numeric::brentq;
use crate::practice::{Draw, Problem, Question, Requirement, kept, number, pick};
use crate::rigid_mounts::{Body, Excitation, Layout, TWO_PI, spectrum};
use crate::text;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<MountsTrial>; 12] = [
    Problem {
        key: "bounce",
        make: bounce,
    },
    Problem {
        key: "roll",
        make: roll,
    },
    Problem {
        key: "focus",
        make: focus,
    },
    Problem {
        key: "lowered",
        make: lowered,
    },
    Problem {
        key: "offset",
        make: offset,
    },
    Problem {
        key: "stiff-shear",
        make: stiff_shear,
    },
    Problem {
        key: "decouple-spec",
        make: decouple_spec,
    },
    Problem {
        key: "transmitted",
        make: transmitted,
    },
    Problem {
        key: "roll-axis",
        make: roll_axis,
    },
    Problem {
        key: "torque-modes",
        make: torque_modes,
    },
    Problem {
        key: "more-damping",
        make: more_damping,
    },
    Problem {
        key: "isolation-spec",
        make: isolation_spec,
    },
];

/// The view's `number(x, 6)`: the inputs as drawn.
fn sig(x: f64) -> String {
    text::number(x, 6)
}

/// The practice module's `number(x)`: 3 figures, trailing zeros kept.
fn n3(x: f64) -> String {
    number(x, 3)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn bounce(rng: &mut dyn Draw) -> Question<MountsTrial> {
    let m = pick(rng, &[10.0, 20.0, 50.0, 100.0]);
    let k = pick(rng, &[20.0, 50.0, 100.0, 200.0]);
    let f = (4.0 * k * 1e3 / m).sqrt() / TWO_PI;
    Question::number(
        format!(
            "A {} kg machine sits on four mounts of {} kN/m each, level with its center of mass and evenly spaced \
             about it. At what frequency does it bounce?",
            sig(m),
            sig(k)
        ),
        f,
        format!(
            "Bounce is a pure mode here: the four mounts in parallel, 4k = {} kN/m, carry m: f = √(4k/m)/2π = {} Hz.",
            n3(4.0 * k),
            n3(f)
        ),
        "Hz",
    )
    .setup(MountsTrial {
        mass: m,
        stiffness: k * 1e3,
        rpm: 0.0,
        release: Some(4),
        ..MountsTrial::default()
    })
}

fn roll(rng: &mut dyn Draw) -> Question<MountsTrial> {
    let m = pick(rng, &[10.0, 20.0, 40.0]);
    let w = pick(rng, &[0.4, 0.5, 0.6]);
    let h = pick(rng, &[0.3, 0.4, 0.6]);
    let s = pick(rng, &[0.1, 0.12, 0.15]);
    let k = pick(rng, &[20.0, 50.0, 100.0]);
    let i_xx = m * (w * w + h * h) / 12.0;
    let f = (4.0 * k * 1e3 * s * s / i_xx).sqrt() / TWO_PI;
    Question::number(
        format!(
            "A {} kg box, {} mm wide and {} mm tall, sits on four mounts of {} kN/m along their axes, {} mm either \
             side of its center and level with its center of mass. At what frequency does it roll?",
            sig(m),
            sig(w * 1000.0),
            sig(h * 1000.0),
            sig(k),
            sig(s * 1000.0)
        ),
        f,
        format!(
            "Level with the center of mass, roll is pure: each mount stretches s<sub>y</sub>θ, so the roll stiffness \
             is 4k s<sub>y</sub>² = {} N·m/rad, against I<sub>xx</sub> = m(w² + h²)/12 = {} kg·m²: f = \
             √(4ks<sub>y</sub>²/I<sub>xx</sub>)/2π = {} Hz.",
            n3(4.0 * k * 1e3 * s * s),
            n3(i_xx),
            n3(f)
        ),
        "Hz",
    )
    .setup(MountsTrial {
        mass: m,
        width: w,
        height: h,
        track: s,
        stiffness: k * 1e3,
        rpm: 0.0,
        release: Some(2),
        ..MountsTrial::default()
    })
}

/// Python's `round(x, 2)`: the exact binary value rounded, half to even (as Rust's formatting).
fn round2(x: f64) -> f64 {
    format!("{x:.2}").parse().expect("a number")
}

fn focus(rng: &mut dyn Draw) -> Question<MountsTrial> {
    let s = pick(rng, &[0.12, 0.15, 0.2]);
    let h = pick(rng, &[0.03, 0.05, 0.06]);
    let rho = pick(rng, &[0.2, 0.25]);
    let beta = Layout {
        track: s,
        drop: h,
        shear_ratio: rho,
        ..Layout::default()
    }
    .focus_tilt()
    .to_degrees();
    Question::number(
        format!(
            "Mounts {} mm either side of a machine's middle sit {} mm below its center of mass, their stiffness \
             across {} of that along their axes. How far should each lean toward the middle, in degrees, to decouple \
             sway from roll?",
            sig(s * 1000.0),
            sig(h * 1000.0),
            sig(rho)
        ),
        beta,
        format!(
            "The roll plane's elastic center must rise h to the center of mass: s<sub>y</sub>(1 − ρ) sin β cos β/(sin²β \
             + ρ cos²β) = h, so with u = tan β, h u² − s<sub>y</sub>(1 − ρ) u + hρ = 0. Its smaller root is u = {}: β \
             = {}°.",
            n3(beta.to_radians().tan()),
            n3(beta)
        ),
        "°",
    )
    .setup(MountsTrial {
        track: s,
        drop: h,
        shear_ratio: rho,
        tilt: round2(beta),
        against: Against::Tilt,
        tab: TAB_CENTRE,
        ..MountsTrial::default()
    })
}

fn lowered(_rng: &mut dyn Draw) -> Question<MountsTrial> {
    Question::choice(
        "A box on four upright mounts level with its center of mass has six pure modes. The mounts are moved down, \
         below the center of mass. Which modes couple?"
            .into(),
        0,
        "Sway with roll and fore-and-aft with pitch: the mounts' shear now acts below the center of mass, so a \
         sideways push also turns it, and turning it also moves the mounts sideways. Bounce and yaw stay pure."
            .into(),
        &strings(&[
            "Sway with roll, and fore-and-aft with pitch",
            "Bounce with pitch",
            "Sway with yaw",
            "None: they stay pure",
        ]),
        &[
            "",
            "Bounce and pitch couple when the mounts sit unevenly fore and aft. Lowering them keeps them even, and \
             the vertical forces still act through the center of mass.",
            "Sway and yaw couple when the mounts sit unevenly about the vertical through the center of mass. \
             Lowering them puts their shear below it instead.",
            "Below the center of mass the mounts' shear turns the box: a sideways push now rolls it, and a \
             fore-and-aft one pitches it.",
        ],
    )
    .predict(MountsTrial {
        drop: 0.08,
        rpm: 0.0,
        release: Some(0),
        ..MountsTrial::default()
    })
}

fn offset(_rng: &mut dyn Draw) -> Question<MountsTrial> {
    Question::choice(
        "A box on four level mounts has its center of mass moved forward, so the mounts no longer sit evenly about \
         it. Which modes couple?"
            .into(),
        0,
        "Bounce with pitch, and sway with yaw: a vertical force through the center of mass now loads the front and \
         rear mounts unequally and turns the box, and the same goes for a sideways one about the vertical."
            .into(),
        &strings(&[
            "Bounce with pitch, and sway with yaw",
            "Sway with roll",
            "Fore-and-aft with pitch",
            "None: they stay pure",
        ]),
        &[
            "",
            "Sway and roll couple when the mounts sit above or below the center of mass; moving it forward keeps \
             them level with it.",
            "Fore-and-aft and pitch couple when the mounts sit above or below the center of mass; moving it forward \
             keeps them level with it.",
            "With the mounts uneven fore and aft, a vertical force through the center of mass loads the front and \
             rear differently, and pitches the box.",
        ],
    )
    .predict(MountsTrial {
        offset: 0.08,
        rpm: 0.0,
        release: Some(4),
        against: Against::Offset,
        ..MountsTrial::default()
    })
}

fn stiff_shear(_rng: &mut dyn Draw) -> Question<MountsTrial> {
    Question::choice(
        "Mounts as stiff across their axes as along them sit 80 mm below a box's center of mass, so sway and roll \
         couple. Can leaning them toward the middle decouple sway and roll?"
            .into(),
        0,
        "No: a mount equally stiff every way is the same spring whichever way it leans, so tilting it changes \
         nothing and the roll plane's elastic center stays at the mounts. Focusing needs k<sub>s</sub> < \
         k<sub>a</sub>, and the softer in shear, the higher it can lift the center: d ≤ s<sub>y</sub>(1 − ρ)/2√ρ."
            .into(),
        &strings(&[
            "No: tilting changes nothing",
            "Yes, at about 17° as for softer mounts",
            "Yes, at 45°",
        ]),
        &[
            "",
            "That tilt lifts the elastic center only because the mounts are softer across than along; equally \
             stiff, they push the same whichever way they lean.",
            "At any tilt a mount equally stiff every way is the same spring: its lines of action don't lean.",
        ],
    )
    .predict(MountsTrial {
        drop: 0.08,
        shear_ratio: 1.0,
        against: Against::Tilt,
        curves: true,
        tab: TAB_CENTRE,
        ..MountsTrial::default()
    })
}

fn decouple_spec(rng: &mut dyn Draw) -> Question<MountsTrial> {
    let drop = pick(rng, &[0.04, 0.06, 0.08]);
    let start = MountsTrial {
        drop,
        ..MountsTrial::default()
    };
    let beta = start.focus_tilt();
    let track = start.track;
    let shear = start.shear_ratio;
    let goal = move |t: &MountsTrial| {
        let (sway, roll) = match t.layout().modes() {
            Ok(m) => {
                let most = |row: usize| (0..6).map(|j| m.energy.at(row, j)).fold(f64::NEG_INFINITY, f64::max);
                (most(1), most(3)) // the purest sway mode's share of y, and roll's
            }
            Err(_) => (0.0, 0.0),
        };
        vec![
            kept("Depth", t.drop * 1000.0, drop * 1000.0, "mm"),
            kept("Track", t.track * 1000.0, track * 1000.0, "mm"),
            kept("Shear over axial", t.shear_ratio, shear, ""),
            Requirement {
                wanted: "A sway mode at least 99 % sway".into(),
                now: format!("{} %", n3(100.0 * sway)),
                met: sway >= 0.99,
                given: false,
            },
            Requirement {
                wanted: "A roll mode at least 99 % roll".into(),
                now: format!("{} %", n3(100.0 * roll)),
                met: roll >= 0.99,
                given: false,
            },
        ]
    };
    let at = |tilt: f64| MountsTrial {
        drop,
        tilt,
        against: Against::Tilt,
        tab: TAB_CENTRE,
        ..MountsTrial::default()
    };
    Question::spec(
        format!(
            "These mounts sit {} mm below the box's center of mass, so sway and roll couple. Without moving them or \
             changing their stiffness, make a mode at least 99 % sway and another at least 99 % roll.",
            sig(drop * 1000.0)
        ),
        format!(
            "Lean them toward the middle until the roll plane's elastic center reaches the center of mass: h u² − \
             s<sub>y</sub>(1 − ρ) u + hρ = 0 with u = tan β gives β = {}°.",
            n3(beta)
        ),
        at(0.0),
        Box::new(goal),
        at(round2(beta)),
    )
}

fn transmitted(rng: &mut dyn Draw) -> Question<MountsTrial> {
    let fn_ = pick(rng, &[8.0, 10.0, 12.0, 15.0]);
    let f = pick(rng, &[25.0, 40.0, 50.0]);
    let zeta = pick(rng, &[0.03, 0.05, 0.1]);
    let r = f / fn_;
    let t = (1.0f64).hypot(2.0 * zeta * r) / (1.0 - r * r).hypot(2.0 * zeta * r);
    Question::number(
        format!(
            "A machine bounces on its mounts at {} Hz, the mounts' damping ratio ζ = {} in that mode. Running at {} \
             Hz, what fraction of its vertical out-of-balance force reaches the floor, in %?",
            sig(fn_),
            sig(zeta),
            sig(f)
        ),
        100.0 * t,
        format!(
            "A pure mode passes on the Vibration isolation page's transmissibility, √(1 + (2ζr)²)/√((1 − r²)² + \
             (2ζr)²), r = f/f<sub>n</sub> = {}: {} %.",
            n3(r),
            n3(100.0 * t)
        ),
        "%",
    )
}

fn roll_axis(rng: &mut dyn Draw) -> Question<MountsTrial> {
    let length = pick(rng, &[0.7, 0.8, 1.0]);
    let gamma = pick(rng, &[10.0, 15.0, 20.0, 30.0]);
    let body = Body {
        mass: 20.0,
        length,
        width: 0.5,
        height: 0.6,
    };
    let [i_xx, _, i_zz] = body.inertia();
    let tra = (i_xx / i_zz * gamma.to_radians().tan()).atan().to_degrees();
    Question::number(
        format!(
            "An engine block (a uniform box {} mm long, 500 mm wide, 600 mm tall) has its crank tilted {}° up from \
             its length, in the length–height plane. Its firing torque is about the crank. About what axis would it \
             turn, free: how many degrees up from its length?",
            sig(length * 1000.0),
            sig(gamma)
        ),
        tra,
        format!(
            "I α = T n, so α ∥ I⁻¹n: with n = (cos γ, 0, sin γ), tan γ' = (I<sub>xx</sub>/I<sub>zz</sub>) tan γ, \
             I<sub>xx</sub> = m(w² + h²)/12 and I<sub>zz</sub> = m(l² + w²)/12: γ' = {}°. (The mass cancels.)",
            n3(tra)
        ),
        "°",
    )
    .setup(MountsTrial {
        excitation: Excitation::Torque,
        length,
        crank: gamma,
        spin_inertia: 0.0,
        start: Some(Start::Run),
        ..MountsTrial::default()
    })
}

fn torque_modes(_rng: &mut dyn Draw) -> Question<MountsTrial> {
    Question::choice(
        "An engine's firing torque about its crank (along x, a principal axis) acts on a block whose mounts are \
         level with its center of mass and even about it. Which modes does it drive?"
            .into(),
        0,
        "The roll mode alone: the modes are pure, and only the roll mode's shape turns about x, so only its modal \
         force φᵀQ is not zero."
            .into(),
        &strings(&["Roll alone", "Roll and sway", "All six", "Bounce and pitch"]),
        &[
            "",
            "Roll couples with sway only when the mounts sit above or below the center of mass; these are level \
             with it, so the modes are pure.",
            "With pure modes only the roll mode's shape turns about x, so only its modal force φᵀQ isn't zero.",
            "A torque about x turns the block about x, which is roll; the bounce and pitch shapes don't turn about x.",
        ],
    )
    .predict(MountsTrial {
        excitation: Excitation::Torque,
        start: Some(Start::Run),
        ..MountsTrial::default()
    })
}

fn more_damping(_rng: &mut dyn Draw) -> Question<MountsTrial> {
    Question::choice(
        "A machine runs well above its mounts' modes, at 3000 rpm. Its mounts' dampers are made three times \
         stronger. What happens to the force reaching the floor at the running speed?"
            .into(),
        0,
        "It rises: a viscous damper pushes iωc, harder the faster the motion, so well above the modes it passes more \
         on (here 23.3 N becomes 30.4 N). It does cut the resonances, passed on the way up, to a third."
            .into(),
        &strings(&[
            "It rises",
            "It falls to a third",
            "It hardly changes",
            "It falls to a ninth",
        ]),
        &[
            "",
            "Damping cuts the force near a resonance; well above it a damper's force, iωc times the motion, is added \
             to the spring's, so more gets through.",
            "That's rubber's hysteretic damping, the same at every frequency; a viscous damper's grows with the \
             speed, and well above resonance it adds to the force.",
            "Well above resonance the damper's force adds to the spring's: more damping passes more on.",
        ],
    )
    .predict(MountsTrial {
        zeta: 0.15,
        rpm: 3000.0,
        ramp: 8.0,
        start: Some(Start::RunUp),
        tab: TAB_FORCE,
        ..MountsTrial::default()
    })
}

/// The force reaching the floor over the unbalance's own, steady at the state's speed (`ratio`).
fn ratio(t: &MountsTrial) -> f64 {
    let sp = spectrum(&t.layout(), 0.0, &t.drive(), &[t.rpm]);
    sp.total[0] / sp.applied[0]
}

fn isolation_spec(rng: &mut dyn Draw) -> Question<MountsTrial> {
    let rpm = pick(rng, &[1200.0, 1500.0, 1800.0]);
    let start = MountsTrial {
        rpm,
        ..MountsTrial::default()
    };
    // the stiffest mounts that pass a tenth, then 10 % softer (the box shows a tenth of a kN/m)
    let k = brentq(
        |log_k| {
            ratio(&MountsTrial {
                rpm,
                stiffness: log_k.exp(),
                ..MountsTrial::default()
            }) - 0.1
        },
        1e3f64.ln(),
        5e4f64.ln(),
    )
    .expect("a tenth passes between 1 and 50 kN/m");
    let best = (0.9 * k.exp() / 100.0).floor() * 100.0;
    let (mass, unbalance, drop, zeta) = (start.mass, start.unbalance, start.drop, start.zeta);
    let goal = move |t: &MountsTrial| {
        let now = ratio(t);
        vec![
            kept("Speed", t.rpm, rpm, "rpm"),
            kept("Mass", t.mass, mass, "kg"),
            kept("Unbalance", t.unbalance * 1e3, unbalance * 1e3, "kg·mm"),
            kept("Depth", t.drop * 1000.0, drop * 1000.0, "mm"),
            kept("Damping", t.zeta, zeta, ""),
            Requirement {
                wanted: "At most 10 % of the unbalance's force reaching the floor".into(),
                now: format!("{} %", n3(100.0 * now)),
                met: now <= 0.1,
                given: false,
            },
        ]
    };
    let at = |stiffness: f64| MountsTrial {
        rpm,
        stiffness,
        theory: true,
        tab: TAB_FORCE,
        ..MountsTrial::default()
    };
    Question::spec(
        format!(
            "This machine runs at {} rpm, and too much of its unbalance reaches the floor. Choose its mounts' \
             stiffness so that at most 10 % does.",
            sig(rpm)
        ),
        format!(
            "Softer mounts lower every mode; the force through them falls as (f<sub>n</sub>/f)² above √2 \
             f<sub>n</sub>. About {} kN/m does it (the Floor force tab, with its theory, shows the force against the \
             speed).",
            n3(best / 1000.0)
        ),
        at(start.stiffness),
        Box::new(goal),
        at(best),
    )
}

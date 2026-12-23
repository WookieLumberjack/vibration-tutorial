//! Pendulums' practice problems, as `course/pendulum_trials.py`'s `PROBLEMS`: each question's numbers printed
//! round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/pendulum_problems.json`, made from the Python's draws. A problem's title, hint and figure are the
//! export's (`native/data/pendulum_page.json`).

use crate::pendulum::{Kind, Pendulum, conjugate_pivot, period};
use crate::pendulum_trials::{PendulumTrial, TAB_PERIOD};
use crate::practice::{Draw, Problem, Question, Requirement, kept, number, pick, rounded};
use crate::text;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<PendulumTrial>; 10] = [
    Problem {
        key: "simple-period",
        make: simple_period,
    },
    Problem {
        key: "rod-period",
        make: rod_period,
    },
    Problem {
        key: "large-swing",
        make: large_swing,
    },
    Problem {
        key: "inverted-spring",
        make: inverted_spring,
    },
    Problem {
        key: "disc-on-wire",
        make: disc_on_wire,
    },
    Problem {
        key: "end-pivot",
        make: end_pivot,
    },
    Problem {
        key: "heavier-bob",
        make: heavier_bob,
    },
    Problem {
        key: "on-the-moon",
        make: on_the_moon,
    },
    Problem {
        key: "wire-large-twist",
        make: wire_large_twist,
    },
    Problem {
        key: "pivot-spec",
        make: pivot_spec,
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

fn trial(kind: Kind) -> PendulumTrial {
    PendulumTrial {
        kind,
        ..PendulumTrial::default()
    }
}

fn pendulum(kind: Kind) -> Pendulum {
    Pendulum {
        kind,
        ..Pendulum::default()
    }
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn simple_period(rng: &mut dyn Draw) -> Question<PendulumTrial> {
    let length = pick(rng, &[0.25, 0.5, 1.0, 2.0, 5.0, 10.0]);
    let p = Pendulum {
        length,
        ..pendulum(Kind::Simple)
    };
    Question::number(
        format!(
            "A small bob hangs on a {} m string (g = 9.81 m/s²). What is its period for small swings?",
            sig(length)
        ),
        p.period0(),
        format!(
            "Gravity is the spring: k<sub>θ</sub> = mgL, J = mL², so ω<sub>n</sub> = √(g/L) = {} rad/s and T = \
             2π/ω<sub>n</sub> = {} s, whatever the bob weighs.",
            n3(p.omega0()),
            n3(p.period0())
        ),
        "s",
    )
    .setup(PendulumTrial {
        length,
        angle: 5.0,
        ..trial(Kind::Simple)
    })
}

fn rod_period(rng: &mut dyn Draw) -> Question<PendulumTrial> {
    let length = pick(rng, &[0.5, 1.0, 1.5, 2.0]);
    let d = rounded(pick(rng, &[0.1, 0.2, 0.3, 0.4, 0.5]) * length, 3);
    let p = Pendulum {
        length,
        pivot: d,
        ..pendulum(Kind::Rod)
    };
    Question::number(
        format!(
            "A uniform rod {} m long swings about a pivot {} m from its center. What is its period for small swings?",
            sig(length),
            n3(d)
        ),
        p.period0(),
        format!(
            "J = m(L²/12 + d²) about the pivot (parallel axes) and k<sub>θ</sub> = mgd: T = 2π√((L²/12 + d²)/gd) = \
             2π√(({} + {})/(9.81 × {})) = {} s, the mass canceling again. It swings like a simple pendulum {} m long.",
            n3(length * length / 12.0),
            n3(d * d),
            n3(d),
            n3(p.period0()),
            n3(p.equivalent_length())
        ),
        "s",
    )
    .setup(PendulumTrial {
        length,
        pivot: d,
        angle: 10.0,
        tab: TAB_PERIOD,
        ..trial(Kind::Rod)
    })
}

fn large_swing(rng: &mut dyn Draw) -> Question<PendulumTrial> {
    let degrees = pick(rng, &[20.0, 30.0, 45.0, 60.0, 90.0, 120.0]);
    let p = pendulum(Kind::Simple);
    let a = degrees.to_radians();
    let longer = 100.0 * (period(&p, a) / p.period0() - 1.0);
    let duffing = 100.0 * (1.0 + a * a / 16.0) * p.period0() / period(&p, a) - 100.0;
    Question::number(
        format!(
            "A simple pendulum is let go from {}° instead of a small angle. By what percentage is its period longer?",
            sig(degrees)
        ),
        longer,
        format!(
            "Exactly, T = T<sub>0</sub>(2/π)K(sin²(A/2)), the energy integral: {} % longer. Duffing's estimate, T ≈ \
             T<sub>0</sub>(1 + A²/16), says {} %, the period itself {} % {}: it keeps the period within 0.14 % up to \
             45° and 1 % up to about 75°, though the lengthening it gives is off by more.",
            n3(longer),
            n3(100.0 * a * a / 16.0),
            number(duffing.abs(), 2),
            if duffing < 0.0 { "short" } else { "long" }
        ),
        "%",
    )
    .tolerance(0.03)
    .setup(PendulumTrial {
        angle: degrees,
        tab: TAB_PERIOD,
        ..trial(Kind::Simple)
    })
}

fn inverted_spring(rng: &mut dyn Draw) -> Question<PendulumTrial> {
    let m = pick(rng, &[0.5, 1.0, 2.0, 5.0]);
    let length = pick(rng, &[0.2, 0.5, 1.0]);
    let least = m * 9.81 * length;
    Question::number(
        format!(
            "A {} kg mass on a light arm {} m long stands upright on a pivot, held up by a torsion spring. How stiff \
             must the spring be for upright to be stable?",
            sig(m),
            sig(length)
        ),
        least,
        format!(
            "Leaning by θ, the weight pushes it over with mgL sin θ ≈ mgLθ, so the stiffness is k<sub>t</sub> − mgL: \
             stable only if k<sub>t</sub> &gt; mgL = {} × 9.81 × {} = {} N·m/rad. A weaker spring lets it fall to a \
             leaning balance, as a column buckles.",
            sig(m),
            sig(length),
            n3(least)
        ),
        "N·m/rad",
    )
    .setup(PendulumTrial {
        mass: m,
        length,
        spring: rounded(1.2 * least, 3),
        angle: 10.0,
        ..trial(Kind::Inverted)
    })
}

fn disc_on_wire(rng: &mut dyn Draw) -> Question<PendulumTrial> {
    let m = pick(rng, &[0.5, 1.0, 2.0, 5.0]);
    let r = pick(rng, &[0.05, 0.1, 0.2]);
    let k = pick(rng, &[0.5, 1.0, 2.0, 5.0]);
    let p = Pendulum {
        mass: m,
        length: r,
        spring: k,
        ..pendulum(Kind::Torsion)
    };
    Question::number(
        format!(
            "A {} kg disk of radius {} m hangs on a wire of torsional stiffness {} N·m/rad. At what frequency does it \
             twist back and forth?",
            sig(m),
            sig(r),
            sig(k)
        ),
        p.natural_hz(),
        format!(
            "J = mr²/2 = {} kg·m², so ω<sub>n</sub> = √(k<sub>t</sub>/J) = {} rad/s and f<sub>n</sub> = {} Hz: the \
             single oscillator, turned.",
            n3(p.inertia()),
            n3(p.omega0()),
            n3(p.natural_hz())
        ),
        "Hz",
    )
    .setup(PendulumTrial {
        mass: m,
        length: r,
        spring: k,
        angle: 30.0,
        ..trial(Kind::Torsion)
    })
}

fn end_pivot(rng: &mut dyn Draw) -> Question<PendulumTrial> {
    let length = pick(rng, &[0.3, 0.6, 0.9, 1.2, 1.5]);
    let p = Pendulum {
        length,
        pivot: length / 2.0,
        ..pendulum(Kind::Rod)
    };
    Question::number(
        format!(
            "A uniform rod {} m long swings about one end. How long a simple pendulum has the same period?",
            sig(length)
        ),
        p.equivalent_length(),
        format!(
            "L<sub>eq</sub> = J/md with J = m(L²/12 + L²/4) = mL²/3 and d = L/2: L<sub>eq</sub> = 2L/3 = {} m.",
            n3(p.equivalent_length())
        ),
        "m",
    )
    .setup(PendulumTrial {
        length,
        pivot: length / 2.0,
        angle: 10.0,
        tab: TAB_PERIOD,
        ..trial(Kind::Rod)
    })
}

fn heavier_bob(rng: &mut dyn Draw) -> Question<PendulumTrial> {
    let n = pick(rng, &[2.0, 4.0, 10.0]) as i64;
    Question::choice(
        format!(
            "A simple pendulum's bob is swapped for one {n} times heavier, on the same string. What happens to its \
             period?"
        ),
        0,
        "Nothing: the restoring moment mgL and the inertia mL² grow together, so ω<sub>n</sub> = √(g/L) has no mass \
         in it."
            .into(),
        &[
            "It stays the same".to_string(),
            format!("It grows √{n} times"),
            format!("It falls to 1/√{n}"),
        ],
        &[
            "",
            "That's a mass on a spring, whose spring stays the same as the mass grows. A pendulum's spring is the \
             bob's own weight, which grows with it.",
            "The heavier bob is pulled back harder, but it is harder to move in the same proportion: the mass cancels \
             out of g/L.",
        ],
    )
    .predict(PendulumTrial {
        mass: n as f64,
        angle: 10.0,
        ..trial(Kind::Simple)
    })
}

fn on_the_moon(_: &mut dyn Draw) -> Question<PendulumTrial> {
    Question::choice(
        "A pendulum clock is taken to the Moon, where gravity is about a sixth of Earth's. What happens to its \
         pendulum's period?"
            .into(),
        0,
        "It grows √6 ≈ 2.4 times: gravity is the spring, ω<sub>n</sub> = √(g/L). (A disk on a torsion wire wouldn't \
         change: its spring isn't gravity.)"
            .into(),
        &strings(&[
            "It grows about 2.4 times",
            "It grows 6 times",
            "It stays the same",
            "It falls to a sixth",
        ]),
        &[
            "",
            "The period goes as 1/√g, not as 1/g: a sixth of the gravity gives √6 ≈ 2.4 times the period.",
            "That holds for a mass on a spring or a disk on a wire, whose springs aren't gravity; a pendulum's spring \
             is gravity.",
            "Weaker gravity pulls the bob back more gently, so it swings more slowly, not faster.",
        ],
    )
    .predict(PendulumTrial {
        gravity: 1.62,
        angle: 10.0,
        ..trial(Kind::Simple)
    })
}

fn wire_large_twist(_: &mut dyn Draw) -> Question<PendulumTrial> {
    Question::choice(
        "A disk on a torsion wire is twisted to 90° and let go, instead of 10°. What happens to its period?".into(),
        0,
        "Nothing: a wire's moment is k<sub>t</sub>θ at any twist, so it is linear and its period doesn't depend on \
         the swing. Only gravity's sin θ makes a pendulum's lengthen."
            .into(),
        &strings(&["It stays the same", "It lengthens, as a pendulum's does", "It shortens"]),
        &[
            "",
            "A pendulum's lengthens because its restoring moment, mgL sin θ, grows more slowly than θ at a large \
             swing. A wire's, k<sub>t</sub>θ, keeps in proportion at any twist.",
            "That would take a spring that stiffens as it's twisted; a wire's moment stays in proportion to the twist \
             (until it yields).",
        ],
    )
    .predict(PendulumTrial {
        angle: 90.0,
        tab: TAB_PERIOD,
        ..trial(Kind::Torsion)
    })
}

fn pivot_spec(rng: &mut dyn Draw) -> Question<PendulumTrial> {
    let length = pick(rng, &[0.5, 1.0, 1.5, 2.0]);
    let d = rounded(pick(rng, &[0.12, 0.18, 0.4, 0.45]) * length, 3);
    let at = |pivot: f64| Pendulum {
        length,
        pivot,
        ..pendulum(Kind::Rod)
    };
    let target = rounded(at(d).period0(), 3);
    let other = conjugate_pivot(length, d);
    let goal = move |t: &PendulumTrial| {
        let now = Pendulum {
            kind: t.kind,
            mass: t.mass,
            length: t.length,
            pivot: t.pivot.max(1e-3),
            spring: t.spring,
            zeta: t.zeta,
            gravity: t.gravity,
        }
        .period0();
        let rod = t.kind == Kind::Rod;
        vec![
            Requirement {
                wanted: "A rod on a pivot".into(),
                now: t.kind.name().into(),
                met: rod,
                given: false,
            },
            kept("Its length", t.length, length, "m"),
            kept("Gravity", t.gravity, 9.81, "m/s²"),
            Requirement {
                wanted: format!("Its period within ±0.5 % of {} s", n3(target)),
                now: format!("{} s", number(now, 4)),
                met: rod && (now / target - 1.0).abs() <= 0.005,
                given: false,
            },
            Requirement {
                wanted: format!("The pivot on the rod (≤ {} m from its center)", n3(length / 2.0)),
                now: format!("{} m", n3(t.pivot)),
                met: t.pivot <= length / 2.0,
                given: false,
            },
        ]
    };
    let rod = |pivot: f64| PendulumTrial {
        length,
        pivot,
        angle: 10.0,
        tab: TAB_PERIOD,
        ..trial(Kind::Rod)
    };
    Question::spec(
        format!(
            "A uniform rod {} m long is to be a clock's pendulum with a period of {} s. Where along it should the \
             pivot go?",
            sig(length),
            n3(target)
        ),
        format!(
            "T = 2π√((L²/12 + d²)/gd) is least at d = L/√12 = {} m and longer either side, so a longer period is \
             reached at two pivots, d and k<sub>G</sub>²/d: here {} m and {} m from the center{}. That is Kater's \
             reversible pendulum: the two pivots are L<sub>eq</sub> apart.",
            n3(length / 12f64.sqrt()),
            n3(d),
            n3(other),
            if other <= length / 2.0 {
                ""
            } else {
                " (off the rod, so only the first)"
            }
        ),
        rod(rounded(length / 12f64.sqrt(), 3)),
        Box::new(goal),
        rod(d),
    )
}

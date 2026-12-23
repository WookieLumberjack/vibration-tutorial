//! The Gyroscope page's practice problems, as `course/gyroscope_trials.py`'s `PROBLEMS`: each question's numbers
//! printed round, its answer worked from them as printed, with `gyroscope.rs`'s closed forms.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/gyroscope_problems.json`, made from the Python's draws. A problem's title and hint are the export's
//! (`native/data/gyroscope_page.json`).

use std::f64::consts::PI;

use crate::gyroscope::{Launch, Motion, RPM, Shape, Top, least_spin, steady_precession};
use crate::gyroscope_views::{GyroState, PLAYBACK, Setting, TAB_PATH, TAB_POTENTIAL, TAB_PRECESSION};
use crate::numeric::brentq;
use crate::practice::{Draw, Problem, Question, Requirement, kept, number, pick, rounded};
use crate::text;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<GyroState>; 17] = [
    Problem {
        key: "moments",
        make: moments,
    },
    Problem {
        key: "square-moments",
        make: square_moments,
    },
    Problem {
        key: "square-swap",
        make: square_swap,
    },
    Problem {
        key: "flat-precession",
        make: flat_precession,
    },
    Problem {
        key: "steady-tilted",
        make: steady_tilted,
    },
    Problem {
        key: "sleeping",
        make: sleeping,
    },
    Problem {
        key: "nutation",
        make: nutation,
    },
    Problem {
        key: "faster-spin",
        make: faster_spin,
    },
    Problem {
        key: "at-rest-path",
        make: at_rest_path,
    },
    Problem {
        key: "pushed-back",
        make: pushed_back,
    },
    Problem {
        key: "too-slow",
        make: too_slow,
    },
    Problem {
        key: "reverse",
        make: reverse,
    },
    Problem {
        key: "period-spec",
        make: period_spec,
    },
    Problem {
        key: "sleep-spec",
        make: sleep_spec,
    },
    Problem {
        key: "rising-end",
        make: rising_end,
    },
    Problem {
        key: "tippe-end",
        make: tippe_end,
    },
    Problem {
        key: "tippe-turns",
        make: tippe_turns,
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

fn playback(rate: f64) -> usize {
    PLAYBACK.iter().position(|p| *p == rate).expect("a playback speed")
}

fn disc(rng: &mut dyn Draw) -> (f64, f64, f64) {
    let m = pick(rng, &[0.2, 0.5, 1.0, 2.0]);
    let r = pick(rng, &[0.03, 0.04, 0.05, 0.06]);
    let l = pick(rng, &[0.02, 0.03, 0.04]);
    (m, r, l)
}

fn plain(m: f64, r: f64, l: f64) -> Top {
    Top {
        mass: m,
        radius: r,
        height: l,
        ..Top::default()
    }
}

fn square_moments(rng: &mut dyn Draw) -> Question<GyroState> {
    let m = pick(rng, &[0.2, 0.5, 1.0, 2.0]);
    let l = pick(rng, &[0.02, 0.03, 0.04]);
    let side = pick(rng, &[0.05, 0.06, 0.08, 0.1]);
    let top = Top {
        shape: Shape::Square,
        ..plain(m, side, l)
    };
    Question::number(
        format!(
            "A top is a {} kg square plate {} mm on a side on a light stem, its center {} mm above the tip. What is \
             its moment of inertia I₁ about a line across the axis through the tip, in kg·cm²?",
            sig(m),
            sig(side * 1000.0),
            sig(l * 1000.0)
        ),
        top.transverse() * 1e4,
        format!(
            "About a line through its center parallel to a side a square plate has ms²/12, and a quarter turn leaves \
             it as it was, so it has that about every line across its axis; moved l up the axis it gains ml²: I₁ = \
             m(s²/12 + l²) = {} × ({} + {}) m² = {} kg·cm². (Along the axis, I₃ = ms²/6 = {} kg·cm².)",
            sig(m),
            n3(side * side / 12.0),
            n3(l * l),
            n3(top.transverse() * 1e4),
            n3(top.polar() * 1e4)
        ),
        "kg·cm²",
    )
    .setup(GyroState {
        mass: m,
        radius: side,
        height: l,
        shape: Shape::Square,
        ..GyroState::default()
    })
}

fn square_swap(_rng: &mut dyn Draw) -> Question<GyroState> {
    Question::choice(
        "A spinning top's 40 mm disk is swapped for a square plate of the same mass, 69.3 mm on a side, at the same \
         height, spun and let go the same way. How does its motion change?"
            .into(),
        0,
        "Not at all: the square's moments are ms²/6 along its axis and ms²/12 across it, about every line across it, \
         which for s = √3 × 40 mm are the disk's mr²/2 and mr²/4. The motion depends only on the moments."
            .into(),
        &strings(&[
            "Not at all",
            "It wobbles four times a turn, at its corners",
            "It precesses faster",
            "It nods more deeply",
        ]),
        &[
            "",
            "A top's motion depends only on its moments of inertia, and the square's, ms²/6 and ms²/12, equal the \
             disk's: the corners don't show.",
            "The precession depends on the moments I₃ and I₁, and the square's equal the disk's.",
            "The nod depends on the moments too, and with s = √3 × 40 mm the square's are the disk's.",
        ],
    )
    .predict(GyroState {
        shape: Shape::Square,
        radius: 0.06928,
        tab: TAB_PATH,
        ..GyroState::default()
    })
}

fn moments(rng: &mut dyn Draw) -> Question<GyroState> {
    let (m, r, l) = disc(rng);
    let top = plain(m, r, l);
    Question::number(
        format!(
            "A top is a {} kg disk of radius {} mm on a light stem, its center {} mm above the tip. What is its \
             moment of inertia I₁ about a line across the axis through the tip, in kg·cm²?",
            sig(m),
            sig(r * 1000.0),
            sig(l * 1000.0)
        ),
        top.transverse() * 1e4,
        format!(
            "About its own diameter a disk has mr²/4; moved l up the axis it gains ml² (parallel axes): I₁ = m(r²/4 + \
             l²) = {} × ({} + {}) m² = {} kg·m² = {} kg·cm². (Along the axis, I₃ = mr²/2 = {} kg·cm².)",
            sig(m),
            n3(r * r / 4.0),
            n3(l * l),
            n3(top.transverse()),
            n3(top.transverse() * 1e4),
            n3(top.polar() * 1e4)
        ),
        "kg·cm²",
    )
    .setup(GyroState {
        mass: m,
        radius: r,
        height: l,
        ..GyroState::default()
    })
}

fn flat_precession(rng: &mut dyn Draw) -> Question<GyroState> {
    let (m, r, l) = disc(rng);
    let rpm = pick(rng, &[1000.0, 1500.0, 2000.0, 3000.0]);
    let top = plain(m, r, l);
    let rate = top.weight_moment() / (top.polar() * rpm * RPM);
    Question::number(
        format!(
            "A {} kg disk of radius {} mm spins at {} rpm on a light axle, its center {} mm from the end of the axle, \
             which rests on a pivot with the axle horizontal. How long does it take to precess once round the pivot?",
            sig(m),
            sig(r * 1000.0),
            sig(rpm),
            sig(l * 1000.0)
        ),
        2.0 * PI / rate,
        format!(
            "Gravity's moment mgl = {} N·m turns the angular momentum I₃ω₃ = {} × {} = {} N·m·s round, at Ω = \
             mgl/I₃ω₃ = {} rad/s: once in 2π/Ω = {} s. Lying flat that is exact (the quadratic for the rate loses its \
             I₁ cos θ term).",
            n3(top.weight_moment()),
            n3(top.polar()),
            n3(rpm * RPM),
            n3(top.polar() * rpm * RPM),
            n3(rate),
            n3(2.0 * PI / rate)
        ),
        "s",
    )
    .setup(GyroState {
        mass: m,
        radius: r,
        height: l,
        spin_rpm: rpm,
        tilt: 90.0,
        launch: Launch::Slow,
        tab: TAB_PATH,
        ..GyroState::default()
    })
}

fn steady_tilted(rng: &mut dyn Draw) -> Question<GyroState> {
    let (m, r, l) = disc(rng);
    let tilt = pick(rng, &[20.0, 30.0, 45.0, 60.0]);
    let top = plain(m, r, l);
    let rpm = rounded(
        pick(rng, &[1.5, 2.0, 3.0, 4.0]) * least_spin(&top, tilt.to_radians()) / RPM,
        2,
    );
    let (slow, fast) = steady_precession(&top, rpm * RPM, tilt.to_radians());
    Question::number(
        format!(
            "A top has I₁ = {} kg·m², I₃ = {} kg·m² and mgl = {} N·m. Spinning at {} rpm, at what rate can it precess \
             slowly and steadily at {}° from the vertical?",
            n3(top.transverse()),
            n3(top.polar()),
            n3(top.weight_moment()),
            sig(rpm),
            sig(tilt)
        ),
        slow,
        format!(
            "Held at θ, the tilt's equation leaves I₁ cos θ φ̇² − I₃ω₃ φ̇ + mgl = 0, with I₃ω₃ = {} N·m·s and I₁ cos θ \
             = {}. Its smaller root is {} rad/s (the larger, {} rad/s, is the fast precession); the fast top's \
             estimate mgl/I₃ω₃ = {} rad/s.",
            n3(top.polar() * rpm * RPM),
            n3(top.transverse() * tilt.to_radians().cos()),
            n3(slow),
            n3(fast),
            n3(top.weight_moment() / (top.polar() * rpm * RPM))
        ),
        "rad/s",
    )
    .setup(GyroState {
        mass: m,
        radius: r,
        height: l,
        spin_rpm: rpm,
        tilt,
        launch: Launch::Slow,
        tab: TAB_PRECESSION,
        ..GyroState::default()
    })
}

fn sleeping(rng: &mut dyn Draw) -> Question<GyroState> {
    let (m, r, l) = disc(rng);
    let top = plain(m, r, l);
    let least = top.sleeping_spin() / RPM;
    Question::number(
        format!(
            "A top has I₁ = {} kg·m², I₃ = {} kg·m² and mgl = {} N·m. How fast must it spin to sleep, upright and \
             steady?",
            n3(top.transverse()),
            n3(top.polar()),
            n3(top.weight_moment())
        ),
        least,
        format!(
            "Upright is stable while I₃²ω₃² &gt; 4I₁mgl: ω₃ &gt; 2√(I₁mgl)/I₃ = {} rad/s = {} rpm.",
            n3(top.sleeping_spin()),
            n3(least)
        ),
        "rpm",
    )
    .setup(GyroState {
        mass: m,
        radius: r,
        height: l,
        spin_rpm: rounded(1.3 * least, 3),
        tilt: 2.0,
        tab: TAB_POTENTIAL,
        ..GyroState::default()
    })
}

fn nutation(rng: &mut dyn Draw) -> Question<GyroState> {
    let (m, r, l) = disc(rng);
    let rpm = pick(rng, &[2000.0, 3000.0, 5000.0]);
    let top = plain(m, r, l);
    let estimate = top.polar() * rpm * RPM / top.transverse() / (2.0 * PI);
    let exact = Motion::new(top, rpm * RPM, 30f64.to_radians(), 0.0).nutation_hz();
    Question::number(
        format!(
            "A top has I₁ = {} kg·m² and I₃ = {} kg·m². Spun fast, at {} rpm, and let go, about how many times a \
             second does its axis nod?",
            n3(top.transverse()),
            n3(top.polar()),
            sig(rpm)
        ),
        estimate,
        format!(
            "A fast top nods at the free top's wobble, I₃ω₃/I₁ = {} rad/s: {} Hz. (Exactly, let go at 30°, the \
             elliptic integral gives {} Hz.)",
            n3(top.polar() * rpm * RPM / top.transverse()),
            n3(estimate),
            n3(exact)
        ),
        "Hz",
    )
    .tolerance(0.03)
    .setup(GyroState {
        mass: m,
        radius: r,
        height: l,
        spin_rpm: rpm,
        tilt: 30.0,
        playback: playback(0.05),
        ..GyroState::default()
    })
}

fn faster_spin(rng: &mut dyn Draw) -> Question<GyroState> {
    let n = pick(rng, &[2.0, 3.0, 4.0]) as i64;
    Question::choice(
        format!("A fast top precesses slowly round at 30°. Spun {n} times faster and let go the same way, how does its precession change?"),
        0,
        format!(
            "It precesses {n} times more slowly: the rate is about mgl/I₃ω₃. Gravity's moment is the same, and turns \
             an angular momentum {n} times larger."
        ),
        &[
            format!("{n} times more slowly"),
            format!("{n} times faster"),
            "No change".into(),
            format!("{} times more slowly", n * n),
        ],
        &[
            "",
            "The rate is about mgl/I₃ω₃: a larger spin is a larger angular momentum for the same moment to turn, so \
             it's slower.",
            &format!("Gravity's moment is the same, but it turns an angular momentum {n} times larger: {n} times slower."),
            &format!("The rate goes as 1/ω₃, not 1/ω₃²: {n} times slower."),
        ],
    )
    .predict(GyroState {
        spin_rpm: 1500.0 * n as f64,
        tilt: 30.0,
        launch: Launch::Slow,
        tab: TAB_PRECESSION,
        ..GyroState::default()
    })
}

fn at_rest_path(_rng: &mut dyn Draw) -> Question<GyroState> {
    Question::choice(
        "A fast top is let go tilted, without being pushed round. What does the tip of its axis trace?".into(),
        0,
        "Cusps: it starts at rest, so at the top of every nod it stops (φ̇ = 0) before it falls and is turned round \
         again."
            .into(),
        &strings(&["Cusps", "Loops", "Smooth waves", "A circle"]),
        &[
            "",
            "Loops need the precession to run backward at a turning point, which takes a push against it; let go at \
             rest, φ̇ only falls to 0 there.",
            "Smooth waves need it pushed round to start; let go at rest, it stops at the top of every nod: a cusp.",
            "A circle is steady precession, which needs just the right push round; let go at rest, it nods.",
        ],
    )
    .predict(GyroState {
        tilt: 30.0,
        launch: Launch::Rest,
        tab: TAB_PATH,
        ..GyroState::default()
    })
}

fn pushed_back(_rng: &mut dyn Draw) -> Question<GyroState> {
    Question::choice(
        "A spinning top is let go tilted with a push the opposite way to its precession. What does the tip of its \
         axis trace?"
            .into(),
        0,
        "Loops: the precession rate φ̇ = (a<sub>φ</sub> − a<sub>ψ</sub> cos θ)/sin²θ changes sign between the \
         turning points, so it runs backward at one of them."
            .into(),
        &strings(&["Loops", "Cusps", "Smooth waves", "A circle"]),
        &[
            "",
            "Cusps are a top let go at rest, φ̇ = 0 at the top of each nod. Pushed against its precession, φ̇ changes \
             sign: loops.",
            "Pushed the opposite way, φ̇ changes sign between the turning points, so the path runs backward: loops.",
            "A circle needs the push that matches steady precession; the opposite one makes it nod and loop.",
        ],
    )
    .predict(GyroState {
        tilt: 30.0,
        launch: Launch::Set,
        precession: -2.0,
        tab: TAB_PATH,
        ..GyroState::default()
    })
}

fn too_slow(_rng: &mut dyn Draw) -> Question<GyroState> {
    Question::choice(
        "A top that sleeps at 1000 rpm (it needs 467) is let go at 2° spinning at 400 rpm instead. What does it do?"
            .into(),
        0,
        "It falls far: under 467 rpm upright is unstable, and it nods from 2° down to 62° and back.".into(),
        &strings(&[
            "It falls far and comes back up",
            "It stays near 2°, nodding a little",
            "It stands upright",
            "It precesses at 2° without nodding",
        ]),
        &[
            "",
            "Under 467 rpm upright is unstable: a 2° lean isn't held but grows, to 62°, before it comes back.",
            "To stand upright it has to spin faster than 467 rpm; at 400 upright is unstable.",
            "Steady precession at 2° needs a fast enough spin; under 467 rpm upright is unstable, and it falls far.",
        ],
    )
    .predict(GyroState {
        spin_rpm: 400.0,
        tilt: 2.0,
        tab: TAB_POTENTIAL,
        ..GyroState::default()
    })
}

fn reverse(_rng: &mut dyn Draw) -> Question<GyroState> {
    Question::choice(
        "A precessing top's spin is reversed and it is let go the same way. Which way does it precess?".into(),
        0,
        "The other way: the precession turns L toward gravity's moment, and with L reversed it has to turn the other \
         way to get there."
            .into(),
        &strings(&["The other way", "The same way", "It doesn't precess"]),
        &[
            "",
            "Precession turns L toward gravity's moment; with L reversed, it has to turn the other way to get there.",
            "Gravity's moment is still there, and turns the reversed L: it precesses, the other way.",
        ],
    )
    .predict(GyroState {
        spin_rpm: -1500.0,
        tilt: 30.0,
        launch: Launch::Slow,
        ..GyroState::default()
    })
}

fn period_spec(rng: &mut dyn Draw) -> Question<GyroState> {
    let (m, r, l) = disc(rng);
    let tilt = pick(rng, &[20.0, 30.0, 45.0]);
    let top = plain(m, r, l);
    let rpm = rounded(
        pick(rng, &[2.0, 3.0, 4.0]) * least_spin(&top, tilt.to_radians()) / RPM,
        2,
    );
    let target = rounded(2.0 * PI / steady_precession(&top, rpm * RPM, tilt.to_radians()).0, 3);
    let goal = move |t: &GyroState| {
        let now = t.motion();
        let rate = now.mean_precession().abs();
        let (lo, hi) = now.turning();
        let nod = (hi - lo).to_degrees();
        vec![
            kept("Mass", t.mass, m, "kg"),
            kept("Radius", t.radius * 1000.0, r * 1000.0, "mm"),
            kept("Height", t.height * 1000.0, l * 1000.0, "mm"),
            kept("Tilt", t.tilt, tilt, "°"),
            Requirement {
                wanted: format!("A precession period within ±2 % of {} s", n3(target)),
                now: if rate != 0.0 {
                    format!("{} s", n3(2.0 * PI / rate))
                } else {
                    "none".into()
                },
                met: rate != 0.0 && (2.0 * PI / rate / target - 1.0).abs() <= 0.02,
                given: false,
            },
            Requirement {
                wanted: "No nodding (turning points within 0.1°)".into(),
                now: format!("{}°", number(nod, 2)),
                met: nod <= 0.1,
                given: false,
            },
        ]
    };
    Question::spec(
        format!(
            "Spin this {} kg top (radius {} mm, {} mm up the stem) and let it go at {}° so that it precesses steadily, \
             once round in {} s, without nodding.",
            sig(m),
            sig(r * 1000.0),
            sig(l * 1000.0),
            sig(tilt),
            n3(target)
        ),
        format!(
            "Steady at θ: I₁ cos θ φ̇² − I₃ω₃ φ̇ + mgl = 0 with φ̇ = 2π/{} s = {} rad/s, so ω₃ = (I₁ cos θ φ̇² + \
             mgl)/I₃φ̇: about {} rpm. Let it go at the slow steady rate, or it nods.",
            n3(target),
            n3(2.0 * PI / target),
            n3(rpm)
        ),
        GyroState {
            mass: m,
            radius: r,
            height: l,
            tilt,
            spin_rpm: rounded(rpm * 0.6, 3),
            launch: Launch::Rest,
            ..GyroState::default()
        },
        Box::new(goal),
        GyroState {
            mass: m,
            radius: r,
            height: l,
            tilt,
            spin_rpm: rpm,
            launch: Launch::Slow,
            ..GyroState::default()
        },
    )
}

fn sleep_spec(rng: &mut dyn Draw) -> Question<GyroState> {
    let m = pick(rng, &[0.2, 0.5, 1.0]);
    let r = pick(rng, &[0.03, 0.04, 0.05]);
    let rpm = pick(rng, &[600.0, 800.0, 1000.0]);
    // the highest center that still sleeps with 20 % to spare (I₃ω₃/1.2 = 2√(I₁ mgl)), down to a tenth of a mm
    let highest = brentq(|h| plain(m, r, h).sleeping_spin() - rpm * RPM / 1.2, 1e-4, 1.0).expect("a bracket");
    let best = (highest * 1e4).floor() / 1e4;
    let goal = move |t: &GyroState| {
        let now = t.top();
        vec![
            kept("Mass", t.mass, m, "kg"),
            kept("Radius", t.radius * 1000.0, r * 1000.0, "mm"),
            kept("Spin", t.spin_rpm, rpm, "rpm"),
            Requirement {
                wanted: format!("It sleeps with 20 % to spare (needs ≤ {} rpm)", n3(rpm / 1.2)),
                now: format!("needs {} rpm", n3(now.sleeping_spin() / RPM)),
                met: now.sleeping_spin() / RPM <= rpm / 1.2,
                given: false,
            },
            Requirement {
                wanted: format!("The disk at least {} mm up the stem", n3(best * 1000.0 * 0.9)),
                now: format!("{} mm", n3(t.height * 1000.0)),
                met: t.height >= 0.9 * best,
                given: false,
            },
        ]
    };
    Question::spec(
        format!(
            "A {} kg disk of radius {} mm will spin at {} rpm. Set how far up its stem it sits so it sleeps with 20 % \
             to spare in spin, as high as that allows (within 10 %).",
            sig(m),
            sig(r * 1000.0),
            sig(rpm)
        ),
        format!(
            "It sleeps if I₃ω₃ &gt; 2√(I₁mgl), with I₁ = m(r²/4 + l²): raising the disk raises both I₁ and mgl, so it \
             needs more spin. With 20 % to spare, I₃ω₃/1.2 = 2√(I₁mgl) at about l = {} mm.",
            n3(best * 1000.0)
        ),
        GyroState {
            mass: m,
            radius: r,
            height: 0.1,
            spin_rpm: rpm,
            tilt: 2.0,
            tab: TAB_POTENTIAL,
            ..GyroState::default()
        },
        Box::new(goal),
        GyroState {
            mass: m,
            radius: r,
            height: best,
            spin_rpm: rpm,
            tilt: 2.0,
            tab: TAB_POTENTIAL,
            ..GyroState::default()
        },
    )
}

fn rising_end(rng: &mut dyn Draw) -> Question<GyroState> {
    let l = pick(rng, &[0.02, 0.025]);
    let big_r = pick(rng, &[0.01, 0.012]);
    let rpm = pick(rng, &[1000.0, 1500.0, 2000.0]);
    let tilt = pick(rng, &[25.0, 30.0]);
    let a = l - big_r;
    let end = rpm * (a + big_r * tilt.to_radians().cos()) / (a + big_r);
    Question::number(
        format!(
            "A disk spins at {} rpm on a stem whose tip is rounded to a radius of {} mm, the disk's center {} mm above \
             the end of the stem. Let go at {}° on a slippery table, it rises. If it rose all the way upright, how \
             fast would it spin?",
            sig(rpm),
            sig(big_r * 1000.0),
            sig(l * 1000.0),
            sig(tilt)
        ),
        end,
        format!(
            "Friction keeps Jellett's λ = I₃ω₃(a + R cos θ), with a = l − R = {} mm the disk's center above the tip's. \
             Upright cos θ = 1: ω₃ = {} × ({} + {} cos {}°)/({} + {}) = {} rpm, a little slower.",
            n3(a * 1000.0),
            sig(rpm),
            n3(a * 1000.0),
            sig(big_r * 1000.0),
            sig(tilt),
            n3(a * 1000.0),
            sig(big_r * 1000.0),
            n3(end)
        ),
        "rpm",
    )
    .setup(GyroState {
        setting: Setting::Table,
        radius: 0.03,
        height: l,
        tip_radius: big_r,
        friction: 0.01,
        spin_rpm: rpm,
        tilt,
        playback: playback(2.0),
        tab: TAB_POTENTIAL,
        ..GyroState::default()
    })
}

fn tippe_end(rng: &mut dyn Draw) -> Question<GyroState> {
    let big_r = pick(rng, &[0.012, 0.015, 0.018]);
    let low = pick(rng, &[0.003, 0.004, 0.005]);
    let rpm = pick(rng, &[800.0, 1000.0, 1200.0, 1500.0]);
    let tilt = pick(rng, &[5.0, 10.0]);
    let end = rpm * (big_r * tilt.to_radians().cos() - low) / (big_r + low);
    Question::number(
        format!(
            "A tippe top is a ball {} mm in radius, its center of mass {} mm below the ball's center. Spun at {} rpm \
             on its bottom, {}° off upright, it turns over. How fast does it spin on its top, seen from above?",
            sig(big_r * 1000.0),
            sig(low * 1000.0),
            sig(rpm),
            sig(tilt)
        ),
        end,
        format!(
            "Friction keeps Jellett's λ = I₃ω₃(a + R cos θ), with a = −{} mm (the weight below the center). Turned \
             over λ = I₃Ω(R − a), so Ω = {} × ({} cos {}° − {})/({} + {}) = {} rpm. About its own axis it now spins \
             the other way.",
            sig(low * 1000.0),
            sig(rpm),
            sig(big_r * 1000.0),
            sig(tilt),
            sig(low * 1000.0),
            sig(big_r * 1000.0),
            sig(low * 1000.0),
            n3(end)
        ),
        "rpm",
    )
    .setup(GyroState {
        setting: Setting::Tippe,
        mass: 0.02,
        radius: big_r,
        low,
        ratio: 0.9,
        spin_rpm: rpm,
        tilt,
        playback: playback(0.25),
        tab: TAB_POTENTIAL,
        ..GyroState::default()
    })
}

fn tippe_turns(rng: &mut dyn Draw) -> Question<GyroState> {
    let ratio = pick(rng, &[0.6, 0.8, 1.0, 1.4]);
    let (over, up, side) = (
        "It turns over onto its top",
        "It stays upright",
        "It rolls onto its side and spins there",
    );
    let (choices, why) = if ratio < 0.7 {
        (
            [up, over, side],
            "under 1 − α, so upright stays E<sub>λ</sub>'s least: it stays up.",
        )
    } else if ratio < 1.3 {
        (
            [over, up, side],
            "between them, so turned over is E<sub>λ</sub>'s least: it turns over.",
        )
    } else {
        (
            [side, over, up],
            "over 1 + α, so turned over is no minimum either: E<sub>λ</sub> is least past its side, and it ends there.",
        )
    };
    let reason = |c: &str| -> String {
        if c == up {
            if ratio < 0.7 {
                String::new()
            } else {
                format!(
                    "Upright stays E<sub>λ</sub>'s least only for I₁/I₃ under 1 − α = 0.7; here it's {}.",
                    sig(ratio)
                )
            }
        } else if c == over {
            if (0.7..1.3).contains(&ratio) {
                String::new()
            } else {
                format!(
                    "Turned over is E<sub>λ</sub>'s least only for I₁/I₃ between 0.7 and 1.3; here it's {}.",
                    sig(ratio)
                )
            }
        } else if ratio >= 1.3 {
            String::new()
        } else {
            format!(
                "It ends on its side only for I₁/I₃ over 1 + α = 1.3; here it's {}.",
                sig(ratio)
            )
        }
    };
    let reasons: Vec<String> = choices.iter().map(|c| reason(c)).collect();
    let reasons: Vec<&str> = reasons.iter().map(String::as_str).collect();
    Question::choice(
        format!(
            "A tippe top's weight sits 0.3 of its radius below the ball's center (α = 0.3), and I₁/I₃ = {} about its \
             center of mass. Spun fast (1200 rpm) on its bottom on a table, what does it do?",
            sig(ratio)
        ),
        0,
        format!("1 − α = 0.7 and 1 + α = 1.3; I₁/I₃ = {} is {why}", sig(ratio)),
        &strings(&choices),
        &reasons,
    )
    .predict(GyroState {
        setting: Setting::Tippe,
        mass: 0.02,
        radius: 0.015,
        low: 0.0045,
        ratio,
        spin_rpm: 1200.0,
        tilt: 5.0,
        playback: playback(0.25),
        tab: TAB_POTENTIAL,
        ..GyroState::default()
    })
}

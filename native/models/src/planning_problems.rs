//! Test planning's practice problems, as `course/planning_trials.py`'s `PROBLEMS`: each question's numbers printed
//! round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/planning_problems.json`, made from the Python's draws. A problem's title and hint are the export's
//! (`native/data/planning_page.json`).

use faer::c64;

use crate::chain::ChainSystem;
use crate::modal::mac;
use crate::planning_trials::{PlanningState, TAB_ODS, TAB_PLACEMENT};
use crate::practice::{Draw, Problem, Question, Requirement, at_least, at_most, number, pick};
use crate::test_planning::{Method, modes, ods, quality, shares, targets};
use crate::text::number as sig;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<PlanningState>; 8] = [
    Problem {
        key: "one-mode-share",
        make: one_mode_share,
    },
    Problem {
        key: "bunched",
        make: bunched,
    },
    Problem {
        key: "ods-at-mode",
        make: ods_at_mode,
    },
    Problem {
        key: "reference",
        make: reference,
    },
    Problem {
        key: "hand-spec",
        make: hand_spec,
    },
    Problem {
        key: "two-mode-share",
        make: two_mode_share,
    },
    Problem {
        key: "mac-pair",
        make: mac_pair,
    },
    Problem {
        key: "excite-point",
        make: excite_point,
    },
];

/// The trials' chain: eight 1 kg masses on 1000 N/m springs with 1 N·s/m dampers (`EIGHT`).
pub fn eight() -> ChainSystem {
    ChainSystem::new(vec![1.0; 8], vec![1000.0; 8], vec![1.0; 8], vec![0.0; 8], 1.0).expect("the eight-mass chain")
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// A state on the eight-mass chain, changed by `f`.
fn on_eight(f: impl FnOnce(&mut PlanningState)) -> PlanningState {
    let mut s = PlanningState::default().with_system(&eight());
    f(&mut s);
    s
}

fn real(v: &[f64]) -> Vec<c64> {
    v.iter().map(|x| c64::new(*x, 0.0)).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The first largest (`np.argmax`).
fn argmax(v: &[f64]) -> usize {
    let mut k = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[k] {
            k = i;
        }
    }
    k
}

fn one_mode_share(rng: &mut dyn Draw) -> Question<PlanningState> {
    let shape: Vec<f64> = (0..3).map(|_| pick(rng, &[0.2, 0.4, 0.5, 0.7, 0.8, 1.0])).collect();
    let i = rng.below(3);
    let column: Vec<Vec<f64>> = shape.iter().map(|x| vec![*x]).collect();
    let e = shares(&column)[i];
    Question::number(
        format!(
            "A test targets one mode, whose shape at three candidate sensors is ({}, {}, {}). What is sensor {}'s \
             effective independence E<sub>{}</sub>?",
            sig(shape[0], 6),
            sig(shape[1], 6),
            sig(shape[2], 6),
            i + 1,
            i + 1
        ),
        e,
        format!(
            "With one target, E<sub>j</sub> = φ<sub>j</sub>² / Σ φ<sub>k</sub>²: {}² / {} = {}. The shares add up to \
             1, the number of targets.",
            sig(shape[i], 6),
            number(shape.iter().map(|x| x * x).sum(), 3),
            number(e, 3)
        ),
        "",
    )
}

fn bunched(_rng: &mut dyn Draw) -> Question<PlanningState> {
    Question::choice(
        "Three sensors for a chain's first three modes are put on the three masses at its free end, m6 to m8. What \
         goes wrong?"
            .into(),
        0,
        "At the free end too the modes look alike, if less than near the ground (the auto-MAC's largest off-diagonal \
         0.82): three neighbors see too little of each shape to tell them apart, and the noise in the estimates grows \
         (44 times for mode 2 on the eight-mass chain). Spreading the sensors out is what keeps the shapes apart."
            .into(),
        &strings(&[
            "The modes look alike at the sensors: the fit can't tell them apart",
            "Nothing: three sensors are enough for three modes",
            "The sensors overload",
            "Only the highest mode is lost",
        ]),
        &[
            "",
            "Three sensors can do it, but not bunched: three neighbors see too little of each shape, and there the \
             modes look alike (0.82).",
            "The free end moves most, but a sensor's range isn't the trouble: the modes look alike at three \
             neighboring masses.",
            "All three suffer: at those sensors the modes look alike, and the noise in every estimate grows (25, 44 \
             and 20 times).",
        ],
    )
    .predict(on_eight(|s| {
        s.method = Method::Hand;
        s.hand = vec![5, 6, 7];
        s.tab = TAB_PLACEMENT;
    }))
}

fn ods_at_mode(_rng: &mut dyn Draw) -> Question<PlanningState> {
    Question::choice(
        "A lightly damped chain is driven at exactly its third natural frequency. What does its operational \
         deflection shape look like?"
            .into(),
        0,
        "Mode 3's shape: at its own frequency a lightly damped mode's response is 1/(2ζ) times its static share, so \
         it outweighs every other mode by far (MAC over 0.99 on the eight-mass chain), though mode 1 is much the \
         largest statically. Between modes, or with heavy damping, the ODS is a mix."
            .into(),
        &strings(&[
            "Mode 3's shape",
            "Mode 1's shape, the largest",
            "The static deflection under the force",
            "An even mix of all the modes",
        ]),
        &[
            "",
            "Mode 1 is the largest statically, but at mode 3's frequency mode 3's response is 1/(2ζ) times its static \
             share: it outweighs the rest.",
            "That's the ODS near 0 Hz. At a natural frequency a lightly damped mode is amplified 1/(2ζ) times, and \
             dominates.",
            "A mix is what a frequency between modes, or heavy damping, gives; at a light mode's own frequency it \
             dominates.",
        ],
    )
    .predict(on_eight(|s| {
        s.hz = Some(4.487);
        s.tab = TAB_ODS;
    }))
}

fn reference(rng: &mut dyn Draw) -> Question<PlanningState> {
    let force = pick(rng, &[3.0, 4.0, 7.0]) as usize;
    let hz = pick(rng, &[1.2, 1.842, 3.6]);
    let x = ods(&eight(), force, hz);
    let best = argmax(&x.iter().map(|v| v.norm()).collect::<Vec<_>>());
    Question::number(
        format!(
            "The eight-mass chain (1 kg, 1000 N/m, 1 N·s/m) runs at {} Hz with a force on mass {}. On which mass \
             should the ODS's reference sensor go?",
            sig(hz, 6),
            force + 1
        ),
        (best + 1) as f64,
        format!(
            "Where the ODS moves most, mass {}: every other sensor is divided by the reference, so a reference that \
             hardly moves magnifies its own noise into every ratio. (The page's center plot shows the ODS: pick its \
             largest entry.)",
            best + 1
        ),
        "",
    )
    .setup(on_eight(|s| {
        s.force = force as i64;
        s.hz = Some(hz);
        s.tab = TAB_ODS;
    }))
}

fn hand_spec(rng: &mut dyn Draw) -> Question<PlanningState> {
    let count = 3;
    let floor = pick(rng, &[8.0, 10.0]);
    let goal = Box::new(move |t: &PlanningState| -> Vec<Requirement> {
        let system = t.chain();
        let n = system.as_ref().map_or(0, ChainSystem::n);
        let by_hand = t.method == Method::Hand;
        let mut sensors: Vec<usize> = if by_hand { t.hand.clone() } else { vec![] };
        sensors.sort_unstable();
        sensors.dedup();
        let q = match (&system, sensors.is_empty()) {
            (Some(system), false) => modes(system)
                .ok()
                .map(|(_, phi)| quality(&targets(&phi, count), &sensors)),
            _ => None,
        };
        vec![
            Requirement {
                wanted: "Placed by hand".into(),
                now: if by_hand { "yes" } else { "no" }.into(),
                met: by_hand,
                given: false,
            },
            Requirement {
                wanted: "The eight-mass chain kept".into(),
                now: if n == 8 { "kept" } else { "changed" }.into(),
                met: n == 8,
                given: false,
            },
            at_most("Sensors", sensors.len() as f64, 3.0, ""),
            at_least(
                "Fisher information",
                q.as_ref().map_or(0.0, |q| 100.0 * q.information),
                floor,
                "%",
            ),
            at_most(
                "Auto-MAC's largest off-diagonal",
                q.as_ref().map_or(1.0, |q| q.worst),
                0.1,
                "",
            ),
        ]
    });
    let hand = |hand: Vec<usize>| {
        on_eight(|s| {
            s.method = Method::Hand;
            s.hand = hand;
            s.tab = TAB_PLACEMENT;
        })
    };
    Question::spec(
        format!(
            "Place three sensors by hand on the eight-mass chain for its first {count} modes, with at least {} % of all \
             eight's Fisher information and no auto-MAC off-diagonal above 0.1.",
            sig(floor, 6)
        ),
        "Spread them, with one at the free end, where every mode moves: masses 2, 5 and 8 (effective independence's \
         pick) give 10.5 % and 0.041. Evenly spaced 3, 5 and 8 fall short: 7.75 % and 0.188."
            .into(),
        hand(vec![0, 1, 2]),
        goal,
        hand(vec![1, 4, 7]),
    )
}

/// A number as a factor in a printed sum: in brackets when it's negative, so (−1)² isn't read as −1².
fn par(x: f64) -> String {
    if x < 0.0 { format!("({})", sig(x, 6)) } else { sig(x, 6) }
}

fn two_mode_share(rng: &mut dyn Draw) -> Question<PlanningState> {
    let rows = loop {
        let rows: Vec<Vec<f64>> = (0..3)
            .map(|_| (0..2).map(|_| pick(rng, &[-1.0, -0.5, 0.5, 1.0, 2.0])).collect())
            .collect();
        let (a, b, c) = (
            rows.iter().map(|r| r[0] * r[0]).sum::<f64>(),
            rows.iter().map(|r| r[0] * r[1]).sum::<f64>(),
            rows.iter().map(|r| r[1] * r[1]).sum::<f64>(),
        );
        if (a * c - b * b).abs() > 0.5 {
            break rows;
        }
    };
    let i = rng.below(3);
    let e = shares(&rows)[i];
    let a: f64 = rows.iter().map(|r| r[0] * r[0]).sum();
    let b: f64 = rows.iter().map(|r| r[0] * r[1]).sum();
    let c: f64 = rows.iter().map(|r| r[1] * r[1]).sum();
    let det = a * c - b * b;
    let (p, q) = (rows[i][0], rows[i][1]);
    let shown: Vec<String> = rows
        .iter()
        .map(|r| format!("({}, {})", sig(r[0], 6), sig(r[1], 6)))
        .collect();
    Question::number(
        format!(
            "A test targets two modes. At three candidate sensors their shapes are, row by row (mode 1, mode 2), {}. \
             What is sensor {}'s effective independence E<sub>{}</sub>?",
            shown.join(", "),
            i + 1,
            i + 1
        ),
        e,
        format!(
            "E<sub>j</sub> = φ<sub>j</sub>ᵀ(ΦᵀΦ)⁻¹φ<sub>j</sub>, the projector's diagonal. ΦᵀΦ = [{}, {}; {}, {}], \
             determinant {}, so E<sub>{}</sub> = ({}·{}² − 2·{}·{}·{} + {}·{}²)/{} = {}. The three add up to 2, the \
             number of targets.",
            sig(a, 6),
            sig(b, 6),
            sig(b, 6),
            sig(c, 6),
            sig(det, 6),
            i + 1,
            sig(c, 6),
            par(p),
            par(b),
            par(p),
            par(q),
            sig(a, 6),
            par(q),
            sig(det, 6),
            number(e, 3)
        ),
        "",
    )
}

fn mac_pair(rng: &mut dyn Draw) -> Question<PlanningState> {
    let (a, b) = loop {
        let a: Vec<f64> = (0..3).map(|_| pick(rng, &[1.0, 2.0, 3.0])).collect();
        let b: Vec<f64> = (0..3).map(|_| pick(rng, &[-2.0, -1.0, 1.0, 2.0])).collect();
        if dot(&a, &b).abs() > 0.0 {
            break (a, b);
        }
    };
    let m = mac(&real(&a), &real(&b));
    let (d, aa, bb) = (dot(&a, &b), dot(&a, &a), dot(&b, &b));
    Question::number(
        format!(
            "Two modes measured at three sensors read ({}, {}, {}) and ({}, {}, {}). What is their MAC?",
            sig(a[0], 6),
            sig(a[1], 6),
            sig(a[2], 6),
            sig(b[0], 6),
            sig(b[1], 6),
            sig(b[2], 6)
        ),
        m,
        format!(
            "MAC = (φ<sub>1</sub>ᵀφ<sub>2</sub>)² / (φ<sub>1</sub>ᵀφ<sub>1</sub> · φ<sub>2</sub>ᵀφ<sub>2</sub>) = {}² / \
             ({} × {}) = {}. Near 1, the two would look alike at these sensors.",
            par(d),
            sig(aa, 6),
            sig(bb, 6),
            number(m, 3)
        ),
        "",
    )
}

fn excite_point(rng: &mut dyn Draw) -> Question<PlanningState> {
    let (shapes, worst, best) = loop {
        let shapes: Vec<(f64, f64)> = (0..4)
            .map(|_| {
                let x = pick(rng, &[-1.0, -0.6, -0.2, 0.0, 0.3, 0.7, 1.0]);
                let y = pick(rng, &[-1.0, -0.6, -0.2, 0.0, 0.3, 0.7, 1.0]);
                (x, y)
            })
            .collect();
        let worst: Vec<f64> = shapes.iter().map(|(x, y)| x.abs().min(y.abs())).collect();
        let best = argmax(&worst);
        let mut sorted = worst.clone();
        sorted.sort_by(f64::total_cmp);
        if sorted[3] > sorted[2] + 0.05 {
            // one clear choice
            break (shapes, worst, best);
        }
    };
    let shown: Vec<String> = shapes
        .iter()
        .enumerate()
        .map(|(k, (x, y))| format!("point {}: ({}, {})", k + 1, sig(*x, 6), sig(*y, 6)))
        .collect();
    let listed: Vec<String> = worst.iter().map(|w| sig(*w, 6)).collect();
    Question::number(
        format!(
            "Two target modes' shapes at four points where a shaker could go are {}. Which point drives both best?",
            shown.join("; ")
        ),
        (best + 1) as f64,
        format!(
            "The one whose smaller |φ| over the targets is the largest: {}, so point {}. A point near a node of either \
             mode would hardly drive it, whatever the other.",
            listed.join(", "),
            best + 1
        ),
        "",
    )
}

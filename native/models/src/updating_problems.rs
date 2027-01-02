//! Model updating's practice problems, as `course/updating_trials.py`'s `PROBLEMS`: each question's numbers printed
//! round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/updating_problems.json`, made from the Python's draws. A problem's title and hint are the export's
//! (`native/data/updating_page.json`).

use faer::c64;

use crate::chain::ChainSystem;
use crate::modal::{mac, modal_analysis};
use crate::model_updating::{MIN_MAC, pair};
use crate::practice::{Draw, Problem, Question, Requirement, at_most, number, pick};
use crate::text::number as sig;
use crate::updating_trials::{TAB_SENSORS, TAB_UPDATING, UpdatingState};

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<UpdatingState>; 11] = [
    Problem {
        key: "mac",
        make: mac_question,
    },
    Problem {
        key: "uniform-error",
        make: uniform_error,
    },
    Problem {
        key: "spring-share",
        make: spring_share,
    },
    Problem {
        key: "mass-share",
        make: mass_share,
    },
    Problem {
        key: "gauss-newton",
        make: gauss_newton,
    },
    Problem {
        key: "pairing",
        make: pairing,
    },
    Problem {
        key: "uniform-shapes",
        make: uniform_shapes,
    },
    Problem {
        key: "dampers",
        make: dampers,
    },
    Problem {
        key: "two-sensors",
        make: two_sensors,
    },
    Problem {
        key: "least-moved",
        make: least_moved,
    },
    Problem {
        key: "sensor-spec",
        make: sensor_spec,
    },
];

/// The spec's largest off-diagonal auto-MAC.
pub const SPEC_LOOK_ALIKE: f64 = 0.1;

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// The uniform chain of `n` masses (1 kg, 400 N/m, 2 N·s/m each).
fn uniform(n: usize) -> ChainSystem {
    ChainSystem::uniform(n, 1.0, 400.0, 2.0).expect("the uniform chain")
}

/// A state on the uniform chain of `n` masses, changed by `f`.
fn on(n: usize, f: impl FnOnce(&mut UpdatingState)) -> UpdatingState {
    let mut s = UpdatingState::default().with_system(&uniform(n));
    f(&mut s);
    s
}

fn one_factor(n: usize, element: usize, factor: f64) -> Vec<f64> {
    let mut f = vec![1.0; n];
    f[element] = factor;
    f
}

fn real(v: &[f64]) -> Vec<c64> {
    v.iter().map(|x| c64::new(*x, 0.0)).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn mac_question(rng: &mut dyn Draw) -> Question<UpdatingState> {
    let (psi, phi, value, a, b, c, d) = loop {
        let (a, b) = (
            pick(rng, &[0.5, 0.8, 1.2, 1.5]),
            pick(rng, &[-1.0, -0.5, 0.5, 1.0, 1.5]),
        );
        let (c, d) = (
            pick(rng, &[0.4, 0.8, 1.0, 1.5]),
            pick(rng, &[-1.2, -0.6, 0.3, 0.9, 2.0]),
        );
        let (psi, phi) = (vec![1.0, a, b], vec![1.0, c, d]);
        let value = mac(&real(&psi), &real(&phi));
        if 0.2 < value && value < 0.95 {
            break (psi, phi, value, a, b, c, d);
        }
    };
    let (dp, pp, ff) = (dot(&psi, &phi), dot(&psi, &psi), dot(&phi, &phi));
    Question::number(
        format!(
            "A test shape ψ = (1, {}, {}) and a model shape φ = (1, {}, {}), at three sensors. What is their MAC?",
            sig(a, 6),
            sig(b, 6),
            sig(c, 6),
            sig(d, 6)
        ),
        value,
        format!(
            "MAC = (ψᵀφ)²/(ψᵀψ φᵀφ) = {}²/({} × {}) = {}.",
            number(dp, 3),
            number(pp, 3),
            number(ff, 3),
            number(value, 3)
        ),
        "",
    )
    .tolerance(0.01)
}

fn uniform_error(rng: &mut dyn Draw) -> Question<UpdatingState> {
    let springs = rng.below(2) == 0;
    let factor = if springs {
        pick(rng, &[0.8, 0.9, 1.1, 1.2, 1.44])
    } else {
        pick(rng, &[0.8, 0.9, 1.1, 1.25])
    };
    let ratio = if springs { factor.sqrt() } else { 1.0 / factor.sqrt() };
    let what = if springs { "spring" } else { "mass" };
    let way = if ratio > 1.0 { "high" } else { "low" };
    Question::number(
        format!(
            "Every {what} of a model is {} times the structure's. By how many percent are all its frequencies too \
             {way}?",
            sig(factor, 6)
        ),
        100.0 * (ratio - 1.0).abs(),
        format!(
            "f ∝ √(k/m), and scaling every {what} scales every mode's frequency alike: {}{} = {}, {} % {way}. The \
             shapes don't change at all.",
            if springs { "√" } else { "1/√" },
            sig(factor, 6),
            number(ratio, 4),
            number(100.0 * (ratio - 1.0).abs(), 3)
        ),
        "%",
    )
    .tolerance(0.01)
    .setup(on(4, |s| {
        if springs {
            s.spring_factors = vec![factor; 4];
        } else {
            s.mass_factors = vec![factor; 4];
        }
    }))
}

fn spring_share(rng: &mut dyn Draw) -> Question<UpdatingState> {
    let (share, change) = (
        pick(rng, &[10.0, 20.0, 30.0, 40.0, 60.0]),
        pick(rng, &[5.0, 10.0, 20.0]),
    );
    let (mode, spring) = (
        pick(rng, &[1.0, 2.0, 3.0]) as usize,
        pick(rng, &[1.0, 2.0, 3.0, 4.0]) as usize,
    );
    let rise = share / 100.0 / 2.0 * change;
    Question::number(
        format!(
            "Spring k{spring} holds {} % of mode {mode}'s strain energy. Made {} % stiffer, by how many percent does \
             mode {mode}'s frequency rise, to first order?",
            sig(share, 6),
            sig(change, 6)
        ),
        rise,
        format!(
            "∂ln f/∂ln k is half the spring's share of the strain energy: {}. So Δf/f ≈ {} × {} % = {} %.",
            sig(share / 200.0, 6),
            sig(share / 200.0, 6),
            sig(change, 6),
            number(rise, 3)
        ),
        "%",
    )
    .tolerance(0.01)
}

fn mass_share(rng: &mut dyn Draw) -> Question<UpdatingState> {
    let (share, change) = (pick(rng, &[10.0, 20.0, 30.0, 50.0]), pick(rng, &[5.0, 10.0, 20.0]));
    let (mode, mass_) = (
        pick(rng, &[1.0, 2.0, 3.0]) as usize,
        pick(rng, &[1.0, 2.0, 3.0, 4.0]) as usize,
    );
    let fall = share / 100.0 / 2.0 * change;
    Question::number(
        format!(
            "Mass m{mass_} carries {} % of mode {mode}'s kinetic energy. Made {} % heavier, by how many percent does \
             mode {mode}'s frequency fall, to first order?",
            sig(share, 6),
            sig(change, 6)
        ),
        fall,
        format!(
            "∂ln f/∂ln m is minus half the mass's share of the kinetic energy: −{}. So Δf/f ≈ −{} × {} % = −{} %.",
            sig(share / 200.0, 6),
            sig(share / 200.0, 6),
            sig(change, 6),
            number(fall, 3)
        ),
        "%",
    )
    .tolerance(0.01)
}

/// Python's `round(x, digits)` (round half to even on the decimal shown, as for a price).
fn round_to(x: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (x * scale).round_ties_even() / scale
}

fn gauss_newton(rng: &mut dyn Draw) -> Question<UpdatingState> {
    let f_test = pick(rng, &[5.0, 8.0, 10.0, 12.0]);
    let off = pick(rng, &[-6.0, -4.0, -3.0, 3.0, 4.0, 6.0]);
    let f_model = round_to(f_test * (1.0 + off / 100.0), 2);
    let s = pick(rng, &[0.2, 0.3, 0.4, 0.5]);
    let residual = (f_test / f_model).ln();
    let step = residual / s;
    let (r, d) = (number(residual, 3).replace('-', "−"), number(step, 3).replace('-', "−"));
    let factor = step.exp();
    Question::number(
        format!(
            "A model's mode is at {} Hz, the test's at {} Hz, and ∂ln f/∂ln k = {} for the one spring being updated. \
             By what factor does one Gauss–Newton step on ln k multiply that spring?",
            sig(f_model, 6),
            sig(f_test, 6),
            sig(s, 6)
        ),
        factor,
        format!(
            "The residual is ln(f<sub>test</sub>/f<sub>model</sub>) = ln({}/{}) = {r}; the step is that over the slope, \
             Δln k = {r}/{} = {d}, so k is multiplied by e<sup>{d}</sup> = {}.",
            sig(f_test, 6),
            sig(f_model, 6),
            sig(s, 6),
            number(factor, 4)
        ),
        "",
    )
    .tolerance(0.005)
}

/// A 3 × 3 MAC table where one test mode's best match is taken by a better pair first.
fn pairing(rng: &mut dyn Draw) -> Question<UpdatingState> {
    let perm = rng.permutation(3);
    let mut m = vec![vec![0.0; 3]; 3];
    for row in m.iter_mut() {
        for v in row.iter_mut() {
            *v = rng.uniform(0.02, 0.3);
        }
    }
    for i in 0..3 {
        m[i][perm[i]] = rng.uniform(0.86, 0.99);
    }
    let t = rng.below(3); // the test mode asked about
    let other = (t + 1 + rng.below(2)) % 3; // a test mode that takes t's second choice first
    m[t][perm[other]] = m[other][perm[other]] - 0.03; // t matches it well too, just not as well
    m[t][perm[t]] = m[t][perm[t]].min(m[t][perm[other]] - 0.05); // and its own a little less: the greedy trap
    for row in m.iter_mut() {
        for v in row.iter_mut() {
            *v = round_to(*v, 2);
        }
    }
    let pairs = pair(&m, &[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0], MIN_MAC);
    let answer = pairs.iter().find(|p| p.test == t).map_or(3, |p| p.model);
    let rows = (0..3)
        .map(|i| {
            format!(
                "test {}: {}",
                i + 1,
                m[i].iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>().join(", ")
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    let owner = |model: usize| pairs.iter().find(|p| p.model == model).map(|p| p.test);
    let wrong = |i: usize| -> String {
        if i == answer {
            return String::new();
        }
        if i == 3 {
            return format!(
                "Test mode {} still has a MAC of {:.2} with model mode {}, above 0.5, once the better pairs are taken.",
                t + 1,
                m[t][answer],
                answer + 1
            );
        }
        if let Some(s) = owner(i) {
            let best = if i == perm[other] {
                format!("test mode {}'s best match, but ", t + 1)
            } else {
                String::new()
            };
            return format!(
                "Model mode {} is {best}taken first by test mode {}, whose MAC with it, {:.2}, is higher than {:.2}.",
                i + 1,
                s + 1,
                m[s][i],
                m[t][i]
            );
        }
        format!(
            "Test mode {}'s MAC with model mode {} is only {:.2}.",
            t + 1,
            i + 1,
            m[t][i]
        )
    };
    let top = m.iter().flatten().fold(f64::NEG_INFINITY, |a, b| a.max(*b));
    let why: Vec<String> = (0..4).map(wrong).collect();
    Question::choice(
        format!(
            "A MAC table, each test mode's row against model modes 1, 2 and 3: {rows}. Pairing best MAC first (none \
             under 0.5), which model mode does test mode {} pair with?",
            t + 1
        ),
        answer,
        format!(
            "The best MAC in the table, {top:.2}, pairs first, then the best left, and so on. Test mode {}'s highest \
             MAC is with model mode {}, but test mode {} matches that one better and takes it; test mode {} goes with {}",
            t + 1,
            perm[other] + 1,
            other + 1,
            t + 1,
            if answer < 3 {
                format!("model mode {}.", answer + 1)
            } else {
                "none: what's left is under 0.5.".into()
            }
        ),
        &strings(&["Model mode 1", "Model mode 2", "Model mode 3", "None"]),
        &why.iter().map(String::as_str).collect::<Vec<_>>(),
    )
}

fn uniform_shapes(_rng: &mut dyn Draw) -> Question<UpdatingState> {
    Question::choice(
        "Every mass of the model is 10 % too heavy. What do the MACs between the test's shapes and the model's say?"
            .into(),
        0,
        "Nothing: they stay at 1 (the test's noise aside), since scaling every mass scales every frequency by 1/√1.1 \
         and leaves every shape exactly as it was. Only the frequencies, all 4.7 % low (the test's noise aside), show \
         the error."
            .into(),
        &strings(&[
            "Nothing: they stay at about 1",
            "They drop most for the highest modes",
            "They drop evenly to about 0.9",
        ]),
        &[
            "",
            "Scaling every mass scales every frequency by 1/√1.1 and leaves every shape exactly as it was: the MACs \
             stay at 1.",
            "The MAC compares shapes, not sizes: a uniform scale of the masses leaves the shapes alone, and the MACs \
             at 1.",
        ],
    )
    .predict(on(4, |s| s.mass_factors = vec![1.1; 4]))
}

fn dampers(_rng: &mut dyn Draw) -> Question<UpdatingState> {
    let same = "The undamped frequencies depend only on M and K, and light damping hardly moves the damped ones: only \
                the damping ratios show it.";
    Question::choice(
        "The model's dampers are half the structure's. What happens to its frequencies against the test's?".into(),
        0,
        "They don't move (the paired frequencies agree to the test's noise): the undamped frequencies don't depend on \
         the dampers, and light damping hardly moves the damped ones. Only the damping ratios, halved, show it."
            .into(),
        &strings(&[
            "They don't move",
            "They all rise",
            "They all fall",
            "The higher modes' rise most",
        ]),
        &[
            "",
            same,
            same,
            "Damping lowers a damped frequency only by √(1 − ζ²), a tiny amount when it's light: the frequencies stay.",
        ],
    )
    .predict(on(4, |s| s.damper_factors = vec![0.5; 4]))
}

fn two_sensors(_rng: &mut dyn Draw) -> Question<UpdatingState> {
    Question::choice(
        "Four modes measured with sensors on m1, m2 and m4, one more than the trial's two. What does the test's \
         auto-MAC show?"
            .into(),
        0,
        "Every mode still looks distinct: the largest off-diagonal term is 0.28, modes 1 and 4. Three numbers a shape \
         can't keep four shapes orthogonal, but they keep these apart; two sensors left some looking alike."
            .into(),
        &strings(&[
            "Every mode still looks distinct",
            "Some modes look alike: high off-diagonal terms",
            "Every off-diagonal term is exactly 0",
        ]),
        &[
            "",
            "Three sensors are enough here: the largest off-diagonal term is only 0.28 (modes 1 and 4). It was two \
             that left modes looking alike.",
            "Four shapes seen at three points can't all be orthogonal there: the terms are small, up to 0.28, but not \
             0.",
        ],
    )
    .predict(on(4, |s| {
        s.sensors = vec![0, 1, 3];
        s.tab = TAB_SENSORS;
    }))
}

fn least_moved(_rng: &mut dyn Draw) -> Question<UpdatingState> {
    let more = |mode: usize| {
        format!(
            "k3 stretches more in mode {mode} than in mode 3: a spring moves a mode's frequency by half its share of \
             the strain energy."
        )
    };
    let (w1, w2, w4) = (more(1), more(2), more(4));
    Question::choice(
        "The model's k3 is 30 % too stiff, on the uniform four-mass chain. Which mode's frequency is least affected?"
            .into(),
        2,
        "Mode 3, only 0.6 % high (the others 2.2, 4.1 and 6.6 %; the test's noise moves these a little): a spring \
         moves a mode's frequency by half its share of the strain energy, and k3 hardly stretches in mode 3."
            .into(),
        &strings(&["Mode 1", "Mode 2", "Mode 3", "Mode 4"]),
        &[&w1, &w2, "", &w4],
    )
    .predict(on(4, |s| {
        s.spring_factors = one_factor(4, 2, 1.3);
        s.tab = TAB_UPDATING;
    }))
}

/// The largest off-diagonal MAC among the structure's first `modes` undamped shapes, at the sensors.
fn auto_mac(system: &ChainSystem, sensors: &[usize], modes: usize) -> f64 {
    let Ok(result) = modal_analysis(&system.linear()) else {
        return 1.0;
    };
    if sensors.is_empty() || result.modes.len() < modes {
        return 1.0;
    }
    let shapes: Vec<Vec<c64>> = result.modes[..modes]
        .iter()
        .map(|m| sensors.iter().map(|&i| c64::new(m.shape[i], 0.0)).collect())
        .collect();
    let mut worst = f64::NEG_INFINITY;
    for i in 0..modes {
        for j in 0..modes {
            if i != j {
                worst = worst.max(mac(&shapes[i], &shapes[j]));
            }
        }
    }
    worst
}

/// Every `k` of `0..n`, in `itertools.combinations`' order.
fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut c: Vec<usize> = (0..k).collect();
    loop {
        out.push(c.clone());
        let Some(i) = (0..k).rev().find(|&i| c[i] != i + n - k) else {
            return out;
        };
        c[i] += 1;
        for j in i + 1..k {
            c[j] = c[j - 1] + 1;
        }
    }
}

fn allclose(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-8 + 1e-5 * y.abs())
}

fn sensor_spec(rng: &mut dyn Draw) -> Question<UpdatingState> {
    let count = pick(rng, &[3.0, 4.0]) as usize;
    let n = if count == 3 {
        pick(rng, &[5.0, 6.0, 7.0, 8.0])
    } else {
        pick(rng, &[6.0, 7.0, 8.0])
    } as usize;
    let system = uniform(n);
    let mut best = Vec::new();
    let mut best_value = f64::INFINITY;
    for sub in combinations(n, count) {
        let v = auto_mac(&system, &sub, count);
        if v < best_value {
            (best, best_value) = (sub, v);
        }
    }
    let given = system.clone();
    let goal = Box::new(move |t: &UpdatingState| -> Vec<Requirement> {
        let s = t.chain();
        let uniform = s.as_ref().is_some_and(|s| {
            s.n() == n
                && allclose(s.masses(), given.masses())
                && allclose(s.stiffness(), given.stiffness())
                && allclose(s.damping(), given.damping())
        });
        let sensors: Vec<usize> = if t.sensors.is_empty() {
            (0..t.masses.len()).collect()
        } else {
            t.sensors
                .iter()
                .map(|&i| i.rem_euclid(t.masses.len().max(1) as i64) as usize)
                .collect()
        };
        let worst = s.as_ref().map_or(1.0, |s| auto_mac(s, &sensors, count));
        vec![
            Requirement {
                wanted: format!("The uniform chain of {n} masses"),
                now: format!("{} masses", t.masses.len()),
                met: uniform,
                given: false,
            },
            Requirement {
                wanted: format!("No more than {count} sensors"),
                now: format!("{}", sensors.len()),
                met: sensors.len() <= count,
                given: false,
            },
            at_most(
                &format!("The largest auto-MAC between modes 1 to {count}"),
                worst,
                SPEC_LOOK_ALIKE,
                "",
            ),
        ]
    });
    let names = best
        .iter()
        .map(|i| format!("m{}", i + 1))
        .collect::<Vec<_>>()
        .join(", ");
    Question::spec(
        format!(
            "The uniform chain of {n} masses. Place no more than {count} sensors so that its first {count} modes all \
             look distinct: no off-diagonal auto-MAC between them above {} (noise-free; the page's Auto-MAC tab shows \
             the test's, with its noise).",
            sig(SPEC_LOOK_ALIKE, 6)
        ),
        format!(
            "Bunched together, sensors see every low mode as nearly the same smooth curve. Spread out, and off the \
             modes' nodes, they keep them apart: {names} gives {}.",
            number(best_value, 3)
        ),
        on(n, |s| {
            s.sensors = (0..count as i64).collect();
            s.tab = TAB_SENSORS;
        }),
        goal,
        on(n, |s| {
            s.sensors = best.iter().map(|&i| i as i64).collect();
            s.tab = TAB_SENSORS;
        }),
    )
}

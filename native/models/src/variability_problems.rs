//! Variability's practice problems, as `course/variability_trials.py`'s `PROBLEMS`: each question's numbers printed
//! round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/variability_problems.json`, made from the Python's draws (a ring's pattern the app's own generator's,
//! replayed there). A problem's title and hint are the export's (`native/data/variability_page.json`).

use crate::chain::ChainSystem;
use crate::oscillator::TWO_PI;
use crate::practice::{Draw, Problem, Question, Requirement, at_least, at_most, kept, number, pick, rounded};
use crate::text::number as sig;
use crate::variability::{Ring, chain_modes, participation, ring_modes};
use crate::variability_trials::{TAB_FORCED, TAB_MODES, VariabilityState};

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<VariabilityState>; 11] = [
    Problem {
        key: "one-mass",
        make: one_mass,
    },
    Problem {
        key: "shares",
        make: shares,
    },
    Problem {
        key: "percentile",
        make: percentile,
    },
    Problem {
        key: "draws",
        make: draws,
    },
    Problem {
        key: "band",
        make: band,
    },
    Problem {
        key: "participation",
        make: participation_number,
    },
    Problem {
        key: "whitehead",
        make: whitehead_bound,
    },
    Problem {
        key: "damping-only",
        make: damping_only,
    },
    Problem {
        key: "weak-coupling",
        make: weak_coupling,
    },
    Problem {
        key: "strong-coupling",
        make: strong_coupling,
    },
    Problem {
        key: "ring-spec",
        make: ring_spec,
    },
];

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn uniform(n: usize) -> ChainSystem {
    ChainSystem::uniform(n, 1.0, 400.0, 2.0).expect("the uniform chain")
}

/// A state changed by `f` (`VariabilityState("", "", **setup)`).
fn state(f: impl FnOnce(&mut VariabilityState)) -> VariabilityState {
    let mut s = VariabilityState::default();
    f(&mut s);
    s
}

/// A state on the uniform chain of `n`, changed by `f`.
fn on_uniform(n: usize, f: impl FnOnce(&mut VariabilityState)) -> VariabilityState {
    let mut s = VariabilityState::default().with_system(&uniform(n));
    f(&mut s);
    s
}

/// Every ring's blade: 1 kg on 10 kN/m (`BLADE_HZ`).
fn blade_hz() -> f64 {
    Ring::default().blade_hz()
}

fn one_mass(rng: &mut dyn Draw) -> Question<VariabilityState> {
    let cm = pick(rng, &[0.0, 2.0, 3.0, 5.0]);
    let ck = pick(rng, &[2.0, 4.0, 5.0, 10.0]);
    let spread = 0.5 * cm.hypot(ck);
    Question::number(
        format!(
            "A single mass on a spring: the mass scatters by {} % and the spring by {} % (coefficients of variation, \
             independent). By how many percent does its natural frequency scatter, to first order?",
            sig(cm, 6),
            sig(ck, 6)
        ),
        spread,
        format!(
            "f ∝ √(k/m), so δf/f = ½(δk/k − δm/m): each source's share is half its own scatter, and independent ones \
             add in quadrature: ½√({}² + {}²) = {} %.",
            sig(ck, 6),
            sig(cm, 6),
            number(spread, 3)
        ),
        "%",
    )
    .setup(state(|s| {
        s.masses = vec![1.0];
        s.springs = vec![400.0];
        s.dampers = vec![2.0];
        s.mass = cm;
        s.stiffness = ck;
    }))
}

fn shares(rng: &mut dyn Draw) -> Question<VariabilityState> {
    let n = pick(rng, &[3.0, 4.0, 5.0]) as usize;
    let r = rng.below(n);
    let c = pick(rng, &[2.0, 5.0, 10.0]);
    let system = uniform(n);
    let (f, phi) = chain_modes(&system).expect("the uniform chain's modes");
    let lam = (TWO_PI * f[r]).powi(2);
    let shares: Vec<f64> = (0..n)
        .map(|i| {
            let below = if i == 0 { 0.0 } else { phi.at(i - 1, r) };
            let d = phi.at(i, r) - below;
            rounded(d * d * system.stiffness()[i] / lam, 3)
        })
        .collect();
    let squares: f64 = shares.iter().map(|v| v * v).sum();
    let spread = 0.5 * c * squares.sqrt();
    let listed: Vec<String> = shares.iter().map(|v| number(*v, 3)).collect();
    Question::number(
        format!(
            "In one mode of a chain, its {n} springs carry these shares of the strain energy: {}. Every spring \
             scatters by {} %, independently. By how many percent does the mode's frequency scatter, to first order?",
            listed.join(", "),
            sig(c, 6)
        ),
        spread,
        format!(
            "A spring's relative change moves ω² by its share s<sub>i</sub> of that change, and f by half of it, so \
             σ<sub>f</sub>/f = ½V<sub>k</sub>√Σs<sub>i</sub>² = ½ × {} × √{} = {} %. Less than the springs' own: the \
             mode averages over them.",
            sig(c, 6),
            number(squares, 3),
            number(spread, 3)
        ),
        "%",
    )
    .setup(on_uniform(n, |s| s.stiffness = c))
}

fn percentile(rng: &mut dyn Draw) -> Question<VariabilityState> {
    let c = pick(rng, &[5.0, 10.0, 20.0, 30.0]);
    let s2 = (1.0 + (c / 100.0).powi(2)).ln();
    let top = 100.0 * ((-s2 / 2.0 + 1.645 * s2.sqrt()).exp() - 1.0);
    Question::number(
        format!(
            "A spring's stiffness is lognormal with mean at its nominal value and a {} % coefficient of variation. How \
             far above nominal is its 95th percentile?",
            sig(c, 6)
        ),
        top,
        format!(
            "ln k is normal with σ² = ln(1 + {}²) = {} and mean −σ²/2 (so the mean of k is nominal): the 95th \
             percentile is exp(−σ²/2 + 1.645σ) = {}, {} % above.",
            sig(c / 100.0, 6),
            number(s2, 3),
            number(1.0 + top / 100.0, 4),
            number(top, 3)
        ),
        "%",
    )
}

fn whitehead_bound(rng: &mut dyn Draw) -> Question<VariabilityState> {
    let n = pick(rng, &[8.0, 12.0, 16.0, 24.0, 36.0, 48.0]) as usize;
    let bound = (1.0 + (n as f64).sqrt()) / 2.0;
    Question::number(
        format!(
            "A bladed disk has {n} blades, lightly damped, driven by one engine order. At most how many times the tuned \
             response can its worst blade see once mistuned?"
        ),
        bound,
        format!("Whitehead's bound: (1 + √N)/2 = (1 + √{n})/2 = {}.", number(bound, 3)),
        "",
    )
    .tolerance(0.01)
    .setup(state(|s| {
        s.blades = n;
        s.coupling = 2.0;
        s.mistuning = 1.0;
        s.tab = TAB_FORCED;
    }))
}

fn band(rng: &mut dyn Draw) -> Question<VariabilityState> {
    let c = pick(rng, &[1.0, 2.0, 5.0, 10.0, 20.0]);
    let fb = rounded(blade_hz(), 3);
    let top = fb * (1.0 + 4.0 * c / 100.0).sqrt();
    Question::number(
        format!(
            "A tuned ring of blades, each alone at {} Hz, joined to its neighbors by springs of {} % of each blade's \
             own. Where is the top of its band of modes?",
            number(fb, 3),
            sig(c, 6)
        ),
        top,
        format!(
            "The 0-nodal-diameter mode leaves the coupling springs unstretched, at the blade's {} Hz; the highest, \
             neighbors in opposition, stretches each by twice the motion: f√(1 + 4k<sub>c</sub>/k) = {} × √{} = {} Hz.",
            number(fb, 3),
            number(fb, 3),
            number(1.0 + 4.0 * c / 100.0, 3),
            number(top, 3)
        ),
        "Hz",
    )
    .setup(state(|s| {
        s.coupling = c;
        s.tab = TAB_MODES;
    }))
}

fn participation_number(rng: &mut dyn Draw) -> Question<VariabilityState> {
    let options = [-0.8, -0.5, -0.2, 0.2, 0.5, 0.8];
    let mut shape = vec![1.0];
    for _ in 0..3 {
        shape.push(pick(rng, &options));
    }
    // `shape[rng.integers(1, 4)] = pick(...)`: Python draws the value first, then where it goes
    let value = pick(rng, &[0.0, 0.1]);
    shape[1 + rng.below(3)] = value;
    let p2: f64 = shape.iter().map(|v| v * v).sum();
    let p4: f64 = shape.iter().map(|v| v.powi(4)).sum();
    let column = vib_kernels::linalg::Mat::from_rows(4, 1, shape.clone());
    let value = participation(&column)[0];
    let listed: Vec<String> = shape.iter().map(|v| number(*v, 3)).collect();
    Question::number(
        format!(
            "A mode of a ring of four blades has amplitudes {}. What is its participation number?",
            listed.join(", ")
        ),
        value,
        format!(
            "(Σφ²)²/Σφ⁴ = {}²/{} = {} blades: 4 if all moved alike, 1 if only one did.",
            number(p2, 3),
            number(p4, 3),
            number(value, 3)
        ),
        "blades",
    )
}

fn draws(rng: &mut dyn Draw) -> Question<VariabilityState> {
    let e = pick(rng, &[2.0, 5.0, 10.0]);
    let count = 1.0 + 1.0 / (2.0 * (e / 100.0).powi(2));
    Question::number(
        format!(
            "Monte Carlo estimates a frequency's standard deviation from N scattered chains. About how many chains does \
             it take for that estimate's own scatter to be {} %?",
            sig(e, 6)
        ),
        count,
        format!(
            "A sample standard deviation from N normal draws scatters by about 1/√(2(N − 1)): N = 1 + 1/(2 × {}²) = {}.",
            sig(e / 100.0, 6),
            number(count, 3)
        ),
        "chains",
    )
    .tolerance(0.03)
}

fn damping_only(_rng: &mut dyn Draw) -> Question<VariabilityState> {
    Question::choice(
        "Only the dampers scatter, by 30 %; the masses and springs are exact. What do the chains' undamped mode \
         shapes do?"
            .into(),
        0,
        "They don't change: the undamped shapes, like the frequencies, come from M and K alone (Kφ = ω²Mφ), and both \
         are exact. The damping's scatter shows only in the peaks' heights, where the band opens."
            .into(),
        &strings(&[
            "They don't change",
            "They scatter by about 15 %",
            "They scatter by about 30 %",
            "They localize onto one mass",
        ]),
        &[
            "",
            "Half the scatter is how a frequency follows a spring's (f ∝ √k), but no spring or mass scatters here, and \
             the shapes come from M and K alone.",
            "The dampers don't enter Kφ = ω²Mφ, which sets the undamped shapes: with M and K exact, they stay.",
            "Localization needs the masses or springs to differ against a weak coupling; dampers don't enter the \
             undamped modes at all.",
        ],
    )
    .predict(on_uniform(4, |s| {
        s.stiffness = 0.0;
        s.damping = 30.0;
    }))
}

fn weak_coupling(_rng: &mut dyn Draw) -> Question<VariabilityState> {
    Question::choice(
        "Sixteen blades with 2 % mistuning, joined by springs of only 1 % of their own. How many blades does the \
         lowest mode move?"
            .into(),
        0,
        "About one (1.2): the mistuning is twice the coupling, the waves can't get past the blades that differ, and the \
         mode collapses onto one blade. Tuned, it moves all sixteen."
            .into(),
        &strings(&["About one", "About half of them", "All sixteen"]),
        &[
            "",
            "The mistuning is twice the coupling: waves can't get past the blades that differ, and the mode collapses \
             onto about one.",
            "That's the tuned assembly. With the mistuning twice the coupling the mode localizes onto about one blade.",
        ],
    )
    .predict(state(|s| {
        s.blades = 16;
        s.coupling = 1.0;
        s.mistuning = 2.0;
        s.tab = TAB_MODES;
    }))
}

fn strong_coupling(_rng: &mut dyn Draw) -> Question<VariabilityState> {
    Question::choice(
        "The same 2 % mistuning on sixteen blades, but the coupling raised to 20 %. How many blades does the lowest \
         mode move?"
            .into(),
        0,
        "Nearly all sixteen (15.4), as tuned: what localizes a mode is the mistuning over the coupling (here 0.1), not \
         the mistuning alone."
            .into(),
        &strings(&["Nearly all sixteen", "About half of them", "About one"]),
        &[
            "",
            "What localizes a mode is the mistuning over the coupling, here 0.1: far too little, so it stays spread \
             over all sixteen.",
            "That's weak coupling's case, the mistuning twice the coupling; at 20 % the ratio is 0.1 and the mode \
             spreads over all sixteen.",
        ],
    )
    .predict(state(|s| {
        s.blades = 16;
        s.coupling = 20.0;
        s.mistuning = 2.0;
        s.tab = TAB_MODES;
    }))
}

/// The ring's lowest mode's participation number (couplings and mistuning in %).
fn spread(blades: usize, coupling: f64, mistuning: f64) -> f64 {
    let ring = Ring {
        blades,
        coupling: coupling / 100.0,
        mistuning: mistuning / 100.0,
        ..Ring::default()
    };
    let (_, phi) = ring_modes(&ring, &ring.deltas()).expect("a ring's modes");
    participation(&phi)[0]
}

fn ring_spec(rng: &mut dyn Draw) -> Question<VariabilityState> {
    let blades = pick(rng, &[8.0, 12.0, 16.0]) as usize;
    let mistuning = pick(rng, &[1.0, 2.0, 5.0]);
    let ratio = pick(rng, &[0.3, 0.4, 0.5]);
    let coupling: f64 = format!("{:.2}", mistuning / ratio).parse().expect("a number"); // %, the design
    let least = (10.0 * spread(blades, 0.85 * coupling, mistuning)).floor() / 10.0;
    let most = rounded(1.25 * coupling, 2);
    let goal = Box::new(move |t: &VariabilityState| -> Vec<Requirement> {
        vec![
            kept("Blades", t.blades as f64, blades as f64, ""),
            kept("Mistuning", t.mistuning, mistuning, "%"),
            at_least(
                "Blades the lowest mode moves",
                spread(t.blades, t.coupling, t.mistuning),
                least,
                "",
            ),
            at_most("Coupling", t.coupling, most, "%"),
        ]
    });
    let ring = |coupling: f64| {
        state(|s| {
            s.blades = blades;
            s.coupling = coupling;
            s.mistuning = mistuning;
            s.tab = TAB_MODES;
        })
    };
    Question::spec(
        format!(
            "A ring of {blades} blades with {} % mistuning (the page's pattern). Choose the coupling between them so \
             that its lowest mode spreads over at least {} blades, with the coupling springs no more than {} % of the \
             blades' own.",
            sig(mistuning, 6),
            number(least, 2),
            number(most, 3)
        ),
        format!(
            "Localization is set by the mistuning over the coupling: the lowest mode moves {} blades at a coupling of \
             {} % (ratio {}), and fewer as the ratio grows: about {} % is the least that does it.",
            number(spread(blades, coupling, mistuning), 3),
            number(coupling, 3),
            sig(ratio, 6),
            number(0.85 * coupling, 3)
        ),
        ring(0.5),
        goal,
        ring(coupling),
    )
}

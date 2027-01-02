//! Frame builder's practice problems, as `course/frame_builder_trials.py`'s `PROBLEMS`: each question's numbers
//! printed round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/frame_problems.json`, made from the Python's draws. A problem's title, hint and figure are the
//! export's (`native/data/frame_page.json`).

use crate::frame::{
    COLUMN, Element, FLOOR, Frame, Kind, Node, SQUARE_50, STEEL, Section, Support, TWO_PI, Theory, assemble,
    cantilever, modes, portal, simply_supported, storeys, warren,
};
use crate::frame_response::{formulations, rayleigh};
use crate::frame_views::{FrameState, Matrix, TAB_ASSEMBLY, TAB_FORMULATIONS};
use crate::practice::{Draw, Problem, Question, Requirement, at_least, kept, number, pick, rounded};
use crate::text;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<FrameState>; 12] = [
    Problem {
        key: "bar-entry",
        make: bar_entry,
    },
    Problem {
        key: "one-element",
        make: one_element,
    },
    Problem {
        key: "truss-dofs",
        make: truss_dofs,
    },
    Problem {
        key: "tip-mass",
        make: tip_mass,
    },
    Problem {
        key: "square",
        make: square_problem,
    },
    Problem {
        key: "lumped",
        make: lumped,
    },
    Problem {
        key: "pinned-bases",
        make: pinned_bases,
    },
    Problem {
        key: "timoshenko",
        make: timoshenko,
    },
    Problem {
        key: "brace-spec",
        make: brace_spec,
    },
    Problem {
        key: "rayleigh",
        make: rayleigh_problem,
    },
    Problem {
        key: "step",
        make: step,
    },
    Problem {
        key: "damper-spec",
        make: damper_spec,
    },
];

fn n3(x: f64) -> String {
    number(x, 3)
}

fn sig(x: f64) -> String {
    text::number(x, 6)
}

fn strings(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

/// The Things to try's square of bars, its bottom corners pinned (`SQUARE`).
pub fn square() -> Frame {
    let nodes = vec![
        Node::new(0.0, 0.0, Support::Pinned),
        Node::new(1.0, 0.0, Support::Pinned),
        Node::new(1.0, 1.0, Support::Free),
        Node::new(0.0, 1.0, Support::Free),
    ];
    let elements = [(0, 1), (1, 2), (2, 3), (3, 0)]
        .into_iter()
        .map(|(i, j)| Element::new(Kind::Bar, i, Some(j)))
        .collect();
    Frame::new(nodes, elements)
}

/// A deep section, its depth a fifth of a 1 m beam (`DEEP`).
pub const DEEP: Section = Section::rect(0.2, 0.05);

fn of(frame: Frame) -> FrameState {
    FrameState {
        frame,
        ..FrameState::default()
    }
}

fn first_hz(frame: &Frame) -> f64 {
    modes(frame, None)
        .ok()
        .and_then(|m| m.hz.first().copied())
        .unwrap_or(0.0)
}

/// Whether `t` keeps `start`'s nodes and supports as its first ones.
fn same_nodes(t: &Frame, start: &Frame) -> Requirement {
    let same = t.nodes.get(..start.nodes.len()) == Some(&start.nodes[..]);
    Requirement {
        wanted: "The nodes and their supports kept".into(),
        now: if same { "kept" } else { "changed" }.into(),
        met: same,
        given: false,
    }
}

fn bar_entry(rng: &mut dyn Draw) -> Question<FrameState> {
    let area = pick(rng, &[100.0, 200.0, 500.0]);
    let length = pick(rng, &[0.5, 1.0, 2.0]);
    let angle = pick(rng, &[30.0, 45.0, 60.0]);
    let a = angle.to_radians();
    let side = area.sqrt() / 1000.0;
    let frame = Frame::new(
        vec![
            Node::new(0.0, 0.0, Support::Pinned),
            Node::new(length * a.cos(), length * a.sin(), Support::Free),
        ],
        vec![Element::member(Kind::Bar, 0, 1, Section::rect(side, side))],
    );
    let part = &assemble(&frame).locals[0];
    let k = part.stiffness().at(2, 2) / 1e6; // u2's diagonal
    Question::number(
        format!(
            "A steel bar (E = 210 GPa) of section {} mm² and length {} m runs from node 1 up at {}° to x. What does it \
             add to K at row and column u<sub>2</sub>, in MN/m?",
            sig(area),
            sig(length),
            sig(angle)
        ),
        k,
        format!(
            "Its own k' is (EA/L)[[1, −1], [−1, 1]] on the stretch, EA/L = {} MN/m, and T takes u<sub>2</sub> into it \
             as cos γ. So Tᵀk′T has (EA/L) cos²γ there: {} MN/m.",
            n3(210e9 * area * 1e-6 / length / 1e6),
            n3(k)
        ),
        "MN/m",
    )
    .setup(FrameState {
        picked: Some(0),
        tab: TAB_ASSEMBLY,
        ..of(frame)
    })
}

fn truss_dofs(rng: &mut dyn Draw) -> Question<FrameState> {
    let bays = pick(rng, &[2.0, 3.0, 4.0, 5.0, 6.0]) as usize;
    let frame = warren(bays, 1.0, 0.8, SQUARE_50);
    let free = assemble(&frame).free().iter().filter(|f| **f).count();
    let joints = frame.nodes.len();
    Question::number(
        format!(
            "A Warren truss of {bays} bays (bars only: {} joints along the bottom, {bays} along the top) is pinned at \
             one end and on a roller at the other. How many free DOFs has it?",
            bays + 1
        ),
        free as f64,
        format!(
            "Each of the {joints} joints has u, v and θ, but bars don't turn the joints: the {joints} θ's are unused. \
             The pin holds two DOFs and the roller one: 2 × {joints} − 3 = {free}."
        ),
        "",
    )
    .setup(FrameState { grid: 0.1, ..of(frame) })
}

fn tip_mass(rng: &mut dyn Draw) -> Question<FrameState> {
    let side = pick(rng, &[10.0, 15.0, 20.0]);
    let length = pick(rng, &[0.5, 0.8, 1.0]);
    let mass = pick(rng, &[5.0, 10.0, 20.0]);
    let inertia = (side / 1000.0).powi(4) / 12.0;
    let k = 3.0 * 210e9 * inertia / length.powi(3);
    let f = (k / mass).sqrt() / TWO_PI;
    let sec = Section::rect(side / 1000.0, side / 1000.0);
    let beam = cantilever(length, 4, sec, STEEL);
    let tip = beam.nodes.len() - 1;
    let frame = beam.with_element(Element::mass(tip, mass));
    Question::number(
        format!(
            "A steel cantilever (E = 210 GPa), {} × {} mm and {} m long, carries a {} kg mass at its tip, much \
             heavier than the beam. About what frequency does it bounce at, the beam's own mass left out?",
            sig(side),
            sig(side),
            sig(length),
            sig(mass)
        ),
        f,
        format!(
            "The tip's stiffness is 3EI/L³, I = s⁴/12 = {} mm⁴: k = {} N/m, and f = √(k/m)/2π = {} Hz. (The page's \
             model counts the beam's mass too, so it comes out a little lower.)",
            n3(inertia * 1e12),
            n3(k),
            n3(f)
        ),
        "Hz",
    )
    .setup(FrameState { grid: 0.1, ..of(frame) })
}

fn square_problem(_rng: &mut dyn Draw) -> Question<FrameState> {
    Question::choice(
        "Four bars make a square, its bottom two corners pinned, and a fifth runs across it from one pinned corner to \
         the opposite top one. How many of its modes are at 0 Hz?"
            .into(),
        0,
        "None: the fold into a parallelogram would stretch the diagonal, so four working bars (the two sides, the top \
         and the diagonal) hold the top joints' four DOFs; its first mode is at 277 Hz. Maxwell's count has one to \
         spare (8 against 5 + 4): the bottom bar between two pins still does nothing."
            .into(),
        &strings(&["None", "One", "Two", "Four"]),
        &[
            "",
            "That's the square without its diagonal, folding into a parallelogram; with it, the fold would stretch the \
             diagonal, so it's held.",
            "Four working bars, the two sides, the top and the diagonal, hold the top joints' four DOFs: none is left \
             free.",
            "Four is the top joints with no bars at all; each working bar holds one of their DOFs, and there are four.",
        ],
    )
    .predict(of(square().with_element(Element::new(Kind::Bar, 0, Some(2)))))
}

fn lumped(_rng: &mut dyn Draw) -> Question<FrameState> {
    let frame = Frame {
        lumped: true,
        ..cantilever(1.0, 4, SQUARE_50, STEEL)
    };
    Question::choice(
        "A beam model's mass is switched from consistent to lumped (half each element's at each end). What happens \
         to its frequencies?"
            .into(),
        0,
        "They fall: the consistent mass makes the mesh a Rayleigh–Ritz model, whose frequencies are upper bounds; \
         lumped puts the mass at the nodes, where it moves most, and the turns get none. For a cantilever in four \
         beams: 41.78 → 40.61 Hz, 262.1 → 238.7, 738.7 → 632.1."
            .into(),
        &strings(&[
            "They fall",
            "They rise",
            "They don't change",
            "Only the axial modes change",
        ]),
        &[
            "",
            "Consistent masses make the mesh a Rayleigh–Ritz model, whose frequencies are upper bounds; lumped masses \
             at the nodes come out below them.",
            "The mass matrix sets the frequencies as much as the stiffness does: lumping it moves them, by several \
             percent at the higher modes.",
            "The bending modes change most: lumping gives the sections' turning no inertia and puts each element's \
             mass at its ends.",
        ],
    )
    .predict(FrameState {
        matrix: Matrix::M,
        grid: 0.125,
        ..of(frame)
    })
}

fn pinned_bases(_rng: &mut dyn Draw) -> Question<FrameState> {
    Question::choice(
        "A portal frame's two column bases are clamped. They're changed to pins. What happens to its sway mode?".into(),
        0,
        "Its frequency drops to about half (14.90 → 6.78 Hz for the Things to try one): pinned at the foot, each \
         column bends in single curvature, like a cantilever held by the girder at the top, instead of double. A \
         cantilever's tip is 4 times as soft as a column clamped at both ends, so f falls by about √4 = 2."
            .into(),
        &strings(&[
            "It falls to about half",
            "It rises",
            "It hardly changes",
            "It falls to 0 Hz: a mechanism",
        ]),
        &[
            "",
            "Pins free the columns' feet to turn, which can only make the frame softer.",
            "Pinned at the foot, each column bends in single curvature, like a cantilever, instead of double: 4 times \
             as soft, half the frequency.",
            "The girder still holds the columns' tops, so the frame still resists sway: softer, not a mechanism.",
        ],
    )
    .predict(of(portal(2.0, 1.5, 4, SQUARE_50, SQUARE_50, Support::Pinned)))
}

fn timoshenko(_rng: &mut dyn Draw) -> Question<FrameState> {
    let frame = Frame {
        theory: Theory::Timoshenko,
        ..simply_supported(1.0, 8, DEEP, STEEL)
    };
    Question::choice(
        "A deep beam (its length 5 times its depth) is switched from Euler–Bernoulli to Timoshenko beams. What \
         happens to its bending frequencies?"
            .into(),
        0,
        "They fall, the higher modes most: shear adds to the bending's deflection, and the sections' turning adds \
         inertia, both more as the half waves shorten toward the depth (−6 %, −18 % and −29 % for the first three \
         here)."
            .into(),
        &strings(&[
            "They fall, the higher modes most",
            "They fall, all by the same fraction",
            "They rise, the higher modes most",
            "They don't change",
        ]),
        &[
            "",
            "Shear and rotary inertia matter more as the half waves shorten toward the depth, so the higher modes \
             fall most.",
            "Shear flexibility and rotary inertia both lower a frequency, and Timoshenko's beam adds both.",
            "At five depths long, shear and the sections' turning matter: −6 % for mode 1, more above.",
        ],
    )
    .predict(FrameState {
        grid: 0.125,
        ..of(frame)
    })
}

fn one_element(_rng: &mut dyn Draw) -> Question<FrameState> {
    Question::choice(
        "A cantilever is modeled as one beam element. Its first mode comes out 0.5 % above Euler's exact value. \
         About how far off is its second?"
            .into(),
        0,
        "About 58 % high (413.6 Hz against 261.8 for a 1 m, 50 × 50 mm steel beam): one element's two cubics can't \
         bend into the second mode's shape, with its node along the beam. Divide the beam (Into, on the left) and \
         the frequencies come down onto Euler's, from above: a consistent-mass mesh is a Rayleigh–Ritz model."
            .into(),
        &strings(&[
            "About 58 % high",
            "About 0.5 % high, like the first",
            "A little low",
            "About 5 % high",
        ]),
        &[
            "",
            "The first mode's shape is close to a cubic, so one element gets it; the second has a node along the \
             beam, which one element's cubics can't make.",
            "A consistent-mass mesh is a Rayleigh–Ritz model: its frequencies can only be too high.",
            "Far worse than that: the second mode's shape is beyond one element's cubics, so it comes out 58 % high.",
        ],
    )
    .predict(FrameState {
        picked: Some(0),
        ..of(cantilever(1.0, 1, SQUARE_50, STEEL))
    })
}

fn brace_spec(rng: &mut dyn Draw) -> Question<FrameState> {
    let span = pick(rng, &[2.0, 3.0]);
    let height = pick(rng, &[1.5, 2.0]);
    let start = portal(span, height, 2, SQUARE_50, SQUARE_50, Support::Pinned);
    let f0 = first_hz(&start);
    let target = 3.0 * rounded(f0, 3);
    let kept_start = start.clone();
    let goal = Box::new(move |t: &FrameState| -> Vec<Requirement> {
        vec![
            same_nodes(&t.frame, &kept_start),
            at_least("The first frequency", first_hz(&t.frame), target, "Hz"),
        ]
    });
    let braced = start.with_element(Element::new(Kind::Bar, 0, Some(4))); // a base to the far top corner
    Question::spec(
        format!(
            "This portal frame ({} m wide, {} m high, 50 × 50 mm steel) stands on pins and sways at {} Hz. Without \
             moving its nodes or changing its supports, raise its first frequency to at least {} Hz.",
            sig(span),
            sig(height),
            n3(f0),
            n3(target)
        ),
        format!(
            "Brace it: a bar across the diagonal (the Bar tool, from a base to the opposite top corner) stops the \
             sway, which only bent the columns, by stretching instead. The first mode is then the girder's bending, \
             {} Hz. Thicker columns would do it too, but slowly: f grows only as the depth to the 1.5.",
            n3(first_hz(&braced))
        ),
        of(start),
        goal,
        of(braced),
    )
}

fn rayleigh_problem(rng: &mut dyn Draw) -> Question<FrameState> {
    let f1 = pick(rng, &[2.0, 5.0, 10.0, 20.0]);
    let f2 = f1 * pick(rng, &[2.5, 3.0, 4.0]);
    let f3 = f2 * pick(rng, &[3.0, 5.0, 10.0]);
    let zeta = pick(rng, &[0.01, 0.02, 0.05]);
    let (alpha, beta) = rayleigh(zeta, &[f1, f2]);
    let w3 = TWO_PI * f3;
    let z3 = 0.5 * (alpha / w3 + beta * w3);
    Question::number(
        format!(
            "A frame's Rayleigh damping C = αM + βK is set to ζ = {} % at its first two modes, {} and {} Hz. What is \
             ζ at a mode at {} Hz, in %?",
            sig(100.0 * zeta),
            sig(f1),
            sig(f2),
            sig(f3)
        ),
        100.0 * z3,
        format!(
            "ζ = (α/ω + βω)/2, and α = 2ζω₁ω₂/(ω₁ + ω₂) = {} 1/s, β = 2ζ/(ω₁ + ω₂) = {} s meet it at both. At ω = 2π \
             × {}: ζ = {} %. Above mode 2 the βω term grows without end: Rayleigh damping kills high modes.",
            n3(alpha),
            n3(beta),
            sig(f3),
            n3(100.0 * z3)
        ),
        "%",
    )
}

fn step(rng: &mut dyn Draw) -> Question<FrameState> {
    let force = pick(rng, &[200.0, 500.0, 1000.0]);
    let length = pick(rng, &[0.5, 0.8, 1.0]);
    let side = pick(rng, &[30.0, 40.0, 50.0]);
    let inertia = (side / 1000.0).powi(4) / 12.0;
    let stat = force * length.powi(3) / (3.0 * 210e9 * inertia);
    let sec = Section::rect(side / 1000.0, side / 1000.0);
    let frame = cantilever(length, 4, sec, STEEL);
    Question::number(
        format!(
            "An undamped steel cantilever (E = 210 GPa), {} × {} mm and {} m long, has a {} N force put on its tip at \
             once, and left there. How far does the tip go at most, in mm?",
            sig(side),
            sig(side),
            sig(length),
            sig(force)
        ),
        2000.0 * stat,
        format!(
            "Twice the static deflection FL³/3EI = {} mm (I = s⁴/12 = {} mm⁴): {} mm. A suddenly applied load does as \
             much work on the way as the spring stores when it stops, F x = ½ k x², so x = 2F/k; the frame's other \
             modes change it by a fraction of a percent.",
            n3(1000.0 * stat),
            n3(inertia * 1e12),
            n3(2000.0 * stat)
        ),
        "mm",
    )
    .setup(FrameState {
        grid: 0.125,
        ..of(frame)
    })
}

/// The two-story frame of the page's Things to try (`storeys()`).
pub fn two_storeys() -> Frame {
    storeys(2, 1.5, 1.0, COLUMN, FLOOR, 100.0, 2)
}

fn damper_spec(rng: &mut dyn Draw) -> Question<FrameState> {
    let target = pick(rng, &[8.0, 10.0, 12.0]);
    let start = two_storeys();
    let kept_start = start.clone();
    let goal = Box::new(move |t: &FrameState| -> Vec<Requirement> {
        let forms = formulations(&t.frame, None, None).ok();
        let first = forms.as_ref().and_then(|f| f.modes.first());
        let zeta = first
            .filter(|m| m.pole.is_some())
            .map_or(0.0, |m| 100.0 * m.zeta_exact());
        let zeta = if zeta.abs() < 1e-6 { 0.0 } else { zeta }; // an undamped mode's is round-off
        let mpc = first.and_then(|m| m.measures.as_ref()).map_or(0.0, |m| m.mpc);
        vec![
            same_nodes(&t.frame, &kept_start),
            kept("Rayleigh damping ζ", 100.0 * t.frame.zeta, 0.0, "%"),
            at_least("Mode 1's ζ (the state space's)", zeta, target, "%"),
            at_least("Mode 1's MPC", mpc, 0.95, ""),
        ]
    });
    let damped = start.with_element(Element {
        value: 1000.0,
        anchor: Some((-0.5, 2.0)),
        ..Element::new(Kind::Damper, 6, None)
    });
    let zeta = formulations(&damped, None, None)
        .map(|f| 100.0 * f.modes[0].zeta_exact())
        .unwrap_or(f64::NAN);
    Question::spec(
        format!(
            "Damp this two-story frame's first mode to ζ ≥ {} % with dampers (Rayleigh damping left at 0), without \
             moving its nodes, and keep the mode nearly real: MPC ≥ 0.95.",
            sig(target)
        ),
        format!(
            "Put a damper where the mode moves most: the top floor sways furthest in mode 1, so 1000 N·s/m from it to \
             the ground gives ζ = {} % with MPC 0.992. On the first floor it takes twice that, and the mode goes more \
             complex (2000 N·s/m: 9.61 %, MPC 0.969).",
            n3(zeta)
        ),
        FrameState {
            tab: TAB_FORMULATIONS,
            ..of(start)
        },
        goal,
        FrameState {
            tab: TAB_FORMULATIONS,
            ..of(damped)
        },
    )
}

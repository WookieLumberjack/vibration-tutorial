//! Continuous systems' practice problems, as `course/continuum_trials.py`'s `PROBLEMS`: each question's numbers
//! printed round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/continuum_problems.json`, made from the Python's draws. A problem's title, hint and figure are the
//! export's (`native/data/continuum_page.json`).

use std::f64::consts::PI;

use crate::beams_plates::{Beam, Material, Plate, Theory, beam_frequencies, rect_modes};
use crate::continuum::{Continuum, End, FeModel, Kind, Scheme, errors, flexible_hz};
use crate::continuum_views::{ContinuumState, Masses, Medium, Start, TAB_DENSITY, TAB_ERRORS};
use crate::practice::{Draw, Problem, Question, Requirement, at_least, at_most, kept, number, pick, rounded};
use crate::text;

const TWO_PI: f64 = 2.0 * PI;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<ContinuumState>; 20] = [
    Problem {
        key: "string-fundamental",
        make: string_fundamental,
    },
    Problem {
        key: "bar-fundamental",
        make: bar_fundamental,
    },
    Problem {
        key: "cantilever-second",
        make: cantilever_second,
    },
    Problem {
        key: "lumped-mode",
        make: lumped_mode,
    },
    Problem {
        key: "cut-off",
        make: cut_off,
    },
    Problem {
        key: "diatomic-gap",
        make: diatomic_gap,
    },
    Problem {
        key: "matched-dashpot",
        make: matched_dashpot,
    },
    Problem {
        key: "consistent-side",
        make: consistent_side,
    },
    Problem {
        key: "halved-elements",
        make: halved_elements,
    },
    Problem {
        key: "beam-overtones",
        make: beam_overtones,
    },
    Problem {
        key: "mesh-spec",
        make: mesh_spec,
    },
    Problem {
        key: "euler-beam",
        make: euler_beam,
    },
    Problem {
        key: "timoshenko-drop",
        make: timoshenko_drop,
    },
    Problem {
        key: "euler-side",
        make: euler_side,
    },
    Problem {
        key: "plate-mode",
        make: plate_mode,
    },
    Problem {
        key: "nodal-lines",
        make: nodal_lines,
    },
    Problem {
        key: "thicker-plate",
        make: thicker_plate,
    },
    Problem {
        key: "modal-density",
        make: modal_density,
    },
    Problem {
        key: "density-trend",
        make: density_trend,
    },
    Problem {
        key: "plate-spec",
        make: plate_spec,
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

fn steel() -> Material {
    Material::default()
}

fn string(length: f64, tension: f64, line_density: f64) -> Continuum {
    Continuum {
        tension,
        line_density,
        ..Continuum::new(Kind::String, length, End::Fixed, End::Fixed)
    }
}

fn unit_string() -> Continuum {
    string(1.0, 100.0, 0.01)
}

fn steel_bar(length: f64) -> Continuum {
    Continuum {
        modulus: 210e9,
        density: 7850.0,
        width: 0.02,
        depth: 0.02,
        ..Continuum::new(Kind::Bar, length, End::Fixed, End::Free)
    }
}

/// A 1D medium's state (a problem's setup, `_of`).
fn of(c: &Continuum, elements: usize) -> ContinuumState {
    ContinuumState {
        medium: match c.kind {
            Kind::String => Medium::String,
            Kind::Bar => Medium::Bar,
            Kind::Beam => Medium::Beam,
        },
        length: c.length,
        left: c.left,
        right: c.right,
        tension: c.tension,
        line_density: c.line_density,
        modulus: c.modulus,
        density: c.density,
        width: c.width,
        depth: c.depth,
        elements,
        ..ContinuumState::default()
    }
}

/// The trials' deep beam (`DEEP_BEAM`).
fn deep_beam() -> ContinuumState {
    ContinuumState {
        medium: Medium::Beam,
        length: 1.0,
        left: End::Pinned,
        right: End::Pinned,
        width: 0.05,
        depth: 0.1,
        elements: 20,
        ..ContinuumState::default()
    }
}

/// A rectangular plate's state (`_plate`).
fn plate_state(a: f64, b: f64, h_mm: f64) -> ContinuumState {
    ContinuumState {
        medium: Medium::Rect,
        length: a,
        side: b,
        thickness: h_mm / 1000.0,
        ..ContinuumState::default()
    }
}

fn rect_plate(rng: &mut dyn Draw) -> (f64, f64, f64) {
    let a = pick(rng, &[0.4, 0.5, 0.6, 1.0]);
    let b = pick(rng, &[0.3, 0.4, 0.5]);
    let h = pick(rng, &[1.0, 2.0, 3.0, 5.0]);
    (a, b, h)
}

fn steel_plate(a: f64, b: f64, h_mm: f64) -> Plate {
    Plate {
        a,
        b,
        thickness: h_mm / 1000.0,
        material: steel(),
        circular: false,
    }
}

fn string_fundamental(rng: &mut dyn Draw) -> Question<ContinuumState> {
    let length = pick(rng, &[0.33, 0.5, 0.65, 1.0]);
    let tension = pick(rng, &[50.0, 70.0, 100.0, 150.0]);
    let mu = pick(rng, &[1.0, 2.0, 5.0, 10.0]); // g/m
    let c = string(length, tension, mu / 1e3);
    let f = c.exact_hz(1)[0];
    Question::number(
        format!(
            "A string {} m long, fixed at both ends, under {} N, weighing {} g/m. What is its fundamental frequency?",
            sig(length),
            sig(tension),
            sig(mu)
        ),
        f,
        format!(
            "c = √(T/μ) = √({}/{}) = {} m/s, and half a wavelength fits: f<sub>1</sub> = c/2L = {} Hz, the overtones \
             whole multiples.",
            sig(tension),
            n3(mu / 1e3),
            n3(c.speed()),
            n3(f)
        ),
        "Hz",
    )
    .setup(of(&c, 12))
}

fn bar_fundamental(rng: &mut dyn Draw) -> Question<ContinuumState> {
    let length = pick(rng, &[0.5, 1.0, 2.0, 3.0]);
    let c = steel_bar(length);
    let f = c.exact_hz(1)[0];
    Question::number(
        format!(
            "A steel bar (E = 210 GPa, ρ = 7850 kg/m³) {} m long is fixed at one end and free at the other. What is \
             its first axial natural frequency?",
            sig(length)
        ),
        f,
        format!(
            "c = √(E/ρ) = {} m/s; fixed–free, a quarter wavelength fits: f<sub>1</sub> = c/4L = {} Hz (then 3, 5, 7 \
             times it).",
            n3(c.speed()),
            n3(f)
        ),
        "Hz",
    )
    .setup(of(&c, 10))
}

fn cantilever_second(rng: &mut dyn Draw) -> Question<ContinuumState> {
    let f1 = pick(rng, &[5.0, 10.0, 12.0, 20.0, 50.0]);
    let beam = Continuum::new(Kind::Beam, 1.0, End::Clamped, End::Free);
    let ratio = beam.exact_hz(2)[1] / beam.exact_hz(1)[0];
    Question::number(
        format!(
            "A cantilever's first bending mode is at {} Hz. Where is its second?",
            sig(f1)
        ),
        f1 * ratio,
        format!(
            "cos βL cosh βL = −1 gives β<sub>1</sub>L = 1.875 and β<sub>2</sub>L = 4.694, and ω ∝ β²: f<sub>2</sub> = \
             (4.694/1.875)² f<sub>1</sub> = {} × {} = {} Hz. A beam's overtones are no multiples.",
            n3(ratio),
            sig(f1),
            n3(f1 * ratio)
        ),
        "Hz",
    )
    .setup(ContinuumState {
        mode: 2,
        tab: TAB_ERRORS,
        ..of(&beam, 8)
    })
}

fn lumped_mode(rng: &mut dyn Draw) -> Question<ContinuumState> {
    let n_el = pick(rng, &[4.0, 6.0, 8.0, 12.0]) as usize;
    let n = pick(rng, &[1.0, 2.0, 3.0]) as usize;
    let c = unit_string();
    let f = flexible_hz(&FeModel::new(c, n_el, Scheme::Lumped))[n - 1];
    let exact = c.exact_hz(n)[n - 1];
    Question::number(
        format!(
            "A string fixed at both ends (c = 100 m/s, 1 m long) is modeled as {n_el} lumped elements (beads on \
             springs). Where does the model put mode {n}?"
        ),
        f,
        format!(
            "The mesh's modes sit on its dispersion curve at the exact κ<sub>n</sub> = nπ/L: ω = (2c/Δx) sin(κΔx/2) \
             with Δx = {} m, so f = (c/πΔx) sin(nπ/2N) = {} Hz, below the exact {} Hz by {} %.",
            n3(1.0 / n_el as f64),
            n3(f),
            n3(exact),
            n3(100.0 * (1.0 - f / exact))
        ),
        "Hz",
    )
    .tolerance(0.005)
    .setup(ContinuumState {
        mode: n,
        tab: TAB_ERRORS,
        ..of(&c, n_el)
    })
}

fn cut_off(rng: &mut dyn Draw) -> Question<ContinuumState> {
    let n_el = pick(rng, &[5.0, 10.0, 20.0, 50.0]) as usize;
    let speed = pick(rng, &[100.0, 200.0, 343.0]);
    let h = 1.0 / n_el as f64;
    let f = speed / (PI * h);
    Question::number(
        format!(
            "A 1 m string with a wave speed of {} m/s is cut into {n_el} lumped elements. What is the highest \
             frequency a wave on the endless chain of such elements can have (its cut-off)?",
            sig(speed)
        ),
        f,
        format!(
            "ω = (2c/Δx) sin(κΔx/2) tops out at κΔx = π: ω = 2c/Δx, f = c/πΔx = {}/(π × {}) = {} Hz. Nothing faster \
             travels on the mesh.",
            sig(speed),
            n3(h),
            n3(f)
        ),
        "Hz",
    )
    .setup(ContinuumState {
        theory: true,
        ..of(&unit_string(), n_el)
    })
}

fn matched_dashpot(rng: &mut dyn Draw) -> Question<ContinuumState> {
    let tension = pick(rng, &[50.0, 100.0, 200.0]);
    let mu = pick(rng, &[1.0, 5.0, 10.0]);
    let z = (tension * mu / 1e3).sqrt();
    Question::number(
        format!(
            "A string under {} N weighing {} g/m ends on a dashpot. What dashpot coefficient lets a wave arrive \
             without reflecting at all?",
            sig(tension),
            sig(mu)
        ),
        z,
        format!(
            "An end reflects (Z − c<sub>d</sub>)/(Z + c<sub>d</sub>) of a wave, so none when c<sub>d</sub> = Z, the \
             string's impedance √(Tμ) = √({} × {}) = {} N·s/m: it takes the wave as an endless string would.",
            sig(tension),
            n3(mu / 1e3),
            n3(z)
        ),
        "N·s/m",
    )
}

fn consistent_side(_rng: &mut dyn Draw) -> Question<ContinuumState> {
    Question::choice(
        "A bar is meshed with consistent masses (the finite element method's). Where do its frequencies lie?".into(),
        0,
        "Above the exact ones, every one: the consistent mesh is a Rayleigh–Ritz model, and Rayleigh–Ritz frequencies \
         are upper bounds. (Lumped masses come out below.)"
            .into(),
        &strings(&["Above the exact ones", "Below the exact ones", "Some above, some below"]),
        &[
            "",
            "That's the lumped mesh. Consistent masses make the mesh a Rayleigh–Ritz model, whose frequencies are \
             upper bounds.",
            "A Rayleigh–Ritz model's frequencies are each above the exact one they stand for, every one.",
        ],
    )
    .predict(ContinuumState {
        masses: Masses::Consistent,
        tab: TAB_ERRORS,
        ..of(&steel_bar(1.0), 10)
    })
}

fn halved_elements(_rng: &mut dyn Draw) -> Question<ContinuumState> {
    Question::choice(
        "A string's lumped mesh is refined to elements half as long. What happens to its low modes' frequency errors?"
            .into(),
        0,
        "They fall to a quarter: the lumped error is −(κΔx)²/24 for long waves, second order in Δx. (The mixed mass's \
         falls 16 times.)"
            .into(),
        &strings(&["They fall to a quarter", "They halve", "They fall 16 times"]),
        &[
            "",
            "The lumped mesh's error is second order in the element's length, (κΔx)²/24: half the length, a quarter of \
             the error.",
            "That's the mixed mass, whose error is fourth order. The lumped mesh's is second order: a quarter.",
        ],
    )
    .predict(ContinuumState {
        tab: TAB_ERRORS,
        ..of(&unit_string(), 24)
    })
}

fn beam_overtones(_rng: &mut dyn Draw) -> Question<ContinuumState> {
    Question::choice(
        "A guitar string's overtones are whole multiples of its fundamental. Are a cantilever beam's?".into(),
        0,
        "No: 1 : 6.27 : 17.5. Bending waves are dispersive, ω = κ²√(EI/ρA), and the clamped and free ends give a \
         transcendental equation for κ, not a whole number of half wavelengths."
            .into(),
        &strings(&["No: 1 : 6.27 : 17.5", "Yes: 1 : 2 : 3", "Yes, the odd ones: 1 : 3 : 5"]),
        &[
            "",
            "That's a string's: its waves travel at one speed whatever their length. Bending waves are dispersive, ω = \
             κ²√(EI/ρA), so a beam's overtones spread far wider and aren't whole multiples.",
            "Odd multiples are a string or bar fixed at one end and free at the other. Bending waves are dispersive, ω \
             = κ²√(EI/ρA), and a beam's overtones spread far wider.",
        ],
    )
    .predict(ContinuumState {
        start: Start::Pluck,
        start_at: 1.0,
        ..of(&Continuum::new(Kind::Beam, 1.0, End::Clamped, End::Free), 8)
    })
}

fn lumped_error(c: Continuum, elements: usize, n: usize) -> Option<f64> {
    let found = errors(&FeModel::new(c, elements, Scheme::Lumped)).1;
    (found.len() >= n).then(|| found[n - 1].abs() * 100.0)
}

fn mesh_spec(rng: &mut dyn Draw) -> Question<ContinuumState> {
    let n = pick(rng, &[2.0, 3.0, 5.0]) as usize;
    let most = pick(rng, &[0.5, 1.0, 2.0]);
    let c = unit_string();
    let fewest = (n + 1..201)
        .find(|elements| lumped_error(c, *elements, n).is_some_and(|e| e <= most))
        .expect("a mesh fine enough");
    let goal = Box::new(move |t: &ContinuumState| -> Vec<Requirement> {
        let is_string = t.medium == Medium::String && t.left == End::Fixed && t.right == End::Fixed && !t.matched;
        let m = string(t.length, t.tension, t.line_density);
        let err = lumped_error(m, t.elements, n).unwrap_or(100.0);
        vec![
            Requirement {
                wanted: "A string fixed at both ends".into(),
                now: format!("{}, {}–{}", t.medium.name(), t.left.name(), t.right.name()),
                met: is_string,
                given: false,
            },
            at_most(&format!("The lumped mesh's error in mode {n}"), err, most, "%"),
            at_most("Elements", t.elements as f64, fewest as f64, ""),
        ]
    });
    let state = |elements: usize| ContinuumState {
        mode: n,
        tab: TAB_ERRORS,
        ..of(&c, elements)
    };
    Question::spec(
        format!(
            "Mesh a string fixed at both ends with lumped masses: the fewest elements that get mode {n} within {} %.",
            sig(most)
        ),
        format!(
            "The lumped error is about −(κΔx)²/24 with κ = nπ/L and Δx = L/N: (nπ/N)²/24 ≤ {} needs N ≥ nπ/√(24 × {}) \
             ≈ {}, so {fewest} elements (the Mesh error tab plots the errors).",
            sig(most / 100.0),
            sig(most / 100.0),
            n3(n as f64 * PI / (24.0 * most / 100.0).sqrt())
        ),
        state(n + 1),
        goal,
        state(fewest),
    )
}

fn plate_mode(rng: &mut dyn Draw) -> Question<ContinuumState> {
    let (a, b, h) = rect_plate(rng);
    let m = pick(rng, &[1.0, 2.0, 3.0]) as usize;
    let n = pick(rng, &[1.0, 2.0]) as usize;
    let plate = steel_plate(a, b, h);
    let (mf, nf) = (m as f64, n as f64);
    let f = PI * PI * (mf * mf / (a * a) + nf * nf / (b * b)) * plate.scale() / TWO_PI;
    Question::number(
        format!(
            "A steel plate (E = 210 GPa, ν = 0.3, ρ = 7850 kg/m³) {} × {} m, {} mm thick, simply supported. At what \
             frequency is its mode ({m}, {n}), {m} half waves along a and {n} along b?",
            sig(a),
            sig(b),
            sig(h)
        ),
        f,
        format!(
            "D = Eh³/12(1 − ν²) = {} N·m and ρh = {} kg/m², so √(D/ρh) = {} m²/s; ω = π²({m}²/{}² + {n}²/{}²) √(D/ρh) \
             = {} rad/s, f = {} Hz.",
            n3(plate.rigidity()),
            n3(plate.surface_mass()),
            n3(plate.scale()),
            sig(a),
            sig(b),
            n3(TWO_PI * f),
            n3(f)
        ),
        "Hz",
    )
    .setup(ContinuumState {
        shake: true,
        freq_hz: rounded(f, 3),
        ..plate_state(a, b, h)
    })
}

fn modal_density(rng: &mut dyn Draw) -> Question<ContinuumState> {
    let (a, b, h) = rect_plate(rng);
    let plate = steel_plate(a, b, h);
    let density = a * b / 2.0 / plate.scale();
    Question::number(
        format!(
            "A steel plate {} × {} m, {} mm thick. How many modes does it have per hertz, high up?",
            sig(a),
            sig(b),
            sig(h)
        ),
        density,
        format!(
            "N ≈ (S/4π) ω √(ρh/D), so dN/df = (S/2) √(ρh/D) = ({}/2)/{} = {} per Hz, whatever the frequency and the \
             shape.",
            n3(a * b),
            n3(plate.scale()),
            n3(density)
        ),
        "per Hz",
    )
    .setup(ContinuumState {
        tab: TAB_DENSITY,
        ..plate_state(a, b, h)
    })
}

fn euler_beam(rng: &mut dyn Draw) -> Question<ContinuumState> {
    let length = pick(rng, &[1.0, 2.0, 3.0, 5.0]);
    let depth = pick(rng, &[0.02, 0.05, 0.1]);
    let n = pick(rng, &[1.0, 2.0, 3.0]) as usize;
    let beam = Beam::new(length, depth, 0.05, steel());
    let f = beam_frequencies(&beam, n, Theory::Euler)[n - 1];
    let a = (beam.material.e * beam.inertia() / (beam.material.rho * beam.area())).sqrt();
    Question::number(
        format!(
            "A steel beam {} m long and {} mm deep, simply supported. By Euler–Bernoulli, where is its mode {n}?",
            sig(length),
            sig(1000.0 * depth)
        ),
        f,
        format!(
            "ω = (nπ/L)² √(EI/ρA), and I/A = h²/12 for a rectangle: √(EI/ρA) = h √(E/12ρ) = {} m²/s, so f = ({n}π/{})² \
             × that /2π = {} Hz.",
            n3(a),
            sig(length),
            n3(f)
        ),
        "Hz",
    )
    .setup(ContinuumState {
        length,
        depth,
        ..deep_beam()
    })
}

fn timoshenko_drop(rng: &mut dyn Draw) -> Question<ContinuumState> {
    let slender = pick(rng, &[5.0, 10.0, 20.0]);
    let n = pick(rng, &[1.0, 3.0, 5.0]) as usize;
    let beam = Beam::new(1.0, 1.0 / slender, 0.05, steel());
    let euler = beam_frequencies(&beam, n, Theory::Euler)[n - 1];
    let tim = beam_frequencies(&beam, n, Theory::Timoshenko)[n - 1];
    let drop = 100.0 * (1.0 - tim / euler);
    Question::number(
        format!(
            "A steel beam with L/h = {}, simply supported. By how many percent does Timoshenko's theory put mode {n} \
             below Euler–Bernoulli's?",
            sig(slender)
        ),
        drop,
        format!(
            "The wavelength 2L/{n} against the depth sets it: rotary inertia and, more, shear deflection both lower \
             the frequency. Timoshenko's 2 × 2 determinant's lower root gives {} Hz against Euler's {} Hz: {} % lower.",
            n3(tim),
            n3(euler),
            n3(drop)
        ),
        "%",
    )
    .tolerance(0.03)
    .setup(ContinuumState {
        depth: rounded(1.0 / slender, 3),
        thick: true,
        tab: TAB_DENSITY,
        ..deep_beam()
    })
}

fn euler_side(_rng: &mut dyn Draw) -> Question<ContinuumState> {
    Question::choice(
        "For a deep beam, which theory gives the higher bending frequencies, Euler–Bernoulli or Timoshenko?".into(),
        0,
        "Euler–Bernoulli's, always: it leaves out rotary inertia (more mass) and shear deflection (more flexibility), \
         and both lower a frequency."
            .into(),
        &strings(&["Euler–Bernoulli", "Timoshenko", "Either, depending on the mode"]),
        &[
            "",
            "Timoshenko's beam adds rotary inertia and shear flexibility to Euler–Bernoulli's, and both lower the \
             frequencies.",
            "Both of Timoshenko's additions, rotary inertia and shear, lower every mode's frequency; the gap only grows \
             with the mode.",
        ],
    )
    .predict(ContinuumState {
        depth: 0.2,
        thick: true,
        theory: true,
        shake: true,
        freq_hz: 3000.0,
        ..deep_beam()
    })
}

fn nodal_lines(rng: &mut dyn Draw) -> Question<ContinuumState> {
    let m = pick(rng, &[1.0, 2.0, 3.0, 4.0]) as usize;
    let n = pick(rng, &[2.0, 3.0]) as usize;
    let lines = (m - 1) + (n - 1);
    Question::number(
        format!("A simply supported rectangular plate vibrates in its mode ({m}, {n}). How many nodal lines cross it?"),
        lines as f64,
        format!(
            "sin(mπx/a) sin(nπy/b) is zero on m − 1 lines across a and n − 1 across b, the edges aside: {} + {} = \
             {lines}.",
            m - 1,
            n - 1
        ),
        "",
    )
    .tolerance(0.01)
}

fn thicker_plate(_rng: &mut dyn Draw) -> Question<ContinuumState> {
    Question::choice(
        "A plate is made twice as thick, the same material and size. What happens to its natural frequencies?".into(),
        0,
        "They double: D ∝ h³ while ρh ∝ h, so √(D/ρh) ∝ h. (Its modal density halves.)".into(),
        &strings(&[
            "They double",
            "They grow √8 times",
            "They grow 8 times",
            "They stay the same",
        ]),
        &[
            "",
            "The stiffness D grows as h³, but the mass per area ρh grows too, as h: √(D/ρh) grows as h.",
            "D grows 8 times, but the mass per area doubles too, and the frequency goes as the square root of their \
             ratio: √(8/2) = 2.",
            "Stiffness grows faster than mass with thickness: D ∝ h³ against ρh ∝ h.",
        ],
    )
    .predict(ContinuumState {
        tab: TAB_DENSITY,
        ..plate_state(0.6, 0.4, 6.0)
    })
}

fn density_trend(_rng: &mut dyn Draw) -> Question<ContinuumState> {
    Question::choice(
        "Counting a plate's modes in each 100 Hz band, high and higher up. How does the count per band change?".into(),
        0,
        "It stays about the same: a plate's modal density, (S/2)√(ρh/D), doesn't depend on frequency. (A beam's \
         falls as 1/√f; a room's grows as f².)"
            .into(),
        &strings(&["It stays about the same", "It grows", "It falls"]),
        &[
            "",
            "That's a room's (∝ f²). A plate's modal density, (S/2)√(ρh/D), has no f in it.",
            "That's a beam's (∝ 1/√f). A plate's, (S/2)√(ρh/D), doesn't depend on frequency.",
        ],
    )
    .predict(ContinuumState {
        tab: TAB_DENSITY,
        ..plate_state(0.6, 0.4, 3.0)
    })
}

fn plate_spec(rng: &mut dyn Draw) -> Question<ContinuumState> {
    let a = pick(rng, &[0.5, 0.6, 1.0]);
    let b = pick(rng, &[0.4, 0.5]);
    let h = pick(rng, &[2.0, 3.0, 4.0, 5.0]); // mm, the design
    let plate = steel_plate(a, b, h);
    let f11 = rect_modes(&plate, 1)[0].freq_hz;
    let lowest = rounded(f11 / 1.2, 2);
    let heaviest = rounded(1.2 * plate.surface_mass() * a * b, 2);
    let goal = Box::new(move |t: &ContinuumState| -> Vec<Requirement> {
        let p = Plate {
            a: t.length,
            b: t.side,
            thickness: t.thickness,
            material: Material {
                e: t.modulus,
                nu: 0.3,
                rho: t.density,
            },
            circular: false,
        };
        let f = rect_modes(&p, 1)[0].freq_hz;
        let is_steel = (t.modulus - 210e9).abs() <= 1e9 && (t.density - 7850.0).abs() <= 10.0;
        vec![
            Requirement {
                wanted: "A rectangular plate, simply supported".into(),
                now: t.medium.name().into(),
                met: t.medium == Medium::Rect,
                given: false,
            },
            kept("Side a", t.length, a, "m"),
            kept("Side b", t.side, b, "m"),
            Requirement {
                wanted: "Steel".into(),
                now: format!("{} GPa, {} kg/m³", n3(t.modulus / 1e9), number(t.density, 4)),
                met: is_steel,
                given: false,
            },
            at_least("Its first mode", f, lowest, "Hz"),
            at_most("Its mass", p.surface_mass() * a * b, heaviest, "kg"),
        ]
    });
    Question::spec(
        format!(
            "A steel panel {} × {} m, simply supported, must have its first mode at {} Hz or above and weigh no more \
             than {} kg. Choose its thickness.",
            sig(a),
            sig(b),
            number(lowest, 2),
            number(heaviest, 2)
        ),
        format!(
            "f<sub>11</sub> = π²(1/a² + 1/b²)√(D/ρh) grows in proportion to h (D ∝ h³, ρh ∝ h), and so does the mass: \
             a window. {} mm gives {} Hz and {} kg; anything from about {} to {} mm does.",
            sig(h),
            n3(f11),
            n3(plate.surface_mass() * a * b),
            n3(h / 1.2),
            n3(1.2 * h)
        ),
        plate_state(a, b, 1.0),
        goal,
        plate_state(a, b, h),
    )
}

fn diatomic_gap(rng: &mut dyn Draw) -> Question<ContinuumState> {
    let ratio = pick(rng, &[2.0, 3.0, 4.0]);
    let n_el = pick(rng, &[10.0, 20.0]) as usize;
    let c = unit_string();
    let h = 1.0 / n_el as f64;
    let (k, m) = (c.tension / h, c.line_density * h);
    let (m1, m2) = (2.0 * m / (1.0 + ratio), 2.0 * m * ratio / (1.0 + ratio));
    let lo = (2.0 * k / m2).sqrt() / TWO_PI;
    Question::number(
        format!(
            "A string (c = 100 m/s, 1 m, 10 g/m) is modeled as {n_el} beads that alternate light and heavy, the heavy \
             {} times the light, the pairs keeping the string's mass. Where does its stop band start (the lower \
             branch's top)?",
            sig(ratio)
        ),
        lo,
        format!(
            "At the band's edge, κ·2Δx = π, the light beads stand still and the heavy ones swing on their two springs: \
             ω² = 2k<sub>e</sub>/m<sub>2</sub>, k<sub>e</sub> = T/Δx = {} N/m and m<sub>2</sub> = 2μΔx·{}/(1 + {}) = \
             {} g, so f = {} Hz. (The upper branch starts at √(2k<sub>e</sub>/m<sub>1</sub>)/2π = {} Hz.)",
            n3(k),
            sig(ratio),
            sig(ratio),
            n3(m2 * 1e3),
            n3(lo),
            n3((2.0 * k / m1).sqrt() / TWO_PI)
        ),
        "Hz",
    )
    .setup(ContinuumState {
        masses: Masses::Two,
        cell_ratio: ratio,
        theory: true,
        shake: true,
        freq_hz: rounded(lo, 2),
        ..of(&c, n_el)
    })
}

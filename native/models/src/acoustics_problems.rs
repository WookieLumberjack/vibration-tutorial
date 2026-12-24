//! Vibro-acoustics' practice problems, as `course/acoustics_trials.py`'s `PROBLEMS`: each question's numbers printed
//! round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/acoustics_problems.json`, made from the Python's draws. A problem's title and hint are the export's
//! (`native/data/acoustics_page.json`). `core/sea.py`'s `group_speed`, the one it uses, is `group_speed` here.

use std::f64::consts::PI;

use crate::acoustics_trials::{AcousticsState, TAB_SEA, TAB_TRANSMISSION, panel};
use crate::beams_plates::{Plate, TWO_PI};
use crate::live_acoustics::{Kind, material};
use crate::practice::{Draw, Problem, Question, Requirement, at_least, kept, number, pick, rounded};
use crate::radiation::{AIR, FIELD_LIMIT, critical_frequency, low_frequency_efficiency, mass_law, transmission_loss};
use crate::text::number as sig_with;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<AcousticsState>; 12] = [
    Problem {
        key: "critical",
        make: critical,
    },
    Problem {
        key: "mass-law",
        make: mass_law_problem,
    },
    Problem {
        key: "radiated",
        make: radiated,
    },
    Problem {
        key: "corner",
        make: corner,
    },
    Problem {
        key: "leak",
        make: leak,
    },
    Problem {
        key: "thicker-fc",
        make: thicker,
    },
    Problem {
        key: "double-mass",
        make: double_mass,
    },
    Problem {
        key: "even-mode",
        make: even_mode,
    },
    Problem {
        key: "window-spec",
        make: window_spec,
    },
    Problem { key: "clf", make: clf },
    Problem {
        key: "reciprocity",
        make: reciprocity,
    },
    Problem {
        key: "two-plates",
        make: two_plates,
    },
];

const CHOICES: [(&str, &str, &str); 3] = [
    ("steel", "Steel", "E = 210 GPa, ν = 0.3, ρ = 7850 kg/m³"),
    ("aluminum", "Aluminum", "E = 70 GPa, ν = 0.33, ρ = 2700 kg/m³"),
    ("glass", "Glass", "E = 70 GPa, ν = 0.22, ρ = 2500 kg/m³"),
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

/// A state changed by `f` (`AcousticsState("", "", **setup)`).
fn state(f: impl FnOnce(&mut AcousticsState)) -> AcousticsState {
    let mut s = AcousticsState::default();
    f(&mut s);
    s
}

fn plate(a: f64, b: f64, h_mm: f64, name: &str) -> Plate {
    Plate {
        a,
        b,
        thickness: h_mm / 1000.0,
        material: material(name),
        circular: false,
    }
}

/// A bending wave's energy travels at twice its phase speed: c_g = 2√(ω√(D/ρh)) (`core/sea.py`'s `group_speed`).
pub fn group_speed(plate: &Plate, f: f64) -> f64 {
    2.0 * (TWO_PI * f * plate.scale()).sqrt()
}

fn critical(rng: &mut dyn Draw) -> Question<AcousticsState> {
    let (name, key, text) = CHOICES[rng.below(CHOICES.len())];
    let h = pick(rng, &[1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0]);
    let p = plate(0.6, 0.4, h, key);
    let fc = critical_frequency(&p, &AIR);
    Question::number(
        format!(
            "A {name} panel ({text}) {} mm thick, in air (c = 343 m/s). At what frequency do its bending waves travel \
             at the speed of sound?",
            sig(h)
        ),
        fc,
        format!(
            "D = Eh³/12(1 − ν²) = {} N·m and ρh = {} kg/m², so f<sub>c</sub> = (c²/2π)√(ρh/D) = (343²/2π) × {} = {} \
             Hz.",
            n3(p.rigidity()),
            n3(p.surface_mass()),
            n3(1.0 / p.scale()),
            n3(fc)
        ),
        "Hz",
    )
    .setup(state(|t| {
        t.thickness = h;
        t.material = key.into();
    }))
}

fn mass_law_problem(rng: &mut dyn Draw) -> Question<AcousticsState> {
    let h = pick(rng, &[1.0, 2.0, 3.0, 5.0]);
    let f = pick(rng, &[125.0, 250.0, 500.0, 1000.0]);
    let p = plate(0.6, 0.4, h, "Steel");
    let tl = mass_law(&p, f, &AIR);
    let x = TWO_PI * f * p.surface_mass() / (2.0 * AIR.impedance());
    Question::number(
        format!(
            "A steel sheet {} mm thick (ρ = 7850 kg/m³) between two rooms of air (ρc = {} rayl). By the mass law, \
             what is its transmission loss at normal incidence at {} Hz?",
            sig(h),
            n3(AIR.impedance()),
            sig(f)
        ),
        tl,
        format!(
            "m″ = ρh = {} kg/m², ωm″/2ρc = {}, and TL = 10 log(1 + {}²) = {} dB.",
            n3(p.surface_mass()),
            n3(x),
            n3(x),
            n3(tl)
        ),
        "dB",
    )
    .tolerance(0.01)
    .setup(state(|t| {
        t.thickness = h;
        t.kind = Kind::Sound;
        t.freq = f;
        t.tab = TAB_TRANSMISSION;
    }))
}

fn radiated(rng: &mut dyn Draw) -> Question<AcousticsState> {
    let a = pick(rng, &[0.5, 0.6, 1.0]);
    let b = pick(rng, &[0.4, 0.5]);
    let v = pick(rng, &[0.5, 1.0, 2.0, 5.0]); // mm/s rms
    let sigma = pick(rng, &[0.01, 0.05, 0.2, 1.0]);
    let w = AIR.impedance() * a * b * sigma * (v / 1000.0).powi(2);
    Question::number(
        format!(
            "A panel {} × {} m vibrates at {} mm/s rms, averaged over it, with a radiation efficiency of {}. What \
             sound power does it radiate into air (ρc = {} rayl)?",
            sig(a),
            sig(b),
            sig(v),
            sig(sigma),
            n3(AIR.impedance())
        ),
        w * 1e6,
        format!(
            "W = ρc S σ ⟨v²⟩ = {} × {} × {} × ({} × 10⁻³)² = {} W, {} µW.",
            n3(AIR.impedance()),
            n3(a * b),
            sig(sigma),
            sig(v),
            n3(w),
            n3(w * 1e6)
        ),
        "µW",
    )
}

fn corner(rng: &mut dyn Draw) -> Question<AcousticsState> {
    let a = pick(rng, &[0.5, 0.6, 1.0]);
    let b = pick(rng, &[0.4, 0.5]);
    let (m, n) = [(1, 1), (1, 3), (3, 1)][rng.below(3)];
    let f = pick(rng, &[20.0, 30.0, 40.0]);
    let p = plate(a, b, 10.0, "Steel");
    let sigma = low_frequency_efficiency(&p, m, n, f, &AIR);
    let k = TWO_PI * f / AIR.c;
    Question::number(
        format!(
            "A baffled steel panel {} × {} m, 10 mm thick, vibrates in its mode ({m}, {n}) at {} Hz, well below the \
             mode's own resonance. From the low-frequency limit for odd m and n, what is its radiation efficiency, in \
             thousandths (σ × 1000)?",
            sig(a),
            sig(b),
            sig(f)
        ),
        1000.0 * sigma,
        format!(
            "k = ω/c = 2π × {}/343 = {} rad/m, and σ<sub>mn</sub> ≈ 32k²ab/π⁵m²n² = 32 × {} × {}/(π⁵ × {}) = {}, {} \
             thousandths: the panel pumps air like a small piston, and most of it sloshes round its edge.",
            sig(f),
            n3(k),
            n3(k * k),
            n3(a * b),
            m * m * n * n,
            n3(sigma),
            n3(1000.0 * sigma)
        ),
        "× 10⁻³",
    )
}

fn thicker(_rng: &mut dyn Draw) -> Question<AcousticsState> {
    Question::choice(
        "A panel is made twice as thick, the same material. What happens to its critical frequency?".into(),
        1,
        "It halves: f<sub>c</sub> = (c²/2π)√(ρh/D), and √(ρh/D) ∝ √(h/h³) = 1/h. A thicker panel's bending waves \
         travel faster, so they catch up with sound at a lower frequency."
            .into(),
        &strings(&["It doubles", "It halves", "It stays the same", "It falls by √8"]),
        &[
            "f<sub>c</sub> goes as √(ρh/D) ∝ 1/h: a thicker panel's bending waves are faster, and catch sound up at a \
             lower frequency.",
            "",
            "The bending stiffness D grows as h³ against the mass ρh's h, so f<sub>c</sub> ∝ √(ρh/D) ∝ 1/h moves.",
            "D grows 8 times, but the mass per area doubles too: √(ρh/D) falls by √(8/2) = 2.",
        ],
    )
    .predict(state(|t| {
        t.thickness = 6.0;
        t.sweep = true;
    }))
}

fn double_mass(_rng: &mut dyn Draw) -> Question<AcousticsState> {
    Question::choice(
        "Below coincidence, how much does doubling a panel's mass per area add to its transmission loss?".into(),
        0,
        "6 dB: the mass law's TL ≈ 20 log(ωm″/2ρc), and 20 log 2 = 6.0 dB. (Doubling the thickness doubles the mass \
         but also halves f<sub>c</sub>, bringing the dip down.)"
            .into(),
        &strings(&["6 dB", "3 dB", "12 dB", "Nothing: it's set by stiffness"]),
        &[
            "",
            "3 dB is twice the power; the mass law's TL goes as 20 log m″, and 20 log 2 = 6 dB.",
            "12 dB is four times the mass: the mass law gives 20 log 2 = 6 dB for twice.",
            "Below coincidence a panel is mass-controlled: its stiffness matters near f<sub>c</sub> and its first \
             modes, not here.",
        ],
    )
    .predict(state(|t| {
        t.thickness = 6.0;
        t.kind = Kind::Sound;
        t.freq = 1000.0;
        t.tab = TAB_TRANSMISSION;
    }))
}

fn even_mode(_rng: &mut dyn Draw) -> Question<AcousticsState> {
    Question::choice(
        "At a low frequency, which of a baffled panel's modes radiates best: (1, 1), (2, 1) or (2, 2)?".into(),
        0,
        "(1, 1): the whole panel moves in phase, a piston. In (2, 1) the halves push and pull, and their sound cancels \
         to a dipole's; in (2, 2), to a quadrupole's. Each even index costs two more powers of k."
            .into(),
        &strings(&["(1, 1)", "(2, 1)", "(2, 2)", "All the same"]),
        &[
            "",
            "In (2, 1) the halves push and pull, and at a low frequency their sound cancels to a dipole's.",
            "In (2, 2) the four quarters cancel to a quadrupole's, the weakest of the three at a low frequency.",
            "At a low frequency the panel is small against the wavelength, and parts moving in antiphase cancel: the \
             in-phase (1, 1) radiates best.",
        ],
    )
    .predict(state(|t| {
        t.freq = 66.6;
        t.at_x = 0.5;
        t.at_y = 0.5;
    }))
}

fn window_spec(rng: &mut dyn Draw) -> Question<AcousticsState> {
    let f = pick(rng, &[250.0, 500.0]);
    let h = pick(rng, &[5.0, 6.0, 8.0]); // mm: the design
    let p = plate(1.2, 1.0, h, "Glass");
    let tl = transmission_loss(&p, 0.01, f, &AIR, FIELD_LIMIT);
    let fc = critical_frequency(&p, &AIR);
    let need_tl = rounded(tl - 1.5, 2);
    let need_fc = rounded(fc / 1.25, 2);
    let goal = Box::new(move |s: &AcousticsState| {
        let pl = panel(s).plate();
        vec![
            Requirement {
                wanted: "Glass".into(),
                now: s.material.clone(),
                met: s.material == "Glass",
                given: false,
            },
            kept("Loss factor η", s.loss, 0.01, ""),
            at_least(
                &format!("TL at {} Hz", sig(f)),
                transmission_loss(&pl, s.loss, f, &AIR, FIELD_LIMIT),
                need_tl,
                "dB",
            ),
            at_least("Critical frequency", critical_frequency(&pl, &AIR), need_fc, "Hz"),
        ]
    });
    let sound = move |h: f64| {
        state(|t| {
            t.thickness = h;
            t.material = "Glass".into();
            t.kind = Kind::Sound;
            t.freq = f;
            t.tab = TAB_TRANSMISSION;
        })
    };
    Question::spec(
        format!(
            "A window of single glass (η = 0.01) must give at least {} dB at {} Hz (field incidence, sound from every \
             angle), and keep its coincidence dip above {} Hz. Choose the thickness.",
            number(need_tl, 2),
            sig(f),
            number(need_fc, 2)
        ),
        format!(
            "The TL below coincidence grows 6 dB per doubling of the thickness (the mass law), while f<sub>c</sub> \
             falls in proportion to 1/h: a window between the two. {} mm gives {} dB and f<sub>c</sub> = {} Hz.",
            sig(h),
            n3(tl),
            n3(fc)
        ),
        sound(3.0),
        goal,
        sound(h),
    )
}

fn clf(rng: &mut dyn Draw) -> Question<AcousticsState> {
    let h = pick(rng, &[2.0, 3.0, 4.0]);
    let f = pick(rng, &[250.0, 500.0, 1000.0, 2000.0]);
    let length = pick(rng, &[0.4, 0.5, 1.0]);
    let a = pick(rng, &[0.6, 1.0, 1.5]);
    let b = pick(rng, &[0.4, 0.5, 1.0]);
    let tau = pick(rng, &[0.1, 0.2, 0.3]);
    let cg = rounded(group_speed(&plate(a, b, h, "Steel"), f), 3);
    let eta = cg * length * tau / (PI * TWO_PI * f * a * b);
    Question::number(
        format!(
            "Bending waves on a steel plate {} × {} m carry energy at c<sub>g</sub> = {} m/s at {} Hz. A corner {} m \
             long lets τ̄ = {} of the diffuse field's energy arriving at it through. What is the coupling loss factor \
             across it, in thousandths?",
            sig(a),
            sig(b),
            number(cg, 3),
            sig(f),
            sig(length),
            sig(tau)
        ),
        1000.0 * eta,
        format!(
            "η₁₂ = c<sub>g</sub>Lτ̄/πωS = {} × {} × {} / (π × 2π × {} × {}) = {}, {} thousandths.",
            number(cg, 3),
            sig(length),
            sig(tau),
            sig(f),
            n3(a * b),
            n3(eta),
            n3(1000.0 * eta)
        ),
        "× 10⁻³",
    )
    .setup(state(|t| t.tab = TAB_SEA))
}

fn reciprocity(rng: &mut dyn Draw) -> Question<AcousticsState> {
    let n1 = pick(rng, &[0.025, 0.05, 0.1]);
    let n2 = pick(rng, &[0.02, 0.04, 0.08, 0.2]);
    let eta12 = pick(rng, &[2.0, 5.0, 8.0]) / 1000.0;
    let eta21 = n1 * eta12 / n2;
    Question::number(
        format!(
            "Subsystem 1 has {} modes per hertz, subsystem 2 {}, and the coupling loss factor from 1 to 2 is η₁₂ = {}. \
             What is η₂₁, in thousandths?",
            sig(n1),
            sig(n2),
            n3(eta12)
        ),
        1000.0 * eta21,
        format!(
            "Reciprocity, n₁η₁₂ = n₂η₂₁: η₂₁ = {} × {}/{} = {}, {} thousandths. The subsystem with fewer modes hands \
             each of its energy on faster.",
            sig(n1),
            n3(eta12),
            sig(n2),
            n3(eta21),
            n3(1000.0 * eta21)
        ),
        "× 10⁻³",
    )
}

fn two_plates(rng: &mut dyn Draw) -> Question<AcousticsState> {
    let eta12 = pick(rng, &[2.0, 4.0, 8.0]) / 1000.0;
    let eta21 = pick(rng, &[3.0, 6.0, 10.0]) / 1000.0;
    let eta2 = pick(rng, &[1.0, 5.0, 10.0, 50.0]) / 1000.0;
    let ratio = eta12 / (eta2 + eta21);
    Question::number(
        format!(
            "Plate 1 is driven; plate 2 is coupled only to it, with η₁₂ = {}, η₂₁ = {}, and its own loss factor η₂ = \
             {}. What is the ratio of their energies, E₂/E₁?",
            n3(eta12),
            n3(eta21),
            n3(eta2)
        ),
        ratio,
        format!(
            "Plate 2's balance: what it gets, ωη₁₂E₁, it loses or sends back, ω(η₂ + η₂₁)E₂. So E₂/E₁ = η₁₂/(η₂ + \
             η₂₁) = {}/{} = {}.",
            n3(eta12),
            n3(eta2 + eta21),
            n3(ratio)
        ),
        "",
    )
    .setup(state(|t| t.tab = TAB_SEA))
}

fn leak(rng: &mut dyn Draw) -> Question<AcousticsState> {
    let eta = pick(rng, &[0.005, 0.01, 0.02, 0.05]);
    let eta_rad = pick(rng, &[1.0, 2.0, 5.0]) / 10_000.0;
    let share = eta_rad / (eta + eta_rad);
    Question::number(
        format!(
            "A panel's own loss factor is {}, and its radiation's loss factor {}. What share of the power a shaker \
             puts in comes out as sound, in percent?",
            sig(eta),
            n3(eta_rad)
        ),
        100.0 * share,
        format!(
            "Steady, the power in leaves by the damping, ωηE, and as sound, ωη<sub>rad</sub>E: the sound's share is \
             η<sub>rad</sub>/(η + η<sub>rad</sub>) = {}/{} = {}, {} %.",
            n3(eta_rad),
            n3(eta + eta_rad),
            n3(share),
            n3(100.0 * share)
        ),
        "%",
    )
    .setup(state(|t| {
        t.loss = eta;
        t.tab = TAB_SEA;
    }))
}

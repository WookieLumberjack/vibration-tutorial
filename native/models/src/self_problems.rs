//! Self-excited vibration's practice problems, as `course/self_excited_trials.py`'s `PROBLEMS`: each question's
//! numbers printed round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/self_problems.json`, made from the Python's draws. A problem's title and hint are the export's
//! (`native/data/self_excited_page.json`).

use crate::live_self::Body;
use crate::practice::{Draw, Problem, Question, at_least, at_most, kept, number, pick, rounded};
use crate::self_excited::{Belt, Flutter, G, Galloping, PARKINSON, TWO_PI, VanDerPol, Viv};
use crate::self_trials::{SelfState, TAB_AMPLITUDE, TAB_ONSET};
use crate::text::number as sig_with;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<SelfState>; 15] = [
    Problem {
        key: "belt-onset",
        make: belt_onset,
    },
    Problem {
        key: "belt-zeta",
        make: belt_zeta,
    },
    Problem {
        key: "vdp-amplitude",
        make: vdp_amplitude,
    },
    Problem {
        key: "vdp-growth",
        make: vdp_growth,
    },
    Problem {
        key: "galloping-onset",
        make: galloping_onset,
    },
    Problem {
        key: "galloping-damping",
        make: galloping_damping,
    },
    Problem {
        key: "lock-in",
        make: lock_in,
    },
    Problem {
        key: "divergence",
        make: divergence,
    },
    Problem {
        key: "double-eps",
        make: double_eps,
    },
    Problem {
        key: "faster-belt",
        make: faster_belt,
    },
    Problem {
        key: "heavier",
        make: heavier,
    },
    Problem {
        key: "past-lock-in",
        make: past_lock_in,
    },
    Problem {
        key: "coalescence",
        make: coalescence,
    },
    Problem {
        key: "mass-balance",
        make: mass_balance,
    },
    Problem {
        key: "scruton-spec",
        make: scruton_spec,
    },
];

const A1: f64 = PARKINSON[0];

fn sig(x: f64) -> String {
    sig_with(x, 6)
}

fn n(x: f64) -> String {
    number(x, 3)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// A state changed by `f` (`SelfTrial("", "", **setup)`).
fn state(f: impl FnOnce(&mut SelfState)) -> SelfState {
    let mut s = SelfState::default();
    f(&mut s);
    s
}

fn belt_onset(rng: &mut dyn Draw) -> Question<SelfState> {
    let m = pick(rng, &[0.5, 1.0, 2.0]);
    let c = pick(rng, &[0.2, 0.5, 1.0]);
    let (ms, mk) = (pick(rng, &[0.4, 0.5, 0.6]), pick(rng, &[0.2, 0.25, 0.3]));
    let belt = Belt {
        mass: m,
        stiffness: 400.0,
        damping: c,
        speed: 0.1,
        static_mu: ms,
        kinetic: mk,
        stribeck: 0.05,
    };
    let normal = m * G;
    Question::number(
        format!(
            "A {} kg block on a spring and a {} N·s/m damper rides a belt. Its friction coefficient falls with the slip \
             s as μ = {} + {} e<sup>−s/0.05 m/s</sup>. Below what belt speed is steady sliding unstable (g = 9.81 \
             m/s²)?",
            sig(m),
            sig(c),
            sig(mk),
            sig(ms - mk)
        ),
        belt.onset(),
        format!(
            "The friction's slope against the block's speed is N(μ<sub>s</sub> − μ<sub>k</sub>)/v<sub>s</sub> \
             e<sup>−V/v<sub>s</sub></sup> with N = mg = {} N: a negative damping. It beats c while V < v<sub>s</sub> \
             ln(NΔμ/(v<sub>s</sub>c)) = 0.05 ln({}) = {} m/s.",
            n(normal),
            n(normal * (ms - mk) / (0.05 * c)),
            n(belt.onset())
        ),
        "m/s",
    )
    .setup(state(|t| {
        t.body = Body::Belt;
        t.mass = Some(m);
        t.damping = Some(c);
        t.static_mu = ms;
        t.kinetic = mk;
        t.tab = TAB_ONSET;
    }))
}

fn belt_zeta(rng: &mut dyn Draw) -> Question<SelfState> {
    let v = pick(rng, &[0.05, 0.075, 0.1]);
    let k = pick(rng, &[100.0, 400.0, 900.0]);
    let belt = Belt {
        mass: 1.0,
        stiffness: k,
        damping: 0.5,
        speed: v,
        static_mu: 0.4,
        kinetic: 0.25,
        stribeck: 0.05,
    };
    let slope = -belt.normal() * 0.15 / 0.05 * (-v / 0.05).exp();
    Question::number(
        format!(
            "A 1 kg block on a {} N/m spring and a 0.5 N·s/m damper rides a belt at {} m/s. Its friction is N(0.25 + \
             0.15 e<sup>−s/0.05 m/s</sup>) at a slip s, with N = 9.81 N. What is its damping ratio about steady \
             sliding? It is negative, the swing growing: give −ζ.",
            sig(k),
            sig(v)
        ),
        -belt.zeta(),
        format!(
            "The friction's slope against the block's speed is −N × 0.15/0.05 × e<sup>−{}/0.05</sup> = {} N·s/m, so \
             ζ = (c + slope)/(2√(km)) = ({})/(2√{}) = {}: −ζ = {}.",
            sig(v),
            n(slope),
            n(0.5 + slope),
            sig(k),
            n(belt.zeta()),
            n(-belt.zeta())
        ),
        "",
    )
    .setup(state(|t| {
        t.body = Body::Belt;
        t.speed = Some(v);
        t.stiffness = Some(k);
        t.tab = TAB_ONSET;
    }))
}

fn vdp_amplitude(rng: &mut dyn Draw) -> Question<SelfState> {
    let eps = pick(rng, &[0.05, 0.1, 0.2, 0.3, 0.5]);
    let xr = pick(rng, &[0.002, 0.005, 0.01, 0.02]);
    let a = VanDerPol {
        freq_hz: 1.0,
        eps,
        x_ref: xr,
    }
    .theory_amplitude(eps);
    Question::number(
        format!(
            "A van der Pol oscillator, ẍ + ω<sub>n</sub>²x = ω<sub>n</sub>(ε − x²/x<sub>r</sub>²)ẋ, with ε = {} and \
             x<sub>r</sub> = {} mm. How large is its limit cycle's amplitude?",
            sig(eps),
            sig(1000.0 * xr)
        ),
        1000.0 * a,
        format!(
            "Averaging: over a cycle of x = a cos ωt the energy in, ε⟨ẋ²⟩, balances the energy out, \
             ⟨x²ẋ²⟩/x<sub>r</sub>², at a²/4 = εx<sub>r</sub>²: a = 2x<sub>r</sub>√ε = 2 × {} × √{} = {} mm.",
            sig(1000.0 * xr),
            sig(eps),
            n(1000.0 * a)
        ),
        "mm",
    )
    .setup(SelfState::default()) // the page has no van der Pol oscillator: as it is
}

fn vdp_growth(rng: &mut dyn Draw) -> Question<SelfState> {
    let eps = pick(rng, &[0.05, 0.1, 0.2]);
    let f = pick(rng, &[0.5, 1.0, 2.0, 5.0]);
    let w = TWO_PI * f;
    let t = 2.0 * 10f64.ln() / (eps * w);
    Question::number(
        format!(
            "A van der Pol oscillator at {} Hz with ε = {} starts from a tiny displacement. How long does its \
             amplitude take to grow ten times, while it's still small?",
            sig(f),
            sig(eps)
        ),
        t,
        format!(
            "Near rest it is ẍ − εω<sub>n</sub>ẋ + ω<sub>n</sub>²x = 0: poles σ ± iω<sub>d</sub> with σ = \
             εω<sub>n</sub>/2 = {} /s. The envelope grows as e<sup>σt</sup>, so ten times takes ln 10/σ = {} s.",
            n(eps * w / 2.0),
            n(t)
        ),
        "s",
    )
    .setup(SelfState::default())
}

fn draw_galloping(rng: &mut dyn Draw) -> (f64, f64, f64, f64) {
    (
        pick(rng, &[0.05, 0.1, 0.2, 0.3]),
        pick(rng, &[2.0, 5.0, 10.0, 20.0]),
        pick(rng, &[1.0, 2.0, 3.0, 5.0]),
        pick(rng, &[0.002, 0.005, 0.01]),
    )
}

/// A square section's setup: its mass, spring and damper from f_n and ζ.
fn section(side: f64, mass: f64, fn_: f64, zeta: f64, more: impl FnOnce(&mut SelfState)) -> SelfState {
    let w = TWO_PI * fn_;
    state(|t| {
        t.body = Body::Gallop;
        t.side = side;
        t.mass = Some(mass);
        t.stiffness = Some(mass * w * w);
        t.damping = Some(2.0 * zeta * mass * w);
        more(t);
    })
}

fn gal(side: f64, mass: f64, freq_hz: f64, zeta: f64) -> Galloping {
    Galloping {
        side,
        mass,
        freq_hz,
        zeta,
        ..Galloping::default()
    }
}

fn galloping_onset(rng: &mut dyn Draw) -> Question<SelfState> {
    let (side, mass, fn_, zeta) = draw_galloping(rng);
    let m = gal(side, mass, fn_, zeta);
    Question::number(
        format!(
            "A square section {} mm across, {} kg/m, on a spring at {} Hz with ζ = {}, in air (ρ = 1.225 kg/m³). \
             Taking Parkinson's A<sub>1</sub> = {}, at what wind speed does it start to gallop?",
            sig(1000.0 * side),
            sig(mass),
            sig(fn_),
            sig(zeta),
            sig(A1)
        ),
        m.onset(),
        format!(
            "The wind's damping, −½ρUDA<sub>1</sub>, beats the structure's 2mζω<sub>n</sub> where U<sub>g</sub> = \
             4mζω<sub>n</sub>/(ρDA<sub>1</sub>) = 4 × {} × {} × {}/(1.225 × {} × {}) = {} m/s.",
            sig(mass),
            sig(zeta),
            n(m.omega()),
            sig(side),
            sig(A1),
            n(m.onset())
        ),
        "m/s",
    )
    .setup(section(side, mass, fn_, zeta, |t| t.tab = TAB_ONSET))
}

fn galloping_damping(rng: &mut dyn Draw) -> Question<SelfState> {
    let (side, mass, fn_, _) = draw_galloping(rng);
    let w = TWO_PI * fn_;
    let u = pick(rng, &[10.0, 15.0, 20.0, 30.0]);
    let zeta = u * 1.225 * side * A1 / (4.0 * mass * w);
    Question::number(
        format!(
            "A square section {} mm across, {} kg/m, on a spring at {} Hz, must not gallop below {} m/s (ρ = 1.225 \
             kg/m³, A<sub>1</sub> = {}). What damping ratio does it need at least?",
            sig(1000.0 * side),
            sig(mass),
            sig(fn_),
            sig(u),
            sig(A1)
        ),
        100.0 * zeta,
        format!(
            "U<sub>g</sub> = 4mζω<sub>n</sub>/(ρDA<sub>1</sub>) ≥ {} m/s, so ζ ≥ ρDA<sub>1</sub>U/(4mω<sub>n</sub>) = \
             1.225 × {} × {} × {}/(4 × {} × {}) = {} %.",
            sig(u),
            sig(side),
            sig(A1),
            sig(u),
            sig(mass),
            n(w),
            n(100.0 * zeta)
        ),
        "%",
    )
    .setup(section(side, mass, fn_, 0.005, |t| {
        t.speed = Some(u);
        t.tab = TAB_ONSET;
    }))
}

fn lock_in(rng: &mut dyn Draw) -> Question<SelfState> {
    let d = pick(rng, &[0.02, 0.05, 0.1, 0.3]);
    let fn_ = pick(rng, &[0.5, 1.0, 2.0, 5.0]);
    let m = Viv::new(d, fn_);
    let u = m.lock_in_at() * fn_ * d;
    let moving = 20.0 + m.added_mass();
    Question::number(
        format!(
            "A cylinder {} mm in diameter on a spring at {} Hz (in water) stands in a current. Taking a Strouhal \
             number of 0.2, at what current speed does the shedding frequency meet its natural frequency?",
            sig(1000.0 * d),
            sig(fn_)
        ),
        u,
        format!(
            "Vortices shed at St U/D; that is f<sub>n</sub> at U = f<sub>n</sub>D/St = {} × {}/0.2 = {} m/s, a \
             reduced velocity U/f<sub>n</sub>D of 5. Lock-in spreads over a band of speeds round it.",
            sig(fn_),
            sig(d),
            n(u)
        ),
        "m/s",
    )
    .setup(state(|t| {
        t.body = Body::Viv;
        t.diameter = d;
        t.stiffness = Some(moving * (TWO_PI * fn_).powi(2));
        t.damping = Some(2.0 * 0.005 * moving * TWO_PI * fn_);
        t.tab = TAB_AMPLITUDE;
    }))
}

fn divergence(rng: &mut dyn Draw) -> Question<SelfState> {
    let pitch = pick(rng, &[4.0, 6.0, 8.0, 10.0]);
    let e = pick(rng, &[0.1, 0.2, 0.3, 0.4]);
    let m = Flutter {
        e,
        pitch_hz: pitch,
        ..Flutter::default()
    };
    let b = m.semichord;
    let inertia = m.mass * (m.radius * b).powi(2);
    let kt = inertia * (TWO_PI * pitch).powi(2);
    let u = m.divergence_speed();
    Question::number(
        format!(
            "A wing section of semichord b = {} m, {} kg per meter of span, radius of gyration {} b, pitches at {} \
             Hz. Its lift, ½ρU² × 2b × 2π per radian (ρ = 1.225), acts {} b ahead of the elastic axis. At what \
             speed does it diverge?",
            sig(b),
            sig(m.mass),
            sig(m.radius),
            sig(pitch),
            sig(e)
        ),
        u,
        format!(
            "I = m(rb)² = {} kg·m, so k<sub>θ</sub> = I(2πf)² = {} N·m/rad. The lift's moment about the axis, ½ρU² × \
             2b × 2π × {}b per radian, uses it up at U = √(k<sub>θ</sub>/(2πρb × {}b)) = {} m/s.",
            n(inertia),
            n(kt),
            sig(e),
            sig(e),
            n(u)
        ),
        "m/s",
    )
    .setup(state(|t| {
        t.body = Body::Wing;
        t.tab = TAB_ONSET;
    }))
}

fn double_eps(_rng: &mut dyn Draw) -> Question<SelfState> {
    Question::choice(
        "A van der Pol oscillator at ε = 0.2 settles on a limit cycle. ε is doubled. What happens to the cycle's \
         amplitude?"
            .into(),
        0,
        "It grows √2 times, 8.9 mm to 12.6 mm: the amplitude is 2x<sub>r</sub>√ε.".into(),
        &strings(&[
            "It grows √2 times",
            "It doubles",
            "It stays the same",
            "It grows four times",
        ]),
        &[
            "",
            "The amplitude is 2x<sub>r</sub>√ε: twice the ε is √2 times the swing.",
            "ε sets the cycle's size: 2x<sub>r</sub>√ε grows with it.",
            "The amplitude goes as √ε, not as ε²: √2 times.",
        ],
    )
    .predict(SelfState::default())
}

fn faster_belt(_rng: &mut dyn Draw) -> Question<SelfState> {
    Question::choice(
        "A block sticks and slips on a slow belt. The belt is sped up, well past where its friction stops falling \
         steeply with the slip. What does the block do?"
            .into(),
        0,
        "It slides steadily: the friction's fall, a negative damping, flattens out at large slip, and once it's \
         weaker than the damper, rest (steady sliding) is stable again."
            .into(),
        &strings(&["It slides steadily", "It sticks and slips harder", "It sticks for good"]),
        &[
            "",
            "The swing grows with the belt's speed only while the friction still falls steeply; past the onset the \
             damper wins and steady sliding is stable.",
            "A faster belt carries a stuck block farther before the spring breaks it free, and past the onset it \
             never sticks: it slides steadily.",
        ],
    )
    .predict(state(|t| {
        t.body = Body::Belt;
        t.speed = Some(0.02);
        t.tab = TAB_AMPLITUDE;
    }))
}

fn heavier(_rng: &mut dyn Draw) -> Question<SelfState> {
    Question::choice(
        "A square section starts to gallop at 3.8 m/s. Its mass per meter is doubled, the frequency and damping \
         ratio kept. Where does it start to gallop now?"
            .into(),
        0,
        "At twice the speed, 7.6 m/s: U<sub>g</sub> = 4mζω<sub>n</sub>/(ρDA<sub>1</sub>) is proportional to the \
         mass–damping (Scruton) number mζ."
            .into(),
        &strings(&[
            "At twice the speed",
            "At √2 times the speed",
            "At the same speed",
            "At half the speed",
        ]),
        &[
            "",
            "U<sub>g</sub> is in proportion to the mass–damping number mζ itself, not its root: twice.",
            "A heavier section takes more of the wind's energy to move: U<sub>g</sub> grows with mζ.",
            "More mass resists galloping: U<sub>g</sub> = 4mζω<sub>n</sub>/(ρDA<sub>1</sub>) grows with it.",
        ],
    )
    .predict(section(0.1, 10.0, 2.0, 0.005, |t| t.tab = TAB_ONSET))
}

fn past_lock_in(_rng: &mut dyn Draw) -> Question<SelfState> {
    Question::choice(
        "A cylinder in a current swings 0.21 D at a reduced velocity of 5.5, locked in. The current rises to a \
         reduced velocity of 9. What does the motion do?"
            .into(),
        0,
        "It falls to a small forced motion: the wake sheds near its own Strouhal frequency, 1.8 f<sub>n</sub>, and no \
         longer follows the structure. Vortex-induced vibration lives in a band of speeds."
            .into(),
        &strings(&[
            "It falls to a small forced motion",
            "It keeps growing with the current",
            "It stays about the same",
        ]),
        &[
            "",
            "Vortex-induced vibration lives in a band of speeds: past lock-in the wake sheds at its own Strouhal \
             frequency, 1.8 f<sub>n</sub>, and no longer drives the structure at resonance.",
            "Past the lock-in band the wake stops following the structure, so the large swing goes.",
        ],
    )
    .predict(state(|t| {
        t.body = Body::Viv;
        t.speed = Some(0.275);
        t.tab = TAB_AMPLITUDE;
    }))
}

fn coalescence(_rng: &mut dyn Draw) -> Question<SelfState> {
    Question::choice(
        "A wing section's plunge and pitch modes are at 2.9 and 6.7 Hz in still air. As the airspeed rises toward \
         flutter, what do their frequencies do?"
            .into(),
        0,
        "They close in, 3.3 and 5.2 Hz at 18 m/s, as the steady lift couples them; one mode's damping reaches zero \
         at 20.7 m/s, the flutter speed."
            .into(),
        &strings(&[
            "They close in",
            "They move apart",
            "They stay where they are",
            "Both fall to zero",
        ]),
        &[
            "",
            "The steady lift couples plunge and pitch, pulling their frequencies together: flutter comes as they \
             close in.",
            "The airflow adds stiffness and coupling: 2.9 and 6.7 Hz move to 3.3 and 5.2 Hz at 18 m/s.",
            "A frequency falling to zero is divergence, the pitch spring giving out; flutter is two modes closing in.",
        ],
    )
    .predict(state(|t| {
        t.body = Body::Wing;
        t.speed = Some(10.0);
        t.tab = TAB_ONSET;
    }))
}

fn mass_balance(_rng: &mut dyn Draw) -> Question<SelfState> {
    Question::choice(
        "A wing section in steady lift flutters at 21 m/s with its center of mass 0.2 semichords behind the elastic \
         axis. The center of mass is moved to 0.2 semichords ahead of it. What happens?"
            .into(),
        0,
        "It no longer flutters: the inertia now couples plunge and pitch the other way, and only divergence is left, \
         at 39 m/s, where the pitch spring gives out. That is mass balance."
            .into(),
        &strings(&[
            "It no longer flutters; it only diverges, at 39 m/s",
            "It flutters at a lower speed",
            "Nothing changes",
        ]),
        &[
            "",
            "Moved ahead of the elastic axis, the center of mass couples plunge and pitch the other way, and they no \
             longer feed each other: that's mass balance.",
            "The center of mass's place sets the inertial coupling between plunge and pitch: moved ahead of the axis, \
             it stops the flutter.",
        ],
    )
    .predict(state(|t| {
        t.body = Body::Wing;
        t.speed = Some(21.0);
        t.tab = TAB_ONSET;
    }))
}

/// A setup's galloping onset.
fn onset_of(t: &SelfState) -> f64 {
    let p = t.params();
    gal(p.side, p.mass, p.natural_hz(), p.zeta()).onset()
}

fn scruton_spec(rng: &mut dyn Draw) -> Question<SelfState> {
    let side = pick(rng, &[0.1, 0.2]);
    let fn_ = pick(rng, &[1.0, 2.0, 3.0]);
    let times = pick(rng, &[3.0, 4.0]);
    let (m0, z0) = (5.0, 0.005);
    let start = gal(side, m0, fn_, z0);
    let wind = rounded(times * start.onset(), 2);
    let setup = section(side, m0, fn_, z0, |t| {
        t.speed = Some(wind);
        t.tab = TAB_ONSET;
    });
    let (k, c0) = (setup.stiffness.expect("set"), setup.damping.expect("set"));
    let need = c0 * wind / start.onset();
    let most = rounded(1.3 * need, 3);
    let design = SelfState {
        damping: Some(rounded(1.1 * need, 4)),
        ..setup.clone()
    };
    let goal = Box::new(move |t: &SelfState| {
        let r = t.resolved();
        vec![
            kept("Side D", t.side, side, "m"),
            kept("Mass", r.mass.expect("resolved"), m0, "kg/m"),
            kept("Stiffness", r.stiffness.expect("resolved"), k, "N/m"),
            at_most("Damping c", r.damping.expect("resolved"), most, "N·s/m"),
            at_least("The onset U<sub>g</sub>", onset_of(t), wind, "m/s"),
        ]
    });
    let design_c = design.damping.expect("set");
    let solution = format!(
        "U<sub>g</sub> = 4mζω<sub>n</sub>/(ρDA<sub>1</sub>) = 2cω<sub>n</sub>/(ρDA<sub>1</sub>) grows in proportion \
         to c: it needs c ≥ {} × {}/{} = {} N·s/m, {} times what it has; c = {} N·s/m gives {} m/s.",
        n(c0),
        number(wind, 2),
        n(start.onset()),
        n(need),
        sig(times),
        sig(design_c),
        n(onset_of(&design))
    );
    Question::spec(
        format!(
            "A square section {} mm across, {} kg/m on a spring at {} Hz, gallops from {} m/s with its damper's c = \
             {} N·s/m (ζ = {}). It must not gallop below {} m/s. Set its damper, c no more than {} N·s/m.",
            sig(1000.0 * side),
            sig(m0),
            sig(fn_),
            n(start.onset()),
            n(c0),
            sig(z0),
            number(wind, 2),
            number(most, 3)
        ),
        solution,
        setup,
        goal,
        design,
    )
}

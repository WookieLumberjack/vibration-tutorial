//! Forcing an oscillator's practice problems, as `course/forcing_trials.py`'s `PROBLEMS`: each question's numbers
//! printed round, its answer worked from them as printed. The two old pages' eighteen (Transient response's nine,
//! then Periodic forcing's), their setups in the merged state's fields, each starting what it sets up.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/forcing_problems.json`, made from the Python's draws. A problem's title, hint and figure are the
//! export's (`native/data/forcing_page.json`).

use std::f64::consts::PI;

use crate::forcing_trials::{ForcingTrial, Start, TAB_CONV, TAB_HARM};
use crate::oscillator::{Oscillator, TWO_PI};
use crate::periodic::{Wave, periodic_steady};
use crate::practice::{Draw, Problem, Question, Requirement, at_most, kept, number, pick, rounded};
use crate::text;
use crate::transient::{PulseKind, peak_ratio, peak_ratio_undamped, step_metrics};

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<ForcingTrial>; 18] = [
    Problem {
        key: "impulse-peak",
        make: impulse_peak,
    },
    Problem {
        key: "step-peak",
        make: step_peak,
    },
    Problem {
        key: "peak-time",
        make: peak_time,
    },
    Problem {
        key: "rectangle-peak",
        make: rectangle_peak,
    },
    Problem {
        key: "ramp-overshoot",
        make: ramp_overshoot,
    },
    Problem {
        key: "sudden-load",
        make: sudden_load,
    },
    Problem {
        key: "short-pulse",
        make: short_pulse,
    },
    Problem {
        key: "whole-periods",
        make: whole_periods,
    },
    Problem {
        key: "ramp-spec",
        make: ramp_spec,
    },
    Problem {
        key: "square-harmonic",
        make: square_harmonic,
    },
    Problem {
        key: "pulse-harmonic",
        make: pulse_harmonic,
    },
    Problem {
        key: "rectified-sag",
        make: rectified_sag,
    },
    Problem {
        key: "harmonic-resonance",
        make: harmonic_resonance,
    },
    Problem {
        key: "impulse-lines",
        make: impulse_lines,
    },
    Problem {
        key: "square-at-half",
        make: square_at_half,
    },
    Problem {
        key: "fastest-falling",
        make: fastest_falling,
    },
    Problem {
        key: "gibbs",
        make: gibbs,
    },
    Problem {
        key: "speed-spec",
        make: speed_spec,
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

fn osc(m: f64, k: f64, c: f64) -> Oscillator {
    Oscillator::new(m, k, c).expect("a problem's oscillator")
}

/// A one-off force from rest.
fn apply(kind: PulseKind) -> ForcingTrial {
    ForcingTrial {
        start: Some(Start::Apply),
        kind,
        ..ForcingTrial::default()
    }
}

/// A wave switched on from rest.
fn wave(wave: Wave) -> ForcingTrial {
    ForcingTrial {
        start: Some(Start::Wave),
        wave,
        ..ForcingTrial::default()
    }
}

// ------------------------------------------------------------------ Transient response's

fn impulse_peak(rng: &mut dyn Draw) -> Question<ForcingTrial> {
    let m = pick(rng, &[0.5, 1.0, 2.0, 5.0]);
    let k = pick(rng, &[200.0, 400.0, 1000.0, 2500.0]);
    let impulse = pick(rng, &[0.05, 0.1, 0.2, 0.5]);
    let wn = (k / m).sqrt();
    let x = impulse / (m * wn);
    Question::number(
        format!(
            "A {} kg mass on a spring of {} N/m, undamped and at rest, is struck a blow of {} N·s. How far does it \
             swing?",
            sig(m),
            sig(k),
            sig(impulse)
        ),
        1e3 * x,
        format!(
            "The blow leaves it at rest where it was with velocity v = I/m = {} m/s, and it vibrates freely from \
             there: x = (I/mω<sub>n</sub>) sin ω<sub>n</sub>t, with ω<sub>n</sub> = √({}/{}) = {} rad/s. It swings \
             ±{} mm.",
            n3(impulse / m),
            sig(k),
            sig(m),
            n3(wn),
            n3(1e3 * x)
        ),
        "mm",
    )
    .setup(ForcingTrial {
        amplitude: impulse,
        mass: m,
        stiffness: k,
        damping: 0.0,
        ..apply(PulseKind::Impulse)
    })
}

fn step_peak(rng: &mut dyn Draw) -> Question<ForcingTrial> {
    let m = pick(rng, &[1.0, 2.0, 5.0]);
    let k = pick(rng, &[400.0, 1000.0, 2500.0]);
    let c = rounded(2.0 * pick(rng, &[0.02, 0.05, 0.1, 0.2, 0.3]) * (k * m).sqrt(), 3);
    let force = pick(rng, &[1.0, 2.0, 5.0, 10.0]);
    let o = osc(m, k, c);
    let over = step_metrics(&o).overshoot;
    let peak = force / k * (1.0 + over);
    Question::number(
        format!(
            "m = {} kg, k = {} N/m and c = {} N·s/m, at rest. A force of {} N is switched on and left on. How far \
             does the mass get at most?",
            sig(m),
            sig(k),
            n3(c),
            sig(force)
        ),
        1e3 * peak,
        format!(
            "ζ = c/2√(km) = {}. It overshoots the static {} mm by M<sub>p</sub> = e<sup>−ζπ/√(1 − ζ²)</sup> = {}: \
             (F/k)(1 + M<sub>p</sub>) = {} mm.",
            n3(o.zeta()),
            n3(1e3 * force / k),
            n3(over),
            n3(1e3 * peak)
        ),
        "mm",
    )
    .setup(ForcingTrial {
        amplitude: force,
        mass: m,
        stiffness: k,
        damping: c,
        tab: TAB_CONV,
        ..apply(PulseKind::Step)
    })
}

fn peak_time(rng: &mut dyn Draw) -> Question<ForcingTrial> {
    let m = pick(rng, &[1.0, 2.0, 5.0]);
    let k = pick(rng, &[400.0, 1000.0, 2500.0]);
    let c = rounded(2.0 * pick(rng, &[0.05, 0.1, 0.2, 0.3, 0.5]) * (k * m).sqrt(), 3);
    let o = osc(m, k, c);
    let tp = PI / o.omega_d();
    Question::number(
        format!(
            "m = {} kg, k = {} N/m and c = {} N·s/m. A force is switched on and left on. How long after does the \
             mass reach its farthest?",
            sig(m),
            sig(k),
            n3(c)
        ),
        tp,
        format!(
            "The step response peaks after half a damped period, π/ω<sub>d</sub>: ζ = {}, ω<sub>n</sub> = {} rad/s, \
             ω<sub>d</sub> = ω<sub>n</sub>√(1 − ζ²) = {} rad/s, so t<sub>p</sub> = {} s.",
            n3(o.zeta()),
            n3(o.omega_n()),
            n3(o.omega_d()),
            n3(tp)
        ),
        "s",
    )
    .setup(ForcingTrial {
        mass: m,
        stiffness: k,
        damping: c,
        tab: TAB_CONV,
        ..apply(PulseKind::Step)
    })
}

fn rectangle_peak(rng: &mut dyn Draw) -> Question<ForcingTrial> {
    let k = pick(rng, &[100.0, 400.0, 1000.0]);
    let tn = TWO_PI / k.sqrt();
    let length = rounded(pick(rng, &[0.05, 0.1, 0.2, 0.3, 0.6, 1.0, 1.5]) * tn, 3);
    let force = pick(rng, &[1.0, 5.0, 10.0, 20.0]);
    let r = length / tn;
    let ratio = peak_ratio_undamped(PulseKind::Rectangle, r).expect("a rectangle's closed form");
    let rule = if r < 0.5 {
        format!(
            "Shorter than half a period, it is nearly an impulse: 2 sin(πT/T<sub>n</sub>) = {} times static",
            n3(ratio)
        )
    } else {
        "Half a period or longer, it throws the mass to twice the static deflection, as a step would".to_string()
    };
    Question::number(
        format!(
            "A 1 kg mass on a spring of {} N/m, undamped and at rest, is pushed with {} N for {} s, then let go. How \
             far does it swing at most?",
            sig(k),
            sig(force),
            n3(length)
        ),
        1e3 * force / k * ratio,
        format!(
            "T<sub>n</sub> = 2π/√{} = {} s, so the pulse lasts r = {} periods. {rule}: {} × {} mm = {} mm.",
            sig(k),
            n3(tn),
            n3(r),
            n3(ratio),
            n3(1e3 * force / k),
            n3(1e3 * force / k * ratio)
        ),
        "mm",
    )
    .setup(ForcingTrial {
        amplitude: force,
        duration: length,
        stiffness: k,
        damping: 0.0,
        ..apply(PulseKind::Rectangle)
    })
}

fn ramp_overshoot(rng: &mut dyn Draw) -> Question<ForcingTrial> {
    let k = pick(rng, &[100.0, 400.0, 1000.0]);
    let tn = TWO_PI / k.sqrt();
    let rise = rounded(pick(rng, &[0.5, 0.75, 1.5, 2.5, 3.25]) * tn, 3);
    let r = rise / tn;
    let over = (PI * r).sin().abs() / (PI * r);
    Question::number(
        format!(
            "A 1 kg mass on a spring of {} N/m, undamped, has a load ramped onto it in a straight line over {} s, \
             then held. By what percentage of the static deflection does it overshoot?",
            sig(k),
            n3(rise)
        ),
        100.0 * over,
        format!(
            "T<sub>n</sub> = 2π/√{} = {} s, so the ramp takes r = {} periods, and it overshoots by |sin πr|/πr = {}: \
             {} %.",
            sig(k),
            n3(tn),
            n3(r),
            n3(over),
            n3(100.0 * over)
        ),
        "%",
    )
    .tolerance(0.03)
    .setup(ForcingTrial {
        duration: rise,
        stiffness: k,
        damping: 0.0,
        ..apply(PulseKind::Ramp)
    })
}

fn sudden_load(_rng: &mut dyn Draw) -> Question<ForcingTrial> {
    Question::choice(
        "A weight is let go onto an undamped spring all at once, instead of being lowered onto it gently. How far \
         does the spring go at most, against how far it sags under the weight lowered gently?"
            .to_string(),
        0,
        "Twice as far. A force switched on suddenly overshoots its static deflection by e<sup>−ζπ/√(1 − ζ²)</sup>, \
         all of it with no damping: x = (F/k)(1 − cos ω<sub>n</sub>t) swings between 0 and 2F/k."
            .to_string(),
        &strings(&["Twice as far", "As far", "√2 times as far", "Half as far again"]),
        &[
            "",
            "That's lowering it gently, the mass never moving fast. Let go at once, it reaches the static deflection \
             moving, and carries on.",
            "No √2 here: with no damping the mass swings as far past the static deflection as it started above it.",
            "That would need damping to take some of the energy out; with none, the overshoot is the whole static \
             deflection.",
        ],
    )
    .predict(ForcingTrial {
        damping: 0.0,
        tab: TAB_CONV,
        ..apply(PulseKind::Step)
    })
}

fn short_pulse(rng: &mut dyn Draw) -> Question<ForcingTrial> {
    let n = pick(rng, &[2.0, 3.0]) as i64;
    let nf = n as f64;
    Question::choice(
        format!(
            "A rectangular push lasting a twentieth of the natural period is made {n} times as long, with the same \
             force. What happens to the largest swing it leaves?"
        ),
        0,
        format!(
            "A pulse much shorter than the period is an impulse: only its area I = FT counts, and the swing grows \
             with it, 2 sin(πT/T<sub>n</sub>) ≈ 2πT/T<sub>n</sub> times static. {n} times the length is about {n} \
             times the swing (exactly {} times, undamped).",
            n3((nf * PI / 20.0).sin() / (PI / 20.0).sin())
        ),
        &[
            format!("About {n} times as large"),
            "About the same".to_string(),
            format!("About 1/{n} as large"),
            format!("About {} times as large", n * n),
        ],
        &[
            "",
            "A push much longer than the period leaves the same swing whatever its length. One much shorter is an \
             impulse, and its swing grows with its area FT.",
            "A longer push gives more impulse, not less: the area FT grows with it.",
            "The swing grows with the impulse FT, which grows as the length itself; it's the energy that goes as its \
             square.",
        ],
    )
    .predict(ForcingTrial {
        amplitude: 10.0,
        duration: rounded(nf * 0.0157, 3),
        ..apply(PulseKind::Rectangle)
    })
}

fn whole_periods(rng: &mut dyn Draw) -> Question<ForcingTrial> {
    let n = pick(rng, &[1.0, 2.0, 3.0]) as i64;
    let periods = if n == 1 {
        "one natural period".to_string()
    } else {
        format!("{n} natural periods")
    };
    Question::choice(
        format!(
            "An undamped mass has a load ramped onto it in a straight line over exactly {periods}, then held. How far \
             past the static deflection does it swing?"
        ),
        0,
        format!(
            "Not at all. During the ramp the mass lags it and swings about it; the overshoot afterwards is |sin \
             πr|/πr of the static, with r = {n} the ramp's length in periods, and sin {n}π = 0. The ramp ends just \
             as the mass has swung back onto it, at rest."
        ),
        &[
            "It doesn't overshoot".to_string(),
            format!("By about 1/{n}π of the static"),
            "To twice the static, as a step would".to_string(),
        ],
        &[
            "",
            "That's the envelope, the most a ramp of that length can leave: |sin πr|/πr. With r a whole number, sin \
             πr = 0 and nothing is left.",
            "A step is a ramp of no length. A ramp over whole periods lets the mass catch up: it ends just as the \
             mass is back on the load, at rest.",
        ],
    )
    .predict(ForcingTrial {
        duration: rounded(n as f64 * TWO_PI / 20.0, 4),
        damping: 0.0,
        ..apply(PulseKind::Ramp)
    })
}

/// The whole numbers of periods up to n, in words, for the ramp-spec solution (its time limit holds two or three).
const WHOLE: [&str; 5] = [
    "",
    "one period",
    "one or two periods",
    "one, two or three periods",
    "one to four periods",
];

fn ramp_spec(rng: &mut dyn Draw) -> Question<ForcingTrial> {
    let k = pick(rng, &[100.0, 400.0, 1000.0]);
    let tn = TWO_PI / k.sqrt();
    let force = pick(rng, &[1.0, 5.0, 10.0]);
    let most = pick(rng, &[1.0, 2.0]); // % overshoot
    let longest = rounded(pick(rng, &[2.5, 3.5]) * tn, 2);
    let design = rounded(2.0 * tn, 4);
    let goal = move |t: &ForcingTrial| {
        let ramp = t.kind == PulseKind::Ramp;
        let over = match t.try_oscillator() {
            Some(o) => 100.0 * (peak_ratio(o.zeta(), PulseKind::Ramp, &[t.duration / o.period()])[0] - 1.0),
            None => f64::NAN,
        };
        vec![
            kept("The mass", t.mass, 1.0, "kg"),
            kept("The spring", t.stiffness, k, "N/m"),
            Requirement {
                wanted: "No damper".into(),
                now: format!("{} N·s/m", n3(t.damping)),
                met: t.damping == 0.0,
                given: false,
            },
            Requirement {
                wanted: format!("A ramp up to {} N", sig(force)),
                now: t.kind.label().into(),
                met: ramp && (t.amplitude - force).abs() <= 0.005 * force,
                given: false,
            },
            at_most("Its rise time", t.duration, longest, "s"),
            at_most("The overshoot", if ramp { over.max(0.0) } else { 100.0 }, most, "%"),
        ]
    };
    let at = |duration: f64| ForcingTrial {
        amplitude: force,
        duration,
        stiffness: k,
        damping: 0.0,
        ..apply(PulseKind::Ramp)
    };
    Question::spec(
        format!(
            "A crane lowers {} N onto a 1 kg mass on an undamped spring of {} N/m (a stand-in for a lightly damped \
             structure), ramping the load on in a straight line. It must be on within {} s, and the structure \
             mustn't swing more than {} % past its static deflection. Choose the ramp's rise time.",
            sig(force),
            sig(k),
            number(longest, 2),
            sig(most)
        ),
        format!(
            "The overshoot is |sin πr|/πr of the static, r the rise time in periods. Its envelope 1/πr would need r ≥ \
             {}, far too slow; but it vanishes at every whole number of periods. T<sub>n</sub> = 2π/√{} = {} s, so within \
             {} s: ramp over {} ({} s for two), to within about ±{} s of it.",
            n3(100.0 / (most * PI)),
            sig(k),
            n3(tn),
            number(longest, 2),
            WHOLE[(longest / tn).floor() as usize],
            n3(design),
            number(2.0 * most / 100.0 * tn, 2)
        ),
        at(rounded(0.5 * tn, 4)),
        Box::new(goal),
        at(design),
    )
}

// ------------------------------------------------------------------ Periodic forcing's

/// The steady swing's largest |x| (m), exactly.
fn swing(t: &ForcingTrial) -> f64 {
    let Some(o) = t.try_oscillator() else {
        return f64::NAN;
    };
    let w = t.forcing();
    let step = w.period() / 600.0; // 600 instants over a period, the end left out
    let times: Vec<f64> = (0..600).map(|i| i as f64 * step).collect();
    periodic_steady(&o, &w, &times)
        .iter()
        .fold(f64::NEG_INFINITY, |m, x| m.max(x.abs()))
}

fn square_harmonic(rng: &mut dyn Draw) -> Question<ForcingTrial> {
    let f = pick(rng, &[1.0, 2.0, 5.0, 10.0]);
    let k = pick(rng, &[1.0, 3.0, 5.0, 7.0, 9.0]) as usize;
    let f0 = pick(rng, &[0.5, 1.0, 2.0]);
    let a = 4.0 * f / (PI * k as f64);
    Question::number(
        format!(
            "A ±{} N square wave repeats at {} Hz. How large is its harmonic at {} Hz?",
            sig(f),
            sig(f0),
            n3(k as f64 * f0)
        ),
        a,
        format!(
            "That is the {k}{} harmonic. A square wave is (4F/π) Σ sin jω₀t / j over odd j: 4 × {}/({k}π) = {} N.",
            if k == 1 { "st" } else { "th" },
            sig(f),
            n3(a)
        ),
        "N",
    )
    .setup(ForcingTrial {
        wave_amplitude: f,
        freq_hz: f0,
        harmonics: k.max(5),
        ..wave(Wave::Square)
    })
}

fn pulse_harmonic(rng: &mut dyn Draw) -> Question<ForcingTrial> {
    let f = pick(rng, &[1.0, 2.0, 5.0]);
    let d = pick(rng, &[0.1, 0.2, 0.3, 0.4]);
    let k = pick(rng, &[1.0, 2.0, 3.0]) as usize;
    let a = 2.0 * f / (PI * k as f64) * (PI * k as f64 * d).sin().abs();
    Question::number(
        format!(
            "A train of rectangular pulses of {} N, each on for {} % of the period. How large is its harmonic number \
             {k}?",
            sig(f),
            sig(100.0 * d)
        ),
        a,
        format!(
            "|C<sub>j</sub>| = (2F/πj)|sin πjd| = (2 × {}/{k}π) |sin({k}π × {})| = {} N. (It is zero at every multiple \
             of 1/d.)",
            sig(f),
            sig(d),
            n3(a)
        ),
        "N",
    )
    .setup(ForcingTrial {
        wave_amplitude: f,
        duty: d,
        harmonics: 8,
        ..wave(Wave::Pulses)
    })
}

fn rectified_sag(rng: &mut dyn Draw) -> Question<ForcingTrial> {
    let f = pick(rng, &[1.0, 2.0, 5.0, 10.0]);
    let k = pick(rng, &[100.0, 400.0, 1000.0]);
    let sag = 2.0 * f / (PI * k);
    Question::number(
        format!(
            "A rectified sine force F|sin πt/T| with F = {} N acts on a {} N/m spring. About what mean deflection \
             does the mass swing around?",
            sig(f),
            sig(k)
        ),
        1e3 * sag,
        format!(
            "The mean of F|sin| is 2F/π = {} N, and the mean only sags the spring (H(0) = 1/k): {} mm.",
            n3(2.0 * f / PI),
            n3(1e3 * sag)
        ),
        "mm",
    )
    .setup(ForcingTrial {
        wave_amplitude: f,
        stiffness: k,
        tab: TAB_HARM,
        ..wave(Wave::Rectified)
    })
}

fn harmonic_resonance(rng: &mut dyn Draw) -> Question<ForcingTrial> {
    let f = pick(rng, &[1.0, 2.0, 5.0]);
    let zeta = pick(rng, &[0.01, 0.02, 0.05]);
    let n = pick(rng, &[3.0, 5.0]) as usize;
    let o = osc(1.0, 400.0, rounded(2.0 * zeta * 20.0, 3));
    let f0 = rounded(o.natural_hz() / n as f64, 3);
    let h = o.receptance(&[n as f64 * f0])[0].norm();
    let x = 4.0 * f / (PI * n as f64) * h;
    let ordinal = if n == 3 { "3rd".to_string() } else { format!("{n}th") };
    Question::number(
        format!(
            "A ±{} N square wave at {} Hz drives a 1 kg mass on 400 N/m with c = {} N·s/m (f<sub>n</sub> = {} Hz). \
             How large is the response at its {ordinal} harmonic?",
            sig(f),
            n3(f0),
            n3(o.damping()),
            n3(o.natural_hz())
        ),
        1e3 * x,
        format!(
            "The {ordinal} harmonic, 4F/{n}π = {} N, lands on f<sub>n</sub>, where |H| ≈ 1/cω<sub>n</sub> = {} m/N: {} \
             mm. The force runs at a {n}th of the natural frequency and still resonates it.",
            n3(4.0 * f / (PI * n as f64)),
            n3(h),
            n3(1e3 * x)
        ),
        "mm",
    )
    .tolerance(0.03)
    .setup(ForcingTrial {
        wave_amplitude: f,
        freq_hz: f0,
        damping: o.damping(),
        harmonics: n + 2,
        ..wave(Wave::Square)
    })
}

fn impulse_lines(rng: &mut dyn Draw) -> Question<ForcingTrial> {
    let blow = pick(rng, &[0.1, 0.2, 0.5, 1.0]);
    let f0 = pick(rng, &[1.0, 2.0, 5.0, 10.0]);
    let a = 2.0 * blow * f0;
    Question::number(
        format!(
            "A hammer strikes a blow of {} N·s {} times a second. How large is each of its harmonics?",
            sig(blow),
            sig(f0)
        ),
        a,
        format!(
            "An impulse train is I/T + (2I/T) Σ cos jω₀t: every harmonic the same, 2I/T = 2 × {} × {} = {} N (the \
             mean is half that).",
            sig(blow),
            sig(f0),
            n3(a)
        ),
        "N",
    )
    .setup(ForcingTrial {
        wave_amplitude: blow,
        freq_hz: f0,
        harmonics: 8,
        ..wave(Wave::Impulses)
    })
}

fn square_at_half(_rng: &mut dyn Draw) -> Question<ForcingTrial> {
    Question::choice(
        "A square wave drives an oscillator at exactly half its natural frequency. Does any harmonic resonate it?"
            .to_string(),
        0,
        "No: a square wave has odd harmonics only (it repeats upside down every half period), so nothing lands on \
         2f₀ = f<sub>n</sub>. A sawtooth there would resonate through its second harmonic."
            .to_string(),
        &strings(&[
            "No: it has no even harmonics",
            "Yes: its 2nd harmonic",
            "Yes: every harmonic adds up",
        ]),
        &[
            "",
            "A square wave has no 2nd harmonic: it repeats upside down every half period, which cancels its even \
             harmonics. A sawtooth's 2nd would resonate it.",
            "Only a harmonic at f<sub>n</sub> resonates it, and the one that would land there, the 2nd, a square wave \
             doesn't have.",
        ],
    )
    .predict(ForcingTrial {
        tune: 2,
        harmonics: 9,
        ..wave(Wave::Square)
    })
}

fn fastest_falling(_rng: &mut dyn Draw) -> Question<ForcingTrial> {
    Question::choice(
        "Of these waves at the same height, which one's 9th harmonic is the smallest?".to_string(),
        0,
        "The triangle's: it has no jump, only kinks, so its harmonics fall as 1/k² (1/81 here). The square's and the \
         sawtooth's jumps make theirs fall as 1/k, and an impulse train's don't fall at all."
            .to_string(),
        &strings(&["Triangle", "Square wave", "Sawtooth", "Impulse train"]),
        &[
            "",
            "A square wave jumps, and a jump's harmonics fall only as 1/k (1/9 here). The triangle has kinks, not \
             jumps, so its fall as 1/k².",
            "A sawtooth jumps once a period, so its harmonics fall as 1/k, as the square's do; the triangle's fall as \
             1/k².",
            "An impulse train's harmonics don't fall at all: every one is the same height.",
        ],
    )
    .predict(ForcingTrial {
        harmonics: 9,
        ..wave(Wave::Triangle)
    })
}

fn gibbs(_rng: &mut dyn Draw) -> Question<ForcingTrial> {
    Question::choice(
        "A square wave's Fourier series is cut at 5 harmonics, then at 50. What happens to its overshoot at the \
         jumps?"
            .to_string(),
        0,
        "It stays about 9 % of the jump (Gibbs), only narrower: the series never matches a jump, it just squeezes the \
         ripple toward it."
            .to_string(),
        &strings(&[
            "It stays about 9 %, only narrower",
            "It shrinks to nothing",
            "It shrinks to a tenth",
        ]),
        &[
            "",
            "The series matches the wave everywhere but at the jump, yet the overshoot beside the jump never goes: it \
             stays about 9 % of the jump, only squeezed closer (Gibbs).",
            "The ripple gets ten times narrower, not lower: its height stays about 9 % of the jump.",
        ],
    )
    .predict(ForcingTrial {
        harmonics: 50,
        ..wave(Wave::Square)
    })
}

fn speed_spec(rng: &mut dyn Draw) -> Question<ForcingTrial> {
    let f = pick(rng, &[1.0, 2.0, 5.0]);
    let zeta = pick(rng, &[0.01, 0.02]);
    let c = rounded(2.0 * zeta * 20.0, 3);
    let fn_hz = osc(1.0, 400.0, c).natural_hz();
    let (lo, hi) = (rounded(fn_hz / 3.6, 3), rounded(fn_hz / 1.6, 3));
    let design = rounded(fn_hz / 2.0, 3);
    let most = rounded(
        1.15 * 1e3
            * swing(&ForcingTrial {
                wave_amplitude: f,
                freq_hz: design,
                damping: c,
                ..ForcingTrial::default()
            }),
        2,
    );
    let goal = move |t: &ForcingTrial| {
        let hz = t.wave_hz();
        vec![
            kept("The mass", t.mass, 1.0, "kg"),
            kept("The spring", t.stiffness, 400.0, "N/m"),
            kept("The damper", t.damping, c, "N·s/m"),
            Requirement {
                wanted: format!("A ±{} N square wave", sig(f)),
                now: format!("{}, {}", t.wave.label(), n3(t.wave_amplitude)),
                met: t.wave == Wave::Square && (t.wave_amplitude - f).abs() <= 0.005 * f,
                given: false,
            },
            Requirement {
                wanted: format!("Its frequency between {} and {} Hz", n3(lo), n3(hi)),
                now: format!("{} Hz", n3(hz)),
                met: lo <= hz && hz <= hi,
                given: false,
            },
            at_most("The steady swing", 1e3 * swing(t), most, "mm"),
        ]
    };
    let at = |freq_hz: f64| ForcingTrial {
        wave_amplitude: f,
        freq_hz,
        damping: c,
        harmonics: 9,
        tab: TAB_HARM,
        ..wave(Wave::Square)
    };
    Question::spec(
        format!(
            "A machine's ±{} N square-wave force can run anywhere from {} to {} Hz. It shakes a 1 kg mass on 400 N/m \
             with c = {} N·s/m (f<sub>n</sub> = {} Hz). Pick a speed where the mass's steady swing stays within ±{} \
             mm.",
            sig(f),
            n3(lo),
            n3(hi),
            n3(c),
            n3(fn_hz),
            number(most, 2)
        ),
        format!(
            "Each odd harmonic jf₀ must keep off f<sub>n</sub>: f₀ = f<sub>n</sub>/3 = {} Hz puts the 3rd on it, \
             f<sub>n</sub>/5 the 5th, and so on, each ringing the mass. f<sub>n</sub>/2 = {} Hz, say, puts none near \
             it: a square wave has no even harmonics, and its 1st is still below resonance.",
            n3(fn_hz / 3.0),
            n3(fn_hz / 2.0)
        ),
        at(rounded(fn_hz / 3.0, 3)),
        Box::new(goal),
        at(design),
    )
}

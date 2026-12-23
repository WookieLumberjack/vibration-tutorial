//! Vibration isolation's practice problems, as `course/isolation_trials.py`'s `PROBLEMS`: each question's numbers
//! printed round, its answer worked from them as printed. The page's machine is 100 kg with a 0.01 kg·m unbalance
//! (the trials and the problems keep it).
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/isolation_problems.json`, made from the Python's draws. A problem's title, hint and figure are the
//! export's (`native/data/isolation_page.json`).

use crate::isolation::{G, Isolator, deflection_for};
use crate::isolation_trials::{IsolationTrial, TAB_CHART, TAB_FORCE, TAB_T};
use crate::oscillator::TWO_PI;
use crate::practice::{Draw, Problem, Question, at_most, kept, number, pick, rounded};
use crate::text;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<IsolationTrial>; 8] = [
    Problem {
        key: "mount-frequency",
        make: mount_frequency,
    },
    Problem {
        key: "transmissibility",
        make: transmissibility,
    },
    Problem {
        key: "sag-for",
        make: sag_for,
    },
    Problem {
        key: "stiff-or-soft",
        make: stiff_or_soft,
    },
    Problem {
        key: "damping-above",
        make: damping_above,
    },
    Problem {
        key: "isolate-spec",
        make: isolate_spec,
    },
    Problem {
        key: "trade-off-spec",
        make: trade_off_spec,
    },
    Problem {
        key: "block-spec",
        make: block_spec,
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

fn iso(rpm: f64, deflection_mm: f64, zeta: f64) -> Isolator {
    Isolator {
        rpm,
        deflection: 1e-3 * deflection_mm,
        zeta,
        ..Isolator::default()
    }
}

fn mount_frequency(rng: &mut dyn Draw) -> Question<IsolationTrial> {
    let sag = pick(rng, &[0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 20.0]);
    let f_n = iso(1500.0, sag, 0.05).natural_hz();
    Question::number(
        format!(
            "A machine sags {} mm on its mounts. What is its natural frequency on them?",
            sig(sag)
        ),
        f_n,
        format!(
            "k = Mg/δ, so ω<sub>n</sub> = √(k/M) = √(g/δ), whatever the machine weighs: f<sub>n</sub> = \
             √(9.81/{})/2π = {} Hz (15.76/√δ with δ in mm).",
            n3(1e-3 * sag),
            n3(f_n)
        ),
        "Hz",
    )
    .setup(IsolationTrial {
        deflection_mm: sag,
        tab: TAB_T,
        ..IsolationTrial::default()
    })
}

fn transmissibility(rng: &mut dyn Draw) -> Question<IsolationTrial> {
    let sag = pick(rng, &[2.0, 3.0, 5.0, 8.0, 10.0]);
    let rpm = pick(rng, &[900.0, 1200.0, 1500.0, 1800.0, 3000.0]);
    let zeta = pick(rng, &[0.02, 0.05, 0.1, 0.2]);
    let i = iso(rpm, sag, zeta);
    let r = i.speed_hz() / i.natural_hz();
    let t = i.at_speed().2;
    Question::number(
        format!(
            "A machine runs at {} rpm on mounts that sag {} mm, with ζ = {}. What percentage of its unbalance's \
             force reaches the floor?",
            sig(rpm),
            sig(sag),
            sig(zeta)
        ),
        100.0 * t,
        format!(
            "f<sub>n</sub> = 15.76/√{} = {} Hz and the speed is {} Hz, so r = {}; T = √(1 + (2ζr)²)/√((1 − r²)² + \
             (2ζr)²) = {}: {} %.",
            sig(sag),
            n3(i.natural_hz()),
            n3(i.speed_hz()),
            n3(r),
            n3(t),
            n3(100.0 * t)
        ),
        "%",
    )
    .tolerance(0.03)
    .setup(IsolationTrial {
        deflection_mm: sag,
        rpm,
        zeta,
        tab: TAB_T,
        ..IsolationTrial::default()
    })
}

fn sag_for(rng: &mut dyn Draw) -> Question<IsolationTrial> {
    let rpm = pick(rng, &[600.0, 900.0, 1200.0, 1500.0, 1800.0, 3000.0]);
    let isolation = pick(rng, &[0.8, 0.9, 0.95]);
    let sag = deflection_for(rpm / 60.0, isolation).expect("an isolation in (0, 1)");
    let t = 1.0 - isolation;
    let r = (1.0 + 1.0 / t).sqrt();
    Question::number(
        format!(
            "Undamped mounts are to isolate {} % of a machine's unbalance at {} rpm. How far must they sag under it?",
            sig(100.0 * isolation),
            sig(rpm)
        ),
        1e3 * sag,
        format!(
            "Undamped and above √2 f<sub>n</sub>, T = 1/(r² − 1) = {}, so r = √(1 + 1/T) = {}: f<sub>n</sub> = {}/{} \
             = {} Hz, and δ = g/(2πf<sub>n</sub>)² = {} mm.",
            n3(t),
            n3(r),
            n3(rpm / 60.0),
            n3(r),
            n3(rpm / 60.0 / r),
            n3(1e3 * sag)
        ),
        "mm",
    )
    .setup(IsolationTrial {
        deflection_mm: rounded(1e3 * sag, 3),
        rpm,
        zeta: 0.0,
        tab: TAB_CHART,
        ..IsolationTrial::default()
    })
}

fn stiff_or_soft(rng: &mut dyn Draw) -> Question<IsolationTrial> {
    let rpm = pick(rng, &[900.0, 1500.0, 3000.0]);
    let ratio = pick(rng, &[0.6, 0.8, 1.1, 2.0, 3.0, 4.0]);
    let f_n = rpm / 60.0 / ratio;
    let sag = rounded(1e3 * G / (TWO_PI * f_n).powi(2), 2);
    let i = iso(rpm, sag, 0.05);
    let t = i.at_speed().2;
    let r = i.speed_hz() / i.natural_hz();
    let more = if t > 1.0 {
        String::new()
    } else {
        format!(
            "Mounts amplify only below √2 f<sub>n</sub>, and here r = {} is above it.",
            n3(r)
        )
    };
    let less = if t <= 1.0 {
        String::new()
    } else {
        format!(
            "Mounts isolate only above √2 f<sub>n</sub>, and here r = {} is below it.",
            n3(r)
        )
    };
    let same = format!("The force is the same only at r = √2 exactly; here r = {}.", n3(r));
    Question::choice(
        format!(
            "A machine running at {} rpm is put on mounts that sag {} mm (ζ = 0.05). Does more or less force reach \
             the floor than if it were bolted down?",
            sig(rpm),
            number(sag, 2)
        ),
        if t > 1.0 { 0 } else { 1 },
        format!(
            "f<sub>n</sub> = 15.76/√{} = {} Hz, so the speed is r = {} times it, {} √2: T = {}. Only above √2 \
             f<sub>n</sub> does a mount isolate.",
            number(sag, 2),
            n3(i.natural_hz()),
            n3(r),
            if r < 2f64.sqrt() { "below" } else { "above" },
            n3(t)
        ),
        &strings(&["More: the mounts amplify it", "Less: the mounts isolate it", "The same"]),
        &[&more, &less, &same],
    )
    .predict(IsolationTrial {
        deflection_mm: sag,
        rpm,
        tab: TAB_T,
        ..IsolationTrial::default()
    })
}

fn damping_above(rng: &mut dyn Draw) -> Question<IsolationTrial> {
    let zeta = pick(rng, &[0.2, 0.3, 0.5]);
    let before = iso(1500.0, 5.0, 0.05).at_speed().2;
    let after = iso(1500.0, 5.0, zeta).at_speed().2;
    Question::choice(
        format!(
            "A machine at 1500 rpm on mounts that sag 5 mm (f<sub>n</sub> = 7 Hz, well below its 25 Hz) has ζ = \
             0.05. The mounts are changed for ones that sag the same but have ζ = {}. What happens to the force on \
             the floor while it runs?",
            sig(zeta)
        ),
        0,
        format!(
            "It rises: T goes from {} % to {} %. Above √2 f<sub>n</sub> the damper pushes on the floor in \
             proportion to the speed; damping only helps near resonance, at start-up.",
            n3(100.0 * before),
            n3(100.0 * after)
        ),
        &strings(&["It rises", "It falls", "It stays the same"]),
        &[
            "",
            "Damping helps only near resonance, at start-up. Above √2 f<sub>n</sub> the damper's force grows with \
             the speed and goes straight to the floor, so more of it lets more through.",
            "The damper's force adds to the spring's on the floor: above √2 f<sub>n</sub>, more damping lets more \
             through.",
        ],
    )
    .predict(IsolationTrial {
        zeta,
        tab: TAB_T,
        ..IsolationTrial::default()
    })
}

fn isolate_spec(rng: &mut dyn Draw) -> Question<IsolationTrial> {
    let rpm = pick(rng, &[900.0, 1200.0, 1500.0, 1800.0, 3000.0]);
    let isolation = pick(rng, &[0.8, 0.9, 0.95]);
    let allowed = 100.0 * (1.0 - isolation);
    let need = 1e3 * deflection_for(rpm / 60.0, isolation).expect("an isolation in (0, 1)"); // mm, undamped
    let design = rounded(1.2 * need, 2);
    let most = rounded(design * pick(rng, &[1.3, 1.6]), 2);
    let t = 100.0 * iso(rpm, design, 0.05).at_speed().2;
    let goal = move |s: &IsolationTrial| {
        vec![
            kept("The speed", s.rpm, rpm, "rpm"),
            at_most(
                "The force reaching the floor, T",
                100.0 * s.isolator().at_speed().2,
                allowed,
                "%",
            ),
            at_most("The mounts' sag", s.deflection_mm, most, "mm"),
        ]
    };
    let at = |deflection_mm: f64| IsolationTrial {
        rpm,
        deflection_mm,
        tab: TAB_CHART,
        ..IsolationTrial::default()
    };
    Question::spec(
        format!(
            "The machine runs at {} rpm and sits on stiff mounts. Choose mounts so no more than {} % of its \
             unbalance's force reaches the floor ({} % isolation), without letting it sag more than {} mm (any more \
             and its pipes won't line up).",
            sig(rpm),
            sig(allowed),
            sig(100.0 * isolation),
            number(most, 2)
        ),
        format!(
            "Undamped, T = 1/(r² − 1) = {} needs r = {}, so a sag of at least {} mm; damping costs a little, so take \
             a little more: {} mm with ζ = 0.05 lets {} % through. The Design chart's <i>Use that sag</i> gives the \
             undamped sag for an isolation.",
            sig(1.0 - isolation),
            n3((1.0 + 1.0 / (1.0 - isolation)).sqrt()),
            n3(need),
            number(design, 2),
            n3(t)
        ),
        at(rounded(0.3 * need, 2)),
        Box::new(goal),
        at(design),
    )
}

fn trade_off_spec(rng: &mut dyn Draw) -> Question<IsolationTrial> {
    let rpm = pick(rng, &[1200.0, 1500.0, 1800.0, 3000.0]);
    let sag = pick(rng, &[3.0, 5.0, 8.0, 10.0]);
    let zeta = pick(rng, &[0.1, 0.15, 0.2, 0.25]);
    let i = iso(rpm, sag, zeta);
    let peak = rounded(1.1 * i.peak_transmissibility(), 2);
    let allowed = rounded(1.15 * 100.0 * i.at_speed().2, 2);
    let goal = move |s: &IsolationTrial| {
        let now = s.isolator();
        vec![
            kept("The speed", s.rpm, rpm, "rpm"),
            at_most("T's peak, at any speed", now.peak_transmissibility(), peak, ""),
            at_most("T at the running speed", 100.0 * now.at_speed().2, allowed, "%"),
            at_most("The mounts' sag", s.deflection_mm, sag, "mm"),
        ]
    };
    let at = |zeta: f64| IsolationTrial {
        rpm,
        deflection_mm: sag,
        zeta,
        tab: TAB_FORCE,
        ..IsolationTrial::default()
    };
    Question::spec(
        format!(
            "The machine runs at {} rpm on mounts that sag {} mm, with hardly any damping (ζ = 0.02): it shakes the \
             floor as it runs up through their resonance. Tune the mounts so the transmissibility never exceeds {} \
             at any speed, while at {} rpm no more than {} % of the force reaches the floor. The mounts may sag {} \
             mm at most.",
            sig(rpm),
            sig(sag),
            number(peak, 2),
            sig(rpm),
            number(allowed, 2),
            sig(sag)
        ),
        format!(
            "Damping lowers the peak (about 1/2ζ) but raises T at speed (the damper's force grows with the speed), \
             so there's a window: ζ = {} at {} mm gives a peak of {} and {} % at speed. Less sag (stiffer mounts) \
             only makes T at speed worse.",
            sig(zeta),
            sig(sag),
            n3(i.peak_transmissibility()),
            n3(100.0 * i.at_speed().2)
        ),
        at(0.02),
        Box::new(goal),
        at(zeta),
    )
}

fn block_spec(rng: &mut dyn Draw) -> Question<IsolationTrial> {
    let rpm = pick(rng, &[900.0, 1200.0, 1500.0, 1800.0]);
    let sag = pick(rng, &[2.0, 3.0, 5.0]);
    let block = pick(rng, &[50.0, 100.0, 200.0, 300.0]);
    let i = Isolator {
        block,
        ..iso(rpm, sag, 0.05)
    };
    let most = rounded(1.1 * 1e6 * i.at_speed().0, 2);
    let r2 = (i.speed_hz() / i.natural_hz()).powi(2);
    let least = 0.01 * r2 / ((r2 - 1.0) * 1e-6 * most) - 100.0;
    let goal = move |s: &IsolationTrial| {
        vec![
            kept("The speed", s.rpm, rpm, "rpm"),
            kept("The machine's mass", s.mass, 100.0, "kg"),
            kept("Its unbalance", s.unbalance, 0.01, "kg·m"),
            kept("The mounts' sag", s.deflection_mm, sag, "mm"),
            at_most("The machine's motion", 1e6 * s.isolator().at_speed().0, most, "µm"),
        ]
    };
    let at = |block: f64| IsolationTrial {
        rpm,
        deflection_mm: sag,
        block,
        tab: TAB_T,
        ..IsolationTrial::default()
    };
    Question::spec(
        format!(
            "The 100 kg machine (0.01 kg·m of unbalance) runs at {} rpm on mounts that sag {} mm. It swings too much \
             for the pipes bolted to it: bring its motion down to ±{} µm, keeping the mounts' sag (they're stiffened \
             to suit whatever they carry).",
            sig(rpm),
            sig(sag),
            number(most, 2)
        ),
        format!(
            "High above resonance the mounts hardly hold the machine: it swings about its center of mass, X = \
             m<sub>e</sub>e r²/((M + B)(r² − 1)) with r² = {} fixed by the sag. So it needs M + B ≥ 0.01 × {}/({} × \
             {}×10<sup>−6</sup>): an inertia block of at least {} kg. A {} kg block gives ±{} µm.",
            n3(r2),
            n3(r2),
            n3(r2 - 1.0),
            number(most, 2),
            number(least.max(0.0), 2),
            sig(block),
            n3(1e6 * i.at_speed().0)
        ),
        at(0.0),
        Box::new(goal),
        at(block),
    )
}

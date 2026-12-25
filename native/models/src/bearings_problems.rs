//! The Bearings page's practice problems, as `course/bearings_trials.py`'s `PROBLEMS`: each question's numbers
//! printed round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/bearings_problems.json`, made from the Python's draws. A problem's title and hint are the export's
//! (`native/data/bearings_page.json`).

use crate::bearings_trials::BearingsTrial;
use crate::fluid_bearing::{JournalBearing, attitude, eccentricity};
use crate::magnetic_bearing::MagneticBearing;
use crate::practice::{Draw, Problem, Question, Requirement, at_least, at_most, kept, pick, rounded};
use crate::rotor_modes::{JOURNAL, stability_onset};
use crate::rotor_simulator::RPM;
use crate::text::number;

/// The speeds `stability_onset` sweeps by default.
const ONSET_SPEEDS: usize = 121;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<BearingsTrial>; 6] = [
    Problem {
        key: "attitude",
        make: attitude_angle,
    },
    Problem {
        key: "eccentricity",
        make: where_it_sits,
    },
    Problem {
        key: "magnet-gain",
        make: min_gain,
    },
    Problem {
        key: "below-whip",
        make: below_whip,
    },
    Problem {
        key: "net-stiffness",
        make: net_stiffness,
    },
    Problem {
        key: "skew",
        make: skew,
    },
];

/// `view_models.text.number` at its default three figures.
fn n(x: f64) -> String {
    number(x, 3)
}

fn attitude_angle(draw: &mut dyn Draw) -> Question<BearingsTrial> {
    let eps = pick(draw, &[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]);
    let chi = attitude(eps).to_degrees();
    Question::number(
        format!(
            "A short plain journal bearing carries its load with the journal {}% of its clearance off center (ε = \
             {}). How far round from the load line, in degrees, does the journal sit?",
            n(100.0 * eps),
            n(eps)
        ),
        chi,
        format!(
            "tan χ = π√(1 − ε²)/(4ε) = {}, so χ = {}°, turned the way the shaft spins.",
            n(chi.to_radians().tan()),
            n(chi)
        ),
        "°",
    )
}

fn where_it_sits(draw: &mut dyn Draw) -> Question<BearingsTrial> {
    let load = pick(draw, &[5.0, 10.0, 20.0]);
    let rpm = pick(draw, &[1000.0, 2000.0, 3000.0]);
    let mu = pick(draw, &[0.01, 0.03]);
    let f = JournalBearing {
        viscosity: mu,
        load,
        ..Default::default()
    };
    let ss = f.modified_sommerfeld(rpm / RPM);
    let eps = eccentricity(ss);
    Question::number(
        format!(
            "A short plain bearing, D = 10 mm, L = 5 mm, c = 15 µm, with oil of {} mPa·s, carries {} N at {} rpm. Its \
             Ocvirk number S<sub>s</sub> = DΩμL³/(8Wc²) is {}. What is its eccentricity ε?",
            n(mu * 1e3),
            n(load),
            n(rpm),
            n(ss)
        ),
        eps,
        format!(
            "Solve S<sub>s</sub>ε√(π²(1 − ε²) + 16ε²) = (1 − ε²)² for ε: ε = {}.",
            n(eps)
        ),
        "",
    )
    .tolerance(0.02)
}

fn min_gain(draw: &mut dyn Draw) -> Question<BearingsTrial> {
    let gap = pick(draw, &[0.5e-3, 1e-3]);
    let bias = pick(draw, &[0.5, 1.0, 2.0]);
    let m = MagneticBearing {
        gap,
        bias,
        ..Default::default()
    };
    let kp = m.negative_stiffness() / m.current_gain();
    Question::number(
        format!(
            "A magnet pair with air gaps of {} mm and a bias of {} A has a negative stiffness k<sub>m</sub> = {} N/m \
             and a current gain k<sub>i</sub> = {} N/A. What is the least proportional gain k<sub>p</sub> (A/mm) that \
             holds the journal?",
            n(gap * 1e3),
            n(bias),
            n(m.negative_stiffness()),
            n(m.current_gain())
        ),
        kp / 1e3,
        format!(
            "The current has to push back harder than the magnets pull: k<sub>i</sub>k<sub>p</sub> &gt; \
             k<sub>m</sub>, so k<sub>p</sub> &gt; k<sub>m</sub>/k<sub>i</sub> = {} A/mm: i<sub>0</sub>/s<sub>0</sub>, \
             whatever the magnets' size and turns. (The integral's and the amplifier's lags ask for a little more.)",
            n(kp / 1e3)
        ),
        "A/mm",
    )
}

/// The rpm the trial's rotor first whips at, up to 12,000 rpm (infinite if it doesn't).
fn onset(t: &BearingsTrial) -> f64 {
    match stability_onset(&t.system(), 12_000.0 / RPM, ONSET_SPEEDS) {
        Ok(Some(o)) => o.omega * RPM,
        _ => f64::INFINITY,
    }
}

fn below_whip(draw: &mut dyn Draw) -> Question<BearingsTrial> {
    let run = pick(draw, &[4000.0, 4500.0, 5000.0]);
    let lowest = rounded(1.05 * run, 3);
    let goal = move |t: &BearingsTrial| -> Vec<Requirement> {
        let s = t.system();
        let f = s.bearing_a.film.expect("the journal-bearing rotor");
        let eps = f.with_load(s.bearing_loads().0.abs()).on_rotor(run / RPM).eccentricity;
        vec![
            kept("Disk mass", s.disc_mass, 1.0, "kg"),
            kept("Journal diameter D", f.diameter * 1e3, 10.0, "mm"),
            kept("Oil viscosity", f.viscosity * 1e3, 30.0, "mPa·s"),
            at_least("The whip's onset", onset(t), lowest, "rpm"),
            at_most("The journal's eccentricity at the running speed", eps, 0.8, ""),
        ]
    };
    let setup = BearingsTrial {
        preset: JOURNAL.into(),
        target_rpm: Some(run),
        ..Default::default()
    };
    let design = BearingsTrial {
        bearing_length: Some(2.5e-3),
        clearance: Some(25e-6),
        ..setup.clone()
    };
    Question::spec(
        format!(
            "The 1 kg rotor in its plain bearings (D = 10 mm, oil of 30 mPa·s) is to run at {} rpm, its oil whip's \
             onset at least 5% above that ({} rpm), the journal no more than 0.8 of its clearance off center there. \
             Choose the bearings' clearance and length.",
            n(run),
            n(lowest)
        ),
        "A heavily loaded film resists whirl: the journal sits low in its clearance, where the film's direct \
         stiffness and damping outgrow its sideways push. So a shorter or looser bearing, carrying the same load on \
         less film, whips later, but sinks nearer the wall. L = 2.5 mm with c = 25 µm whips only at 5720 rpm, the \
         journal at ε = 0.73 to 0.76."
            .into(),
        setup,
        Box::new(goal),
        design,
    )
}

fn net_stiffness(draw: &mut dyn Draw) -> Question<BearingsTrial> {
    let bias = pick(draw, &[0.5, 1.0, 2.0]);
    let kp = pick(draw, &[3.0, 3.5, 5.0]);
    let m = MagneticBearing {
        bias,
        ..Default::default()
    };
    let (km, ki) = (rounded(m.negative_stiffness(), 3), rounded(m.current_gain(), 3)); // as printed
    let net = ki * kp * 1e3 - km;
    Question::number(
        format!(
            "A magnet pair with 1 mm air gaps and a bias of {} A has a negative stiffness k<sub>m</sub> = {} N/m and \
             a current gain k<sub>i</sub> = {} N/A. Run with a proportional gain of {} A/mm, what stiffness (kN/m) \
             does the bearing hold the journal with?",
            n(bias),
            n(km),
            n(ki),
            n(kp)
        ),
        net / 1e3,
        format!(
            "The current pushes back with k<sub>i</sub>k<sub>p</sub> and the magnets pull with k<sub>m</sub>: \
             k<sub>i</sub>k<sub>p</sub> − k<sub>m</sub> = {} × {} − {} = {} kN/m. Below the integral's corner it \
             is stiffer, and the derivative adds the damping.",
            n(ki),
            n(kp * 1e3),
            n(km),
            n(net / 1e3)
        ),
        "kN/m",
    )
}

fn skew(draw: &mut dyn Draw) -> Question<BearingsTrial> {
    let rpm = pick(draw, &[2000.0, 3000.0, 5000.0]);
    let cxx = pick(draw, &[5.0, 10.0, 20.0]);
    let cyy = pick(draw, &[10.0, 20.0, 40.0]);
    let omega = rpm / RPM;
    let skew = 0.5 * omega * (cxx + cyy) * 1e3;
    Question::number(
        format!(
            "A short plain bearing at {} rpm has direct damping coefficients c<sub>xx</sub> = {} and c<sub>yy</sub> = \
             {} kN·s/m. What is its cross-coupling's skew part, k<sub>xy</sub> − k<sub>yx</sub>, in MN/m?",
            n(rpm),
            n(cxx),
            n(cyy)
        ),
        skew / 1e6,
        format!(
            "For the short bearing k<sub>xy</sub> − k<sub>yx</sub> = ½Ω(c<sub>xx</sub> + c<sub>yy</sub>) at every \
             load: Ω = {} rpm = {} rad/s, so ½ × {} × {} = {} MN/m. It is the oil swirling round at half the \
             shaft's speed, λ = ½.",
            n(rpm),
            n(omega),
            n(omega),
            n((cxx + cyy) * 1e3),
            n(skew / 1e6)
        ),
        "MN/m",
    )
}

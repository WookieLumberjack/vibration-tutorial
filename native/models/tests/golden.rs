//! The models against the Python's golden fixtures (`tests/golden/*.json` in the repo, `tests/golden.py` says
//! what they hold): the asymmetric shaft's rotating frame built from the matrices the Python kept, its state
//! matrix, its growth rate on the Python's grid of speeds, and its onset; and the Single oscillator's three live
//! runs (plucked, stiffened and driven; plucked against friction, stick–slip; and with a Zener arm, changed,
//! taken away and put back, then driven), and its damping laws matched at f_n on two oscillators.

use std::path::PathBuf;

use faer::Mat;
use serde_json::Value;
use vib_models::damping_models::{Matched, Model};
use vib_models::live_mass::{COLUMNS, Drive, DriveKind, LiveMass, Params};
use vib_models::rotor::RotatingFrame;
use vib_models::stepping::Stepper;

/// RTOL of the largest in an array, as `tests/golden.py` compares.
const RTOL: f64 = 1e-6;
const RPM: f64 = 60.0 / (2.0 * std::f64::consts::PI);

fn fixture(name: &str) -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        &format!("{name}.json"),
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

/// A number, or a non-finite one spelled as the fixtures do ("nan", "inf", "-inf").
fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {s}")),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(number).collect()
}

fn matrix(v: &Value) -> Mat<f64> {
    let rows: Vec<Vec<f64>> = v.as_array().unwrap().iter().map(numbers).collect();
    Mat::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

fn close(found: &[f64], want: &[f64], what: &str) {
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    let scale = want.iter().fold(0.0_f64, |m, w| m.max(w.abs()));
    for (i, (f, w)) in found.iter().zip(want).enumerate() {
        assert!(
            (f - w).abs() <= RTOL * scale,
            "{what}[{i}]: {f} against {w} (of {scale})"
        );
    }
}

fn shaft() -> (RotatingFrame, Value) {
    let cases = fixture("asymmetric_shaft")["cases"].clone();
    let i = &cases["rotating frame"]["inputs"];
    let r = RotatingFrame::new(
        matrix(&i["M"]),
        matrix(&i["C"]),
        matrix(&i["K"]),
        matrix(&i["H"]),
        matrix(&i["G"]),
        matrix(&i["J"]),
    )
    .unwrap();
    (r, cases)
}

#[test]
fn the_state_matrix_is_the_pythons() {
    let (r, cases) = shaft();
    let case = &cases["rotating frame"];
    let a = r.state_matrix(number(&case["inputs"]["omega"]));
    let want = matrix(&case["outputs"]["A"]);
    let found: Vec<f64> = (0..a.nrows())
        .flat_map(|i| (0..a.ncols()).map(move |j| (i, j)))
        .map(|(i, j)| a[(i, j)])
        .collect();
    let wanted: Vec<f64> = (0..want.nrows())
        .flat_map(|i| (0..want.ncols()).map(move |j| (i, j)))
        .map(|(i, j)| want[(i, j)])
        .collect();
    close(&found, &wanted, "A_r");
}

#[test]
fn the_growth_rate_on_the_pythons_grid_is_the_pythons() {
    let (r, cases) = shaft();
    let case = &cases["growth_rate"];
    let found: Vec<f64> = numbers(&case["inputs"]["rpm"])
        .iter()
        .map(|rpm| r.growth_rate(rpm / RPM).unwrap())
        .collect();
    close(&found, &numbers(&case["outputs"]), "growth_rate");
}

#[test]
fn the_onset_and_the_bands_end_are_the_pythons() {
    let (r, cases) = shaft();
    let case = &cases["stability_onset"];
    let onset = r
        .onset(number(&case["inputs"]["omega_max"]), 121)
        .unwrap()
        .expect("unstable in the band");
    // Both bisect the damping ratio's crossing to 1e-3 rad/s, from modes found two ways: within 2e-3.
    assert!(
        (onset.omega - number(&case["outputs"]["omega"])).abs() < 2e-3,
        "{onset:?}"
    );
    assert!((onset.end - number(&case["outputs"]["end"])).abs() < 2e-3, "{onset:?}");
}

fn live_params(v: &Value) -> Params {
    Params {
        mass: number(&v["mass"]),
        stiffness: number(&v["stiffness"]),
        damping: number(&v["damping"]),
        friction: number(&v["friction"]),
        static_ratio: number(&v["static_ratio"]),
        arm_stiffness: number(&v["arm_stiffness"]),
        arm_damping: number(&v["arm_damping"]),
    }
}

/// A live run of the Single oscillator (`tests/golden.py`'s steps), its record held to the Python's: every
/// `every`th row's time and each column to RTOL of the column's largest.
fn live_run(name: &str) -> LiveMass {
    let case = &fixture("sdof")["cases"][name];
    let mut live = LiveMass::new(live_params(&case["inputs"]["params"]), Drive::default(), 1_000_000).unwrap();
    for step in case["inputs"]["steps"].as_array().unwrap() {
        if step == "let_go" {
            live.let_go();
        } else if let Some(x) = step.get("hold") {
            live.hold(number(x));
        } else if let Some(p) = step.get("set_params") {
            live.set_params(live_params(p)).unwrap();
        } else if let Some(d) = step.get("set_drive") {
            live.set_drive(Drive {
                on: d["on"].as_bool().unwrap(),
                kind: if d["kind"] == 0 {
                    DriveKind::Force
                } else {
                    DriveKind::Unbalance
                },
                amplitude: number(&d["amplitude"]),
                freq_hz: number(&d["freq_hz"]),
            });
        } else if let Some(a) = step.get("advance") {
            for _ in 0..step["frames"].as_u64().unwrap() {
                live.advance(number(a));
            }
        } else {
            panic!("unknown step {step}");
        }
    }
    let out = &case["outputs"];
    let every = out["every"].as_u64().unwrap() as usize;
    let t = numbers(&out["t"]);
    assert_eq!(
        live.record.len().div_ceil(every),
        t.len(),
        "{name}: the samples recorded"
    );
    let found_t: Vec<f64> = (0..t.len()).map(|i| live.record.t[i * every]).collect();
    close(&found_t, &t, &format!("{name}: t"));
    let rows: Vec<Vec<f64>> = out["columns"].as_array().unwrap().iter().map(numbers).collect();
    for (c, column) in COLUMNS.iter().enumerate() {
        let want: Vec<f64> = rows.iter().map(|r| r[c]).collect();
        let found: Vec<f64> = (0..t.len()).map(|i| live.record.rows[i * every][c]).collect();
        close(&found, &want, &format!("{name}: {column}"));
    }
    live
}

#[test]
fn the_live_run_is_the_pythons() {
    let live = live_run("live run");
    let edits = numbers(&fixture("sdof")["cases"]["live run"]["outputs"]["edits"]);
    close(live.edits(), &edits, "edits");
}

#[test]
fn the_live_run_against_friction_is_the_pythons() {
    live_run("live run, friction");
}

#[test]
fn the_live_run_with_a_zener_arm_is_the_pythons() {
    let live = live_run("live run, Zener");
    let edits = numbers(&fixture("sdof")["cases"]["live run, Zener"]["outputs"]["edits"]);
    close(live.edits(), &edits, "edits");
}

/// A complex array as the fixtures keep it: `{"re": [...], "im": [...]}`.
fn complex(v: &Value) -> (Vec<f64>, Vec<f64>) {
    (numbers(&v["re"]), numbers(&v["im"]))
}

#[test]
fn the_matched_laws_are_the_pythons() {
    let case = &fixture("sdof")["cases"]["matched laws"];
    let oscillators = case["inputs"]["oscillators"].as_array().unwrap();
    for (o, want) in oscillators.iter().zip(case["outputs"].as_array().unwrap()) {
        let m = Matched::new(
            number(&o["mass"]),
            number(&o["stiffness"]),
            number(&o["zeta"]),
            number(&o["amplitude"]),
            number(&o["relax"]),
        )
        .unwrap();
        let (k0, k1, tau) = m.zener().unwrap();
        close(
            &[m.c(), m.eta(), m.friction()],
            &[number(&want["c"]), number(&want["eta"]), number(&want["friction"])],
            "c, η, F_f",
        );
        close(&[k0, k1, tau], &numbers(&want["zener"]), "zener");
        let stop = m.amplitude() * 3.0;
        let (n, at) = vib_models::damping_models::coulomb_stop(m.stiffness(), m.friction(), stop);
        let want_stop = numbers(&want["coulomb_stop"]);
        assert_eq!(n as f64, want_stop[0], "coulomb_stop's half cycles");
        assert!((at - want_stop[1]).abs() <= 1e-9 * stop, "coulomb_stop: {at}");
        let (omega, freqs, t) = (numbers(&want["omega"]), numbers(&want["freqs"]), numbers(&want["t"]));
        for model in Model::ALL {
            let w = &want[model.name()];
            let what = |s: &str| format!("{}: {s}", model.name());
            let k = m.dynamic_stiffness(model, &omega, None).unwrap();
            let (re, im) = complex(&w["dynamic_stiffness"]);
            close(&k.iter().map(|k| k.re).collect::<Vec<_>>(), &re, &what("K'"));
            close(&k.iter().map(|k| k.im).collect::<Vec<_>>(), &im, &what("K''"));
            close(
                &m.loss_factor(model, &omega, None).unwrap(),
                &numbers(&w["loss_factor"]),
                &what("η"),
            );
            let e = m.energy_per_cycle(model, &omega, None).unwrap();
            close(&e, &numbers(&w["energy_per_cycle"]), &what("energy a cycle"));
            let l = m.hysteresis_loop(model, m.omega_n(), 60, None).unwrap();
            close(&l.x, &numbers(&w["loop"]["x"]), &what("loop x"));
            close(&l.force, &numbers(&w["loop"]["force"]), &what("loop force"));
            close(&l.damping, &numbers(&w["loop"]["damping"]), &what("loop damping"));
            let r = m.receptance(model, &freqs, 1.5).unwrap();
            let (re, im) = complex(&w["receptance"]);
            close(&r.iter().map(|r| r.re).collect::<Vec<_>>(), &re, &what("receptance re"));
            close(&r.iter().map(|r| r.im).collect::<Vec<_>>(), &im, &what("receptance im"));
            let x = m.free_decay(model, 2.0 * m.amplitude(), &t).unwrap();
            close(&x, &numbers(&w["free_decay"]), &what("free decay"));
        }
    }
}

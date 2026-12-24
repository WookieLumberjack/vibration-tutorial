//! Model updating's live run against the Python's (`tests/golden/live_updating.json`; `tests/golden.py`'s
//! `live_updating` says what it holds): the two chains under the drive, a grip's change to the model, another mode
//! driven, update presses, other sensors and a reset, the run's state after each.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::live_updating::{Drive, LiveUpdating, PERIODS, Updating};
use vib_models::model_updating::{Errors, Kind, Residuals, Source, measure};

const RTOL: f64 = 1e-7; // the fixture keeps ten figures; the steps' round-off grows past them over a run
const STEP: f64 = 1e-5; // an update's step: J by finite differences of 1e-6

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "live_updating.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {s}")),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        Value::Null => vec![],
        _ => vec![number(v)],
    }
}

fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= rtol * scale.max(1e-300),
            "{what}[{i}]: {g}, the Python's {w}"
        );
    }
}

fn joint(z: &[c64]) -> Vec<f64> {
    z.iter().map(|v| v.re).chain(z.iter().map(|v| v.im)).collect()
}

/// `updated`: the model has taken an update's step, which carries its round-off into everything after.
fn check(live: &LiveUpdating, want: &Value, updated: bool) {
    let action = want["action"].as_str().unwrap();
    let what = |s: &str| format!("{action}: {s}");
    close(
        &what("t"),
        &[live.t, live.h, live.changed_at],
        &[number(&want["t"]), number(&want["h"]), number(&want["changed_at"])],
        1e-12,
    );
    close(&what("marks"), &live.edits, &flat(&want["edits"]), 1e-12);
    // the response is ~1e-4 m; the update moves the model a step's round-off
    let tol = if updated { STEP } else { RTOL };
    close(&what("z"), &live.z, &flat(&want["z"]), tol);
    close(&what("the force"), &[live.force()], &[number(&want["force"])], RTOL);
    assert_eq!(
        live.record.len() as u64,
        want["records"].as_u64().unwrap(),
        "{action}: the record's rows"
    );
    let rows = live.record.len();
    let tail: Vec<f64> = (rows.saturating_sub(3)..rows)
        .flat_map(|i| live.record.row(i).to_vec())
        .collect();
    close(&what("the record's tail"), &tail, &flat(&want["record_tail"]), tol);
    assert_eq!(
        live.drive_periods() as u64,
        want["periods"].as_u64().unwrap(),
        "{action}: the periods"
    );
    match (live.phasors(PERIODS), &want["phasors"]) {
        (None, Value::Null) => {}
        (Some(p), w) if !w.is_null() => {
            assert_eq!(
                p.periods as u64,
                w["periods"].as_u64().unwrap(),
                "{action}: the phasors' periods"
            );
            close(
                &what("the structure's phasors"),
                &joint(&p.structure),
                &flat(&w["structure"]),
                tol,
            );
            close(&what("the model's phasors"), &joint(&p.model), &flat(&w["model"]), tol);
        }
        (got, w) => panic!("{action}: phasors {got:?}, the Python's {w}"),
    }
    let e = &want["errors"];
    let errors = [
        live.errors.mass.clone(),
        live.errors.stiffness.clone(),
        live.errors.damping.clone(),
    ]
    .concat();
    close(
        &what("the errors"),
        &errors,
        &[flat(&e["m"]), flat(&e["k"]), flat(&e["c"])].concat(),
        STEP,
    );
    let history = want["history"].as_array().unwrap();
    assert_eq!(live.history.len(), history.len(), "{action}: the updating's steps");
    for (got, w) in live.history.iter().zip(history) {
        close(&what("θ"), &got.theta, &flat(&w["theta"]), STEP);
        close(&what("the cost"), &[got.cost], &[number(&w["cost"])], STEP);
        close(&what("the singular values"), &got.singular, &flat(&w["singular"]), STEP);
    }
    let names: Vec<String> = live.params().iter().map(|p| p.name()).collect();
    let want_names: Vec<String> = want["params"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert_eq!(names, want_names, "{action}: the parameters");
}

#[test]
fn the_live_run_matches_the_python() {
    let data = fixture();
    let structure = ChainSystem::new(
        vec![1.0, 1.5, 2.0],
        vec![4000.0, 3000.0, 2500.0],
        vec![4.0, 3.0, 5.0],
        vec![0.0; 3],
        1.0,
    )
    .unwrap();
    let wrong = Errors {
        mass: vec![1.0, 1.0, 1.2],
        stiffness: vec![1.0, 1.3, 1.0],
        damping: vec![1.0, 1.0, 2.0],
    };
    let test = measure(&structure, Source::Exact, vec![true; 3], 5, None).unwrap();
    let modes = data["test"].as_array().unwrap();
    assert_eq!(test.modes.len(), modes.len());
    for (m, w) in test.modes.iter().zip(modes) {
        close("the test's fₙ", &[m.fn_hz], &[number(&w["fn_hz"])], 1e-9);
    }
    let mut live = LiveUpdating::new(&structure, &wrong, test.clone(), Drive::default(), Updating::default()).unwrap();
    let steps = data["steps"].as_array().unwrap();
    let mut at = steps.iter();
    let mut next = || at.next().unwrap();
    live.advance(3.0, usize::MAX).unwrap();
    check(&live, next(), false);
    live.set_errors(&Errors {
        mass: vec![1.0, 1.4, 1.2],
        ..wrong.clone()
    })
    .unwrap();
    live.advance(1.5, usize::MAX).unwrap();
    check(&live, next(), false);
    live.set_drive(Drive { mode: 1, force: 2.0 }).unwrap();
    live.advance(2.0, usize::MAX).unwrap();
    check(&live, next(), false);
    assert!(live.update_step().unwrap().is_some());
    live.advance(1.0, usize::MAX).unwrap();
    check(&live, next(), true);
    live.set_updating(Updating {
        kinds: vec![Kind::Mass, Kind::Spring],
        residuals: Residuals::default(),
        regularization: 0.05,
    });
    live.update_step().unwrap();
    live.update_step().unwrap();
    live.advance(2.5, usize::MAX).unwrap();
    check(&live, next(), true);
    live.set_test(test.with_sensors(vec![true, false, true])).unwrap();
    live.advance(1.0, usize::MAX).unwrap();
    check(&live, next(), true);
    live.set_drive(Drive { mode: 7, force: 1.0 }).unwrap();
    live.advance(0.7, usize::MAX).unwrap();
    check(&live, next(), true);
    live.reset().unwrap();
    live.advance(0.5, usize::MAX).unwrap();
    check(&live, next(), true);
}

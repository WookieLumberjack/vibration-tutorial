//! The models against the Python's golden fixtures (`tests/golden/*.json` in the repo, `tests/golden.py` says
//! what they hold): the asymmetric shaft's rotating frame built from the matrices the Python kept, its state
//! matrix, its growth rate on the Python's grid of speeds, and its onset.

use std::path::PathBuf;

use faer::Mat;
use serde_json::Value;
use vib_models::rotor::RotatingFrame;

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

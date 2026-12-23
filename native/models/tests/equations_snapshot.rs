//! The equations at an instant written out, against the Python's (`tests/golden/equations_snapshot.json`;
//! `tests/golden.py` says what it holds): each snapshot made from the same samples, and its rich text, exactly.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::equations_snapshot::{self as es, Piece, bracket, column, html, snapshot_parts};
use vib_models::rotation::{M3, Turning, V3, snapshot};

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "equations_snapshot.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

fn v3(v: &Value) -> V3 {
    std::array::from_fn(|i| f(&v[i]))
}

fn m3(v: &Value) -> M3 {
    std::array::from_fn(|i| v3(&v[i]))
}

fn list<T>(v: &Value, each: fn(&Value) -> T) -> Vec<T> {
    v.as_array().unwrap().iter().map(each).collect()
}

#[test]
fn every_snapshot_is_written_as_the_python_writes_it() {
    let fx = fixture();
    let cases = fx["cases"].as_object().unwrap();
    for (name, case) in cases.iter().filter(|(k, _)| *k != "brackets") {
        let i = &case["inputs"];
        let turning = match i["turning"].as_str().unwrap() {
            "FIXED" => Turning::Fixed,
            "BODY" => Turning::Body,
            _ => Turning::Other,
        };
        let about_z = |w: &V3| -> V3 { [0.0, 0.0, w[2]] };
        let rate: Option<&dyn Fn(&V3) -> V3> = (turning == Turning::Other).then_some(&about_z as &dyn Fn(&V3) -> V3);
        let s = snapshot(
            &list(&i["t"], f),
            &list(&i["body"], m3),
            &list(&i["axes"], m3),
            &list(&i["L"], v3),
            &list(&i["tau"], v3),
            &m3(&i["inertia"]),
            turning,
            i["k"].as_u64().unwrap() as usize,
            rate,
        );
        let parts = snapshot_parts(
            &s,
            i["where"].as_str().unwrap(),
            i["frame_note"].as_str().unwrap(),
            i["turning_note"].as_str().unwrap_or(""),
        );
        assert_eq!(html(&parts), case["html"].as_str().unwrap(), "{name}");
    }
    let want = &cases["brackets"]["html"];
    let eq = html(&[es::Part::Equation(vec![
        Piece::Words("q =".into()),
        Piece::Bracket(column(&[0.9, -0.1, 0.3, 1e-12])),
        Piece::Words("n̂ =".into()),
        Piece::Bracket(column(&[0.0, 2.5e-5, 1.0])),
    ])]);
    assert_eq!(eq, want[0].as_str().unwrap());
    let big = bracket(&[vec![12345.0, 0.0], vec![0.0, -3.0]], true);
    assert_eq!(es::bracket_html(&big), want[1].as_str().unwrap());
    let small = bracket(&[vec![1e-4, 2e-5], vec![2e-5, 3e-4]], true);
    assert_eq!(es::bracket_html(&small), want[2].as_str().unwrap());
}

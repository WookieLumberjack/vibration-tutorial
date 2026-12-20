//! The oscillator against the Python's golden "live run" (tests/golden/sdof.json, `tests/golden.py`): plucked,
//! the spring stiffened mid-run, then the drive switched on; every column of the record, every 10th row, to
//! 1e-6 of each column's largest value.

use serde_json::Value;
use spike_core::oscillator::{Drive, Oscillator, Params, COLUMNS};

fn params(v: &Value) -> Params {
    Params {
        mass: v["mass"].as_f64().unwrap(),
        stiffness: v["stiffness"].as_f64().unwrap(),
        damping: v["damping"].as_f64().unwrap(),
    }
}

#[test]
fn the_live_run_matches_the_python() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/golden/sdof.json");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = &golden["cases"]["live run"];
    let mut osc = Oscillator::new(params(&case["inputs"]["params"]), 1_000_000);
    for step in case["inputs"]["steps"].as_array().unwrap() {
        if step == "let_go" {
            osc.let_go();
        } else if let Some(x) = step.get("hold") {
            osc.hold(x.as_f64().unwrap());
        } else if let Some(p) = step.get("set_params") {
            osc.set_params(params(p));
        } else if let Some(d) = step.get("set_drive") {
            assert_eq!(d["kind"], 0, "the force drive only");
            osc.set_drive(Drive {
                on: d["on"].as_bool().unwrap(),
                amplitude: d["amplitude"].as_f64().unwrap(),
                freq_hz: d["freq_hz"].as_f64().unwrap(),
            });
        } else if let Some(a) = step.get("advance") {
            for _ in 0..step["frames"].as_u64().unwrap() {
                osc.advance(a.as_f64().unwrap());
            }
        } else {
            panic!("unknown step {step}");
        }
    }
    let out = &case["outputs"];
    let every = out["every"].as_u64().unwrap() as usize;
    let t: Vec<f64> = out["t"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let rows: Vec<Vec<f64>> = out["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect()
        })
        .collect();
    assert_eq!(
        osc.record.len().div_ceil(every),
        t.len(),
        "the samples recorded"
    );
    assert_eq!(osc.edits, vec![1.0]);
    for (i, &ti) in t.iter().enumerate() {
        assert!((osc.record.t[i * every] - ti).abs() < 1e-9, "t at row {i}");
    }
    for (c, name) in COLUMNS.iter().enumerate() {
        let scale = rows
            .iter()
            .map(|r| r[c].abs())
            .fold(0.0, f64::max)
            .max(1e-300);
        let worst = rows
            .iter()
            .enumerate()
            .map(|(i, r)| (osc.record.rows[i * every][c] - r[c]).abs() / scale)
            .fold(0.0, f64::max);
        assert!(worst < 1e-6, "{name}: off by {worst:e} of its largest");
    }
}

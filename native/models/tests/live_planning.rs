//! Test planning's live run against the Python's (`tests/golden/live_planning.json`; `tests/golden.py`'s
//! `live_planning` says what it holds): a scripted run's state after each of the reader's changes, its ODS built live
//! and what a test records of it, and that the ODS settles onto the steady response.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::live_planning::{Drive, LivePlanning, MAX_STEPS, PERIODS};
use vib_models::test_planning as tp;

/// The steps' round-off over a run of thousands, past the fixture's ten figures.
const RTOL: f64 = 1e-7;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "live_planning.json",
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
        .filter(|v| v.abs() < 1e299)
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn joint(z: &[c64]) -> Vec<f64> {
    z.iter().map(|v| v.re).chain(z.iter().map(|v| v.im)).collect()
}

fn check(live: &LivePlanning, want: &Value) {
    let what = want["action"].as_str().unwrap();
    close(
        &format!("{what}: t"),
        &[live.t, live.h, live.changed_at],
        &[number(&want["t"]), number(&want["h"]), number(&want["changed_at"])],
        1e-9,
    );
    close(&format!("{what}: edits"), &live.edits, &flat(&want["edits"]), 1e-9);
    close(&format!("{what}: z"), &live.z, &flat(&want["z"]), RTOL);
    // the phase summed step by step: held to the drive's amplitude, not the force's own size near a zero
    let force = number(&want["force"]);
    assert!(
        (live.force() - force).abs() <= 1e-8 * live.drive.force,
        "{what}: force {}, {force}",
        live.force()
    );
    assert_eq!(
        live.record.len() as u64,
        want["records"].as_u64().unwrap(),
        "{what}: records"
    );
    let rows = live.record.len();
    let tail: Vec<f64> = (rows.saturating_sub(3)..rows)
        .flat_map(|i| live.record.row(i).to_vec())
        .collect();
    close(
        &format!("{what}: the record's tail"),
        &tail,
        &flat(&want["record_tail"]),
        RTOL,
    );
    assert_eq!(
        live.drive_periods() as u64,
        want["periods"].as_u64().unwrap(),
        "{what}: periods"
    );
    let ods = live.ods(PERIODS).expect("a whole period in");
    close(&format!("{what}: ODS"), &joint(&ods), &flat(&want["ods"]), RTOL);
    let t = live.measured(PERIODS).expect("measured");
    let t: Vec<c64> = t
        .iter()
        .map(|v| if v.re.is_nan() { c64::new(1e300, v.im) } else { *v })
        .collect();
    close(&format!("{what}: measured"), &joint(&t), &flat(&want["measured"]), RTOL);
    let steady: Vec<c64> = tp::ods(&live.system, live.drive.mass, live.drive.freq)
        .iter()
        .map(|v| v * live.drive.force)
        .collect();
    close(
        &format!("{what}: steady"),
        &joint(&steady),
        &flat(&want["steady"]),
        1e-9,
    );
}

#[test]
fn a_scripted_run_matches_the_python_and_the_ods_settles() {
    let data = fixture();
    let steps = data["steps"].as_array().unwrap();
    let system = ChainSystem::new(
        vec![1.0, 2.0, 0.5, 1.2],
        vec![500.0, 300.0, 800.0, 400.0],
        vec![0.5, 8.0, 0.2, 1.0],
        vec![0.0; 4],
        1.0,
    )
    .unwrap();
    let mut live = LivePlanning::new(
        &system,
        Drive {
            mass: 2,
            freq: 3.0,
            force: 1.5,
        },
        None,
        0,
    )
    .unwrap();
    // one advance a call, as the Python's script: the clock carries what's left of a step
    let run = |live: &mut LivePlanning, s: f64| {
        live.advance(s, MAX_STEPS);
    };
    run(&mut live, 40.0);
    check(&live, &steps[0]);
    let x = live.ods(PERIODS).unwrap();
    let steady: Vec<c64> = tp::ods(&live.system, 2, 3.0)
        .iter()
        .map(|v| v * c64::new(0.0, -1.5)) // the force F sin Ωt's phasor is −iF
        .collect();
    let off = x.iter().zip(&steady).map(|(a, b)| (a - b).norm()).fold(0.0, f64::max);
    let size = steady.iter().map(|v| v.norm()).fold(0.0, f64::max);
    assert!(off < 1e-3 * size, "settled onto H(Ω)F: {off} of {size}");
    let grip = ChainSystem::new(
        vec![1.0, 2.6, 0.5, 1.2],
        vec![500.0, 420.0, 800.0, 400.0],
        vec![0.5, 8.0, 0.2, 1.0],
        vec![0.0; 4],
        1.0,
    )
    .unwrap();
    live.set_system(&grip).unwrap();
    run(&mut live, 1.2);
    check(&live, &steps[1]);
    live.set_drive(Drive {
        mass: 2,
        freq: 4.5,
        force: 1.5,
    })
    .unwrap();
    run(&mut live, 2.0);
    check(&live, &steps[2]);
    live.set_drive(Drive {
        mass: 0,
        freq: 4.5,
        force: 0.5,
    })
    .unwrap();
    run(&mut live, 3.0);
    check(&live, &steps[3]);
    live.set_sensors(&[true, false, true, true]);
    live.set_reference(3);
    run(&mut live, 0.5);
    check(&live, &steps[4]);
    live.set_drive(Drive {
        mass: 9,
        freq: 60.0,
        force: 1.0,
    })
    .unwrap();
    run(&mut live, 0.8);
    check(&live, &steps[5]);
    live.reset().unwrap();
    run(&mut live, 0.6);
    check(&live, &steps[6]);
}

//! Variability's live run against the Python's (`tests/golden/live_ring.json`; `tests/golden.py`'s `live_ring` says
//! what it holds): a scripted run's state after each of the reader's changes, its amplitudes fitted live, a sweep's
//! frequency and peaks, and that the amplitudes settle onto the steady response.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::live_ring::{Drive, LiveRing, MAX_STEPS, PERIODS};
use vib_models::variability::{Ring, forced};

/// The steps' round-off over a run of thousands, past the fixture's ten figures.
const RTOL: f64 = 1e-7;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "live_ring.json",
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

fn check(live: &LiveRing, want: &Value) {
    let what = want["action"].as_str().unwrap();
    close(
        &format!("{what}: t"),
        &[live.t, live.h, live.changed_at, live.drive.freq],
        &[
            number(&want["t"]),
            number(&want["h"]),
            number(&want["changed_at"]),
            number(&want["freq"]),
        ],
        1e-9,
    );
    close(&format!("{what}: edits"), &live.edits, &flat(&want["edits"]), 1e-9);
    close(&format!("{what}: deltas"), &live.deltas, &flat(&want["deltas"]), 1e-9);
    close(&format!("{what}: z"), &live.z, &flat(&want["z"]), RTOL);
    close(&format!("{what}: peaks"), &live.peaks, &flat(&want["peaks"]), RTOL);
    // the phase summed step by step: held to the drive's amplitude
    let forces = flat(&want["forces"]);
    for (g, w) in live.forces().iter().zip(&forces) {
        assert!((g - w).abs() <= 1e-8 * live.drive.force, "{what}: force {g}, {w}");
    }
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
    let x = live.amplitudes(PERIODS).expect("a whole period in");
    close(
        &format!("{what}: amplitudes"),
        &joint(&x),
        &flat(&want["amplitudes"]),
        RTOL,
    );
    let d = live.drive;
    let steady: Vec<f64> = forced(&live.ring, d.engine_order, &[d.freq], &live.deltas)[0]
        .iter()
        .map(|v| v * d.force)
        .collect();
    close(&format!("{what}: steady"), &steady, &flat(&want["steady"]), 1e-9);
}

#[test]
fn a_scripted_run_matches_the_python_and_the_amplitudes_settle() {
    let data = fixture();
    let steps = data["steps"].as_array().unwrap();
    let ring = Ring {
        blades: 6,
        coupling: 0.05,
        mistuning: 0.02,
        seed: 2,
        ..Ring::default()
    };
    let drive = |engine_order, freq, force| Drive {
        engine_order,
        freq,
        force,
        ..Drive::default()
    };
    let mut live = LiveRing::new(ring, drive(2, 16.4, 1.5), None).unwrap();
    // one advance a call, as the Python's script: the clock carries what's left of a step
    let run = |live: &mut LiveRing, s: f64| {
        live.advance(s, MAX_STEPS);
    };
    run(&mut live, 30.0);
    check(&live, &steps[0]);
    let x = live.amplitudes(PERIODS).unwrap();
    let steady: Vec<f64> = forced(&live.ring, 2, &[16.4], &live.deltas)[0]
        .iter()
        .map(|v| v * 1.5)
        .collect();
    let size = steady.iter().fold(0.0f64, |a, v| a.max(*v));
    for (a, b) in x.iter().zip(&steady) {
        assert!(
            (a.norm() - b).abs() < 1e-3 * size,
            "settled onto the steady response: {a} against {b}"
        );
    }
    live.set_blade(1, 0.08).unwrap();
    run(&mut live, 1.2);
    check(&live, &steps[1]);
    live.set_ring(
        Ring {
            coupling: 0.1,
            ..live.ring
        },
        None,
    )
    .unwrap();
    run(&mut live, 2.0);
    check(&live, &steps[2]);
    live.set_drive(drive(2, 17.0, 1.5));
    run(&mut live, 2.0);
    check(&live, &steps[3]);
    live.set_drive(Drive {
        sweep: 0.5,
        to: 17.5,
        ..drive(2, 15.5, 1.5)
    });
    run(&mut live, 3.0);
    check(&live, &steps[4]);
    run(&mut live, 2.5);
    check(&live, &steps[5]);
    assert_eq!(live.edits.len(), 4, "a sweep's own change isn't marked");
    live.set_drive(drive(0, 16.0, 1.0));
    run(&mut live, 1.0);
    check(&live, &steps[6]);
    live.reset();
    run(&mut live, 0.6);
    check(&live, &steps[7]);
}

#[test]
fn a_change_keeps_every_blades_place_and_speed() {
    let mut live = LiveRing::new(Ring::default(), Drive::default(), None).unwrap();
    live.advance(2.0, MAX_STEPS);
    let z = live.z.clone();
    live.set_blade(3, 0.1).unwrap();
    assert_eq!(live.z, z);
    assert_eq!(live.peaks, vec![0.0; 12], "the peaks start again");
    assert!(
        live.set_ring(
            Ring {
                blades: 8,
                ..Ring::default()
            },
            None
        )
        .is_err()
    );
    assert!(live.set_blade(0, -1.0).is_err(), "a spring stiffer than nothing");
}

#[test]
fn a_tuned_ring_drives_a_traveling_wave() {
    // every blade alike: the same amplitude, the phase stepping 2πE/N blade to blade
    let mut live = LiveRing::new(Ring::default(), Drive::default(), None).unwrap();
    live.advance(40.0, MAX_STEPS);
    let x: Vec<c64> = live.amplitudes(PERIODS).unwrap();
    let n = x.len();
    for j in 1..n {
        let step = x[j] / x[j - 1];
        assert!((step.norm() - 1.0).abs() < 1e-3, "blade {j}: {}", step.norm());
        let want = c64::cis(std::f64::consts::TAU * 3.0 / n as f64);
        assert!((step - want).norm() < 1e-3, "blade {j}: {step}");
    }
}

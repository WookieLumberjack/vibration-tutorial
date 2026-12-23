//! The top on a table against the Python's numbers (`tests/golden/sliding_top.json`; `tests/golden.py` says what it
//! holds): round tops' tilts, Jellett's J, E_J, the end and turning spins, the least and rolling tilts and friction's
//! rate; the launch state; and `SlidingSimulator` scripted with the hand's push and spin and a live change, to the
//! rim's event, sample by sample.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::sliding_top::{Event, RoundTop, SlidingSimulator, launch_state};

const RTOL: f64 = 1e-9;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "sliding_top.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {v}")),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

/// Each of `got` within `rtol` of the largest of `want` (NaN where the Python's is).
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: {g}, the Python's NaN");
            continue;
        }
        assert!(
            (g - w).abs() <= rtol * scale.max(1e-300),
            "{what}[{i}]: {g}, the Python's {w}"
        );
    }
}

fn round_top(v: &Value) -> RoundTop {
    RoundTop {
        mass: number(&v["mass"]),
        polar: number(&v["polar"]),
        central: number(&v["central"]),
        offset: number(&v["offset"]),
        radius: number(&v["radius"]),
        friction: number(&v["friction"]),
        gravity: number(&v["gravity"]),
        rim: number(&v["rim"]),
    }
}

#[test]
fn round_tops_match() {
    let f = fixture();
    let theta = flat(&f["theta"]);
    for (name, t) in f["tops"].as_object().unwrap() {
        let top = round_top(&t["top"]);
        let what = |k: &str| format!("{name}: {k}");
        close(
            &what("weight"),
            &[top.weight(), top.alpha(), top.ratio()],
            &[number(&t["weight"]), number(&t["alpha"]), number(&t["ratio"])],
            RTOL,
        );
        assert_eq!(top.inverts(), t["inverts"].as_bool().unwrap(), "{name}");
        let heights: Vec<f64> = [0.0, 0.5, 1.5].iter().map(|th| top.height(*th)).collect();
        close(&what("height"), &heights, &flat(&t["height"]), RTOL);
        close(&what("rim"), &[top.rim_tilt()], &[number(&t["rim_tilt"])], RTOL);
        let j = top.jellett(100.0, 0.2);
        close(&what("J"), &[j], &[number(&t["J"])], RTOL);
        let e: Vec<f64> = theta.iter().map(|th| top.least_energy(j, *th)).collect();
        close(&what("E_J"), &e, &flat(&t["least_energy"]), RTOL);
        close(
            &what("end spins"),
            &[top.end_spin(j, true), top.end_spin(j, false)],
            &flat(&t["end_spin"]),
            RTOL,
        );
        close(
            &what("turning spin"),
            &[top.turning_spin()],
            &[number(&t["turning_spin"])],
            RTOL,
        );
        close(
            &what("least tilt"),
            &[top.least_tilt(j)],
            &[number(&t["least_tilt"])],
            1e-8,
        );
        close(
            &what("rolling tilt"),
            &[top.rolling_tilt()],
            &[number(&t["rolling_tilt"])],
            RTOL,
        );
        close(
            &what("contact rate"),
            &[top.contact_rate()],
            &[number(&t["contact_rate"])],
            RTOL,
        );
        close(&what("launch"), &launch_state(100.0, 0.2), &flat(&t["launch"]), RTOL);
    }
}

#[test]
fn the_simulator_steps_as_the_pythons() {
    let f = fixture();
    for (name, r) in f["runs"].as_object().unwrap() {
        let mut sim = SlidingSimulator::new(round_top(&r["top"]), number(&r["spin"]), number(&r["tilt"]));
        for (k, step) in r["steps"].as_array().unwrap().iter().enumerate() {
            let what = format!("{name} step {k}");
            match step["op"].as_str().unwrap() {
                "advance" => {
                    let s = sim.advance(number(&step["duration"]));
                    assert_eq!(s.len() as u64, step["count"].as_u64().unwrap(), "{what}: count");
                    let rows = step["rows"].as_array().unwrap();
                    let n = s.len();
                    let mut keep: Vec<usize> = (19..n).step_by(20).collect();
                    if keep.last() != Some(&(n - 1)) {
                        keep.push(n - 1);
                    }
                    assert_eq!(keep.len(), rows.len(), "{what}: rows");
                    for (i, row) in keep.iter().zip(rows) {
                        let want = flat(row);
                        let got = &s.rows[*i];
                        // by kind: time, directions, lengths, energies, J, forces, L, the slip
                        for (lo, hi, kind) in [
                            (0, 1, "t"),
                            (1, 7, "axis, mark"),
                            (7, 12, "G, P"),
                            (12, 14, "E, work"),
                            (14, 15, "J"),
                            (15, 18, "N, F"),
                            (18, 21, "L"),
                            (21, 22, "slip"),
                            (22, 23, "hand"),
                        ] {
                            let scale = if kind == "hand" { want[12].abs() } else { 0.0 };
                            let (g, w) = (&got[lo..hi], &want[lo..hi]);
                            let top = w.iter().fold(scale, |m, v| m.max(v.abs()));
                            for (a, b) in g.iter().zip(w) {
                                assert!(
                                    (a - b).abs() <= 1e-7 * top.max(1e-12),
                                    "{what} {kind}: {a}, the Python's {b}"
                                );
                            }
                        }
                    }
                }
                "push" => sim.push(flat(&step["torque"]).try_into().unwrap(), number(&step["duration"])),
                "axial" => sim.set_axial(number(&step["torque"])),
                _ => {
                    let jump = sim.set_top(round_top(&step["top"])).expect("its shape kept");
                    close(&format!("{what} jump"), &[jump], &[number(&step["jump"])], 1e-8);
                }
            }
            let after = &step["after"];
            close(&format!("{what} state"), &sim.state, &flat(&after["state"]), 1e-7);
            close(
                &format!("{what} t, h"),
                &[sim.t, sim.h],
                &[number(&after["t"]), number(&after["h"])],
                RTOL,
            );
            assert_eq!(sim.stride as u64, after["stride"].as_u64().unwrap(), "{what}");
            let event = sim.event.map(|e| match e {
                Event::Hops => "HOPS",
                Event::Rim => "RIM",
            });
            assert_eq!(event, after["event"].as_str(), "{what}");
            close(&format!("{what} spin"), &[sim.spin()], &[number(&after["spin"])], 1e-8);
        }
    }
}

#[test]
fn a_shape_cant_change_as_it_runs() {
    let f = fixture();
    let disk = round_top(&f["tops"]["disk"]["top"]);
    let mut sim = SlidingSimulator::new(disk, 100.0, 0.2);
    let rounder = RoundTop {
        radius: 2.0 * disk.radius,
        ..disk
    };
    assert!(sim.set_top(rounder).is_err());
}

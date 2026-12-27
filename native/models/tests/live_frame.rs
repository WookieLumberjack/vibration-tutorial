//! The Frame builder's live run against the Python's (`tests/golden/live_frame.json`; `tests/golden.py` says what it
//! holds): each script's steps (tap, hold and let go, drive, start from a mode, edit as it runs, a layout change,
//! reset), and after each the clock, the drive's phase, the samples stepped, the displacements, energies, reactions,
//! members' forces, the books and the record.
//!
//! Each step is the Python's to round-off, but a run is thousands of them: the driven portal's 5,000 near resonance
//! drift to 1e-7 of its motion, against 1e-12 for a short free run. So the motion (and the energy's jumps) is
//! compared to `MOTION`, and the forces and reactions, the motion times a member's axial stiffness, to `FORCES`.

use crate::frame_plain;

use frame_plain::{close, fixture, flat, frame, number};
use serde_json::Value;
use vib_models::live_frame::{Drive, LiveFrame};
use vib_models::stepping::Stepper;

const MOTION: f64 = 1e-6;
const FORCES: f64 = 1e-5;

fn drive(v: &Value) -> Option<Drive> {
    (!v.is_null()).then(|| Drive {
        node: v["node"].as_u64().unwrap() as usize,
        dof: v["dof"].as_u64().unwrap() as usize,
        force: number(&v["force"]),
        hz: number(&v["hz"]),
    })
}

fn index(v: &Value) -> usize {
    v.as_u64().unwrap() as usize
}

/// Close to the Python's to `rtol` of the largest of `want`, or to `floor` where that's all round-off.
fn near(what: &str, got: &[f64], want: &[f64], floor: f64, rtol: f64) {
    let top = want.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if top <= floor {
        assert!(
            got.iter().all(|g| g.abs() <= 10.0 * floor),
            "{what}: {got:?}, the Python's round-off"
        );
        return;
    }
    close(what, got, want, rtol);
}

fn check(what: &str, live: &LiveFrame, want: &Value, samples: Option<usize>) {
    let err = live.error.as_deref();
    assert_eq!(err, want["error"].as_str(), "{what}: error");
    close(&format!("{what}: t"), &[live.t], &[number(&want["t"])], 1e-9);
    let theta = number(&want["theta"]);
    assert!(
        (live.theta - theta).abs() <= 1e-7 * theta.abs().max(1.0), // a rotation e^{A h} turned a thousand times
        "{what}: θ {}, the Python's {theta}",
        live.theta
    );
    if let Some(n) = samples {
        assert_eq!(n as f64, number(&want["samples"]), "{what}: samples");
    }
    near(
        &format!("{what}: q"),
        &live.displacements(),
        &flat(&want["q"]),
        1e-15,
        MOTION,
    );
    let (k, s) = live.energies();
    near(
        &format!("{what}: energies"),
        &[k, s],
        &flat(&want["energies"]),
        1e-15,
        MOTION,
    );
    near(
        &format!("{what}: reactions"),
        &live.reactions(),
        &flat(&want["reactions"]),
        1e-9,
        FORCES,
    );
    let forces: Vec<f64> = live
        .member_forces()
        .into_iter()
        .zip(&live.frame.elements)
        .filter(|(_, e)| e.kind.member())
        .flat_map(|(f, _)| f)
        .collect();
    near(
        &format!("{what}: forces"),
        &forces,
        &flat(&want["forces"]),
        1e-6,
        FORCES,
    );
    let jumps = want["jumps"].as_array().unwrap();
    assert_eq!(live.jumps.len(), jumps.len(), "{what}: jumps");
    for (j, w) in live.jumps.iter().zip(jumps) {
        assert_eq!(j.cause, w[2].as_str().unwrap(), "{what}: a jump's cause");
        close(&format!("{what}: a jump's time"), &[j.t], &[number(&w[0])], 1e-9);
        close(&format!("{what}: a jump"), &[j.energy], &[number(&w[1])], MOTION);
    }
    assert_eq!(live.records.len() as f64, number(&want["records"]), "{what}: records");
    if !live.records.is_empty() {
        let last = live.records.row(live.records.len() - 1);
        near(&format!("{what}: last row"), last, &flat(&want["last"]), 1e-15, MOTION);
    }
    assert_eq!(live.held.is_some(), want["held"].as_bool().unwrap(), "{what}: held");
    if live.result.is_some() {
        close(
            &format!("{what}: step"),
            &[live.step_size()],
            &[number(&want["step"])],
            1e-9,
        );
    }
    close(&format!("{what}: pace"), &[live.pace()], &[number(&want["pace"])], 1e-9);
}

#[test]
fn every_script_runs_as_the_pythons() {
    let fx = fixture("live_frame.json");
    let cases = fx["cases"].as_object().unwrap();
    assert!(cases.len() >= 12);
    for (name, case) in cases {
        let mut live = LiveFrame::new(frame(&case["frame"]), drive(&case["drive"]));
        let steps = case["steps"].as_array().unwrap();
        check(&format!("{name}, new"), &live, &steps[0], None);
        for (k, want) in steps.iter().enumerate().skip(1) {
            let op = want["op"].as_array().unwrap();
            let what = format!("{name}, step {k} ({})", op[0].as_str().unwrap());
            let samples = match op[0].as_str().unwrap() {
                "advance" => Some(live.advance(number(&op[1]))),
                "tap" => {
                    live.tap(index(&op[1]), (number(&op[2]), number(&op[3])));
                    None
                }
                "hold" => Some(usize::from(live.hold(index(&op[1]), (number(&op[2]), number(&op[3]))))),
                "let go" => {
                    live.let_go();
                    None
                }
                "drive" => {
                    live.set_drive(Drive {
                        node: index(&op[1]),
                        dof: index(&op[2]),
                        force: number(&op[3]),
                        hz: number(&op[4]),
                    });
                    None
                }
                "frame" => Some(usize::from(live.set_frame(frame(&op[1])))),
                "mode" => {
                    let r = live.result.as_ref().unwrap();
                    let scale = number(&op[2]);
                    let q: Vec<f64> = (0..live.frame.n_dof())
                        .map(|i| r.shapes.at(i, index(&op[1])) * scale)
                        .collect();
                    live.start(&q, None);
                    None
                }
                "reset" => {
                    live.reset();
                    None
                }
                other => panic!("{what}: no op {other}"),
            };
            check(&what, &live, want, samples);
        }
    }
}

//! The Rotor builder's live run against the Python's (`tests/golden/builder_live.json`; `tests/golden.py`'s
//! `builder_live` says what it holds): scripted runs, a snapshot at each look.

use crate::builder_plain;

use builder_plain::{close, close_to, complex, fixture, flat, number, rotor};
use faer::c64;
use serde_json::Value;
use vib_models::live_builder::LiveBuilder;

/// Complex numbers in the fixture: each {re, im}, or an array's as {re: [...], im: [...]}.
fn complexes(v: &Value) -> Vec<c64> {
    match v {
        Value::Array(a) => a.iter().flat_map(complexes).collect(),
        Value::Object(o) if o["re"].is_array() => flat(&o["re"])
            .into_iter()
            .zip(flat(&o["im"]))
            .map(|(re, im)| c64::new(re, im))
            .collect(),
        _ => vec![complex(v)],
    }
}

fn parts(v: &[c64]) -> Vec<f64> {
    v.iter().flat_map(|c| [c.re, c.im]).collect()
}

/// Forces rounded to 1e-9 N in the fixture: to their snapshot's largest, or that.
fn forces_close(found: &[c64], want: &[c64], scale: f64, what: &str) {
    close_to(&parts(found), &parts(want), scale.max(1e-3), 1e-6, what);
}

fn look(live: &LiveBuilder, w: &Value, what: &str) {
    let at = |k: &str| format!("{what}: {k}");
    close(&[live.t()], &[number(&w["t"])], &at("t"));
    close(
        &[live.rpm(), live.target],
        &[number(&w["rpm"]), number(&w["target"])],
        &at("speed"),
    );
    close(&[live.phase], &[number(&w["phase"])], &at("phase"));
    close_to(&[live.owed], &[number(&w["owed"])], 1e-3, 1e-6, &at("owed"));
    assert_eq!(live.tripped, w["tripped"].as_bool().unwrap(), "{}", at("tripped"));
    assert_eq!(live.held(), w["held"].as_bool().unwrap(), "{}", at("held"));
    close(&live.q(), &flat(&w["q"]), &at("q"));
    close(&live.qdot(), &flat(&w["qdot"]), &at("q'"));
    close(&[live.energy()], &[number(&w["energy"])], &at("energy"));
    // q'' to 1e-5: it weighs the basis' stiff high modes, whose share of q is the FOH's round-off (the kernels'
    // balanced exponential against SciPy's)
    let want = flat(&w["acceleration"]);
    let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    close_to(&live.acceleration(), &want, scale, 1e-5, &at("q''"));
    let moments: Vec<f64> = live.moments().iter().flatten().copied().collect();
    close(&moments, &flat(&w["moments"]), &at("moments"));
    let want_parts = w["parts"].as_array().unwrap();
    let scale = want_parts
        .iter()
        .flat_map(|p| {
            p[2].as_object()
                .unwrap()
                .values()
                .flat_map(complexes)
                .collect::<Vec<_>>()
        })
        .fold(0.0_f64, |m, c| m.max(c.norm()));
    forces_close(
        &live.bearing_forces(),
        &complexes(&w["bearing_forces"]),
        scale,
        &at("bearing forces"),
    );
    for p in want_parts {
        let kind = p[0].as_str().unwrap();
        let kind: &'static str = ["disc", "bearing", "seal", "pedestal"]
            .into_iter()
            .find(|k| *k == kind)
            .unwrap();
        let i = number(&p[1]) as usize;
        let found = live.part_forces((kind, i));
        let want = p[2].as_object().unwrap();
        assert_eq!(found.len(), want.len(), "{}", at(&format!("{kind} {i}'s forces")));
        for (name, v) in want {
            forces_close(
                &[found[name.as_str()]],
                &[complex(v)],
                scale,
                &at(&format!("{kind} {i}'s {name}")),
            );
        }
    }
    close(&[live.largest_swing(0.5)], &[number(&w["swing"])], &at("largest swing"));
    let rec = &w["record"];
    let size = number(&rec["size"]) as usize;
    assert_eq!(live.record.len(), size, "{}", at("record"));
    if size > 0 {
        let rows: Vec<f64> = [0, size / 2, size - 1]
            .iter()
            .flat_map(|i| live.record.row(*i).to_vec())
            .collect();
        let want = flat(&rec["rows"]);
        // each column at its own scale: the speed and the angle against the motion
        let cols = live.record.columns;
        for c in 0..cols {
            let f: Vec<f64> = (0..3).map(|r| rows[r * cols + c]).collect();
            let wv: Vec<f64> = (0..3).map(|r| want[r * cols + c]).collect();
            let scale = if c < 2 { 1.0 } else { live.largest_swing(1e9).max(1e-12) };
            close_to(
                &f,
                &wv,
                wv.iter().fold(scale, |m, x| m.max(x.abs())),
                1e-6,
                &at(&format!("record column {c}")),
            );
        }
        let t: Vec<f64> = [0, size / 2, size - 1].iter().map(|i| live.record.t[*i]).collect();
        close(&t, &flat(&rec["t"]), &at("record t"));
    }
    let stale: Vec<bool> = live.sweeps.iter().map(|s| s.stale).collect();
    let want: Vec<bool> = w["sweeps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b.as_bool().unwrap())
        .collect();
    assert_eq!(stale, want, "{}", at("sweeps"));
    let tracked = &live.sweeps.last().unwrap().tracked;
    let sw = &w["sweep"];
    assert_eq!(
        tracked.speed.len() as f64,
        number(&sw["count"]),
        "{}",
        at("Bode points")
    );
    let k = tracked.speed.len().min(3);
    let from = tracked.speed.len() - k;
    close(&tracked.speed[from..], &flat(&sw["speed"]), &at("Bode speeds"));
    let vectors: Vec<c64> = tracked.vectors[from..]
        .iter()
        .flatten()
        .flat_map(|p| p.to_vec())
        .collect();
    let want = complexes(&sw["vectors"]);
    let scale = want.iter().fold(0.0_f64, |m, c| m.max(c.norm()));
    close_to(&parts(&vectors), &parts(&want), scale, 1e-5, &at("Bode vectors"));
    close(&live.edits, &flat(&w["edits"]), &at("marks"));
    let jumps: Vec<f64> = live.jumps.iter().flat_map(|j| [j.t, j.energy]).collect();
    close(&jumps, &flat(&w["jumps"]), &at("jumps"));
    close(&[live.changed_at], &[number(&w["changed_at"])], &at("changed at"));
}

#[test]
fn the_live_run_is_the_pythons() {
    let data = fixture("builder_live");
    let cases = data["cases"].as_object().unwrap();
    assert_eq!(cases.len(), 9);
    for (name, c) in cases {
        let r = rotor(&c["inputs"]["rotor"]);
        let mut live = LiveBuilder::new(r.clone(), 0.0, false).unwrap();
        let outputs = c["outputs"].as_array().unwrap();
        let mut out = outputs.iter();
        for (s, step) in c["inputs"]["steps"].as_array().unwrap().iter().enumerate() {
            let what = format!("{name}, step {s}");
            let n = |k: usize| number(&step[k]);
            match step[0].as_str().unwrap() {
                "start" => live.start(r.clone(), n(1), step[2].as_bool().unwrap()).unwrap(),
                "ramp" => live.set_ramp(n(1)),
                "speed" => live.set_speed(n(1)),
                "advance" => {
                    let frames = n(2) as usize;
                    let steps: Vec<f64> = (0..frames).map(|_| live.advance(n(1) / frames as f64) as f64).collect();
                    assert_eq!(steps, flat(&out.next().unwrap()["steps"]), "{what}: steps");
                }
                "push" => live.push(n(1) as usize, c64::new(n(2), n(3))),
                "tap" => live.tap(n(1) as usize, c64::new(n(2), n(3))),
                "swing" => {
                    let swung = live.swing(n(1) as usize, n(2)).unwrap();
                    assert_eq!(swung, out.next().unwrap()["swung"].as_bool().unwrap(), "{what}: swung");
                }
                "rotor" => {
                    let carried = live.set_rotor(rotor(&step[1])).unwrap();
                    assert_eq!(
                        carried,
                        out.next().unwrap()["carried"].as_bool().unwrap(),
                        "{what}: carried"
                    );
                }
                _ => look(&live, out.next().unwrap(), &what),
            }
        }
        assert!(out.next().is_none(), "{name}: every output read");
    }
}

//! The Virtual modal test's live run against the Python's (`tests/golden/live_modal_test.json`; `tests/golden.py`
//! says what it holds): three scripts (a hammer with a blow inside a block, its processing changed after; continuous
//! random with a heavier mass as it runs; burst random on a chain with friction, its sensors changed), the Python's
//! NumPy draws replayed (`Replay`); and the measurement's helpers.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::live_modal_test::{Draws, Exciter, LiveModalTest, MAX_STEPS, Measurement, sample_rate, steps_a_sample};
use vib_models::measurement::{
    Estimator, MeasurementSettings, Processing, Response, Window, add_noise, block_windows, from_receptance,
    impact_spectrum, settle_time, to_receptance, transfer,
};
use vib_models::modal::modal_analysis;

const RTOL: f64 = 1e-8;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "live_modal_test.json",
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
        _ => vec![number(v)],
    }
}

/// Each of `got` within `rtol` of the largest of `want`, NaN where it's NaN.
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: {g}, the Python's NaN");
            continue;
        }
        assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn complex(v: &Value) -> Vec<c64> {
    flat(&v["re"])
        .into_iter()
        .zip(flat(&v["im"]))
        .map(|(a, b)| c64::new(a, b))
        .collect()
}

fn close_c(what: &str, got: &[c64], want: &Value, rtol: f64) {
    let want = complex(want);
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|z| z.norm().is_finite())
        .fold(0.0f64, |m, z| m.max(z.norm()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        if w.re.is_nan() {
            assert!(g.re.is_nan(), "{what}[{i}]: {g}, the Python's NaN");
            continue;
        }
        assert!((g - w).norm() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn chain(c: &Value) -> ChainSystem {
    ChainSystem::new(
        flat(&c["masses"]),
        flat(&c["stiffness"]),
        flat(&c["damping"]),
        flat(&c["friction"]),
        number(&c["static_ratio"]),
    )
    .unwrap()
}

fn measurement(v: &Value) -> Measurement {
    Measurement {
        exciter: Exciter::from_name(v["exciter"].as_str().unwrap()).unwrap(),
        at: v["at"].as_u64().unwrap() as usize,
        sensors: v["sensors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_u64().unwrap() as usize)
            .collect(),
        tip: number(&v["tip"]),
        blow: number(&v["blow"]),
        shaker: number(&v["shaker"]),
        burst: number(&v["burst"]),
        auto: v["auto"].as_bool().unwrap(),
        block: v["block"].as_u64().unwrap() as usize,
        averages: v["averages"].as_u64().unwrap() as usize,
    }
}

fn processing(v: &Value) -> Processing {
    Processing {
        window: Window::from_name(v["window"].as_str().unwrap()).unwrap(),
        exp_end: number(&v["exp_end"]),
        estimator: Estimator::from_name(v["estimator"].as_str().unwrap()).unwrap(),
        force_noise: number(&v["force_noise"]),
        response_noise: number(&v["response_noise"]),
    }
}

/// The Python's draws (`tests/golden.py`'s `_KeyedReplay`): the kth normal √2 sin(1.3 (k + o) + 0.4), o 0 for the
/// shaker's stream and 1000 + 7919 b + 104729 r for a block's.
struct Replay {
    k: u64,
}

fn normals(k: &mut u64, count: usize) -> Vec<f64> {
    (0..count)
        .map(|_| {
            *k += 1;
            2f64.sqrt() * (1.3 * *k as f64 + 0.4).sin()
        })
        .collect()
}

impl Draws for Replay {
    fn start(&mut self, _seed: u64) {
        self.k = 0;
    }

    fn shaker(&mut self) -> f64 {
        normals(&mut self.k, 1)[0]
    }

    fn noise(
        &mut self,
        _seed: u64,
        block: usize,
        rejected: usize,
        len: usize,
        cols: usize,
    ) -> (Vec<f64>, Vec<Vec<f64>>) {
        let mut k = 1000 + 7919 * block as u64 + 104729 * rejected as u64;
        let nf = normals(&mut k, len);
        let flat = normals(&mut k, len * cols);
        (nf, flat.chunks(cols.max(1)).take(len).map(|r| r.to_vec()).collect())
    }
}

fn check(what: &str, live: &mut LiveModalTest, want: &Value) {
    close(&format!("{what}: t"), &[live.t], &[number(&want["t"])], 1e-9);
    close(&format!("{what}: fs"), &[live.fs], &[number(&want["fs"])], 1e-9);
    assert_eq!(live.per as u64, want["per"].as_u64().unwrap(), "{what}: per");
    close(&format!("{what}: z"), &live.z, &flat(&want["z"]), RTOL);
    close(&format!("{what}: accel"), &live.accel, &flat(&want["accel"]), RTOL);
    close(
        &format!("{what}: force"),
        &[live.force()],
        &[number(&want["force"])],
        RTOL,
    );
    let blocks = want["blocks"].as_array().unwrap();
    assert_eq!(live.blocks.len(), blocks.len(), "{what}: blocks");
    for (b, (got, w)) in live.blocks.iter().zip(blocks).enumerate() {
        close(&format!("{what}: block {b}'s force"), &got.f, &flat(&w["f"]), RTOL);
        close(
            &format!("{what}: block {b}'s sensors"),
            &got.x.concat(),
            &flat(&w["x"]),
            RTOL,
        );
    }
    assert_eq!(
        live.rejected as u64,
        want["rejected"].as_u64().unwrap(),
        "{what}: rejected"
    );
    close(
        &format!("{what}: filled"),
        &[live.filled()],
        &[number(&want["filled"])],
        1e-9,
    );
    close(
        &format!("{what}: filling"),
        &live.filling().concat(),
        &flat(&want["filling"]),
        RTOL,
    );
    close(&format!("{what}: edits"), &live.edits, &flat(&want["edits"]), 1e-9);
    let rows = want["record_t"].as_array().unwrap().len();
    let n = live.record.len();
    close(
        &format!("{what}: record's times"),
        &live.record.t[n - rows..],
        &flat(&want["record_t"]),
        1e-9,
    );
    let cols = live.record.columns;
    close(
        &format!("{what}: record"),
        &live.record.y[(n - rows) * cols..],
        &flat(&want["record"]),
        RTOL,
    );
    close(
        &format!("{what}: lines across"),
        &live.lines_across(),
        &flat(&want["lines"]),
        RTOL,
    );
    let estimate = live.estimate();
    if want["estimate"].is_null() {
        assert!(estimate.is_none(), "{what}: no estimate yet");
        return;
    }
    let e = estimate.expect("an estimate");
    let w = &want["estimate"];
    assert_eq!(e.count as u64, w["count"].as_u64().unwrap(), "{what}: averaged");
    close(&format!("{what}: lines"), &e.freqs, &flat(&w["freqs"]), 1e-9);
    close_c(&format!("{what}: H"), &e.h.concat(), &w["H"], 1e-7);
    close(
        &format!("{what}: coherence"),
        &e.coherence.concat(),
        &flat(&w["coherence"]),
        1e-7,
    );
    close(&format!("{what}: the block's force"), &e.f, &flat(&w["f"]), RTOL);
    close(
        &format!("{what}: the block's sensors"),
        &e.x.concat(),
        &flat(&w["x"]),
        RTOL,
    );
    close(
        &format!("{what}: window"),
        &e.response_window,
        &flat(&w["window"]),
        1e-9,
    );
    let at: Vec<f64> = e.freqs.iter().skip(1).step_by(5).copied().collect();
    close_c(
        &format!("{what}: truth"),
        &live.truth(&at).concat(),
        &want["truth"],
        1e-9,
    );
}

#[test]
fn live_runs_match_the_python() {
    let fx = fixture();
    for name in ["hammer", "random", "burst, friction"] {
        let i = &fx["cases"][name]["inputs"];
        let checkpoints = fx["cases"][name]["outputs"]["checkpoints"].as_array().unwrap();
        let mut live = LiveModalTest::new(
            chain(&i["chain"]),
            measurement(&i["test"]),
            processing(&i["processing"]),
            3,
        )
        .unwrap();
        live.set_draws(Box::new(Replay { k: 0 }));
        let frame = number(&i["frame"]);
        let mut at = 0;
        for action in i["actions"].as_array().unwrap() {
            match action[0].as_str().unwrap() {
                "run" => {
                    for _ in 0..(number(&action[1]) / frame).round() as usize {
                        live.advance(frame, MAX_STEPS).unwrap();
                    }
                    check(&format!("{name}, checkpoint {at}"), &mut live, &checkpoints[at]);
                    at += 1;
                }
                "hit" => live.hit(),
                "system" => live.set_system(chain(&action[1])).unwrap(),
                "measurement" => live.set_measurement(measurement(&action[1])).unwrap(),
                "processing" => live.set_processing(processing(&action[1])),
                other => panic!("no action {other}"),
            }
        }
        assert_eq!(at, checkpoints.len(), "{name}: every checkpoint");
    }
}

#[test]
fn helpers_match_the_python() {
    let fx = fixture();
    let (i, o) = (&fx["cases"]["helpers"]["inputs"], &fx["cases"]["helpers"]["outputs"]);
    let settings = MeasurementSettings {
        fs: number(&i["settings"]["fs"]),
        block: i["settings"]["block"].as_u64().unwrap() as usize,
        tip_width: number(&i["settings"]["tip_width"]),
    };
    for w in Window::ALL {
        let p = Processing {
            window: w,
            exp_end: 0.1,
            ..Processing::default()
        };
        let (wf, wx) = block_windows(&settings, &p);
        let key = match w {
            Window::Rectangular => "RECTANGULAR",
            Window::Hann => "HANN",
            Window::FlatTop => "FLAT_TOP",
            Window::ForceExponential => "FORCE_EXPONENTIAL",
        };
        close(
            &format!("{key}'s force window"),
            &wf,
            &flat(&o["windows"][key][0]),
            1e-9,
        );
        close(
            &format!("{key}'s response window"),
            &wx,
            &flat(&o["windows"][key][1]),
            1e-9,
        );
    }
    close(
        "impact",
        &impact_spectrum(0.05, &[0.0, 5.0, 10.0, 15.0, 30.0, 50.0]),
        &flat(&o["impact"]),
        1e-9,
    );
    let system = chain(&i["chain"]);
    let result = modal_analysis(&system).unwrap();
    close("settle", &[settle_time(&result)], &[number(&o["settle"])], 1e-9);
    let freqs = flat(&i["freqs"]);
    let h = transfer(&system, &freqs, 1);
    close_c("transfer", &h.concat(), &o["transfer"], 1e-9);
    close_c(
        "accelerance",
        &from_receptance(&freqs, &h, Response::Acceleration).concat(),
        &o["accelerance"],
        1e-9,
    );
    let tripled: Vec<Vec<c64>> = h[1..].iter().map(|r| r.iter().map(|x| x * 3.0).collect()).collect();
    close_c(
        "back",
        &to_receptance(&freqs[1..], &tripled, Response::Acceleration).concat(),
        &o["back"],
        1e-9,
    );
    let rows = |v: &Value| -> Vec<Vec<f64>> { v.as_array().unwrap().iter().map(flat).collect() };
    let p = Processing {
        force_noise: 0.1,
        response_noise: 0.2,
        ..Processing::default()
    };
    let (f, x) = add_noise(&flat(&i["f"]), &rows(&i["x"]), &flat(&i["nf"]), &rows(&i["nx"]), &p);
    close("noisy force", &f, &flat(&o["noise"][0]), 1e-9);
    close("noisy sensors", &x.concat(), &flat(&o["noise"][1]), 1e-9);
    close("rate", &[sample_rate(&result)], &[number(&o["rate"])], 1e-9);
    let steps: Vec<f64> = [0.05, 0.01, 0.002]
        .iter()
        .map(|&tip| {
            steps_a_sample(
                52.0,
                &Measurement {
                    tip,
                    ..Measurement::default()
                },
            ) as f64
        })
        .collect();
    close("steps", &steps, &flat(&o["steps"]), 0.0);
}

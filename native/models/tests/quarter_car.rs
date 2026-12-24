//! The Quarter-car's core and live run against the Python's (`tests/golden/quarter_car.json` and `live_car.json`;
//! `tests/golden.py`'s `quarter_car` and `live_car` say what they hold): the quarter car and half car, the transfer,
//! the response and the tradeoff, the road laid knot by knot; and the drive, changed as it goes, its counts, Welch's
//! spectra and the prediction.

use std::path::PathBuf;

use serde_json::Value;
use vib_kernels::linalg::Mat;
use vib_models::live_car::{LiveCar, MAX_STEPS};
use vib_models::quarter_car::{
    Car, HalfCar, LaidRoad, OUTPUTS, Road, best_damper, grid, response, road_psd, road_sigma, tradeoff,
    transfer_squared,
};

const FIGURES: f64 = 1e-9; // the fixture's 10 significant figures

fn fixture(name: &str) -> Value {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "..", "tests", "golden", name]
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

/// Each value within `rtol` of the largest of `want`.
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    let rtol = rtol.max(FIGURES);
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn close_v(what: &str, got: &[f64], want: &Value, rtol: f64) {
    close(what, got, &flat(want), rtol);
}

fn mat(m: &Mat) -> Vec<f64> {
    m.data.clone()
}

/// A long sequence kept small, as `golden._sparse`: its length, every `every`th value and its last.
fn sparse(what: &str, got: &[f64], want: &Value, every: usize, rtol: f64) {
    assert_eq!(got.len() as f64, number(&want["n"]), "{what}: length");
    let kept: Vec<f64> = got.iter().step_by(every).copied().collect();
    close_v(&format!("{what} (every {every})"), &kept, &want["every"], rtol);
    close_v(&format!("{what} (last)"), &[*got.last().unwrap()], &want["last"], rtol);
}

#[test]
fn the_cars_the_response_and_the_road_match_the_python() {
    let g = fixture("quarter_car.json");
    let car = Car::default();
    let (m, c, k) = car.matrices();
    let gc = &g["car"];
    close_v("M", &mat(&m), &gc["M"], 0.0);
    close_v("C", &mat(&c), &gc["C"], 0.0);
    close_v("K", &mat(&k), &gc["K"], 0.0);
    let (f1, f2) = car.modes();
    close_v("modes", &[f1, f2], &gc["modes"], 1e-12);
    close_v(
        "ζ",
        &[car.body_zeta(), car.weight()],
        &[gc["zeta"].clone(), gc["weight"].clone()].into(),
        0.0,
    );

    let f = flat(&g["transfer"]["f"]);
    let h = transfer_squared(&car, &f);
    for (i, o) in OUTPUTS.iter().enumerate() {
        close_v(&format!("|H|² {}", o.name()), &h[i], &g["transfer"][o.name()], 1e-10);
    }
    sparse("grid", &grid(&car), &g["grid"], 97, 1e-12);
    let road = Road::default();
    let r = response(&car, &road).unwrap();
    for o in OUTPUTS {
        sparse(o.name(), r.psd_of(o), &g["response"][o.name()], 97, 1e-10);
    }
    close_v("RMS", &r.rms, &g["response"]["rms"], 1e-10);
    close_v("load ratio", &[r.load_ratio()], &g["response"]["load_ratio"], 1e-10);
    close_v("lift", &[r.lift_probability()], &g["response"]["lift"], 1e-8);

    let springs = flat(&g["tradeoff"]["springs"]);
    let dampers = flat(&g["tradeoff"]["dampers"]);
    let t = tradeoff(&car, &road, &springs, &dampers).unwrap();
    close_v("tradeoff body", &t.body.concat(), &g["tradeoff"]["body"], 1e-10);
    close_v("tradeoff tyre", &t.tyre.concat(), &g["tradeoff"]["tyre"], 1e-10);
    close_v("tradeoff travel", &t.travel.concat(), &g["tradeoff"]["travel"], 1e-10);
    for o in OUTPUTS {
        let best = best_damper(&car, &road, o, &dampers).unwrap();
        close_v(&format!("best for {}", o.name()), &[best], &g["best"][o.name()], 0.0);
    }

    for gh in g["half"].as_array().unwrap() {
        let half = HalfCar {
            index: number(&gh["index"]),
            ..HalfCar::default()
        };
        let (m, c, k, e) = half.matrices();
        close_v("half M", &mat(&m), &gh["M"], 1e-14);
        close_v("half C", &mat(&c), &gh["C"], 1e-14);
        close_v("half K", &mat(&k), &gh["K"], 1e-14);
        let inputs: Vec<f64> = (0..4).flat_map(|i| [e[0][i], e[1][i]]).collect();
        close_v("half inputs", &inputs, &gh["inputs"], 0.0);
        close_v("half modes", &half.modes().unwrap(), &gh["modes"], 1e-10);
        let (a, b) = half.ends();
        close_v("half ends", &[a, b], &gh["ends"], 1e-12);
        let (wf, wr) = half.weights();
        close_v("half weights", &[wf, wr], &gh["weights"], 1e-14);
        close_v("half inertia", &[half.inertia()], &gh["inertia"], 1e-14);
    }
    for grade in ["A", "C", "E"] {
        close_v(
            &format!("σ {grade}"),
            &[road_sigma(grade).unwrap()],
            &g["sigma"][grade],
            1e-14,
        );
    }
    close_v("laid PSD", &road_psd("C", 20.0, &f).unwrap(), &g["road_psd"], 1e-12);
    let mut laid = LaidRoad::new("D", 3).unwrap();
    let first = laid.take(100);
    laid.lay_bump(0.05, 0.5, 10);
    let rest = laid.take(200);
    close_v("laid first", &first, &g["laid"]["first"], 1e-12);
    close_v("laid rest", &rest, &g["laid"]["rest"], 1e-12);
}

/// The run's state against the Python's `now`.
fn same(what: &str, run: &LiveCar, want: &Value, rtol: f64) {
    close_v(
        &format!("{what}: t"),
        &[run.t, run.h],
        &[want["t"].clone(), want["h"].clone()].into(),
        1e-12,
    );
    close_v(&format!("{what}: z"), &run.z, &want["z"], rtol);
    let (f, r) = run.under();
    close_v(&format!("{what}: under"), &[f, r], &want["under"], rtol);
    close_v(&format!("{what}: rms"), &run.rms(), &want["rms"], rtol);
    close_v(&format!("{what}: lift"), &[run.lift()], &want["lift"], 1e-12);
    assert_eq!(run.blocks() as f64, number(&want["blocks"]), "{what}: blocks");
    close_v(&format!("{what}: counted"), &[run.counted()], &want["counted"], 1e-12);
    close_v(&format!("{what}: edits"), &run.edits, &want["edits"], 1e-12);
    let jumps: Vec<f64> = run.jumps.iter().flat_map(|j| [j.t, j.energy]).collect();
    let want_jumps: Vec<f64> = want["jumps"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|j| [number(&j[0]), number(&j[1])])
        .collect();
    assert_eq!(jumps.len(), want_jumps.len(), "{what}: jumps");
    for (i, (g, w)) in jumps.iter().zip(&want_jumps).enumerate() {
        assert!(
            (g - w).abs() <= rtol.max(FIGURES) * w.abs().max(1e-9),
            "{what}: jump {i}: {g}, the Python's {w}"
        );
    }
    let ahead: Vec<f64> = run.ahead().into_iter().step_by(7).collect();
    close_v(&format!("{what}: ahead"), &ahead, &want["ahead"], 1e-12);
    let last = run.record.row(run.record.len() - 1).to_vec();
    close_v(&format!("{what}: last row"), &last, &want["last"], rtol);
}

#[test]
fn the_drive_matches_the_python() {
    let g = fixture("live_car.json");
    let mut run = LiveCar::new(Car::default(), 20.0, "C", None, 1).unwrap();
    assert!(run.record.is_empty() && run.z.iter().all(|z| *z == 0.0), "at rest");
    for _ in 0..3 {
        run.advance(1.0, MAX_STEPS);
    }
    let d = &g["drive"];
    let ts: Vec<f64> = (0..run.record.len()).step_by(41).map(|i| run.record.t[i]).collect();
    close_v("record t", &ts, &d["record_t"], 1e-12);
    let ys: Vec<f64> = (0..run.record.len())
        .step_by(41)
        .flat_map(|i| run.record.row(i).to_vec())
        .collect();
    close_v("record y", &ys, &d["y"], 1e-8);
    same("drive", &run, d, 1e-8);

    for want in g["changes"].as_array().unwrap() {
        let name = want["change"].as_str().unwrap();
        match name {
            "softer" => run.set_car(Car {
                spring: 15e3,
                damper: 800.0,
                ..run.car
            }),
            "heavier" => run.set_car(Car {
                sprung: 400.0,
                unsprung: 30.0,
                ..run.car
            }),
            "bump" => run.bump(0.05, 0.5),
            "speed" => run.set_speed(30.0),
            "grade" => run.set_grade("D").unwrap(),
            "half" => run.set_body(Some(HalfCar::default())).unwrap(),
            "half heavier" => {
                let h = run.half.unwrap();
                run.set_half(HalfCar {
                    mass: 700.0,
                    spring_r: 26e3,
                    ..h
                })
                .unwrap()
            }
            "wheelbase" => {
                let h = run.half.unwrap();
                run.set_half(HalfCar { rear: 1.6, ..h }).unwrap()
            }
            "quarter" => run.set_body(None).unwrap(),
            other => panic!("no change {other}"),
        }
        run.advance(if name == "half" { 2.0 } else { 1.0 }, MAX_STEPS);
        same(name, &run, want, 1e-7);
    }

    let mut minute = LiveCar::new(Car::default(), 20.0, "C", None, 1).unwrap();
    for _ in 0..60 {
        minute.advance(1.0, MAX_STEPS);
    }
    let w = &g["minute"];
    same("minute", &minute, w, 1e-7);
    close_v("block seconds", &[minute.block_seconds()], &w["block_seconds"], 1e-14);
    let s = minute.spectra().expect("blocks in");
    let lines: Vec<f64> = s.f.iter().skip(1).step_by(9).copied().collect();
    close_v("Welch f", &lines, &w["f"], 1e-14);
    let psd: Vec<f64> = s.psd.iter().skip(1).step_by(9).flat_map(|p| p.to_vec()).collect();
    close_v("Welch PSD", &psd, &w["psd"], 1e-6);
    let p = minute.prediction(&lines).unwrap();
    close_v("prediction", &p.concat(), &w["prediction"], 1e-9);

    let mut half = LiveCar::new(Car::default(), 15.0, "C", Some(HalfCar::default()), 1).unwrap();
    half.advance(1.0, MAX_STEPS);
    let w = &g["half"];
    same("half", &half, w, 1e-8);
    let p = half.prediction(&[0.5, 1.2, 3.0, 11.0]).unwrap();
    close_v("half prediction", &p.concat(), &w["prediction"], 1e-9);
}

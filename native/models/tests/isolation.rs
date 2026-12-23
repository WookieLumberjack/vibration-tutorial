//! Vibration isolation's isolator and live run against the Python's numbers (`tests/golden/isolation.json`;
//! `tests/golden.py` says what it holds): each isolator's stiffness, response, peak and live state space; `carry`
//! across kinds and masses; `deflection_for`; and live runs scripted through dwells, ramps, live changes, a pluck,
//! a switch of what shakes and a reset.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::isolation::{Isolator, Mount, carry, deflection_for, held, live_system};
use vib_models::live_isolation::{CAPACITY, LiveIsolation, N_COLUMNS, Shaking, by_speed, col, dwell, free_body};

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "isolation.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {s}")),
        Value::Null => f64::NAN,
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

/// Each number to RTOL of the largest finite one in its array; NaN against NaN, ∞ against ∞.
fn close(found: &[f64], want: &[f64], what: &str) {
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    let scale = want
        .iter()
        .filter(|w| w.is_finite())
        .fold(0.0f64, |m, w| m.max(w.abs()))
        .max(1e-300);
    for (i, (f, w)) in found.iter().zip(want).enumerate() {
        let same = if w.is_finite() {
            (f - w).abs() <= RTOL * scale
        } else {
            w.is_nan() && f.is_nan() || f == w
        };
        assert!(same, "{what}[{i}]: {f} against {w} (of {scale})");
    }
}

fn one(found: f64, want: &Value, what: &str) {
    close(&[found], &[number(want)], what);
}

pub fn isolator(v: &Value) -> Isolator {
    Isolator {
        mass: number(&v["mass"]),
        rpm: number(&v["rpm"]),
        unbalance: number(&v["unbalance"]),
        deflection: number(&v["deflection"]),
        zeta: number(&v["zeta"]),
        mount: Mount::from_name(v["mount"].as_str().unwrap()).unwrap(),
        stiffness_ratio: number(&v["stiffness_ratio"]),
        stage_mass: number(&v["stage_mass"]),
        block: number(&v["block"]),
    }
}

fn shaking(v: &Value) -> Shaking {
    if v.as_u64().unwrap() == 0 {
        Shaking::Machine
    } else {
        Shaking::Floor
    }
}

#[test]
fn each_isolator_is_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if name.contains(": ") || name == "deflection_for" {
            continue;
        }
        seen += 1;
        let iso = isolator(&case["inputs"]["isolator"]);
        assert!(iso.valid(), "{name}: valid");
        let freqs = flat(&case["inputs"]["freqs"]);
        let out = &case["outputs"];
        let w = |k: &str| format!("{name}: {k}");
        for (k, v) in [
            ("total", iso.total()),
            ("stiffness", iso.stiffness()),
            ("damping", iso.damping()),
            ("natural_hz", iso.natural_hz()),
            ("speed_hz", iso.speed_hz()),
            ("force_at", iso.force_at(iso.speed_hz())),
            ("held_stage", iso.held_stage(0.003)),
            ("peak_transmissibility", iso.peak_transmissibility()),
        ] {
            one(v, &out[k], &w(k));
        }
        let response = iso.response(&freqs);
        for (k, pick) in [("receptance", 0), ("transmissibility", 1)] {
            let re: Vec<f64> = response
                .iter()
                .map(|r| if pick == 0 { r.0.re } else { r.1.re })
                .collect();
            let im: Vec<f64> = response
                .iter()
                .map(|r| if pick == 0 { r.0.im } else { r.1.im })
                .collect();
            close(&re, &flat(&out[k]["re"]), &w(&format!("{k} re")));
            close(&im, &flat(&out[k]["im"]), &w(&format!("{k} im")));
        }
        let (x, fl, t) = iso.at_speed();
        close(&[x, fl, t], &flat(&out["at_speed"]), &w("at_speed"));
        let live = live_system(&iso);
        let ls = &out["live_system"];
        close(&live.a.data, &flat(&ls["A"]), &w("A"));
        close(&live.b.data, &flat(&ls["B"]), &w("B"));
        close(&live.d, &flat(&ls["D"]), &w("D"));
        close(&live.e, &flat(&ls["E"]), &w("E"));
        assert_eq!(
            live.velocity as u64,
            ls["velocity"].as_u64().unwrap(),
            "{name}: velocity"
        );
        close(&held(&iso, 0.002, -0.0005), &flat(&out["held"]), &w("held"));
    }
    assert_eq!(seen, 8);
}

#[test]
fn carry_is_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if !name.starts_with("carry: ") {
            continue;
        }
        seen += 1;
        let i = &case["inputs"];
        let z = carry(
            &isolator(&i["old"]),
            &isolator(&i["new"]),
            &flat(&i["z"]),
            number(&i["g"]),
        );
        close(&z, &flat(&case["outputs"]["z"]), name);
    }
    assert_eq!(seen, 7);
}

#[test]
fn deflection_for_is_the_pythons() {
    let f = fixture();
    let case = &f["cases"]["deflection_for"];
    let found: Vec<f64> = case["inputs"]["pairs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| deflection_for(number(&p[0]), number(&p[1])).unwrap())
        .collect();
    close(&found, &flat(&case["outputs"]["deflection"]), "deflection_for");
    assert_eq!(deflection_for(25.0, 1.0), None);
}

fn run(case: &Value) -> LiveIsolation {
    let i = &case["inputs"];
    let mut live = LiveIsolation::new(isolator(&i["isolator"]), shaking(&i["shaking"]), CAPACITY);
    for step in i["script"].as_array().unwrap() {
        if let Some(n) = step.as_u64() {
            for _ in 0..n {
                live.advance(1.0 / 60.0);
            }
            continue;
        }
        match step[0].as_str().unwrap() {
            "set" => live.set_isolator(isolator(&step[1])),
            "speed" => live.set_speed(number(&step[1]), number(&step[2])),
            "shake" => live.set_shaking(shaking(&step[1])),
            "hold" => live.hold(number(&step[1])),
            "let_go" => live.let_go(),
            "reset" => live.reset(),
            s => panic!("no step {s}"),
        }
    }
    live
}

#[test]
fn the_live_runs_are_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if !name.starts_with("live: ") {
            continue;
        }
        seen += 1;
        let live = run(case);
        let out = &case["outputs"];
        let w = |k: &str| format!("{name}: {k}");

        // The record, every `every`th row, column by column.
        let rec = &out["record"];
        let every = rec["every"].as_u64().unwrap() as usize;
        let t: Vec<f64> = live.record.t.iter().copied().step_by(every).collect();
        close(&t, &flat(&rec["t"]), &w("record t"));
        let rows = rec["columns"].as_array().unwrap();
        assert_eq!(rows.len(), t.len(), "{name}: rows");
        for c in 0..N_COLUMNS {
            let found: Vec<f64> = live.record.rows.iter().step_by(every).map(|r| r[c]).collect();
            let want: Vec<f64> = rows.iter().map(|r| number(&r[c])).collect();
            close(
                &found,
                &want,
                &w(&format!("record {}", vib_models::live_isolation::COLUMNS[c])),
            );
        }

        let b = &out["books"];
        for (k, v) in [
            ("t", live.t),
            ("omega", live.omega),
            ("phase", live.phase),
            ("target", live.target),
            ("rate", live.rate),
            ("changed_at", live.changed_at),
            ("step_size", live.step_size()),
            ("floor_force", live.floor_force()),
        ] {
            one(v, &b[k], &w(k));
        }
        close(&live.z, &flat(&b["z"]), &w("z"));
        close(&live.edits, &flat(&b["edits"]), &w("edits"));
        assert_eq!(live.ramping(), b["ramping"].as_bool().unwrap(), "{name}: ramping");
        match (&b["held_at"], live.held_at) {
            (Value::Null, None) => {}
            (v, Some(x)) => one(x, v, &w("held_at")),
            (v, None) => panic!("{name}: held_at {v} against none"),
        }

        match (&out["dwell"], dwell(&live)) {
            (Value::Null, None) => {}
            (d, Some(m)) => {
                one(m.freq_hz, &d["freq_hz"], &w("dwell f"));
                close(
                    &[m.response.re, m.response.im],
                    &[number(&d["re"]), number(&d["im"])],
                    &w("dwell"),
                );
                assert_eq!(m.steady, d["steady"].as_bool().unwrap(), "{name}: steady");
            }
            (d, None) => panic!("{name}: dwell {d} against none"),
        }

        let speed: Vec<f64> = live.record.rows.iter().map(|r| r[col("speed")]).collect();
        let phase: Vec<f64> = live.record.rows.iter().map(|r| r[col("phase")]).collect();
        let floor: Vec<f64> = live.record.rows.iter().map(|r| r[col("floor")]).collect();
        let (rpm, peak) = by_speed(&speed, &phase, &floor);
        close(&rpm, &flat(&out["by_speed"]["rpm"]), &w("by_speed rpm"));
        close(&peak, &flat(&out["by_speed"]["peak"]), &w("by_speed peak"));

        let fb = free_body(&live, None, None);
        let fo = &out["free_body"];
        let arrows: Vec<_> = fb.arrows.iter().chain([&fb.net]).chain(fb.aside.iter()).collect();
        let want = fo["arrows"].as_array().unwrap();
        assert_eq!(arrows.len(), want.len(), "{name}: arrows");
        for (a, v) in arrows.iter().zip(want) {
            assert_eq!(a.name, v["name"].as_str().unwrap(), "{name}: arrow");
            assert_eq!(a.label, v["label"].as_str().unwrap(), "{name}: {} label", a.name);
            assert_eq!(a.role, v["role"].as_str().unwrap(), "{name}: {} role", a.name);
            assert_eq!(a.symbol, v["symbol"].as_str().unwrap(), "{name}: {} symbol", a.name);
            one(a.value, &v["value"], &w(&a.name));
        }
        one(fb.scale, &fo["scale"], &w("scale"));
        one(fb.aside_scale, &fo["aside_scale"], &w("aside_scale"));
    }
    assert_eq!(seen, 7);
}

//! Forcing an oscillator's core and live forced mass against the Python's numbers (`tests/golden/forcing.json`;
//! `tests/golden.py` says what it holds): each pulse's force and impulse, the pulse spectrum, the closed-form
//! responses and the step's shape, each wave's force, series and steady state; and live runs scripted through
//! hits, pushes let go, pulses, waves changed and stopped, live changes, a pluck and a reset.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::live_forcing::{CAPACITY, COLUMNS, LiveForcing, N_COLUMNS, convolution, harmonics, pulse_peak};
use vib_models::oscillator::Oscillator;
use vib_models::periodic::{Forcing, Wave, periodic_steady, response_coefficients};
use vib_models::transient::{Pulse, PulseKind, peak_ratio, peak_ratio_undamped, step_metrics};

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "forcing.json",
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

fn complex(found: &[c64], want: &Value, what: &str) {
    let re: Vec<f64> = found.iter().map(|c| c.re).collect();
    let im: Vec<f64> = found.iter().map(|c| c.im).collect();
    // one scale for both parts: a part that is zero in exact arithmetic is rounding either side
    let mut both = flat(&want["re"]);
    both.extend(flat(&want["im"]));
    let mut mine = re;
    mine.extend(im);
    close(&mine, &both, what);
}

fn oscillator(v: &Value) -> Oscillator {
    Oscillator::new(number(&v["mass"]), number(&v["stiffness"]), number(&v["damping"])).unwrap()
}

fn forcing(v: &Value) -> Forcing {
    Forcing {
        wave: Wave::from_name(v["wave"].as_str().unwrap()).unwrap(),
        amplitude: number(&v["amplitude"]),
        freq_hz: number(&v["freq_hz"]),
        duty: number(&v["duty"]),
    }
}

#[test]
fn the_pulses_are_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        let Some(kind) = name.strip_prefix("pulse: ") else {
            continue;
        };
        seen += 1;
        let p = &case["inputs"]["pulse"];
        let kind = PulseKind::from_name(kind).unwrap();
        assert_eq!(p["kind"].as_str().unwrap(), kind.name(), "{name}: kind");
        let pulse = Pulse::new(kind, number(&p["amplitude"]), number(&p["duration"]));
        let t = flat(&case["inputs"]["t"]);
        let out = &case["outputs"];
        let force: Vec<f64> = t.iter().map(|&t| pulse.force(t)).collect();
        close(&force, &flat(&out["force"]), &format!("{name}: force"));
        one(pulse.impulse(), &out["impulse"], &format!("{name}: impulse"));
        assert_eq!(pulse.has_duration(), out["has_duration"].as_bool().unwrap(), "{name}");
    }
    assert_eq!(seen, 5);
}

#[test]
fn the_pulse_spectrum_is_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if !name.starts_with("peak_ratio: ") {
            continue;
        }
        seen += 1;
        let i = &case["inputs"];
        let kind = PulseKind::from_name(i["kind"].as_str().unwrap()).unwrap();
        let ratios = flat(&i["ratios"]);
        let out = &case["outputs"];
        for (z, want) in flat(&i["zetas"]).iter().zip(out["peak"].as_array().unwrap()) {
            close(&peak_ratio(*z, kind, &ratios), &flat(want), &format!("{name}: ζ {z}"));
        }
        match &out["undamped"] {
            Value::Null => assert!(peak_ratio_undamped(kind, 0.3).is_none(), "{name}"),
            want => {
                let found: Vec<f64> = ratios.iter().map(|r| peak_ratio_undamped(kind, *r).unwrap()).collect();
                close(&found, &flat(want), &format!("{name}: undamped"));
            }
        }
    }
    assert_eq!(seen, 3);
}

#[test]
fn the_closed_forms_are_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if !name.starts_with("oscillator: ") {
            continue;
        }
        seen += 1;
        let osc = oscillator(&case["inputs"]["osc"]);
        let t = flat(&case["inputs"]["t"]);
        let out = &case["outputs"];
        let w = |k: &str| format!("{name}: {k}");
        close(
            &osc.impulse_response(&t),
            &flat(&out["impulse_response"]),
            &w("impulse"),
        );
        close(&osc.step_response(&t), &flat(&out["step_response"]), &w("step"));
        one(osc.step_overshoot(), &out["step_overshoot"], &w("overshoot"));
        let m = step_metrics(&osc);
        let sm = &out["step_metrics"];
        for (k, v) in [
            ("overshoot", m.overshoot),
            ("peak_time", m.peak_time),
            ("settling", m.settling),
            ("settling_estimate", m.settling_estimate),
        ] {
            one(v, &sm[k], &w(k));
        }
    }
    assert_eq!(seen, 5);
}

#[test]
fn the_waves_are_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if !name.starts_with("wave: ") {
            continue;
        }
        seen += 1;
        let i = &case["inputs"];
        let (fo, osc, t) = (forcing(&i["forcing"]), oscillator(&i["osc"]), flat(&i["t"]));
        let out = &case["outputs"];
        let w = |k: &str| format!("{name}: {k}");
        close(&periodic_steady(&osc, &fo, &t), &flat(&out["steady"]), &w("steady"));
        if out.get("force").is_none() {
            continue;
        }
        let n = i["harmonics"].as_u64().unwrap() as usize;
        let force: Vec<f64> = t.iter().map(|&t| fo.force(t)).collect();
        close(&force, &flat(&out["force"]), &w("force"));
        complex(&fo.coefficients(n), &out["coefficients"], &w("coefficients"));
        complex(&response_coefficients(&osc, &fo, n), &out["response"], &w("response"));
    }
    assert_eq!(seen, 7);
}

fn run(case: &Value) -> LiveForcing {
    let i = &case["inputs"];
    let mut live = LiveForcing::new(oscillator(&i["osc"]), CAPACITY);
    for step in i["script"].as_array().unwrap() {
        if let Some(n) = step.as_u64() {
            for _ in 0..n {
                live.advance(1.0 / 60.0);
            }
            continue;
        }
        match step[0].as_str().unwrap() {
            "apply" => {
                let kind = PulseKind::from_name(step[1].as_str().unwrap()).unwrap();
                live.apply(Pulse::new(kind, number(&step[2]), number(&step[3])));
            }
            "release" => live.release(),
            "wave" => live.set_wave(match &step[1] {
                Value::Null => None,
                w => Some(Forcing {
                    wave: Wave::from_name(w.as_str().unwrap()).unwrap(),
                    amplitude: number(&step[2]),
                    freq_hz: number(&step[3]),
                    duty: number(&step[4]),
                }),
            }),
            "params" => live.set_params(Oscillator::new(number(&step[1]), number(&step[2]), number(&step[3])).unwrap()),
            "hold" => live.hold(number(&step[1])),
            "let_go" => live.let_go(),
            "reset" => live.reset(),
            s => panic!("no step {s}"),
        }
    }
    live
}

fn optional(found: Option<f64>, want: &Value, what: &str) {
    match (want, found) {
        (Value::Null, None) => {}
        (v, Some(x)) => one(x, v, what),
        (v, None) => panic!("{what}: {v} against none"),
    }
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

        let rec = &out["record"];
        let every = rec["every"].as_u64().unwrap() as usize;
        let t: Vec<f64> = live.record.t.iter().copied().step_by(every).collect();
        close(&t, &flat(&rec["t"]), &w("record t"));
        let rows = rec["columns"].as_array().unwrap();
        assert_eq!(rows.len(), t.len(), "{name}: rows");
        for c in 0..N_COLUMNS {
            let found: Vec<f64> = live.record.rows.iter().step_by(every).map(|r| r[c]).collect();
            let want: Vec<f64> = rows.iter().map(|r| number(&r[c])).collect();
            close(&found, &want, &w(&format!("record {}", COLUMNS[c])));
        }

        let b = &out["books"];
        for (k, v) in [
            ("t", live.t),
            ("wave_start", live.wave_start),
            ("since", live.since),
            ("changed_at", live.changed_at),
            ("step_size", live.step_size()),
            ("force_now", live.force_now()),
        ] {
            one(v, &b[k], &w(k));
        }
        close(&live.z, &flat(&b["z"]), &w("z"));
        close(&live.edits, &flat(&b["edits"]), &w("edits"));
        let hits: Vec<f64> = live.hits.iter().flat_map(|(t, i)| [*t, *i]).collect();
        close(&hits, &flat(&b["hits"]), &w("hits"));
        assert_eq!(live.holding(), b["holding"].as_bool().unwrap(), "{name}: holding");
        optional(live.held_at, &b["held_at"], &w("held_at"));

        let pushes = out["pushes"].as_array().unwrap();
        assert_eq!(live.pushes.len(), pushes.len(), "{name}: pushes");
        for (j, (p, want)) in live.pushes.iter().zip(pushes).enumerate() {
            let pw = |k: &str| format!("{name}: push {j} {k}");
            one(p.start, &want["start"], &pw("start"));
            one(p.end, &want["end"], &pw("end"));
            one(p.finish(), &want["finish"], &pw("finish"));
            assert_eq!(p.quiet, want["quiet"].as_bool().unwrap(), "{}", pw("quiet"));
            assert_eq!(p.alone, want["alone"].as_bool().unwrap(), "{}", pw("alone"));
            match (&want["peak"], pulse_peak(&live, p)) {
                (Value::Null, None) => {}
                (v, Some(pk)) => {
                    assert_eq!(pk.kind, p.pulse.kind);
                    close(
                        &[pk.ratio, pk.peak, pk.zeta],
                        &[number(&v["ratio"]), number(&v["peak"]), number(&v["zeta"])],
                        &pw("peak"),
                    );
                }
                (v, None) => panic!("{}: {v} against none", pw("peak")),
            }
        }

        for count in [5usize, 12] {
            match (&out["harmonics"][count.to_string()], harmonics(&live, count)) {
                (Value::Null, None) => {}
                (v, Some(h)) => {
                    complex(&h.force, &v["force"], &w(&format!("harmonics {count} force")));
                    complex(&h.response, &v["response"], &w(&format!("harmonics {count} response")));
                    assert_eq!(h.steady, v["steady"].as_bool().unwrap(), "{name}: steady");
                }
                (v, None) => panic!("{name}: harmonics {count} {v} against none"),
            }
        }

        for (key, at) in [("now", None), ("before", Some(live.t - 0.3))] {
            match (&out["convolution"][key], convolution(&live, at)) {
                (Value::Null, None) => {}
                (v, Some(c)) => {
                    let cw = |k: &str| format!("{name}: convolution {key} {k}");
                    assert_eq!(c.tau.len() as u64, v["size"].as_u64().unwrap(), "{}", cw("size"));
                    let thin = |a: &[f64]| a.iter().copied().step_by(10).collect::<Vec<_>>();
                    close(&thin(&c.tau), &flat(&v["tau"]), &cw("tau"));
                    close(&thin(&c.force), &flat(&v["force"]), &cw("force"));
                    close(&thin(&c.h), &flat(&v["h"]), &cw("h"));
                    close(&thin(&c.product), &flat(&v["product"]), &cw("product"));
                    let hits: Vec<f64> = c.hits.iter().flat_map(|(t, i)| [*t, *i]).collect();
                    close(&hits, &flat(&v["hits"]), &cw("hits"));
                    for (k, x) in [("area", c.area), ("x", c.x), ("since", c.since), ("at", c.at)] {
                        one(x, &v[k], &cw(k));
                    }
                }
                (v, None) => panic!("{name}: convolution {key} {v} against none"),
            }
        }
    }
    assert_eq!(seen, 10);
}

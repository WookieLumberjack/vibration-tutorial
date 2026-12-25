//! Active control's panels against the Python's (`tests/golden/control_views.json`; `tests/golden.py`'s
//! `control_views` says what it holds): its scripts replayed, a state set, a tap rung and landed, a dwell run until
//! its point lands, and at each look the chain, the trace, the three tabs, the readout and the sweep.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::active_control::Law;
use vib_models::chain::ChainSystem;
use vib_models::control_trials::{self as ct, ControlState, Landed};
use vib_models::control_views::{self as cv, ResponseKey};
use vib_models::live_control::{self as lc, Kind};
use vib_models::plot::Curve;
use vib_models::recorder::Recorder;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "control_views.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {s}")),
        Value::Bool(b) => f64::from(u8::from(*b)),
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

fn text(v: &Value) -> &str {
    v.as_str().unwrap_or_else(|| panic!("not a string: {v}"))
}

/// Each within `rtol` of the largest finite value wanted; NaN where the Python's is.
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
        } else if w.is_infinite() {
            assert_eq!(g, w, "{what}[{i}]");
        } else {
            assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
        }
    }
}

fn five(x: f64) -> f64 {
    format!("{x:.4e}").parse().unwrap()
}

/// A long array as `_digest` keeps it (its size, finite count, Σ log₁₀|x| and every tenth value to 5 figures), a
/// short one whole.
fn values(found: &[f64], want: &Value, what: &str, rtol: f64) {
    if want.get("size").is_none() {
        return close(what, found, &flat(want), rtol);
    }
    assert_eq!(found.len() as f64, number(&want["size"]), "{what}: size");
    let finite = found.iter().filter(|x| x.is_finite()).count();
    assert_eq!(finite as f64, number(&want["finite"]), "{what}: finite");
    let logs: f64 = found
        .iter()
        .filter(|x| x.is_finite() && **x != 0.0)
        .map(|x| x.abs().log10())
        .sum();
    let w = flat(&want["logs"])[0];
    assert!(
        (logs - w).abs() <= 1e-4 * w.abs().max(1.0),
        "{what}: logs {logs}, the Python's {w}"
    );
    let every: Vec<f64> = found.iter().step_by(10).map(|x| five(*x)).collect();
    // to 1e-4 of their scale: rounded to 5 figures, a value on a rounding's edge lands either side
    close(&format!("{what}: every tenth"), &every, &flat(&want["every"]), 1e-4);
}

fn curve(found: &Curve, want: &Value, what: &str, rtol: f64) {
    values(&found.x, &want["x"], &format!("{what} x"), rtol);
    values(&found.y, &want["y"], &format!("{what} y"), rtol);
}

/// `fields` over `s`: the plain keys a script's state sets.
fn apply(s: &ControlState, fields: &Value) -> ControlState {
    let mut s = s.clone();
    for (k, v) in fields.as_object().unwrap() {
        match k.as_str() {
            "sensor" => s.sensor = v.as_i64().unwrap(),
            "actuator" => s.actuator = v.as_i64().unwrap(),
            "mass" => s.mass = v.as_i64().unwrap(),
            "out" => s.out = v.as_i64().unwrap(),
            "law" => s.law = Law::from_text(text(v)).unwrap(),
            "kind" => s.kind = Kind::from_text(text(v)).unwrap(),
            "gain" => s.gain = number(v),
            "lag_ms" => s.lag_ms = number(v),
            "limit" => s.limit = number(v),
            "hz" => s.hz = v.as_f64(),
            "ratio" => s.ratio = number(v),
            "on" => s.on = v.as_bool().unwrap(),
            "absorber" => s.absorber = v.as_bool().unwrap(),
            "tab" => s.tab = v.as_u64().unwrap() as usize,
            other => panic!("a field the script sets: {other}"),
        }
    }
    s
}

fn state_matches(s: &ControlState, want: &Value, what: &str) {
    assert_eq!(s.sensor, want["sensor"].as_i64().unwrap(), "{what}: sensor");
    assert_eq!(s.actuator, want["actuator"].as_i64().unwrap(), "{what}: actuator");
    assert_eq!(s.mass, want["mass"].as_i64().unwrap(), "{what}: mass");
    assert_eq!(s.out, want["out"].as_i64().unwrap(), "{what}: out");
    assert_eq!(s.law.text(), text(&want["law"]), "{what}: law");
    assert_eq!(s.kind.text(), text(&want["kind"]), "{what}: kind");
    assert_eq!(s.on, want["on"].as_bool().unwrap(), "{what}: on");
    assert_eq!(s.absorber, want["absorber"].as_bool().unwrap(), "{what}: absorber");
    close(
        &format!("{what}: numbers"),
        &[s.gain, s.lag_ms, s.limit, s.hz.unwrap(), s.ratio],
        &["gain", "lag_ms", "limit", "hz", "ratio"].map(|k| number(&want[k])),
        1e-12,
    );
}

#[test]
fn every_panel_on_the_scripts_is_the_pythons() {
    let fx = fixture();
    for (r, run) in fx["runs"].as_array().unwrap().iter().enumerate() {
        let sys = &run["system"];
        let masses = flat(&sys[0]);
        let n = masses.len();
        let system = ChainSystem::new(masses, flat(&sys[1]), flat(&sys[2]), vec![0.0; n], 1.0).unwrap();
        let mut state = ct::resolve(
            &apply(&ControlState::default(), &run["start"]).with_system(&system),
            &system,
        )
        .unwrap();
        let mut live = ct::live(&state, &system).unwrap();
        let mut landed = Landed::default();
        let mut recorder: Recorder<ResponseKey> = Recorder::default();
        let mut looks = run["looks"].as_array().unwrap().iter();
        for step in run["script"].as_array().unwrap() {
            let (op, arg) = (text(&step[0]), &step[1]);
            match op {
                "state" => {
                    state = ct::resolve(&apply(&state, arg), &system).unwrap();
                    ct::configure(&mut live, &state).unwrap();
                }
                "ring" => {
                    live.tap(Some(arg.as_u64().unwrap() as usize));
                    for _ in 0..400 {
                        if lc::ring_ready(&live).unwrap() {
                            break;
                        }
                        live.advance(0.1, lc::MAX_STEPS);
                    }
                    landed.land(lc::damping_point(&live).expect("a ring"));
                }
                "dwell" => {
                    let out = state.out_mass();
                    for _ in 0..1200 {
                        live.advance(0.1, lc::MAX_STEPS);
                        if let Some(m) = lc::response_measurement(&live, out)
                            && recorder.land(&m, &cv::response_key(&live, out)).is_some()
                        {
                            break;
                        }
                    }
                }
                "run" => {
                    live.advance(number(arg), lc::MAX_STEPS);
                }
                "look" => {
                    let want = looks.next().unwrap();
                    let what = format!("run {r} at {}", number(&want["t"]));
                    close(&format!("{what}: t"), &[live.t], &[number(&want["t"])], 1e-9);
                    state_matches(&state, &want["state"], &what);
                    let out = state.out_mass();
                    let pic = cv::chain_picture(&live, None);
                    let p = &want["picture"];
                    close(&format!("{what}: picture x"), &pic.x, &flat(&p[0]), 1e-6);
                    close(
                        &format!("{what}: picture"),
                        &[pic.force, pic.force_scale, pic.peak, pic.floor],
                        &[number(&p[1]), number(&p[2]), number(&p[3]), number(&p[6])],
                        1e-6,
                    );
                    assert_eq!(
                        (pic.actuator as u64, pic.sensor as u64),
                        (p[4].as_u64().unwrap(), p[5].as_u64().unwrap())
                    );
                    assert_eq!(pic.absorber.is_some(), !p[7].is_null(), "{what}: absorber");
                    assert_eq!(pic.saturated, p[8].as_bool().unwrap(), "{what}: saturated");
                    let back = cv::chain_picture(&live, Some(number(&want_at(step))));
                    let b = &want["back"];
                    close(&format!("{what}: back x"), &back.x, &flat(&b[0]), 1e-6);
                    close(
                        &format!("{what}: back"),
                        &[back.force, back.floor],
                        &[number(&b[1]), number(&b[2])],
                        1e-6,
                    );
                    let tv = cv::trace(&live, out);
                    let t = &want["trace"];
                    curve(&tv.watched, &t["watched"], &format!("{what}: trace watched"), 1e-6);
                    curve(&tv.sensor, &t["sensor"], &format!("{what}: trace sensor"), 1e-6);
                    curve(&tv.force, &t["force"], &format!("{what}: trace force"), 1e-6);
                    let rest = &t["rest"];
                    close(
                        &format!("{what}: trace rest"),
                        &[tv.limit, tv.span.0, tv.span.1, tv.top, tv.force_top],
                        &[
                            number(&rest[0]),
                            number(&rest[1][0]),
                            number(&rest[1][1]),
                            number(&rest[3]),
                            number(&rest[4]),
                        ],
                        1e-6,
                    );
                    close(&format!("{what}: marks"), &tv.marks, &flat(&rest[2]), 1e-9);
                    let dv = cv::damping_view(&live, &landed);
                    let d = &want["damping"];
                    curve(&dv.now, &d["now"], &format!("{what}: damping now"), 1e-6);
                    curve(&dv.earlier, &d["earlier"], &format!("{what}: damping earlier"), 1e-6);
                    let exact = d["exact"].as_array().unwrap();
                    assert_eq!(dv.exact.len(), exact.len(), "{what}: damping exact");
                    for (i, (c, w)) in dv.exact.iter().zip(exact).enumerate() {
                        curve(c, w, &format!("{what}: damping exact {i}"), 1e-8);
                    }
                    let rest = &d["rest"];
                    close(
                        &format!("{what}: damping rest"),
                        &[dv.gain, dv.x_range.0, dv.x_range.1, dv.y_range.0, dv.y_range.1],
                        &[
                            number(&rest[0]),
                            number(&rest[1][0]),
                            number(&rest[1][1]),
                            number(&rest[2][0]),
                            number(&rest[2][1]),
                        ],
                        1e-6,
                    );
                    assert_eq!(dv.unit, text(&rest[3]), "{what}: damping unit");
                    assert_eq!(dv.note, text(&rest[4]), "{what}: damping note");
                    let trail: Vec<f64> = flat(&want_trail(step));
                    let lv = cv::locus_view(&live, &trail, want_whole(step)).unwrap();
                    let l = &want["locus"];
                    curve(&lv.open, &l["open"], &format!("{what}: locus open"), 1e-8);
                    curve(&lv.now, &l["now"], &format!("{what}: locus now"), 1e-8);
                    curve(&lv.trail, &l["trail"], &format!("{what}: locus trail"), 1e-8);
                    curve(&lv.path, &l["path"], &format!("{what}: locus path"), 1e-8);
                    values(
                        &lv.path_gains,
                        &l["path"]["gains"],
                        &format!("{what}: locus gains"),
                        1e-12,
                    );
                    let rest = &l["rest"];
                    assert_eq!(lv.whole, rest[0].as_bool().unwrap(), "{what}: whole");
                    assert_eq!(lv.stable, rest[1].as_bool().unwrap(), "{what}: stable");
                    close(
                        &format!("{what}: locus ranges"),
                        &[lv.x_range.0, lv.x_range.1, lv.y_range.0, lv.y_range.1],
                        &[
                            number(&rest[2][0]),
                            number(&rest[2][1]),
                            number(&rest[3][0]),
                            number(&rest[3][1]),
                        ],
                        1e-8,
                    );
                    assert_eq!(lv.note, text(&rest[4]), "{what}: locus note");
                    let rv = cv::response_view(&live, &recorder, out).unwrap();
                    let w = &want["response"];
                    curve(&rv.now, &w["now"], &format!("{what}: response now"), 1e-6);
                    curve(&rv.earlier, &w["earlier"], &format!("{what}: response earlier"), 1e-6);
                    let exact = w["exact"].as_array().unwrap();
                    assert_eq!(rv.exact.len(), exact.len(), "{what}: response exact");
                    for ((c, name), e) in rv.exact.iter().zip(exact) {
                        curve(c, &e[0], &format!("{what}: response {name}"), 1e-8);
                        assert_eq!(*name, text(&e[1]), "{what}: response name");
                    }
                    let rest = &w["rest"];
                    close(
                        &format!("{what}: response rest"),
                        &[rv.hz, rv.x_range.0, rv.x_range.1],
                        &[number(&rest[0]), number(&rest[1][0]), number(&rest[1][1])],
                        1e-6,
                    );
                    assert_eq!(rv.label, text(&rest[2]), "{what}: label");
                    assert_eq!(rv.units, rest[3].as_str(), "{what}: units");
                    assert_eq!(rv.note, text(&rest[4]), "{what}: response note");
                    assert_eq!(cv::readout(&live).unwrap(), text(&want["readout"]), "{what}: readout");
                    assert_eq!(ct::info(&live).unwrap(), text(&want["info"]), "{what}: info");
                    close(
                        &format!("{what}: sweep"),
                        &cv::sweep_frequencies(&live).unwrap(),
                        &flat(&want["sweep"]),
                        1e-12,
                    );
                }
                other => panic!("a step: {other}"),
            }
        }
        assert!(looks.next().is_none(), "run {r}: every look replayed");
    }
}

fn want_at(step: &Value) -> Value {
    step[1]["at"].clone()
}

fn want_trail(step: &Value) -> Value {
    step[1]["trail"].clone()
}

fn want_whole(step: &Value) -> bool {
    step[1]["whole"].as_bool().unwrap()
}

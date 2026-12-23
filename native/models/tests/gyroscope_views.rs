//! The Gyroscope's views against the Python's (`tests/golden/gyroscope_views.json`; `tests/golden.py` says what it
//! holds): each trial's top let go live and run, its precession offered each quarter second; its texts, the
//! readout, the path, the potential (or E_λ), the log's points beside the steady rates, the free-body diagram;
//! then a push and the hand on the rim.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::free_body::{Arrow, FreeBody};
use vib_models::gyroscope::{Launch, Shape};
use vib_models::gyroscope_views::{self as view, GyroState, PrecessionLog, Setting};
use vib_models::live_top::{AXIS, CAPACITY, LiveTop, MOMENTUM, col};
use vib_models::stepping::Stepper;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "gyroscope_views.json",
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

/// The page's state from its plain form.
pub fn state(v: &Value) -> GyroState {
    GyroState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        mass: number(&v["mass"]),
        radius: number(&v["radius"]),
        height: number(&v["height"]),
        gravity: number(&v["gravity"]),
        spin_rpm: number(&v["spin_rpm"]),
        tilt: number(&v["tilt"]),
        launch: match v["launch"].as_str() {
            Some("REST") => Launch::Rest,
            Some("SLOW") => Launch::Slow,
            Some("FAST") => Launch::Fast,
            Some("SET") => Launch::Set,
            s => panic!("a launch {s:?}"),
        },
        precession: number(&v["precession"]),
        playback: v["playback"].as_u64().unwrap() as usize,
        tab: v["tab"].as_u64().unwrap() as usize,
        setting: match v["setting"].as_str() {
            Some("CUP") => Setting::Cup,
            Some("TABLE") => Setting::Table,
            Some("TIPPE") => Setting::Tippe,
            s => panic!("a setting {s:?}"),
        },
        tip_radius: number(&v["tip_radius"]),
        friction: number(&v["friction"]),
        low: number(&v["low"]),
        ratio: number(&v["ratio"]),
        shape: match v["shape"].as_str() {
            Some("DISC") => Shape::Disc,
            Some("SQUARE") => Shape::Square,
            Some("RECTANGLE") => Shape::Rectangle,
            s => panic!("a shape {s:?}"),
        },
        breadth: number(&v["breadth"]),
    }
}

/// Each within `rtol` of the largest of `want`, or both NaN.
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let scale = want
        .iter()
        .filter(|w| w.is_finite())
        .fold(0.0f64, |a, w| a.max(w.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: {g}, the Python's NaN");
        } else {
            assert!(
                (g - w).abs() <= rtol * scale,
                "{what}[{i}]: {g} against the Python's {w}"
            );
        }
    }
}

/// Every `every`-th item, and the last (`golden._thin`).
fn thin(v: &[f64], every: usize) -> Vec<f64> {
    if v.is_empty() {
        return vec![];
    }
    let mut keep: Vec<usize> = (every - 1..v.len()).step_by(every).collect();
    if keep.last() != Some(&(v.len() - 1)) {
        keep.push(v.len() - 1);
    }
    keep.iter().map(|&i| v[i]).collect()
}

/// The books' text up to the residual, which is round-off.
fn before_residual(s: &str) -> String {
    s.split(" It closes to").next().unwrap().to_string()
}

fn arrow(what: &str, got: &Arrow, want: &Value, rtol: f64) {
    assert_eq!(got.name, want["name"].as_str().unwrap(), "{what}: name");
    assert_eq!(got.label, want["label"].as_str().unwrap(), "{what} {}: label", got.name);
    assert_eq!(
        got.symbol,
        want["symbol"].as_str().unwrap(),
        "{what} {}: symbol",
        got.name
    );
    assert_eq!(got.role, want["role"].as_str().unwrap(), "{what} {}: role", got.name);
    let scale = number(&want["value"]).abs().max(1e-6);
    assert!(
        (got.value - number(&want["value"])).abs() <= rtol * scale,
        "{what} {}: {} against {}",
        got.name,
        got.value,
        want["value"]
    );
    match (got.at, want["at"].is_null()) {
        (None, true) => {}
        (Some((x, y)), false) => close(&format!("{what} {} at", got.name), &[x, y], &flat(&want["at"]), rtol),
        _ => panic!("{what} {}: at", got.name),
    }
    if let (Some((x, y)), false) = (got.direction, want["direction"].is_null()) {
        let w = flat(&want["direction"]);
        assert!(
            (x - w[0]).abs() <= 1e-6 && (y - w[1]).abs() <= 1e-6,
            "{what} {}: direction",
            got.name
        );
    }
}

fn free_body(what: &str, got: &FreeBody, want: &Value, rtol: f64) {
    let arrows = want["arrows"].as_array().unwrap();
    assert_eq!(got.arrows.len(), arrows.len(), "{what}: arrows");
    for (g, w) in got.arrows.iter().zip(arrows) {
        arrow(what, g, w, rtol);
    }
    arrow(what, &got.net, &want["net"], rtol);
    let aside = want["aside"].as_array().unwrap();
    assert_eq!(got.aside.len(), aside.len(), "{what}: aside");
    for (g, w) in got.aside.iter().zip(aside) {
        arrow(what, g, w, rtol);
    }
    close(
        &format!("{what}: scales"),
        &[got.scale, got.aside_scale],
        &[number(&want["scale"]), number(&want["aside_scale"])],
        rtol,
    );
    let (o, w) = (got.outline.as_ref().unwrap(), &want["outline"]);
    let lines: Vec<f64> = o.lines.iter().flatten().copied().collect();
    let bars: Vec<f64> = o.bars.iter().flatten().copied().collect();
    let circles: Vec<f64> = o.circles.iter().flatten().copied().collect();
    let pins: Vec<f64> = o.pins.iter().flat_map(|p| [p.0, p.1]).collect();
    close(&format!("{what}: lines"), &lines, &flat(&w["lines"]), rtol);
    close(&format!("{what}: bars"), &bars, &flat(&w["bars"]), rtol);
    close(&format!("{what}: circles"), &circles, &flat(&w["circles"]), rtol);
    close(&format!("{what}: pins"), &pins, &flat(&w["pins"]), rtol);
}

fn views(what: &str, live: &LiveTop, log: &PrecessionLog, trial: &GyroState, want: &Value, rtol: f64) {
    close(&format!("{what}: t"), &[live.t()], &[number(&want["t"])], 1e-9);
    assert_eq!(
        before_residual(&view::readout(live)),
        before_residual(want["readout"].as_str().unwrap()),
        "{what}: the readout"
    );
    let path = view::path_view(live);
    let w = &want["path"];
    assert_eq!(
        path.x.len() as u64,
        w["size"].as_u64().unwrap(),
        "{what}: the path's size"
    );
    assert_eq!(path.track, w["track"].as_bool().unwrap(), "{what}: track");
    close(&format!("{what}: path x"), &thin(&path.x, 25), &flat(&w["x"]), rtol);
    close(&format!("{what}: path y"), &thin(&path.y, 25), &flat(&w["y"]), rtol);
    close(
        &format!("{what}: path now"),
        &[path.now.0, path.now.1],
        &flat(&w["now"]),
        rtol,
    );

    let row = live.last();
    let e3 = [row[AXIS], row[AXIS + 1], row[AXIS + 2]];
    let l = [row[MOMENTUM], row[MOMENTUM + 1], row[MOMENTUM + 2]];
    let pv = if live.on_table() {
        view::table_potential_view(&live.table.unwrap(), row[col("jellett")], e3, row[col("energy")])
    } else {
        view::potential_view(&live.motion.top, l, e3, row[col("energy")])
    };
    let w = &want["potential"];
    close(&format!("{what}: θ"), &thin(&pv.theta, 12), &flat(&w["theta"]), 1e-9);
    close(&format!("{what}: U"), &thin(&pv.u, 12), &flat(&w["U"]), rtol);
    close(&format!("{what}: level"), &[pv.level], &[number(&w["level"])], rtol);
    close(&format!("{what}: now"), &[pv.now], &[number(&w["now"])], rtol);
    let turns = flat(&w["turns"]);
    for (g, t) in [pv.turns.0, pv.turns.1].iter().zip(&turns) {
        assert!(
            t.is_nan() && g.is_nan() || (g - t).abs() <= 1e-6 * 180.0,
            "{what}: turns {:?} against {turns:?}",
            pv.turns
        );
    }

    let points = want["points"].as_array().unwrap();
    assert_eq!(log.points.len(), points.len(), "{what}: the log's points");
    for (p, w) in log.points.iter().zip(points) {
        close(
            &format!("{what}: a point"),
            &[p.since, p.spin, p.rate, p.tilt],
            &[
                number(&w["since"]),
                number(&w["spin"]),
                number(&w["rate"]),
                number(&w["tilt"]),
            ],
            rtol,
        );
    }
    let w = &want["precession"];
    let tilt = row[AXIS + 2].clamp(-1.0, 1.0).acos().to_degrees();
    let most = log
        .points
        .iter()
        .map(|p| p.spin.abs())
        .chain([trial.spin_rpm.abs(), 100.0])
        .fold(f64::NEG_INFINITY, f64::max)
        * 2.0;
    close(
        &format!("{what}: tilt, most"),
        &[tilt, most],
        &[number(&w["tilt"]), number(&w["most"])],
        rtol,
    );
    let prec = view::precession_view(&live.motion.top, tilt, &log.points, most);
    close(
        &format!("{what}: spins"),
        &thin(&prec.spin, 10),
        &flat(&w["spin"]),
        1e-9,
    );
    close(&format!("{what}: slow"), &thin(&prec.slow, 10), &flat(&w["slow"]), rtol);
    close(&format!("{what}: fast"), &thin(&prec.fast, 10), &flat(&w["fast"]), rtol);

    free_body(what, &view::free_body(live, None, None), &want["free_body"], rtol);
}

const RTOL: f64 = 1e-9;

#[test]
fn each_trial_run_live_shows_what_the_python_does() {
    let fx = fixture();
    for (name, case) in fx["cases"].as_object().unwrap() {
        let trial = state(&case["state"]);
        assert_eq!(view::info(&trial.top()), case["info"].as_str().unwrap(), "{name}: info");
        match trial.round_top() {
            Some(t) => assert_eq!(
                view::table_info(&t),
                case["table_info"].as_str().unwrap(),
                "{name}: table"
            ),
            None => assert!(case["table_info"].is_null(), "{name}: no table"),
        }
        assert_eq!(
            view::launch_info(&trial.motion(), trial.launch),
            case["launch_info"].as_str().unwrap(),
            "{name}: launch"
        );
        let mut live = LiveTop::new(Some(trial.motion()), trial.round_top(), CAPACITY);
        let mut log = PrecessionLog::default();
        let seconds = number(&case["seconds"]);
        let mut offered = vec![];
        while live.t() < seconds - 1e-9 {
            live.advance_most(0.25);
            offered.push(log.offer(&live, live.motion.top.polar()).is_some());
        }
        let want: Vec<bool> = case["offered"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        assert_eq!(offered, want, "{name}: when it offered a point");
        views(name, &live, &log, &trial, &case["views"], RTOL);
    }
}

#[test]
fn a_push_and_the_hand_on_the_rim_as_the_python() {
    let fx = fixture();
    let w = &fx["hand"];
    let trial = state(&fx["cases"]["Let go at rest"]["state"]);
    let mut live = LiveTop::new(Some(trial.motion()), None, CAPACITY);
    let log = PrecessionLog::default();
    live.advance_most(0.5);
    let reach = 0.05;
    let row = live.last();
    let at = [row[AXIS] * reach, row[AXIS + 1] * reach, row[AXIS + 2] * reach];
    close("at", &at, &flat(&w["at"]), RTOL);
    let torque = view::push_torque(view::live_mass(&live), reach, at, [0.0, 0.01, 0.0], None);
    close("the push", &torque, &flat(&w["torque"]), RTOL);
    live.push(torque);
    live.advance_most(0.02);
    free_body("pushed", &view::free_body(&live, None, None), &w["pushed"], RTOL);
    let rim = view::rim_torque(live.motion.top.polar(), live.motion.spin, 1);
    close("the rim", &[rim], &[number(&w["rim"])], 1e-9);
    live.spin(rim);
    live.advance_most(0.25);
    views("spun", &live, &log, &trial, &w["spun"], RTOL);
    let about = view::push_torque(0.3, 0.04, [0.01, 0.0, 0.04], [0.0, 0.02, 0.0], Some([0.0, 0.0, 0.02]));
    close("about G", &about, &flat(&w["about"]), 1e-9);
    close(
        "against",
        &[view::rim_torque(4e-4, -10.0, -1)],
        &[number(&w["against"])],
        1e-9,
    );
}

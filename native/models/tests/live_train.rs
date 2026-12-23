//! The live train against the Python's numbers (`tests/golden/live_train.json`; `tests/golden.py` says what it
//! holds): the fan run up in frames on its drive, a new speed, a live change, the hand, the changes it refuses and a
//! new motor; the compressor's synchronous start with the excitation changed and the mesh's error taken away; the
//! record row by row (thinned), its marks, the tracker's points and the books.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::live_train::{LiveTrain, columns};
use vib_models::torsional::{Disc, DriveTrain, Excitation, Link, Mesh, Shaft};
use vib_models::torsional_startup::{Motor, MotorKind};

const RTOL: f64 = 1e-9;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "live_train.json",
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

/// Each of `got` within `rtol` of the largest of `want`.
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if !w.is_finite() {
            assert!(
                g.is_nan() == w.is_nan() && (w.is_nan() || g == w),
                "{what}[{i}]: {g}, the Python's {w}"
            );
            continue;
        }
        assert!(
            (g - w).abs() <= rtol * scale.max(1e-300),
            "{what}[{i}]: {g}, the Python's {w}"
        );
    }
}

/// Each of `got` within `tol` of `want`.
fn close_on(what: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn train(v: &Value) -> DriveTrain {
    let discs = v["discs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| {
            Disc::new(
                d["name"].as_str().unwrap(),
                number(&d["inertia"]),
                number(&d["damping"]),
            )
        })
        .collect();
    let links = v["links"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| {
            let name = l["name"].as_str().unwrap().to_string();
            if l.get("teeth_in").is_some() {
                Link::Mesh(Mesh {
                    teeth_in: l["teeth_in"].as_u64().unwrap() as u32,
                    teeth_out: l["teeth_out"].as_u64().unwrap() as u32,
                    base_radius: number(&l["base_radius"]),
                    stiffness: number(&l["stiffness"]),
                    damping: number(&l["damping"]),
                    error: number(&l["error"]),
                    name,
                })
            } else {
                Link::Shaft(Shaft {
                    stiffness: number(&l["stiffness"]),
                    damping: number(&l["damping"]),
                    name,
                })
            }
        })
        .collect();
    let excitation = match &v["excitation"] {
        Value::Null => None,
        e => Some(Excitation {
            disc: e["disc"].as_u64().unwrap() as usize,
            harmonics: e["harmonics"]
                .as_array()
                .unwrap()
                .iter()
                .map(|h| (number(&h[0]), number(&h[1])))
                .collect(),
            name: e["name"].as_str().unwrap().into(),
        }),
    };
    DriveTrain::new(discs, links, excitation).unwrap()
}

fn motor(v: &Value) -> Motor {
    Motor {
        kind: MotorKind::from_name(v["kind"].as_str().unwrap()).unwrap(),
        line_hz: number(&v["line_hz"]),
        pole_pairs: v["pole_pairs"].as_u64().unwrap() as u32,
        breakdown: number(&v["breakdown"]),
        breakdown_slip: number(&v["breakdown_slip"]),
        transient: number(&v["transient"]),
        time_constant: number(&v["time_constant"]),
        pulsating: number(&v["pulsating"]),
        field: number(&v["field"]),
        field_slip: number(&v["field_slip"]),
    }
}

fn option(v: &Value) -> Option<f64> {
    (!v.is_null()).then(|| number(v))
}

#[test]
fn the_live_train_records_as_the_pythons() {
    let f = fixture();
    for (name, case) in f.as_object().unwrap() {
        let s = &case["start"];
        let tr = train(&s["train"]);
        let names = columns(tr.n());
        assert_eq!(
            names,
            case["columns"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect::<Vec<_>>()
        );
        let mut live = LiveTrain::new(tr, motor(&s["motor"]), number(&s["load"]), option(&s["rpm"]), 60_000);
        for (k, step) in case["steps"].as_array().unwrap().iter().enumerate() {
            let what = format!("{name} step {k} ({})", step["op"].as_str().unwrap());
            match step["op"].as_str().unwrap() {
                "frames" => {
                    let kept: usize = (0..step["count"].as_u64().unwrap())
                        .map(|_| live.advance(1.0 / 60.0))
                        .sum();
                    assert_eq!(kept as u64, step["kept"].as_u64().unwrap(), "{what}");
                }
                "advance" => {
                    assert_eq!(
                        live.advance(number(&step["duration"])) as u64,
                        step["kept"].as_u64().unwrap(),
                        "{what}"
                    )
                }
                "speed" => live.set_speed(number(&step["rpm"])),
                "train" => assert_eq!(
                    live.set_train(train(&step["train"])),
                    step["carried"].as_bool().unwrap(),
                    "{what}"
                ),
                "motor" => assert_eq!(
                    live.set_motor(motor(&step["motor"]), number(&step["load"])),
                    step["carried"].as_bool().unwrap(),
                    "{what}"
                ),
                _ => live.hand(step["disc"].as_u64().unwrap() as usize, number(&step["torque"])),
            }
            let a = &step["after"];
            close(
                &format!("{what} t"),
                &[live.t(), live.changed_at],
                &[number(&a["t"]), number(&a["changed_at"])],
                RTOL,
            );
            close(&format!("{what} h"), &[live.sim.h], &[number(&a["h"])], RTOL);
            assert_eq!(live.held(), a["held"].as_bool().unwrap(), "{what}");
            assert_eq!(live.record.len() as u64, a["size"].as_u64().unwrap(), "{what} size");
            assert_eq!(
                live.tracker.points.len() as u64,
                a["points"].as_u64().unwrap(),
                "{what} points"
            );
        }
        let every = case["every"].as_u64().unwrap() as usize;
        let size = live.record.len();
        let mut keep: Vec<usize> = (0..size).step_by(every).collect();
        if !(size - 1).is_multiple_of(every) {
            keep.push(size - 1);
        }
        close(
            &format!("{name} t"),
            &keep.iter().map(|&i| live.record.t[i]).collect::<Vec<_>>(),
            &flat(&case["t"]),
            RTOL,
        );
        let want: Vec<Vec<f64>> = case["rows"].as_array().unwrap().iter().map(flat).collect();
        let n = live.train().n();
        let top_speed = live
            .record
            .column(live.col("speed0"), 0)
            .iter()
            .fold(0.0f64, |m, v| m.max(v.abs()));
        let books = live.col("stored");
        let book_scale = want
            .iter()
            .flat_map(|r| &r[books..])
            .fold(0.0f64, |m, v| m.max(v.abs()));
        for (c, col) in names.iter().enumerate() {
            let g: Vec<f64> = keep.iter().map(|&i| live.record.row(i)[c]).collect();
            let w: Vec<f64> = want.iter().map(|r| r[c]).collect();
            let what = format!("{name} {col}");
            let own = w.iter().fold(0.0f64, |m, v| m.max(v.abs())); // the fixture keeps 10 digits of each
            if col.starts_with("link") || col.starts_with("high") || col.starts_with("low") {
                // a link's torque k (w·θ) w₀ cancels the whole turn's angles: its rounding is theirs (the run's
                // own test, tests/torsional.rs, says more)
                let i: usize = col.trim_start_matches(char::is_alphabetic).parse().unwrap();
                let (wi, ki, _) = live.train().link_terms(i);
                let scale = w.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let fastest = live.train().speeds().iter().fold(1.0f64, |m, v| m.max(v.abs()));
                let turn = top_speed * live.record.t[size - 1] * fastest * (wi[0].abs() + wi[1].abs());
                for (r, (gv, wv)) in g.iter().zip(&w).enumerate() {
                    let tol = RTOL * scale + 1e-14 * ki * wi[0].abs() * turn;
                    assert!((gv - wv).abs() <= tol, "{what}[{r}]: {gv}, the Python's {wv}");
                }
            } else if c >= books {
                close_on(&what, &g, &w, RTOL * book_scale);
            } else if col == "angle" {
                // the whole turn kept off: θ mod 2π, rounded as the whole angle is
                let turn = top_speed * live.record.t[size - 1];
                close_on(&what, &g, &w, RTOL * own + 1e-13 * turn.max(1.0));
            } else if col.starts_with("twist") {
                // θ_i/s_i − θ₀: the whole turn cancels, its rounding is the turn's
                let turn = top_speed * live.record.t[size - 1];
                close_on(&what, &g, &w, RTOL * own + 1e-13 * turn.max(1.0) * (n as f64));
            } else {
                close(&what, &g, &w, RTOL);
            }
        }
        close(&format!("{name} marks"), &live.edits, &flat(&case["edits"]), RTOL);
        close(
            &format!("{name} orders"),
            &live.tracker.orders,
            &flat(&case["orders"]),
            RTOL,
        );
        let points = case["points"].as_array().unwrap();
        assert_eq!(live.tracker.points.len(), points.len(), "{name} points");
        for (k, (p, w)) in live.tracker.points.iter().zip(points).enumerate() {
            let what = format!("{name} point {k}");
            close(
                &format!("{what} t"),
                &[p.t, p.rpm],
                &[number(&w["t"]), number(&w["rpm"])],
                RTOL,
            );
            assert_eq!(p.steady, w["steady"].as_bool().unwrap(), "{what} steady");
            let got: Vec<f64> = p.swing.iter().flatten().copied().collect();
            close(&format!("{what} swing"), &got, &flat(&w["swing"]), 1e-7);
        }
        let view = live.energy_view().unwrap();
        let rows = case["energy"]["rows"].as_array().unwrap();
        let scale = rows.iter().map(|r| number(&r[1]).abs()).fold(0.0f64, f64::max);
        for (r, w) in view.rows.iter().zip(rows) {
            assert_eq!(
                (r.name.as_str(), r.role.as_str()),
                (w[0].as_str().unwrap(), w[2].as_str().unwrap())
            );
            close_on(
                &format!("{name} {}", r.name),
                &[r.value],
                &[number(&w[1])],
                RTOL * scale,
            );
        }
        let text = case["energy"]["text"].as_str().unwrap();
        let cut = |t: &str| t.split(" It closes to").next().unwrap().to_string();
        assert_eq!(cut(&view.text), cut(text), "{name} books");
    }
}

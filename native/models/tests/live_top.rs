//! The top live against the Python's (`tests/golden/live_top.json`; `tests/golden.py` says what it holds): in its
//! cup and on a table, let go, run, pushed, spun on the rim, changed as it turns (and a change it can't carry),
//! the record thinned to RECORD_DT row by row, its marks, the change's time and the books.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::gyroscope::{Motion, RPM, Shape, Top};
use vib_models::live_top::{CAPACITY, LiveTop, N_COLUMNS};
use vib_models::sliding_top::RoundTop;
use vib_models::stepping::Stepper;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "live_top.json",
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

fn top(v: &Value) -> Top {
    Top {
        mass: number(&v["mass"]),
        radius: number(&v["radius"]),
        height: number(&v["height"]),
        gravity: number(&v["gravity"]),
        shape: match v["shape"].as_str() {
            Some("DISC") => Shape::Disc,
            Some("SQUARE") => Shape::Square,
            Some("RECTANGLE") => Shape::Rectangle,
            s => panic!("a shape {s:?}"),
        },
        breadth: number(&v["breadth"]),
    }
}

fn table(v: &Value) -> Option<RoundTop> {
    if v.is_null() {
        return None;
    }
    Some(RoundTop {
        mass: number(&v["mass"]),
        polar: number(&v["polar"]),
        central: number(&v["central"]),
        offset: number(&v["offset"]),
        radius: number(&v["radius"]),
        friction: number(&v["friction"]),
        gravity: number(&v["gravity"]),
        rim: number(&v["rim"]),
    })
}

/// Within `rtol` of `scale`, or both NaN.
fn near(what: &str, got: f64, want: f64, scale: f64, rtol: f64) {
    if want.is_nan() {
        assert!(got.is_nan(), "{what}: {got}, the Python's NaN");
    } else {
        assert!(
            (got - want).abs() <= rtol * scale.max(1e-300),
            "{what}: {got}, the Python's {want}"
        );
    }
}

#[test]
fn the_live_top_runs_as_the_pythons() {
    let f = fixture();
    for (name, run) in f.as_object().unwrap() {
        let m = &run["motion"];
        let motion = Motion::new(top(&m["top"]), number(&m["rpm"]) * RPM, number(&m["tilt"]), 0.0);
        let mut live = LiveTop::new(Some(motion), table(&run["table"]), CAPACITY);
        for (k, step) in run["steps"].as_array().unwrap().iter().enumerate() {
            let what = format!("{name} step {k}");
            match step["op"].as_str().unwrap() {
                "advance" => {
                    let kept = live.advance(number(&step["duration"]));
                    assert_eq!(kept as u64, step["kept"].as_u64().unwrap(), "{what}: kept");
                }
                "push" => live.push(flat(&step["torque"]).try_into().unwrap()),
                "spin" => live.spin(number(&step["torque"])),
                _ => {
                    let carried = live.set_top(top(&step["top"]), table(&step["table"]));
                    assert_eq!(carried, step["carried"].as_bool().unwrap(), "{what}: carried");
                }
            }
            let after = &step["after"];
            near(&format!("{what} t"), live.t(), number(&after["t"]), 1.0, 1e-9);
            assert_eq!(live.held(), after["held"].as_bool().unwrap(), "{what}: held");
            near(
                &format!("{what} changed at"),
                live.changed_at,
                number(&after["changed_at"]),
                1.0,
                1e-9,
            );
            near(
                &format!("{what} changes"),
                live.changes,
                number(&after["changes"]),
                1.0,
                1e-9,
            );
            assert_eq!(
                live.record.len() as u64,
                after["size"].as_u64().unwrap(),
                "{what}: size"
            );
        }
        // the record, row by row: each column against its own size over the run
        let every = run["every"].as_u64().unwrap() as usize;
        let size = live.record.len();
        let mut keep: Vec<usize> = (0..size).step_by(every).collect();
        if !(size - 1).is_multiple_of(every) {
            keep.push(size - 1);
        }
        let want_t = flat(&run["t"]);
        let want_rows: Vec<Vec<f64>> = run["rows"].as_array().unwrap().iter().map(flat).collect();
        assert_eq!(keep.len(), want_rows.len(), "{name}: rows kept");
        let mut scale = [0.0f64; N_COLUMNS];
        for row in &want_rows {
            for (j, v) in row.iter().enumerate() {
                if v.is_finite() {
                    scale[j] = scale[j].max(v.abs());
                }
            }
        }
        for (i, (k, want)) in keep.iter().zip(&want_rows).enumerate() {
            near(&format!("{name} t[{i}]"), live.record.t[*k], want_t[i], 1.0, 1e-9);
            for (j, w) in want.iter().enumerate() {
                // positions and directions against 1, energies and momenta against their run's largest
                // (the books' columns, the energy, the hand's, friction's and the changes', against the largest of them)
                let books = scale[18..22].iter().fold(0.0f64, |m, v| m.max(*v));
                let s = if j < 6 || (9..14).contains(&j) {
                    1.0f64.max(scale[j])
                } else if j >= 18 {
                    books
                } else {
                    scale[j]
                };
                near(
                    &format!("{name} row {i} column {j}"),
                    live.record.rows[*k][j],
                    *w,
                    s,
                    1e-7,
                );
            }
        }
        let edits = flat(&run["edits"]);
        assert_eq!(live.edits.len(), edits.len(), "{name}: marks");
        for (g, w) in live.edits.iter().zip(&edits) {
            near(&format!("{name} mark"), *g, *w, 1.0, 1e-9);
        }
        assert_eq!(live.stopped(), run["stopped"].as_str().unwrap(), "{name}: stopped");
        let view = live.energy_view().expect("a record");
        let want = &run["energy"];
        let rows = want["rows"].as_array().unwrap();
        let largest = rows.iter().map(|r| number(&r[1]).abs()).fold(0.0, f64::max);
        for (g, w) in view.rows.iter().zip(rows) {
            assert_eq!(g.name, w[0].as_str().unwrap(), "{name}");
            assert_eq!(g.role, w[2].as_str().unwrap(), "{name}");
            near(&format!("{name} {}", g.name), g.value, number(&w[1]), largest, 1e-8);
        }
        near(
            &format!("{name} residual"),
            view.residual,
            number(&want["residual"]),
            largest,
            1e-8,
        );
        let text = want["text"].as_str().unwrap();
        let before = |s: &str| s.split(" It closes to").next().unwrap().to_string();
        assert_eq!(before(&view.text), before(text), "{name}: the books' text");
    }
}

#[test]
fn a_push_moves_l_by_its_impulse_and_the_books_close() {
    let motion = Motion::new(Top::default(), 1500.0 * RPM, 0.5, 0.0);
    let mut live = LiveTop::new(Some(motion), None, CAPACITY);
    live.advance(0.2);
    let before = live.last()[6..9].to_vec();
    live.push([0.0, 0.0, 0.02]);
    live.advance(0.2);
    // gravity's moment is horizontal, so L's vertical part moves by the push's alone
    let after = live.last()[6..9].to_vec();
    assert!(
        (after[2] - before[2] - 0.02 * 0.05).abs() < 1e-12,
        "{} → {}",
        before[2],
        after[2]
    );
    let view = live.energy_view().unwrap();
    assert!(
        view.residual.abs() < 1e-5 * view.rows[0].value.abs(),
        "the books close: {}",
        view.residual
    );
}

//! Coordinates & bases' core and live model against the Python's numbers (`tests/golden/bases.json`;
//! `tests/golden.py` says what it holds): each system's matrices, modes, the matrices and frequencies in three bases,
//! Rayleigh's quotient along five rails, the state matrix and the exact steps; and the live two masses scripted
//! through plucks, rails put on, turned and taken off, live changes, holds and resets.

use std::path::PathBuf;

use serde_json::Value;
use vib_kernels::linalg::Mat;
use vib_models::bases::{self as b, Steps, TwoMass};
use vib_models::live_bases::{self as lb, LiveBases};
use vib_models::live_run::EnergyView;

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "..", "tests", "golden", "bases.json"]
        .iter()
        .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {s}")),
        Value::Null => f64::NAN,
        Value::Bool(b) => f64::from(u8::from(*b)),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

/// Each number to RTOL of the largest finite one in its array.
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

fn two_mass(v: &Value) -> TwoMass {
    let f = |k: &str| number(&v[k]);
    TwoMass {
        m1: f("m1"),
        m2: f("m2"),
        k1: f("k1"),
        k2: f("k2"),
        k3: f("k3"),
        c: f("c"),
    }
}

fn m2(m: [[f64; 2]; 2]) -> Vec<f64> {
    vec![m[0][0], m[0][1], m[1][0], m[1][1]]
}

fn columns(v: &Value) -> Vec<[f64; 2]> {
    let a = flat(v);
    vec![[a[0], a[2]], [a[1], a[3]]]
}

fn energy(view: Option<EnergyView>, want: &Value, name: &str) {
    match (&view, want) {
        (None, Value::Null) => {}
        (Some(v), e) => {
            for (r, want) in v.rows.iter().zip(e["rows"].as_array().unwrap()) {
                assert_eq!(r.name, want["name"].as_str().unwrap());
                assert_eq!(r.role, want["role"].as_str().unwrap());
                one(r.value, &want["value"], &format!("{name}: {}", r.name));
            }
            // the text to its residual, which is round-off
            let cut = |s: &str| s.split(" It closes").next().unwrap().to_string();
            assert_eq!(cut(&v.text), cut(e["text"].as_str().unwrap()), "{name}: text");
            assert!(v.residual.abs() < 1e-6, "{name}: the books close");
        }
        (None, e) => panic!("{name}: no energy view, the Python's {e}"),
    }
}

fn record<const N: usize>(t: &[f64], rows: &[[f64; N]], want: &Value, columns: &[&str], name: &str) {
    let every = want["every"].as_u64().unwrap() as usize;
    let ts: Vec<f64> = t.iter().copied().step_by(every).collect();
    close(&ts, &flat(&want["t"]), &format!("{name}: record t"));
    let wanted = want["columns"].as_array().unwrap();
    assert_eq!(wanted.len(), ts.len(), "{name}: rows");
    for (c, column) in columns.iter().enumerate() {
        let found: Vec<f64> = rows.iter().step_by(every).map(|r| r[c]).collect();
        let w: Vec<f64> = wanted.iter().map(|r| number(&r[c])).collect();
        close(&found, &w, &format!("{name}: record {column}"));
    }
}

#[test]
fn the_two_masses_match_the_python() {
    let fx = fixture();
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        if !name.starts_with("system: ") {
            continue;
        }
        seen += 1;
        let (inp, out) = (&case["inputs"], &case["outputs"]);
        let p = two_mass(&inp["system"]);
        let w = |k: &str| format!("{name}: {k}");
        let (m, c, k) = p.matrices();
        close(&m2(m), &flat(&out["M"]), &w("M"));
        close(&m2(c), &flat(&out["C"]), &w("C"));
        close(&m2(k), &flat(&out["K"]), &w("K"));
        let (hz, shapes) = p.modes();
        close(&hz, &flat(&out["hz"]), &w("hz"));
        close(&m2(shapes), &flat(&out["shapes"]), &w("shapes"));
        let arrows = [
            ("the masses", vec![[1.0, 0.0], [0.0, 1.0]]),
            ("skewed", vec![b::direction(20.0), b::direction(115.0)]),
            ("the modes", columns(&out["shapes"])),
        ];
        for (basis, v) in arrows {
            let want = &out["in bases"][basis];
            let (bm, bc, bk) = (b::transformed(&v, &m), b::transformed(&v, &c), b::transformed(&v, &k));
            close(&bm.data, &flat(&want["M"]), &w(&format!("{basis} M")));
            close(&bc.data, &flat(&want["C"]), &w(&format!("{basis} C")));
            close(&bk.data, &flat(&want["K"]), &w(&format!("{basis} K")));
            close(
                &b::frequencies(&bm, &bk),
                &flat(&want["hz"]),
                &w(&format!("{basis} hz")),
            );
        }
        for rail in out["rails"].as_array().unwrap() {
            let d = number(&rail["degrees"]);
            let u = b::direction(d);
            let what = |k: &str| w(&format!("rail {d}° {k}"));
            close(&u, &flat(&rail["u"]), &what("u"));
            one(b::rayleigh(&u, &m, &k), &rail["rayleigh"], &what("rayleigh"));
            one(b::rayleigh_hz(&u, &m, &k), &rail["hz"], &what("hz"));
            one(b::angle(&[-u[0], -u[1]]), &rail["angle"], &what("angle"));
            close(
                &b::unit([-3.0 * u[0], -3.0 * u[1]]),
                &flat(&rail["unit"]),
                &what("unit"),
            );
        }
        let mat = |a: [[f64; 2]; 2]| Mat::from_rows(2, 2, m2(a));
        let a = b::state_matrix(&mat(m), &mat(c), &mat(k));
        close(&a.data, &flat(&out["state matrix"]), &w("state matrix"));
        let st = &out["steps"];
        let mut steps = Steps::new(mat(m), mat(c), mat(k), Some(vec![0.02, -0.01, 0.0, 0.3]), 0.0);
        one(steps.step_size(), &st["h"], &w("h"));
        for (i, (d, want)) in [0.1, 0.0123, 0.25]
            .iter()
            .zip(st["runs"].as_array().unwrap())
            .enumerate()
        {
            let run = steps.advance(*d);
            assert_eq!(run.t.len() as u64, want["n"].as_u64().unwrap(), "{name}: run {i} steps");
            let thin = |v: &[f64]| v.iter().copied().step_by(5).collect::<Vec<f64>>();
            close(&thin(&run.t), &flat(&want["t"]), &w(&format!("run {i} t")));
            let zs: Vec<f64> = run.z.iter().step_by(5).flatten().copied().collect();
            close(&zs, &flat(&want["z"]), &w(&format!("run {i} z")));
            close(&thin(&run.lost), &flat(&want["lost"]), &w(&format!("run {i} lost")));
        }
        one(steps.t, &st["t"], &w("t"));
        close(&steps.z, &flat(&st["z"]), &w("z"));
        one(steps.dissipated, &st["dissipated"], &w("dissipated"));
    }
    assert_eq!(seen, 4);
}

#[test]
fn the_live_two_masses_match_the_python() {
    let fx = fixture();
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        if !name.starts_with("live: ") {
            continue;
        }
        seen += 1;
        let (inp, out) = (&case["inputs"], &case["outputs"]);
        let mut live = LiveBases::new(two_mass(&inp["system"]), lb::CAPACITY);
        for step in inp["script"].as_array().unwrap() {
            if let Some(n) = step.as_u64() {
                for _ in 0..n {
                    live.advance(1.0 / 60.0);
                }
                continue;
            }
            let f = |i: usize| number(&step[i]);
            match step[0].as_str().unwrap() {
                "set" => live.set_system(two_mass(&step[1])),
                "rail" => live.set_rail(if step[1].is_null() {
                    None
                } else {
                    Some(b::direction(f(1)))
                }),
                "hold" => live.hold([f(1), f(2)]),
                "hold_state" => live.hold_state([f(1), f(2)], [f(3), f(4)]),
                "let_go" => live.let_go(),
                "reset" => live.reset(),
                other => panic!("{other}"),
            }
        }
        let (t, rows): (Vec<f64>, Vec<_>) = (
            live.record.t.iter().copied().collect(),
            live.record.rows.iter().copied().collect(),
        );
        record(&t, &rows, &out["record"], &lb::COLUMNS, name);
        let bk = &out["books"];
        let w = |k: &str| format!("{name}: {k}");
        one(live.t(), &bk["t"], &w("t"));
        close(&live.x(), &flat(&bk["x"]), &w("x"));
        close(&live.v(), &flat(&bk["v"]), &w("v"));
        match live.rail {
            None => assert!(bk["rail"].is_null(), "{name}: rail"),
            Some(u) => close(&u, &flat(&bk["rail"]), &w("rail")),
        }
        assert_eq!(live.held.is_none(), bk["held"].is_null(), "{name}: held");
        one(live.changed_at, &bk["changed_at"], &w("changed_at"));
        close(&live.edits, &flat(&bk["edits"]), &w("edits"));
        let books = &bk["books"];
        for (k, v) in [
            ("released", live.books.released),
            ("spring_work", live.books.spring_work),
            ("capture_loss", live.books.capture_loss),
            ("carried_off", live.books.carried_off),
            ("rail_work", live.books.rail_work),
        ] {
            one(v, &books[k], &w(k));
        }
        one(live.stored(), &bk["stored"], &w("stored"));
        match live.rail_hz() {
            None => assert!(bk["rail_hz"].is_null(), "{name}: rail_hz"),
            Some(f) => one(f, &bk["rail_hz"], &w("rail_hz")),
        }
        energy(lb::energy_view(&t, &rows), &out["energy"], name);
    }
    assert_eq!(seen, 5);
}

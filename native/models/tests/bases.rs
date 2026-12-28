//! Coordinates & bases' core and live model against the Python's numbers (`tests/golden/bases.json`;
//! `tests/golden.py` says what it holds): each system's matrices, modes, the matrices and frequencies in three bases,
//! Rayleigh's quotient along five rails, the state matrix and the exact steps; and the live two masses scripted
//! through plucks, rails put on, turned and taken off, live changes, holds and resets.

use crate::helpers::{close, flat_nan, golden, number};
use serde_json::Value;
use vib_kernels::linalg::Mat;
use vib_models::bases::{self as b, Steps, TwoMass};
use vib_models::live_bases::{self as lb, LiveBases};
use vib_models::live_run::EnergyView;

const RTOL: f64 = 1e-6;

fn one(found: f64, want: &Value, what: &str) {
    close(what, &[found], &[number(want)], RTOL);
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
    let a = flat_nan(v);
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
    close(&format!("{name}: record t"), &ts, &flat_nan(&want["t"]), RTOL);
    let wanted = want["columns"].as_array().unwrap();
    assert_eq!(wanted.len(), ts.len(), "{name}: rows");
    for (c, column) in columns.iter().enumerate() {
        let found: Vec<f64> = rows.iter().step_by(every).map(|r| r[c]).collect();
        let w: Vec<f64> = wanted.iter().map(|r| number(&r[c])).collect();
        close(&format!("{name}: record {column}"), &found, &w, RTOL);
    }
}

#[test]
fn the_two_masses_match_the_python() {
    let fx = golden("bases.json");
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
        close(&w("M"), &m2(m), &flat_nan(&out["M"]), RTOL);
        close(&w("C"), &m2(c), &flat_nan(&out["C"]), RTOL);
        close(&w("K"), &m2(k), &flat_nan(&out["K"]), RTOL);
        let (hz, shapes) = p.modes();
        close(&w("hz"), &hz, &flat_nan(&out["hz"]), RTOL);
        close(&w("shapes"), &m2(shapes), &flat_nan(&out["shapes"]), RTOL);
        let arrows = [
            ("the masses", vec![[1.0, 0.0], [0.0, 1.0]]),
            ("skewed", vec![b::direction(20.0), b::direction(115.0)]),
            ("the modes", columns(&out["shapes"])),
        ];
        for (basis, v) in arrows {
            let want = &out["in bases"][basis];
            let (bm, bc, bk) = (b::transformed(&v, &m), b::transformed(&v, &c), b::transformed(&v, &k));
            close(&w(&format!("{basis} M")), &bm.data, &flat_nan(&want["M"]), RTOL);
            close(&w(&format!("{basis} C")), &bc.data, &flat_nan(&want["C"]), RTOL);
            close(&w(&format!("{basis} K")), &bk.data, &flat_nan(&want["K"]), RTOL);
            close(
                &w(&format!("{basis} hz")),
                &b::frequencies(&bm, &bk),
                &flat_nan(&want["hz"]),
                RTOL,
            );
        }
        for rail in out["rails"].as_array().unwrap() {
            let d = number(&rail["degrees"]);
            let u = b::direction(d);
            let what = |k: &str| w(&format!("rail {d}° {k}"));
            close(&what("u"), &u, &flat_nan(&rail["u"]), RTOL);
            one(b::rayleigh(&u, &m, &k), &rail["rayleigh"], &what("rayleigh"));
            one(b::rayleigh_hz(&u, &m, &k), &rail["hz"], &what("hz"));
            one(b::angle(&[-u[0], -u[1]]), &rail["angle"], &what("angle"));
            close(
                &what("unit"),
                &b::unit([-3.0 * u[0], -3.0 * u[1]]),
                &flat_nan(&rail["unit"]),
                RTOL,
            );
        }
        let mat = |a: [[f64; 2]; 2]| Mat::from_rows(2, 2, m2(a));
        let a = b::state_matrix(&mat(m), &mat(c), &mat(k));
        close(&w("state matrix"), &a.data, &flat_nan(&out["state matrix"]), RTOL);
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
            close(&w(&format!("run {i} t")), &thin(&run.t), &flat_nan(&want["t"]), RTOL);
            let zs: Vec<f64> = run.z.iter().step_by(5).flatten().copied().collect();
            close(&w(&format!("run {i} z")), &zs, &flat_nan(&want["z"]), RTOL);
            close(
                &w(&format!("run {i} lost")),
                &thin(&run.lost),
                &flat_nan(&want["lost"]),
                RTOL,
            );
        }
        one(steps.t, &st["t"], &w("t"));
        close(&w("z"), &steps.z, &flat_nan(&st["z"]), RTOL);
        one(steps.dissipated, &st["dissipated"], &w("dissipated"));
    }
    assert_eq!(seen, 4);
}

#[test]
fn the_live_two_masses_match_the_python() {
    let fx = golden("bases.json");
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
        close(&w("x"), &live.x(), &flat_nan(&bk["x"]), RTOL);
        close(&w("v"), &live.v(), &flat_nan(&bk["v"]), RTOL);
        match live.rail {
            None => assert!(bk["rail"].is_null(), "{name}: rail"),
            Some(u) => close(&w("rail"), &u, &flat_nan(&bk["rail"]), RTOL),
        }
        assert_eq!(live.held.is_none(), bk["held"].is_null(), "{name}: held");
        one(live.changed_at, &bk["changed_at"], &w("changed_at"));
        close(&w("edits"), &live.edits, &flat_nan(&bk["edits"]), RTOL);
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

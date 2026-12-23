//! Modal coupling's views against the Python's (`tests/golden/coupling_views.json`; `tests/golden.py` says what it
//! holds): for each state, the mode boxes, the tables, the summary and the note, the schematic, the three plotted
//! tabs and the Matrices tab's numbers. Texts exactly; numbers to RTOL of the largest in their array (a lone number,
//! of itself or 1).

use std::path::PathBuf;

use serde_json::{Value, json};
use vib_kernels::linalg::Mat;
use vib_models::chain::ChainSystem;
use vib_models::coupling_views::{
    CouplingTrial, Curve, couple, frf_view, matrix_steps, mode_choices, oscillator_rows, result_note, result_rows,
    schematic_view, shapes_view, subsystem_rows, summary, veering_view,
};
use vib_models::modal::modal_analysis;
use vib_models::table::Row;

const RTOL: f64 = 1e-6;
const EVERY: usize = 6; // `COUPLING_EVERY`
const FRF_EVERY: usize = 50; // `COUPLING_FRF_EVERY`

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "coupling_views.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

/// A number as the fixture writes it: a string where it isn't finite.
fn num(x: f64) -> Value {
    if x.is_nan() {
        json!("nan")
    } else if x.is_infinite() {
        json!(if x > 0.0 { "inf" } else { "-inf" })
    } else {
        json!(x)
    }
}

fn nums(xs: &[f64]) -> Value {
    Value::Array(xs.iter().map(|x| num(*x)).collect())
}

fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) if ["inf", "-inf", "nan"].contains(&s.as_str()) => s.parse().ok(),
        _ => None,
    }
}

fn leaves(v: &Value, out: &mut Vec<f64>) -> bool {
    match v {
        Value::Array(a) => a.iter().all(|x| leaves(x, out)),
        _ => number(v).map(|x| out.push(x)).is_some(),
    }
}

fn same_number(f: f64, w: f64, scale: f64) -> bool {
    if w.is_finite() {
        (f - w).abs() <= RTOL * scale
    } else {
        f == w || (f.is_nan() && w.is_nan())
    }
}

fn same(found: &Value, want: &Value, path: &str) {
    let (mut fw, mut ww) = (Vec::new(), Vec::new());
    if matches!(want, Value::Array(_)) && leaves(want, &mut ww) {
        assert!(leaves(found, &mut fw), "{path}: not numbers: {found}");
        assert_eq!(fw.len(), ww.len(), "{path}: lengths");
        let scale = ww
            .iter()
            .filter(|w| w.is_finite())
            .fold(0.0f64, |m, w| m.max(w.abs()))
            .max(1e-300);
        for (i, (f, w)) in fw.iter().zip(&ww).enumerate() {
            assert!(same_number(*f, *w, scale), "{path}[{i}]: {f} against {w} (of {scale})");
        }
        return;
    }
    if let Some(w) = number(want) {
        let f = number(found).unwrap_or_else(|| panic!("{path}: {found} against {w}"));
        assert!(same_number(f, w, w.abs().max(1.0)), "{path}: {f} against {w}");
        return;
    }
    match want {
        Value::Array(w) => {
            let f = found.as_array().unwrap_or_else(|| panic!("{path}: {found}"));
            assert_eq!(f.len(), w.len(), "{path}: lengths");
            for (i, (a, b)) in f.iter().zip(w).enumerate() {
                same(a, b, &format!("{path}[{i}]"));
            }
        }
        Value::Object(w) => {
            for (k, b) in w {
                let a = found.get(k).unwrap_or_else(|| panic!("{path}.{k}: missing"));
                same(a, b, &format!("{path}.{k}"));
            }
        }
        _ => assert_eq!(found, want, "{path}"),
    }
}

fn arr(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| number(x).unwrap()).collect()
}

fn chain(c: &Value) -> ChainSystem {
    ChainSystem::new(
        arr(&c["masses"]),
        arr(&c["stiffness"]),
        arr(&c["damping"]),
        arr(&c["friction"]),
        number(&c["static_ratio"]).unwrap(),
    )
    .unwrap()
}

fn mat(m: &Mat) -> Value {
    Value::Array(
        (0..m.rows)
            .map(|i| nums(&(0..m.cols).map(|j| m.at(i, j)).collect::<Vec<_>>()))
            .collect(),
    )
}

fn table(rows: &[Row]) -> Value {
    Value::Array(
        rows.iter()
            .map(|r| {
                json!({
                    "cells": r.cells.iter().map(|c| json!([c.text, c.role.clone().unwrap_or_default(), c.bold]))
                        .collect::<Vec<_>>(),
                    "sub": r.sub,
                    "mode": r.mode,
                })
            })
            .collect(),
    )
}

fn curves(cs: &[Curve], every: usize) -> Value {
    Value::Array(
        cs.iter()
            .map(|c| {
                let mut idx: Vec<usize> = (0..c.x.len()).step_by(every).collect();
                if *idx.last().unwrap() != c.x.len() - 1 {
                    idx.push(c.x.len() - 1);
                }
                json!({
                    "x": nums(&idx.iter().map(|&i| c.x[i]).collect::<Vec<_>>()),
                    "y": nums(&idx.iter().map(|&i| c.y[i]).collect::<Vec<_>>()),
                    "role": c.role, "width": c.width, "style": c.style, "name": c.name, "points": c.x.len(),
                })
            })
            .collect(),
    )
}

fn state(s: &Value) -> CouplingTrial {
    let chain = chain(s);
    let text = |k: &str| s[k].as_str().unwrap().to_string();
    let at = |k: &str| s[k].as_u64().unwrap() as usize;
    CouplingTrial {
        split: at("split"),
        mode_a: at("mode_a"),
        mode_b: at("mode_b"),
        a_mass: text("a_mass"),
        residual: s["residual"].as_bool().unwrap(),
        sweep: text("sweep"),
        frf_point: text("frf_point"),
        ..CouplingTrial::default()
    }
    .with_system(&chain)
}

#[test]
fn every_state_s_views() {
    let f = fixture();
    let cases = f["cases"].as_object().unwrap();
    assert!(cases.len() >= 13);
    for (name, c) in cases {
        let t = state(&c["state"]);
        let system = t.system();
        let k = couple(&t, modal_analysis(&system).unwrap(), None);
        let (a_items, b_items) = mode_choices(&k);
        let sch = schematic_view(&k);
        let mut found = json!({
            "split": k.split, "mode_a": k.mode_a, "mode_b": k.mode_b, "reason": k.reason,
            "choices": [a_items, b_items],
            "subsystems": table(&subsystem_rows(&k)),
            "summary": summary(&k),
            "note": result_note(&k),
            "schematic": {"n": sch.n, "split": sch.split, "model": sch.model, "label_a": sch.label_a,
                          "label_b": sch.label_b, "mass_a": sch.mass_a, "mass_b": sch.mass_b},
        });
        if let Some(model) = &k.model {
            found["oscillators"] = table(&oscillator_rows(model));
            found["results"] = table(&result_rows(&k.comparisons));
            found["veering"] = match veering_view(&k, &t.sweep) {
                Err(why) => json!(why),
                Ok(v) => json!({
                    "kind": v.kind, "curves": curves(&v.curves, EVERY), "x_now": num(v.x_now), "now": nums(&v.now),
                    "x_range": nums(&[v.x_range.0, v.x_range.1]), "y_range": nums(&[v.y_range.0, v.y_range.1]),
                    "bottom": v.bottom, "title": v.title, "note": v.note,
                }),
            };
            found["shapes"] = Value::Array(
                shapes_view(&k)
                    .iter()
                    .map(|p| {
                        json!({
                            "x": nums(&p.x), "chain": nums(&p.chain), "model": nums(&p.model), "role": p.role,
                            "chain_name": p.chain_name, "model_name": p.model_name, "title": p.title,
                            "split_at": num(p.split_at),
                        })
                    })
                    .collect(),
            );
            let frf = frf_view(&k, &t.frf_point).unwrap();
            found["frf"] = json!({
                "freqs": frf.freqs.len(), "curves": curves(&frf.curves, FRF_EVERY), "lines": nums(&frf.lines),
                "title": frf.title,
            });
            let s = matrix_steps(model);
            found["steps"] = json!({
                "psi_a": nums(&s.psi_a), "gm_a": num(s.gm_a), "tip": num(s.tip), "peak": s.peak,
                "psi_b": nums(&s.psi_b), "gm_b": num(s.gm_b), "rhs": nums(&s.rhs), "r": nums(&s.r),
                "part_b": nums(&s.part_b), "gamma": num(s.gamma), "m_tip": num(s.m_tip), "psi_mr": num(s.psi_mr),
                "gamma_a": num(s.gamma_a), "T": mat(&s.t), "TM": mat(&s.tm), "TK": mat(&s.tk), "same": s.same,
            });
        }
        for key in c.as_object().unwrap().keys().filter(|k| *k != "state") {
            assert!(found.get(key).is_some(), "{name}: {key} missing");
        }
        let mut want = c.clone();
        want.as_object_mut().unwrap().remove("state");
        same(&found, &want, name);
    }
}

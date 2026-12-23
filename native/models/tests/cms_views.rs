//! Substructuring's views against the Python's (`tests/golden/cms_views.json`; `tests/golden.py` says what it
//! holds): for each state, the cuts and modes kept fitted, the left column's buttons, boxes, summary, tables and
//! note, the schematic, each mode's shape, the FRF, the basis and the three methods compared. Texts exactly; numbers
//! to RTOL of the largest in their array (a lone number, of itself or 1).

use std::path::PathBuf;

use serde_json::{Value, json};

use vib_models::chain::ChainSystem;
use vib_models::cms_views::{
    COMPONENT_HEADERS, CONVERGENCE_NOTE, CmsTrial, Curve, basis_view, comparison_headers, comparison_rows,
    component_note, component_rows, component_tips, convergence_view, frf_view, kept_rows, method_text, methods,
    methods_header, methods_headers, methods_rows, methods_tips, reduce, schematic_view, shape_view, summary,
};
use vib_models::modal::modal_analysis;
use vib_models::table::Row;

const RTOL: f64 = 1e-6;
const FRF_EVERY: usize = 50; // `COUPLING_FRF_EVERY`

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "cms_views.json",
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

fn table(rows: &[Row]) -> Value {
    Value::Array(
        rows.iter()
            .map(|r| {
                json!({
                    "cells": r.cells.iter().map(|c| json!([c.text, c.role.clone().unwrap_or_default(), c.bold, c.tip]))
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
                    "role": c.role, "width": c.width, "style": c.style, "name": c.name, "symbol": c.symbol,
                    "filled": c.filled, "points": c.x.len(),
                })
            })
            .collect(),
    )
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}

fn state(s: &Value) -> CmsTrial {
    CmsTrial {
        interfaces: usizes(&s["interfaces"]),
        kept: usizes(&s["kept"]),
        method: s["method"].as_str().unwrap().to_string(),
        ..CmsTrial::default()
    }
    .with_system(&chain(s))
}

#[test]
fn every_state_s_views() {
    let f = fixture();
    assert_eq!(
        json!([COMPONENT_HEADERS, methods_headers(), methods_tips()]),
        f["headers"]
    );
    assert_eq!(json!(CONVERGENCE_NOTE), f["note"]);
    let cases = f["cases"].as_object().unwrap();
    assert!(cases.len() >= 16);
    for (name, c) in cases {
        let t = state(&c["state"]);
        let system = t.system();
        let k = reduce(&t, modal_analysis(&system).unwrap(), None);
        let text = method_text(&t.method);
        let (headers, tips) = comparison_headers(&t.method);
        let sch = schematic_view(&k);
        let mut found = json!({
            "interfaces": k.interfaces,
            "ranges": k.ranges.iter().map(|&(lo, hi)| [lo, hi]).collect::<Vec<_>>(),
            "kept": k.kept,
            "reason": k.reason,
            "method_text": {"fewest": text.fewest, "fewest_tip": text.fewest_tip, "most": text.most,
                            "most_tip": text.most_tip, "components_title": text.components_title},
            "kept_rows": kept_rows(&k).iter().map(|r| json!({"label": r.label, "lo": r.lo, "hi": r.hi,
                "value": r.value, "tip": r.tip, "info": r.info})).collect::<Vec<_>>(),
            "summary": summary(&k),
            "comparison_headers": [headers, tips],
            "comparisons": table(&comparison_rows(&k)),
            "component_tips": component_tips(&t.method),
            "components": table(&component_rows(&k)),
            "component_note": component_note(&k),
            "schematic": {
                "n": sch.n,
                "bands": sch.bands.iter().map(|b| json!({"x0": b.x0, "x1": b.x1, "y0": b.y0, "y1": b.y1,
                    "role": b.role, "label": b.label, "above": b.above})).collect::<Vec<_>>(),
                "springs": sch.springs, "boundary": sch.boundary, "marks": sch.marks,
            },
        });
        found["shapes"] = Value::Array(
            (0..k.comparisons.len())
                .map(|r| {
                    let comp = k.components.iter().position(|m| m.closest == r + 1);
                    let v = shape_view(&k, r, comp).expect("a mode compared");
                    json!({"component": comp, "n": v.n, "interfaces": nums(&v.interfaces),
                           "curves": curves(&v.curves, 1), "title": v.title})
                })
                .collect(),
        );
        let frf = frf_view(&k);
        found["frf"] = json!({"freqs": frf.freqs.len(), "curves": curves(&frf.curves, FRF_EVERY),
            "lines": nums(&frf.lines), "span": nums(&[frf.span.0, frf.span.1]), "title": frf.title});
        found["basis"] = basis_view(&k).map_or(Value::Null, |b| {
            json!({"header": b.header, "n": b.n, "boundary": nums(&b.boundary),
                "columns": b.columns.iter().map(|c| json!({"title": c.title, "role": c.role, "y": nums(&c.y),
                    "y_range": nums(&[c.y_range.0, c.y_range.1])})).collect::<Vec<_>>()})
        });
        let m = methods(&k);
        found["methods"] = json!({
            "rows": table(&methods_rows(&m)),
            "header": methods_header(&m),
            "errors": m.errors.iter().map(|e| nums(e)).collect::<Vec<_>>(),
            "reasons": m.reasons,
            "sweeps": m.sweeps.iter().map(|points| points.iter().map(|(n, e)| json!([n, nums(e)]))
                .collect::<Vec<_>>()).collect::<Vec<_>>(),
            "convergence": (0..m.full.modes.len()).filter_map(|r| convergence_view(&m, r)).map(|cv| json!({
                "curves": curves(&cv.curves, 1), "now": curves(&cv.now, 1), "ticks": cv.ticks, "title": cv.title,
            })).collect::<Vec<_>>(),
        });
        for key in found.as_object().unwrap().keys() {
            same(&found[key], &c[key], &format!("{name}.{key}"));
        }
    }
}

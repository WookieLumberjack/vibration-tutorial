//! FRF matrix's views against the Python's (`tests/golden/frf_views.json`; `tests/golden.py` says what it holds): for
//! each state what every panel draws from, the mode boxes, the grid, the selected cell large, the Antiresonances tab,
//! and for the Forces tab's states the force worked back, the L-curve and the Picard plot. Texts exactly; numbers to
//! RTOL of the largest in their array (a lone number, of itself or 1).

use std::path::PathBuf;

use faer::c64;
use serde_json::{Value, json};
use vib_models::force_id::{Method, Output, Shape};
use vib_models::frf_forces::{force_view, how, identify, lcurve_view, picard_view};
use vib_models::frf_views::{
    Expansion, FrfTrial, Quantity, antiresonance_view, detail_view, frf_data, grid_view, hz_list, log_ticks,
    mode_items, selected,
};
use vib_models::modal::modal_analysis;

const RTOL: f64 = 1e-6;
const EVERY: usize = 20; // tests/golden.py's FRF_EVERY

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "frf_views.json",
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

fn every<T: Clone>(v: &[T]) -> Vec<T> {
    v.iter().step_by(EVERY).cloned().collect()
}

fn cells(v: &[Vec<Vec<f64>>]) -> Value {
    Value::Array(
        every(v)
            .iter()
            .map(|m| Value::Array(m.iter().map(|r| nums(r)).collect()))
            .collect(),
    )
}

fn pair2(p: (f64, f64)) -> Value {
    json!([num(p.0), num(p.1)])
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}

fn trial(v: &Value) -> FrfTrial {
    let pick = |name: &str, all: &[&str]| all.iter().position(|a| *a == v[name].as_str().unwrap()).unwrap();
    FrfTrial {
        name: String::new(),
        note: String::new(),
        output: v["output"].as_u64().unwrap() as usize,
        inputs: usizes(&v["inputs"]),
        quantity: Quantity::ALL[pick("quantity", &Quantity::ALL.map(Quantity::name))],
        unticked: usizes(&v["unticked"]),
        damping: arr(&v["damping"]),
        expansion: [Expansion::Exact, Expansion::Classical][pick("expansion", &["EXACT", "CLASSICAL"])],
        show_terms: v["show_terms"].as_bool().unwrap(),
        stiffness: arr(&v["stiffness"]),
        shape: Shape::ALL[pick("shape", &Shape::ALL.map(Shape::name))],
        width: number(&v["width"]).unwrap(),
        measure: Output::ALL[pick("measure", &Output::ALL.map(Output::name))],
        noise: number(&v["noise"]).unwrap(),
        method: Method::ALL[pick("method", &Method::ALL.map(Method::name))],
        log_lam: number(&v["log_lam"]).unwrap(),
        keep: v["keep"].as_u64().unwrap() as usize,
        tab: v["tab"].as_u64().unwrap() as usize,
    }
}

/// A detail curve's values, or "round-off" where the complex values it comes from are (`_frf_curve`).
fn curve(values: &[f64], source: &[c64], scale: f64) -> Value {
    let biggest = source
        .iter()
        .map(|v| v.norm())
        .filter(|v| !v.is_nan())
        .fold(f64::NEG_INFINITY, f64::max);
    if biggest <= 1e-12 * scale {
        json!("round-off")
    } else {
        nums(&every(values))
    }
}

fn case(t: &FrfTrial) -> Value {
    let system = t.system();
    let result = modal_analysis(&system).unwrap();
    let data = frf_data(&system, &result, t.expansion);
    let sel = selected(&data, &t.unticked);
    let grid = grid_view(&data, t.quantity, &sel, t.show_terms);
    let detail = detail_view(&data, t.quantity, t.output, &t.inputs, &sel);
    let anti = antiresonance_view(&system, &result, &data, t.output, &t.inputs);
    let j = t.output;
    let mut ks = t.inputs.clone();
    ks.sort_unstable();
    let cell_scale = data
        .h
        .iter()
        .map(|m| ks.iter().map(|&k| m[j][k]).sum::<c64>().norm())
        .fold(0.0f64, f64::max);
    let sources: Vec<Vec<c64>> = if ks.len() == 1 {
        data.term_h
            .iter()
            .zip(&sel)
            .filter(|(_, on)| **on)
            .map(|(h, _)| h.iter().map(|m| m[j][ks[0]]).collect())
            .collect()
    } else {
        ks.iter()
            .map(|&k| {
                data.h
                    .iter()
                    .enumerate()
                    .map(|(i, _)| {
                        data.term_h
                            .iter()
                            .zip(&sel)
                            .filter(|(_, on)| **on)
                            .map(|(h, _)| h[i][j][k])
                            .sum()
                    })
                    .collect()
            })
            .collect()
    };
    let term_static: Vec<f64> = data.term_static.iter().flatten().flatten().copied().collect();
    let ts_scale = term_static
        .iter()
        .filter(|v| !v.is_nan())
        .fold(0.0f64, |a, v| a.max(v.abs()));
    let mut out = json!({
        "freqs": nums(&every(&data.freqs)),
        "count": data.freqs.len(),
        "terms": data.terms.iter().map(|tm| json!({"label": tm.label, "mode": tm.mode, "fn_hz": num(tm.fn_hz),
            "zeta": num(if tm.zeta.abs() < 1e-12 { 0.0 } else { tm.zeta })})).collect::<Vec<_>>(),
        "roles": data.roles,
        "static": data.static_.as_ref().map(|s| Value::Array(s.iter().map(|r| nums(r)).collect())),
        "note": data.note,
        "items": mode_items(&data).iter().map(|(a, b)| json!([a, b])).collect::<Vec<_>>(),
        "selected": sel,
        "grid": {
            "title": grid.title, "y_range": pair2(grid.y_range), "full": cells(&grid.full), "total": cells(&grid.total),
            "terms": grid.terms.iter().map(|g| g.as_ref().map(|(r, v)| json!([r, cells(v)]))).collect::<Vec<_>>(),
        },
        "detail": {
            "header": detail.header,
            "lines": detail.lines.iter().map(|(f, r)| json!([num(*f), r])).collect::<Vec<_>>(),
            "worst": detail.worst.map(|(a, b, c)| json!([num(a), num(b), num(c)])),
            "panels": detail.panels.iter().map(|p| json!({
                "quantity": p.quantity.name(), "y_range": pair2(p.y_range), "full": nums(&every(&p.full)),
                "total": nums(&every(&p.total)),
                "curves": p.terms.iter().zip(&sources).map(|(c, src)| json!([c.name, c.role, curve(&c.values, src, cell_scale)])).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
        },
        "antiresonances": {
            "header": anti.header, "note": anti.note, "zeros": nums(&anti.zeros),
            "peaks": anti.peaks.iter().map(|(f, r)| json!([num(*f), r])).collect::<Vec<_>>(),
            "y_range": pair2(anti.y_range), "damped_range": pair2(anti.damped_range), "single": anti.single,
            "terms": anti.terms.iter().map(|c| json!([c.name, c.role, nums(&every(&c.values))])).collect::<Vec<_>>(),
            "total": nums(&every(&anti.total)), "damped": nums(&every(&anti.damped)),
        },
    });
    if data.static_.is_some() {
        // without K⁻¹ the shares aren't shown, and a rigid mode's term at Ω = 0 is round-off over round-off
        let zeroed: Vec<Vec<Vec<f64>>> = data
            .term_static
            .iter()
            .map(|m| {
                m.iter()
                    .map(|r| {
                        r.iter()
                            .map(|v| if v.abs() < 1e-12 * ts_scale { 0.0 } else { *v })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        out["term_static"] = Value::Array(
            zeroed
                .iter()
                .map(|m| Value::Array(m.iter().map(|r| nums(r)).collect()))
                .collect(),
        );
    }
    if t.tab == 2 {
        let found = identify(t, &system).unwrap();
        let force = force_view(t, &found);
        let picard = picard_view(t, &found);
        let lc = lcurve_view(&found);
        let mut forces = json!({
            "h": num(found.h), "truth": nums(&found.truth), "s": nums(&found.problem.s), "decades": num(found.decades()),
            "how": how(t, &found), "title": force.title, "y_range": force.y_range.map(pair2), "smooth": force.smooth,
            "lcurve": {"note": lc.note, "curve": [nums(&lc.curve.x), nums(&lc.curve.y)], "corner": [nums(&lc.corner.x), nums(&lc.corner.y)]},
            "picard": {"note": picard.note, "lam": picard.lam.map(num), "top": num(picard.y_range.1),
                       "singular": nums(&picard.singular.y), "data": nums(&picard.data.y[..20])},
        });
        if t.method != Method::Inverse {
            forces["error"] = num(found.error());
            forces["lam"] = found.lam.map_or(Value::Null, num);
            forces["estimate"] = nums(&found.estimate);
            forces["note"] = json!(force.note);
            forces["now"] = json!([nums(&lc.now.x), nums(&lc.now.y)]);
        }
        out["forces"] = forces;
    }
    out
}

#[test]
fn every_state_s_panels() {
    let f = fixture();
    for (name, c) in f["cases"].as_object().unwrap() {
        let t = trial(&c["state"]);
        let found = case(&t);
        for (key, want) in c.as_object().unwrap() {
            if key == "state" || (key == "term_static" && c["static"].is_null()) {
                continue;
            }
            same(&found[key], want, &format!("{name}.{key}"));
        }
    }
}

#[test]
fn log_ticks_and_hz_lists() {
    let f = fixture();
    for (key, mantissas) in [("1e-05 0.03 (1,)", vec![1]), ("0.2 15.0 (1, 2, 5)", vec![1, 2, 5])] {
        let parts: Vec<&str> = key.split(' ').collect();
        let (lo, hi) = (parts[0].parse::<f64>().unwrap(), parts[1].parse::<f64>().unwrap());
        let ticks = log_ticks(lo, hi, &mantissas);
        let found: Vec<Value> = ticks
            .iter()
            .map(|level| Value::Array(level.iter().map(|(v, s)| json!([num(*v), s])).collect()))
            .collect();
        same(&Value::Array(found), &f["log_ticks"][key], key);
    }
    let lists = [hz_list(&[1.42]), hz_list(&[1.97, 5.15])];
    same(&json!(lists), &f["hz_list"], "hz_list");
}

//! State-space modes' views against the Python's (`tests/golden/state_space_views.json`; `tests/golden.py` says what
//! it holds): for each state, every basis's labels, names and pairs as shapes, the matrices written real and complex,
//! the (x₁, x₂) plane, the starts, the Sizes tab, a state placed on a plane, and drags snapped. Texts exactly; numbers
//! to RTOL of the largest in their array (a lone number, of itself or 1).

use std::path::PathBuf;

use faer::c64;
use serde_json::{Value, json};
use vib_models::state_space_trials::{OWN, StateTrial};
use vib_models::state_space_views::{self as v, Grid, MatricesView, PairShape, PlaneLabels};

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "state_space_views.json",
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

fn re_im(z: c64) -> Value {
    Value::Array(vec![num(z.re), num(z.im)])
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

fn labels(l: &PlaneLabels) -> Value {
    json!({"title": l.title, "x": l.x, "y": l.y})
}

fn grid(g: &Grid) -> Value {
    json!({
        "symbol": g.symbol, "unit": g.unit, "entries": g.entries, "marked": g.marked, "blocks": g.blocks,
        "rows": g.rows, "cols": g.cols, "row_groups": g.row_groups, "col_groups": g.col_groups, "lit": g.lit,
    })
}

fn matrices(m: &MatricesView) -> Value {
    json!({
        "given": m.given.iter().map(grid).collect::<Vec<_>>(), "state": grid(&m.state), "basis": grid(&m.basis),
        "product": grid(&m.product), "modes": m.modes, "coupled": m.coupled, "note": m.note,
    })
}

fn shape(p: &PairShape) -> Value {
    json!({
        "title": p.title, "span": num(p.span), "m1": nums(&p.m1), "m1_cut": p.m1_cut, "m2": nums(&p.m2),
        "start": p.start.map(num), "movable": p.movable, "closeness": p.closeness.map(num), "columns": p.columns,
        "note": p.note,
    })
}

fn trial(w: &Value) -> StateTrial {
    let f = |k: &str| w[k].as_f64().unwrap();
    let own = |k: &str| {
        w[k].as_array()
            .map(|a| [a[0].as_f64().unwrap(), a[1].as_f64().unwrap()])
    };
    StateTrial {
        m1: f("m1"),
        m2: f("m2"),
        k1: f("k1"),
        k2: f("k2"),
        k3: f("k3"),
        c: f("c"),
        basis: w["basis"].as_u64().unwrap() as usize,
        start: w["start"].as_u64().map(|n| n as usize),
        tab: w["tab"].as_u64().unwrap() as usize,
        written: w["written"].as_u64().unwrap() as usize,
        own1: own("own1"),
        own2: own("own2"),
        ..StateTrial::default()
    }
}

#[test]
fn every_state_matches_the_python() {
    let fx = fixture();
    let cases = fx["cases"].as_object().unwrap();
    assert_eq!(cases.len(), 12, "the opening, 8 trials and 3 more");
    let x = [[0.03, -0.01], [0.0, 0.02], [-0.012, 0.004]];
    let vel = [[0.2, 0.5], [-0.4, 0.1], [0.0, -0.3]];
    for (name, want) in cases {
        let t = trial(&want["state"]);
        let s = t.system();
        let own = t.own();
        let ratios = v::undamped_ratios(&s);
        same(
            &json!([re_im(ratios[0]), re_im(ratios[1])]),
            &want["undamped_ratios"],
            &format!("{name}: ratios"),
        );
        let spans: Vec<f64> = (0..2).map(|r| v::own_span(&s, r)).collect();
        same(&nums(&spans), &want["own_span"], &format!("{name}: own_span"));
        let xp = v::x_plane(&s);
        let found = json!({
            "shapes": xp.shapes.iter().map(|m| json!({
                // Im ψ's round-off about zero cut beside the shape's drawn size, as the fixture's is
                "re": nums(&m.re), "im": nums(&m.im.map(|u| if u.abs() < 1e-9 * 35.0 { 0.0 } else { u })), "ellipse": [nums(&m.ellipse.0), nums(&m.ellipse.1)],
                "swings": m.swings,
            })).collect::<Vec<_>>(),
            "span": num(xp.span), "note": xp.note,
        });
        same(&found, &want["x_plane"], &format!("{name}: x_plane"));
        let sz = v::sizes(&s, &x, &vel);
        let found = json!({
            "undamped": [nums(&sz.undamped[0]), nums(&sz.undamped[1])],
            "state": [nums(&sz.state[0]), nums(&sz.state[1])], "note": sz.note,
        });
        same(&found, &want["sizes"], &format!("{name}: sizes"));
        for (i, w) in want["starts"].as_array().unwrap().iter().enumerate() {
            let (sx, sv) = v::start_state(&s, i);
            let found = json!({
                "state": [nums(&sx), nums(&sv)], "conditions": v::start_conditions(&s, i),
                "note": v::start_note(&s, i, t.basis, own),
            });
            same(&found, w, &format!("{name}: start {i}"));
        }
        let modes = v::modes(&s);
        let mut snapped = Vec::new();
        for (r, mode) in modes.iter().enumerate() {
            let truth = vib_models::state_modes::ratio(mode);
            for at in [c64::new(0.2, 0.1), truth + c64::new(0.01, -0.01), c64::new(9.0, -9.0)] {
                snapped.push(re_im(v::snap(&s, r, at)));
            }
        }
        same(&Value::Array(snapped), &want["snapped"], &format!("{name}: snapped"));
        let bases = want["bases"].as_object().unwrap();
        for (which, basis_name) in vib_models::state_space_trials::BASIS_NAMES.iter().enumerate() {
            let Some(w) = bases.get(*basis_name) else {
                assert!(which == OWN, "{name}: only your own basis is left out");
                continue;
            };
            let what = format!("{name}: {basis_name}");
            let b = v::basis_of(&s, which, own);
            let pairs = v::pairs(&b, &x, &vel);
            let (px, pv) = v::place(&b, &pairs[0], 1, 3.0, -2.0);
            let lit = (which == OWN).then_some(1);
            let found = json!({
                "B": b.iter().map(|r| nums(r)).collect::<Vec<_>>(),
                "labels": v::labels(&s, which).iter().map(labels).collect::<Vec<_>>(),
                "names": v::names(&s, which),
                "complex_names": v::complex_names(&s, which),
                "pairs_swing": v::pairs_swing(&s, which),
                "pairs": pairs.iter().map(|r| nums(r)).collect::<Vec<_>>(),
                "placed": [nums(&px), nums(&pv)],
                "matrices": (0..2).map(|wr| matrices(&v::matrices_view(&s, which, own, lit, wr))).collect::<Vec<_>>(),
                "shapes": (0..2).map(|wr| v::pair_shapes(&s, which, own, wr).iter().map(shape).collect::<Vec<_>>())
                    .collect::<Vec<_>>(),
            });
            same(&found, w, &what);
        }
    }
}

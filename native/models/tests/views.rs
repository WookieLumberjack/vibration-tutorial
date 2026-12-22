//! The Single oscillator's views against the Python's golden fixtures (`tests/golden/sdof.json`): the readiness
//! views (`tests/readiness/sdof.py`) on the opening state and a trial of each law and drive, and the views those
//! leave out (`views, more`). Each view is turned into the JSON the Python's `to_plain` makes of it and compared as
//! `tests/golden.py` compares: numbers to 1e-6 of the largest in their array, text exactly. A field the Python has
//! and the port doesn't (a plane body's outline) is left out of the comparison, never one the port has.

use std::path::PathBuf;

use faer::c64;
use serde_json::{Value, json};
use vib_models::damping::{self, LoopView, LossView, Phasor, Turn};
use vib_models::damping_models::Model;
use vib_models::free_body::{Also, Arrow, ArrowScale, FreeBody, one_mass};
use vib_models::grips::{Grip, body_size};
use vib_models::live_mass::{DriveKind, Row, energy_view, ring_down};
use vib_models::live_run::EnergyView;
use vib_models::plot::Curve;
use vib_models::recorder::Point;
use vib_models::sdof::{FrfView, Key, PolesView, SdofTrial, pole_drag, poles_view};

const RTOL: f64 = 1e-6;

fn fixture(name: &str) -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        &format!("{name}.json"),
    ]
    .iter()
    .collect();
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {s}")),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(number).collect()
}

/// A float as the fixtures spell it: a string if it isn't finite.
fn f(v: f64) -> Value {
    if v.is_nan() {
        json!("nan")
    } else if v.is_infinite() {
        json!(if v > 0.0 { "inf" } else { "-inf" })
    } else {
        json!(v)
    }
}

fn fs(v: &[f64]) -> Value {
    Value::Array(v.iter().map(|x| f(*x)).collect())
}

fn is_number(v: &Value) -> bool {
    v.is_number() || matches!(v.as_str(), Some("nan" | "inf" | "-inf"))
}

/// Where `found` differs from `want` beyond the tolerances (`golden.compare`), `found`'s keys a subset of `want`'s.
fn compare(found: &Value, want: &Value, path: &str, out: &mut Vec<String>) {
    let numeric = |v: &Value| match v {
        Value::Array(a) if a.iter().all(is_number) && !a.is_empty() => Some(numbers(v)),
        v if is_number(v) => Some(vec![number(v)]),
        _ => None,
    };
    if let (Some(a), Some(b)) = (numeric(found), numeric(want)) {
        if a.len() != b.len() {
            return out.push(format!("{path}: {} numbers against {}", a.len(), b.len()));
        }
        let scale = b.iter().filter(|x| x.is_finite()).fold(0.0_f64, |m, x| m.max(x.abs()));
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            let same = if y.is_finite() {
                (x - y).abs() <= RTOL * scale
            } else {
                x == y || (x.is_nan() && y.is_nan())
            };
            if !same {
                return out.push(format!("{path}[{i}]: {x} against {y} (of {scale})"));
            }
        }
        return;
    }
    match (found, want) {
        (Value::Object(a), Value::Object(b)) => {
            for (k, v) in a {
                match b.get(k) {
                    Some(w) => compare(v, w, &format!("{path}.{k}"), out),
                    None => out.push(format!("{path}: no {k} in the fixture")),
                }
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return out.push(format!("{path}: {} items against {}", a.len(), b.len()));
            }
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                compare(x, y, &format!("{path}[{i}]"), out);
            }
        }
        _ if found == want => {}
        _ => out.push(format!("{path}: {found} against {want}")),
    }
}

fn assert_same(found: &Value, want: &Value, what: &str) {
    let mut out = Vec::new();
    compare(found, want, what, &mut out);
    assert!(out.is_empty(), "{}", out[..out.len().min(20)].join("\n"));
}

// ------------------------------------------------------------------ the views as JSON

fn curve(c: &Curve) -> Value {
    json!({"x": fs(&c.x), "y": fs(&c.y)})
}

fn pair(p: Option<(f64, f64)>) -> Value {
    p.map_or(Value::Null, |(a, b)| fs(&[a, b]))
}

fn model_name(m: Model) -> &'static str {
    match m {
        Model::Viscous => "VISCOUS",
        Model::Hysteretic => "HYSTERETIC",
        Model::Coulomb => "COULOMB",
        Model::Zener => "ZENER",
    }
}

fn by_model(v: &[(Model, Curve)]) -> Value {
    Value::Array(v.iter().map(|(m, c)| json!([model_name(*m), curve(c)])).collect())
}

fn frf(v: &FrfView) -> Value {
    json!({
        "points": curve(&v.points), "lags": curve(&v.lags), "earlier": curve(&v.earlier),
        "earlier_lags": curve(&v.earlier_lags), "theory": curve(&v.theory), "theory_lag": curve(&v.theory_lag),
        "band": pair(v.band), "natural_hz": f(v.natural_hz), "drive": curve(&v.drive), "drive_lag": curve(&v.drive_lag),
        "nyquist": curve(&v.nyquist), "nyquist_theory": curve(&v.nyquist_theory), "amplification": v.amplification,
        "note": v.note, "ghost": curve(&v.ghost), "joined": curve(&v.joined), "joined_lag": curve(&v.joined_lag),
        "joined_nyquist": curve(&v.joined_nyquist), "x_span": pair(Some(v.x_span)), "y_span": pair(Some(v.y_span)),
    })
}

fn poles(v: &PolesView) -> Value {
    json!({"poles": curve(&v.poles), "rays": v.rays.iter().map(curve).collect::<Vec<_>>(), "arc": curve(&v.arc), "note": v.note})
}

fn hysteresis(v: &LoopView) -> Value {
    json!({"live": curve(&v.live), "theory": by_model(&v.theory), "spring": curve(&v.spring), "energy": f(v.energy),
           "note": v.note, "axis": v.axis})
}

fn loss(v: &LossView) -> Value {
    json!({"storage": by_model(&v.storage), "loss": by_model(&v.loss), "now": v.now.map_or(Value::Null, f)})
}

fn phasors(v: &[Phasor]) -> Value {
    Value::Array(
        v.iter()
            .map(|p| json!({"name": p.name, "start": pair(Some(p.start)), "end": pair(Some(p.end)), "role": p.role}))
            .collect(),
    )
}

fn turn(v: &Option<Turn>) -> Value {
    v.as_ref()
        .map_or(Value::Null, |t| json!({"arc": curve(&t.arc), "note": t.note}))
}

fn arrow(a: &Arrow) -> Value {
    json!({"name": a.name, "label": a.label, "value": f(a.value), "role": a.role, "symbol": a.symbol, "unit": a.unit})
}

fn free_body(b: &FreeBody) -> Value {
    json!({"arrows": b.arrows.iter().map(arrow).collect::<Vec<_>>(), "net": arrow(&b.net), "scale": f(b.scale)})
}

fn energy(v: &EnergyView) -> Value {
    json!({
        "t": fs(&v.t), "stored": fs(&v.stored), "put_in": fs(&v.put_in), "taken_out": fs(&v.taken_out),
        "changes": fs(&v.changes), "residual": f(v.residual), "text": v.text,
        "rows": v.rows.iter().map(|r| json!({"name": r.name, "value": f(r.value), "role": r.role})).collect::<Vec<_>>(),
    })
}

// ------------------------------------------------------------------ the states

fn trial(v: &Value) -> SdofTrial {
    let model = match v["model"].as_str().unwrap() {
        "VISCOUS" => Model::Viscous,
        "HYSTERETIC" => Model::Hysteretic,
        "COULOMB" => Model::Coulomb,
        "ZENER" => Model::Zener,
        m => panic!("no law {m}"),
    };
    SdofTrial {
        name: v["name"].as_str().unwrap().into(),
        note: v["note"].as_str().unwrap().into(),
        mass: number(&v["mass"]),
        stiffness: number(&v["stiffness"]),
        damping: number(&v["damping"]),
        model,
        friction_mm: number(&v["friction_mm"]),
        relax: number(&v["relax"]),
        ghost: v["ghost"].as_bool().unwrap(),
        x0_mm: number(&v["x0_mm"]),
        drive: v["drive"].as_bool().unwrap(),
        kind: if v["kind"] == 0 {
            DriveKind::Force
        } else {
            DriveKind::Unbalance
        },
        amplitude: number(&v["amplitude"]),
        freq_hz: number(&v["freq_hz"]),
        tune: v["tune"].as_bool().unwrap(),
        sweep: v["sweep"].as_bool().unwrap(),
        sweep_from: number(&v["sweep_from"]),
        sweep_to: number(&v["sweep_to"]),
        sweep_points: v["sweep_points"].as_u64().unwrap() as usize,
        damping_only: v["damping_only"].as_bool().unwrap(),
        tab: v["tab"].as_u64().unwrap() as usize,
    }
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    vib_models::damping_models::linspace(a, b, n)
}

/// `tests/readiness/sdof.py`'s `_sdof_views`.
fn readiness(state: &SdofTrial) -> Value {
    use std::f64::consts::PI;
    let d = state.drive();
    let measured = [Point {
        freq_hz: d.freq_hz,
        response: c64::new(1e-3, -5e-4),
        key: state.key(),
    }];
    let t = linspace(0.0, 1.0, 400);
    let x: Vec<f64> = t.iter().map(|t| 0.01 * (2.0 * PI * 3.0 * t).sin()).collect();
    let v = vib_models::numeric::gradient(&x, &t);
    let force: Vec<f64> = t.iter().map(|t| 0.4 * (2.0 * PI * 3.0 * t).cos()).collect();
    json!([
        state.info().unwrap(),
        frf(&state.frf_view(&measured, &measured, true).unwrap()),
        frf(&state.frf_view(&[], &[], false).unwrap()),
        poles(&poles_view(&state.viscous(), state.model).unwrap()),
        hysteresis(&damping::loop_view(state, &t, &x, &v, &force, Some(1.0 / 3.0)).unwrap()),
        loss(&damping::loss_view(state).unwrap()),
        phasors(&damping::phasors(state, 0.3).unwrap()),
        damping::decay_readout(state, &t, &x, false).unwrap(),
    ])
}

#[test]
fn the_readiness_views_are_the_pythons() {
    let cases = fixture("sdof")["cases"].as_object().unwrap().clone();
    let views: Vec<_> = cases
        .iter()
        .filter(|(k, _)| k.starts_with("views, ") && *k != "views, more")
        .collect();
    assert_eq!(views.len(), 6, "the opening state and five trials");
    for (name, case) in views {
        assert_same(&readiness(&trial(&case["inputs"]["state"])), &case["outputs"], name);
    }
}

#[test]
fn the_other_views_are_the_pythons() {
    use std::f64::consts::PI;
    let case = &fixture("sdof")["cases"]["views, more"];
    let want = &case["outputs"];
    let freqs = numbers(&case["inputs"]["freqs"]);
    let states = [
        (
            "unbalanced",
            SdofTrial {
                drive: true,
                kind: DriveKind::Unbalance,
                amplitude: 0.002,
                freq_hz: 2.5,
                ..Default::default()
            },
        ),
        (
            "zener",
            SdofTrial {
                model: Model::Zener,
                drive: true,
                freq_hz: 3.5,
                damping_only: false,
                ..Default::default()
            },
        ),
        (
            "coulomb",
            SdofTrial {
                model: Model::Coulomb,
                drive: true,
                freq_hz: 2.0,
                ..Default::default()
            },
        ),
    ];
    for (name, state) in &states {
        let o = state.oscillator().unwrap();
        let pts: Vec<Point<Key>> = freqs
            .iter()
            .map(|&fq| Point {
                freq_hz: fq,
                response: o.receptance(&[fq])[0] * c64::new(1.0, 0.05),
                key: state.key(),
            })
            .collect();
        let found = json!({
            "frf": frf(&state.frf_view(&pts[1..], &pts[..1], true).unwrap()),
            "turn": turn(&damping::turn(state, 0.37).unwrap()),
            "phasors": phasors(&damping::phasors(state, 0.37).unwrap()),
        });
        assert_same(&found, &want[name], name);
    }
    let zener = &states[1].1;
    let coulomb = &states[2].1;
    let t = linspace(0.0, 2.0, 800);
    let x: Vec<f64> = t
        .iter()
        .map(|t| 0.01 * (-0.5 * t).exp() * (2.0 * PI * 3.2 * t).cos())
        .collect();
    let v = vib_models::numeric::gradient(&x, &t);
    let push: Vec<f64> = t.iter().map(|t| 0.3 * (2.0 * PI * 3.5 * t).sin()).collect();
    let l = damping::loop_view(zener, &t, &x, &v, &push, Some(1.0 / 3.5)).unwrap();
    assert_same(&hysteresis(&l), &want["loop, spring in"], "loop, spring in");
    let floored: Vec<f64> = x.iter().map(|x| x.max(0.002)).collect();
    let stuck = damping::decay_readout(coulomb, &t, &floored, true).unwrap();
    assert_same(&json!(stuck), &want["decay, friction stuck"], "decay, friction stuck");
    let rd = ring_down(&t, &x).unwrap();
    let found = json!({"times": fs(&rd.times), "heights": fs(&rd.heights), "ratio": f(rd.ratio),
                       "decrement": f(rd.decrement), "zeta": f(rd.zeta), "text": rd.text});
    assert_same(&found, &want["ring_down"], "ring_down");

    // the energy books on the same pluck run here (the fixture's record keeps every 10th row only), the residual,
    // rounding, left out: the Python's and this one's differ in the last digits
    let mut live = vib_models::live_mass::LiveMass::new(Default::default(), Default::default(), 200_000).unwrap();
    live.hold(0.02);
    live.let_go();
    for _ in 0..40 {
        vib_models::stepping::Stepper::advance(&mut live, 1.0 / 60.0);
    }
    let t: Vec<f64> = live.record.t.iter().copied().collect();
    let rows: Vec<Row> = live.record.rows.iter().copied().collect();
    let mut mine = energy(&energy_view(&t, &rows).unwrap());
    let mut theirs = want["energy_view"]["view"].clone();
    for v in [&mut mine, &mut theirs] {
        let o = v.as_object_mut().unwrap();
        o.remove("residual");
        let text = o["text"].as_str().unwrap();
        let kept = text[..text.find(" It closes to").expect("the books' sentence")].to_string();
        o.insert("text".into(), json!(kept));
    }
    assert_same(&mine, &theirs, "energy_view");
    assert!(live.record.len() == t.len() && energy_view(&t, &rows).unwrap().residual.abs() < 1e-12);

    let mut scale = ArrowScale::new(1.5);
    let bodies = [
        one_mass(
            400.0,
            2.0,
            0.01,
            -0.3,
            Also {
                drive: 1.5,
                ..Default::default()
            },
            None,
        ),
        one_mass(
            400.0,
            0.0,
            -0.004,
            0.0,
            Also {
                drive: 0.5,
                friction: Some(-1.2),
                hand: Some(2.0),
                ..Default::default()
            },
            None,
        ),
        one_mass(
            364.0,
            0.0,
            0.02,
            0.1,
            Also {
                arm: Some(-1.7),
                ground: 0.001,
                ..Default::default()
            },
            Some((&mut scale, 0.0)),
        ),
    ];
    assert_same(
        &Value::Array(bodies.iter().map(free_body).collect()),
        &want["free bodies"],
        "free bodies",
    );
    let scales: Vec<f64> = [(0.5, 3.0), (1.0, 12.0), (2.0, 4.0), (3.5, 4.0), (3.4, 1.0)]
        .iter()
        .map(|(t, fo)| scale.update(*t, *fo))
        .collect();
    assert_same(&fs(&scales), &want["scale"], "scale");

    let grip = Grip::new("damper", 0.05, 200.0, 0.4, 0.06);
    let dragged: Vec<f64> = [0.0, 2.0, 150.0]
        .iter()
        .flat_map(|s| [-1.0, -0.1, 0.0, 0.3, 2.0].map(|d| grip.dragged(*s, d)))
        .collect();
    let distance: Vec<f64> = [0.0, 2.0]
        .iter()
        .flat_map(|s| [0.01, 1.0, 50.0].map(|v| grip.distance(*s, v)))
        .collect();
    let sizes: Vec<f64> = [0.05, 0.5, 1.0, 8.0, 100.0].map(|m| body_size(m, 1.0)).to_vec();
    assert_same(
        &json!({"dragged": fs(&dragged), "distance": fs(&distance), "body_size": fs(&sizes)}),
        &want["grips"],
        "grips",
    );

    let p = SdofTrial::default().viscous();
    let held = c64::new(-1.0, 20.0);
    let drags: Vec<Value> = [
        (-3.0, 12.0, held),
        (-5.0, 0.5, held),
        (2.0, 0.4, c64::new(-8.0, 0.0)),
        (-0.01, 0.0, c64::new(-40.0, 0.2)),
    ]
    .iter()
    .map(|(x, y, h)| {
        let (k, c) = pole_drag(&p, *x, *y, *h, (60.0, 50.0));
        fs(&[k, c])
    })
    .collect();
    assert_same(&Value::Array(drags), &want["pole_drag"], "pole_drag");
}

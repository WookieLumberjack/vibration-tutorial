//! 3D rigid body's views against the Python's (`tests/golden/rigid_body_views.json`; `tests/golden.py` says what it
//! holds): for each state, the info line, the Principal axes tab, drags snapped, the nudge note, the orientation,
//! and the Components tab's every show in every frame over a short run; then the notes, the readout, a drift note,
//! the kicks and the drags. Texts exactly; numbers to RTOL of the largest in their array (a lone number, of itself
//! or 1).

use std::path::PathBuf;

use serde_json::{Value, json};
use vib_models::components::{self as cv, InAxes};
use vib_models::rigid_body::{Drift, Shape, Torque};
use vib_models::rigid_body_trials::{self as rt, Axes, FRAMES, RigidTrial};
use vib_models::rigid_body_views as v;
use vib_models::rotation::{EYE, M3, Q, V3};

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "rigid_body_views.json",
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

fn mat(m: &M3) -> Value {
    json!(m.iter().map(|r| nums(r)).collect::<Vec<_>>())
}

fn vecs(v: &[V3]) -> Value {
    json!(v.iter().map(|r| nums(r)).collect::<Vec<_>>())
}

/// Round-off beside `scale` set to zero, as the fixture's is (`_cut`).
fn cut(x: f64, scale: f64) -> f64 {
    if x.abs() < 1e-9 * scale { 0.0 } else { x }
}

fn cut_mat(m: &M3, scale: f64) -> Value {
    json!(m.iter().map(|r| nums(&r.map(|x| cut(x, scale)))).collect::<Vec<_>>())
}

fn rows_of<const N: usize>(w: &Value) -> Vec<[f64; N]> {
    w.as_array()
        .unwrap()
        .iter()
        .map(|r| std::array::from_fn(|i| number(&r[i]).unwrap()))
        .collect()
}

fn floats(w: &Value) -> Vec<f64> {
    w.as_array().unwrap().iter().map(|x| number(x).unwrap()).collect()
}

fn trial(w: &Value) -> RigidTrial {
    let f = |k: &str| w[k].as_f64().unwrap();
    let u = |k: &str| w[k].as_u64().unwrap() as usize;
    RigidTrial {
        shape: Shape::from_key(w["shape"].as_str().unwrap()),
        mass: f("mass"),
        a: f("a"),
        b: f("b"),
        c: f("c"),
        point: f("point"),
        point_x: f("point_x"),
        point_y: f("point_y"),
        point_z: f("point_z"),
        spin_axis: u("spin_axis"),
        rate: f("rate"),
        nudge: f("nudge"),
        pose_phi: f("pose_phi"),
        pose_theta: f("pose_theta"),
        pose_psi: f("pose_psi"),
        kick_axis: u("kick_axis"),
        kick_size: f("kick_size"),
        kicked: w["kicked"].as_bool().unwrap(),
        tab: u("tab"),
        show: u("show"),
        frame: Axes::from_key(w["frame"].as_str().unwrap()),
        vectors: w["vectors"].as_bool().unwrap(),
        principal: w["principal"].as_bool().unwrap(),
        path: u("path"),
        drift_step: u("drift_step"),
        drift_span: u("drift_span"),
        speed: f("speed"),
        ..RigidTrial::default()
    }
}

#[test]
fn every_state_matches_the_python() {
    let fx = fixture();
    let cases = fx["cases"].as_object().unwrap();
    assert_eq!(
        cases.len(),
        12,
        "the opening, 8 trials, a cylinder, a sphere and the notes"
    );
    for (name, want) in cases.iter().filter(|(k, _)| *k != "notes") {
        let t = trial(&want["state"]);
        let body = rt::body_of(&t);
        let (moments, p) = body.principal();
        let scale = moments.iter().fold(0.0f64, |m, x| m.max(*x));
        assert_eq!(v::info(&body), want["info"].as_str().unwrap(), "{name}: info");
        assert_eq!(v::nudge_note(&t), want["nudge"].as_str().unwrap(), "{name}: nudge");
        let tilted = v::turned(&EYE, &[1.0, 0.0, 0.0], &[1.0, 0.3, 0.1]);
        for (which, r) in [("body", EYE), ("tilted", tilted), ("principal", p)] {
            let a = v::axes_view(&body, &r);
            let found = json!({
                "tensor": cut_mat(&a.tensor, scale), "snapped": a.snapped, "moments": nums(&a.moments), "note": a.note,
            });
            same(&found, &want["axes"][which], &format!("{name}: axes {which}"));
        }
        let col = |j: usize| -> V3 { std::array::from_fn(|i| p[i][j]) };
        let near: V3 = std::array::from_fn(|i| col(0)[i] + 0.02 * col(1)[i]);
        for (which, to) in [("near", near), ("far", [1.0, 1.0, 0.0])] {
            let found = cut_mat(&v::frame_after_drag(&EYE, &p, &[1.0, 0.0, 0.0], &to), 1.0);
            same(&found, &want["snap"][which], &format!("{name}: snap {which}"));
        }
        let run = &want["run"];
        let (q, l, tau): (Vec<Q>, Vec<V3>, Vec<V3>) = (rows_of(&run["q"]), rows_of(&run["L"]), rows_of(&run["tau"]));
        same(
            &vecs(&v::spin_in_body(&body, &q, &l)),
            &want["spin_body"],
            &format!("{name}: spin_body"),
        );
        same(
            &vecs(&v::spin_in_space(&body, &q, &l)),
            &want["spin_space"],
            &format!("{name}: spin_space"),
        );
        let mut with_zero = l.clone();
        with_zero.push([0.0; 3]);
        same(
            &vecs(&v::directions(&with_zero)),
            &want["directions"],
            &format!("{name}: directions"),
        );
        let rows = v::body_rows(&q);
        for show in 0..cv::SHOWS.len() {
            for frame in FRAMES {
                let got = v::components(&body, show, frame, &rows, &l, &tau);
                let size = match &got {
                    InAxes::Tensors(_) => scale,
                    InAxes::Vectors(vs) => {
                        let m = vs.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
                        if m == 0.0 { 1.0 } else { m }
                    }
                };
                let s = cv::series(show, &frame.axis_names(), &got);
                let found = json!({
                    "labels": s.labels(), "name": s.name, "unit": s.unit,
                    "curves": s.curves.iter().map(|(_, c)| nums(&c.iter().map(|x| cut(*x, size)).collect::<Vec<_>>())).collect::<Vec<_>>(),
                    "size": s.size.as_deref().map(nums),
                });
                let key = format!("{show} {}", frame.key());
                same(&found, &want["shows"][&key], &format!("{name}: {key}"));
            }
        }
        let o = v::orientation_view(0.3, q.last().unwrap(), l.last().unwrap(), &body);
        let found = json!({
            "B": mat(&o.b), "angles": nums(&o.angles), "locked": o.locked, "rates": nums(&o.rates),
            "sin_theta": num(o.sin_theta), "q": nums(&o.q), "chi": num(o.chi), "axis": nums(&o.axis),
            "T": json!(o.transform.iter().map(|r| nums(r)).collect::<Vec<_>>()),
            "point": o.point.map(|(a, b)| json!([nums(&a), nums(&b)])),
        });
        same(&found, &want["orientation"], &format!("{name}: orientation"));
    }
}

#[test]
fn the_notes_readouts_kicks_and_drags_match_the_python() {
    let fx = fixture();
    let want = &fx["cases"]["notes"];
    for show in 0..4 {
        for frame in FRAMES {
            for kicked in [false, true] {
                let key = format!("{show} {} {}", frame.key(), if kicked { "True" } else { "False" });
                assert_eq!(
                    v::components_note(show, frame, kicked),
                    want["components"][&key].as_str().unwrap(),
                    "{key}"
                );
            }
        }
    }
    let readouts = [
        v::readout(1.25, &[0.5, 2.0, 0.1], &[0.01, 0.06, 0.004], 0.0612, " Nudged.", 1.0),
        v::readout(0.0, &[0.0; 3], &[0.0; 3], 0.0, "", 1.0),
        v::readout(12.5, &[20.0, 0.0, 0.0], &[0.2, 0.0, 0.0], 2.0, "", 0.4),
    ];
    same(&json!(readouts), &want["readouts"], "readouts");
    for (which, w) in want["drifts"].as_object().unwrap() {
        let i = &w["inputs"];
        let d = Drift {
            t: floats(&i["t"]),
            matrix: floats(&i["matrix"]),
            euler: floats(&i["euler"]),
            quaternion: floats(&i["quaternion"]),
            orthogonality: floats(&i["orthogonality"]),
            length: floats(&i["length"]),
            lock: floats(&i["lock"]),
        };
        assert_eq!(v::drift_note(&d, 0.0125), w["note"].as_str().unwrap(), "drift {which}");
    }
    for axis in 0..6 {
        let (j, held) = rt::kick_impulse(axis, 0.02);
        let held = if held == Torque::Space { "SPACE" } else { "BODY" };
        same(&json!([nums(&j), held]), &want["kicks"][axis], &format!("kick {axis}"));
    }
    same(
        &nums(&rt::drag_kick(1.5, &[0.1, 0.0, 0.05], &[0.0, 0.02, 0.0])),
        &want["drag_kick"],
        "drag_kick",
    );
    let sides: Vec<f64> = [0.05, -0.2, 0.5].iter().map(|o| rt::side_dragged(0.3, *o)).collect();
    same(&nums(&sides), &want["sides"], "sides");
    let offsets: Vec<Value> = [[0.05, 0.02, 0.0], [0.6, 0.3, 0.0]]
        .iter()
        .map(|m| nums(&rt::offset_dragged(&[0.1, 0.0, 0.0], m)))
        .collect();
    same(&json!(offsets), &want["offsets"], "offsets");
    for key in ["mass", "point"] {
        let g = rt::grip(key);
        let found: Vec<f64> = [-0.3, 0.0, 0.2].iter().map(|d| g.dragged(0.5, *d)).collect();
        same(&nums(&found), &want["grips"][key], &format!("grip {key}"));
    }
}

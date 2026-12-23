//! 3D rigid body's core against the Python's (`tests/golden/rigid_body.json`; `tests/golden.py` says what it holds):
//! the rotations written every way, five bodies' tensors and principal axes, frames turned and snapped, the
//! transport theorem at a run's samples, a tumbler stepped free, thinned, kicked and changed, the three ways of
//! stepping compared, and a live run with its books. Texts exactly; numbers to RTOL of the largest in their array (a
//! lone number, of itself or 1).

use std::path::PathBuf;

use serde_json::{Value, json};
use vib_models::live_rigid_body::{self as lrb, LiveRigidBody};
use vib_models::rigid_body::{Body, Samples, Shape, Torque, Tumbler, compare, in_frame, products_share, snapped};
use vib_models::rotation::{self as rot, M3, Turning};

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "rigid_body.json",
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

fn m3(m: &M3) -> Value {
    json!(m.iter().map(|r| nums(r)).collect::<Vec<_>>())
}

fn arr(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| number(x).unwrap()).collect()
}

fn v3(v: &Value) -> [f64; 3] {
    let a = arr(v);
    [a[0], a[1], a[2]]
}

fn q4(v: &Value) -> [f64; 4] {
    let a = arr(v);
    [a[0], a[1], a[2], a[3]]
}

fn samples(s: &Samples) -> Value {
    json!({
        "t": nums(&s.t),
        "q": s.q.iter().map(|q| nums(q)).collect::<Vec<_>>(),
        "momentum": s.momentum.iter().map(|v| nums(v)).collect::<Vec<_>>(),
        "torque": s.torque.iter().map(|v| nums(v)).collect::<Vec<_>>(),
        "work": nums(&s.work),
    })
}

fn tumbler_state(tb: &Tumbler) -> Value {
    json!({
        "t": num(tb.t), "q": nums(&tb.q), "L": nums(&tb.l), "work": num(tb.work), "energy": num(tb.energy()),
        "last_steps": tb.last_steps, "dropped": num(tb.dropped),
    })
}

fn body(w: &Value) -> Body {
    let f = |k: &str| w[k].as_f64().unwrap();
    Body {
        shape: match w["shape"].as_str().unwrap() {
            "CUBOID" => Shape::Cuboid,
            "CYLINDER" => Shape::Cylinder,
            _ => Shape::Sphere,
        },
        mass: f("mass"),
        a: f("a"),
        b: f("b"),
        c: f("c"),
        point: f("point"),
        offset: v3(&w["offset"]),
    }
}

#[test]
fn the_rotations_match() {
    let want = &fixture()["cases"];
    let qs: Vec<[f64; 4]> = want["quaternions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| q4(&c["q"]))
        .collect();
    let found: Vec<Value> = qs
        .iter()
        .enumerate()
        .map(|(i, q)| {
            let (angle, axis) = rot::axis_angle(q);
            json!({
                "q": nums(q), "matrix": m3(&rot::matrix(q)), "back": nums(&rot::quaternion(&rot::matrix(q))),
                "axis_angle": [num(angle), nums(&axis)], "times_next": nums(&rot::multiply(q, &qs[(i + 1) % qs.len()])),
            })
        })
        .collect();
    same(&json!(found), &want["quaternions"], "quaternions");
    let found: Vec<Value> = want["euler"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let a = v3(&c["angles"]);
            let b = rot::from_euler(a[0], a[1], a[2]);
            let (p, t, s, locked) = rot::to_euler(&b);
            json!({"angles": nums(&a), "matrix": m3(&b), "back": [num(p), num(t), num(s), locked]})
        })
        .collect();
    same(&json!(found), &want["euler"], "euler");
    let about: Vec<Value> = (0..3).map(|i| m3(&rot::about(i, 0.7))).collect();
    same(&json!(about), &want["about"], "about");
    let found: Vec<Value> = want["euler_rates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let (th, ps) = (c["theta"].as_f64().unwrap(), c["psi"].as_f64().unwrap());
            let r = rot::euler_rates(th, ps, &v3(&c["w"]));
            json!({"theta": num(th), "psi": num(ps), "w": c["w"], "rates": [num(r.0), num(r.1), num(r.2)]})
        })
        .collect();
    same(&json!(found), &want["euler_rates"], "euler_rates");
    let h = rot::homogeneous(&rot::matrix(&qs[1]), &[0.1, -0.2, 0.3]);
    same(
        &json!(h.iter().map(|r| nums(r)).collect::<Vec<_>>()),
        &want["homogeneous"],
        "homogeneous",
    );
    let points = [[0.1, 0.2, 0.3], [-0.4, 0.05, 0.2]];
    let z: Vec<Value> = points
        .iter()
        .map(|p| {
            let (a, b) = rot::project_z_up(p, 0.6, 0.4);
            json!([a, b])
        })
        .collect();
    let y: Vec<Value> = points
        .iter()
        .map(|p| {
            let (a, b) = rot::project_y_up(p, 0.6, 0.4);
            json!([a, b])
        })
        .collect();
    same(&json!({"z_up": z, "y_up": y}), &want["projections"], "projections");
}

#[test]
fn the_bodies_and_frames_match() {
    let want = &fixture()["cases"];
    for (name, case) in want["bodies"].as_object().unwrap() {
        let b = body(&case["body"]);
        let (moments, p) = b.principal();
        let found = json!({
            "body": case["body"], "total": num(b.total()), "shape_inertia": m3(&b.shape_inertia()),
            "centre": nums(&b.centre()), "inertia": m3(&b.inertia()), "moments": nums(&moments),
            "axes": if case["axes"].is_null() { Value::Null } else { m3(&p) },
            "corners": b.corners().iter().map(|c| nums(c)).collect::<Vec<_>>(),
        });
        same(&found, case, &format!("bodies.{name}"));
    }
    let lumpy = body(&want["bodies"]["box with a point mass"]["body"]);
    let i = lumpy.inertia();
    let (_, p) = lumpy.principal();
    let near = rot::mat_mul(&p, &rot::about(2, 3f64.to_radians()));
    let far = rot::from_euler(0.3, 0.5, 0.2);
    let swapped: M3 = std::array::from_fn(|r| [near[r][1], near[r][0], -near[r][2]]);
    let opt = |m: Option<M3>| m.map_or(Value::Null, |m| m3(&m));
    let found = json!({
        "in_frame": m3(&in_frame(&i, &far)),
        "share": [num(products_share(&i)), num(products_share(&in_frame(&i, &p))), num(products_share(&in_frame(&i, &far)))],
        "snapped near": opt(snapped(&near, &p, 5.0)),
        "snapped far": opt(snapped(&far, &p, 5.0)),
        "snapped swapped": opt(snapped(&swapped, &p, 5.0)),
    });
    let mut w = want["frames"].clone();
    // products' share in principal axes is round-off beside the others: compared as zero
    w["share"][1] = json!(0.0);
    let mut f = found;
    f["share"][1] = json!(if f["share"][1].as_f64().unwrap() < 1e-12 {
        0.0
    } else {
        1.0
    });
    same(&f, &w, "frames");
}

#[test]
fn the_transport_theorem_matches_at_a_runs_samples() {
    let want = &fixture()["cases"]["snapshot"];
    let lumpy = body(&fixture()["cases"]["bodies"]["box with a point mass"]["body"]);
    let mut sim = Tumbler::new(lumpy, [1.0, 5.0, 0.5], [1.0, 0.0, 0.0, 0.0]);
    let s = sim.advance(0.2, vib_models::rigid_body::MAX_STEPS_PER_ADVANCE, false);
    let rows: Vec<M3> = s.q.iter().map(|q| rot::transpose(&rot::matrix(q))).collect();
    let fixed = vec![rot::EYE; rows.len()];
    let n = s.t.len();
    let i = lumpy.inertia();
    let mut found = Vec::new();
    for (turning, name, axes) in [(Turning::Fixed, "FIXED", &fixed), (Turning::Body, "BODY", &rows)] {
        for k in [0, 1, n / 2, n - 1] {
            let sn = rot::snapshot(&s.t, &rows, axes, &s.momentum, &s.torque, &i, turning, k, None);
            found.push(json!({"turning": name, "k": k, "snapshot": {
                "t": num(sn.t), "orientation": m3(&sn.orientation), "frame": m3(&sn.frame), "inertia": m3(&sn.inertia),
                "omega": nums(&sn.omega), "momentum": nums(&sn.momentum), "rate": nums(&sn.rate),
                "frame_rate": nums(&sn.frame_rate), "torque": nums(&sn.torque), "turn": m3(&sn.turn()),
                "carried": nums(&sn.carried()),
            }}));
        }
    }
    same(&json!(found), &want["cases"], "snapshot");
}

#[test]
fn a_tumbler_matches_free_thinned_kicked_and_changed() {
    let cases = &fixture()["cases"];
    let want = &cases["tumbler"];
    let lumpy = body(&cases["bodies"]["box with a point mass"]["body"]);
    let omega = lrb::start_rate(&lumpy, 1, 20.0, 2.0);
    let mut free = Tumbler::new(lumpy, omega, [1.0, 0.0, 0.0, 0.0]);
    let step = free.step_size();
    let stride = free.store_stride(step);
    let most = vib_models::rigid_body::MAX_STEPS_PER_ADVANCE;
    let all = free.advance(0.5, most, false);
    let thinned = free.advance(0.5, most, true);
    let short = free.advance(1.0, 50, false);
    let free_state = tumbler_state(&free);
    free.held = Torque::Body;
    free.torque = [0.2, 0.0, 0.1];
    free.kick(0.05);
    let kicked = free.advance(0.3, most, true);
    let kicked_state = tumbler_state(&free);
    let jump = free.set_body(Body { point: 0.8, ..lumpy });
    let after = free.advance(0.2, most, true);
    let found = json!({
        "omega": nums(&omega), "step": num(step), "stride": stride,
        "all steps": {"n": all.t.len(), "last": nums(all.q.last().unwrap()), "L": nums(all.momentum.last().unwrap())},
        "thinned": samples(&thinned), "short": {"n": short.t.len()}, "free": free_state, "kicked": samples(&kicked),
        "kicked state": kicked_state, "jump": num(jump), "after": samples(&after), "end": tumbler_state(&free),
    });
    same(&found, want, "tumbler");
}

#[test]
fn the_three_ways_of_stepping_compare_as_the_pythons() {
    let cases = &fixture()["cases"];
    let want = &cases["compare"];
    let lumpy = body(&cases["bodies"]["box with a point mass"]["body"]);
    let q0 = rot::quaternion(&rot::from_euler(0.4, 0.9, -0.3));
    let drift = |d: &vib_models::rigid_body::Drift| {
        json!({
            "t": nums(&d.t), "matrix": nums(&d.matrix), "euler": nums(&d.euler), "quaternion": nums(&d.quaternion),
            "orthogonality": nums(&d.orthogonality), "length": nums(&d.length), "lock": nums(&d.lock),
        })
    };
    let found = json!({
        "q0": nums(&q0),
        "drift": drift(&compare(&lumpy, &[0.5, 4.0, 0.3], &q0, 0.5, 0.02, 8)),
        "locked": drift(&compare(&lumpy, &[0.5, 4.0, 0.3], &[1.0, 0.0, 0.0, 0.0], 0.1, 0.02, 8)),
    });
    same(&found, want, "compare");
}

#[test]
fn a_live_run_matches_started_changed_and_kicked() {
    let cases = &fixture()["cases"];
    let want = &cases["live"];
    let lumpy = body(&cases["bodies"]["box with a point mass"]["body"]);
    let start = Body {
        point: 0.3,
        offset: [0.1, 0.0, 0.05],
        ..lumpy
    };
    let mut live = LiveRigidBody::new(start, lrb::CAPACITY);
    let most = vib_models::rigid_body::MAX_STEPS_PER_ADVANCE;
    live.start(1, 15.0, 3.0, [20.0, 30.0, 10.0]);
    live.advance_most(0.5, most);
    live.set_body(Body {
        point: 0.6,
        ..live.body
    });
    live.advance_most(0.3, most);
    live.kick([0.01, 0.0, 0.02], Torque::Space);
    live.advance_most(0.4, most);
    live.kick([0.0, 0.01, 0.0], Torque::Body);
    live.advance_most(0.2, most);
    let t: Vec<f64> = live.record.t.iter().copied().collect();
    let rows: Vec<[f64; lrb::N_COLUMNS]> = live.record.rows.iter().copied().collect();
    let ev = lrb::energy_view(&t, &rows).unwrap();
    let energy = json!({
        "t": nums(&ev.t), "stored": nums(&ev.stored), "put_in": nums(&ev.put_in), "taken_out": nums(&ev.taken_out),
        "changes": nums(&ev.changes),
        "rows": ev.rows.iter().map(|r| json!({"name": r.name, "value": num(r.value), "role": r.role})).collect::<Vec<_>>(),
        "text": ev.text.split(" It closes").next().unwrap(),
    });
    let found = json!({
        "start_q": nums(&live.start_q), "t": nums(&t), "rows": rows.iter().map(|r| nums(r)).collect::<Vec<_>>(),
        "edits": nums(&live.edits), "omega": nums(&live.omega()), "energy": energy,
    });
    same(&found, want, "live");
}

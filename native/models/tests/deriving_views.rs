//! Deriving the equations' views against the Python's (`tests/golden/deriving_views.json`; `tests/golden.py` says
//! what it holds): each state's numbers under the boxes and its derivations in both coordinates, each body's
//! free-body diagram unscaled and on scales through time, and the Two ways tab's constraint forces from live runs.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::deriving_trials::{DISC, DerivingTrial};
use vib_models::deriving_views::{
    ConstraintView, block_body, bob_bodies, contact_view, disc_body, disc_equations, disc_info, disc_two_ways,
    pendulum_equations, pendulum_info, pendulum_two_ways, pulls_view,
};
use vib_models::disc_block::{COORDINATES, Coordinates, Shape};
use vib_models::double_pendulum::{ANGLES, Angles};
use vib_models::free_body::{Arrow, ArrowScale, FreeBody, Outline};
use vib_models::live_disc_block::LiveDiscBlock;
use vib_models::live_double_pendulum::LiveDoublePendulum;

const RTOL: f64 = 1e-6;
const EVERY: usize = 10;
const SECONDS: f64 = vib_models::deriving_views::CONSTRAINT_SECONDS;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "deriving_views.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {s}")),
        Value::Null => f64::NAN,
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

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

fn text(found: &str, want: &Value, what: &str) {
    assert_eq!(found, want.as_str().unwrap(), "{what}");
}

fn state(v: &Value) -> DerivingTrial {
    let shape = Shape::from_name(v["shape"].as_str().unwrap()).unwrap();
    let coordinates = Coordinates::from_name(v["coordinates"].as_str().unwrap()).unwrap();
    let angles = Angles::from_name(v["angles"].as_str().unwrap()).unwrap();
    DerivingTrial {
        system: v["system"].as_u64().unwrap() as usize,
        block: number(&v["block"]),
        disc: number(&v["disc"]),
        radius: number(&v["radius"]),
        shape,
        k1: number(&v["k1"]),
        c1: number(&v["c1"]),
        k2: number(&v["k2"]),
        c2: number(&v["c2"]),
        friction: number(&v["friction"]),
        coordinates,
        upper: number(&v["upper"]),
        lower: number(&v["lower"]),
        upper_length: number(&v["upper_length"]),
        lower_length: number(&v["lower_length"]),
        damping: number(&v["damping"]),
        gravity: number(&v["gravity"]),
        angles,
        pull1: number(&v["pull1"]),
        pull2: number(&v["pull2"]),
        tab: v["tab"].as_u64().unwrap() as usize,
        ..DerivingTrial::default()
    }
}

fn pair(found: (f64, f64), want: &Value, what: &str) {
    close(&[found.0, found.1], &flat(want), what);
}

fn arrow(a: &Arrow, want: &Value, what: &str) {
    let what = format!("{what} {}", a.name);
    for (k, v) in [
        ("name", &a.name),
        ("label", &a.label),
        ("role", &a.role),
        ("symbol", &a.symbol),
        ("unit", &a.unit),
    ] {
        assert_eq!(v, want[k].as_str().unwrap(), "{what}: {k}");
    }
    close(
        &[a.value, a.radius],
        &[number(&want["value"]), number(&want["radius"])],
        &what,
    );
    for (k, v) in [("at", a.at), ("direction", a.direction)] {
        match v {
            None => assert!(want[k].is_null(), "{what}: {k}"),
            Some(p) => pair(p, &want[k], &format!("{what}: {k}")),
        }
    }
}

fn outline(o: &Outline, want: &Value, what: &str) {
    close(&o.lines.concat(), &flat(&want["lines"]), &format!("{what}: lines"));
    close(&o.bars.concat(), &flat(&want["bars"]), &format!("{what}: bars"));
    close(
        &o.circles.concat(),
        &flat(&want["circles"]),
        &format!("{what}: circles"),
    );
    close(&o.boxes.concat(), &flat(&want["boxes"]), &format!("{what}: boxes"));
    let pins: Vec<f64> = o.pins.iter().flat_map(|p| [p.0, p.1]).collect();
    close(&pins, &flat(&want["pins"]), &format!("{what}: pins"));
    assert_eq!(o.role, want["role"].as_str().unwrap(), "{what}: role");
    close(&[o.room], &[number(&want["room"])], &format!("{what}: room"));
}

fn body(b: &FreeBody, want: &Value, what: &str) {
    let rows = |found: &[Arrow], want: &Value, which: &str| {
        let want = want.as_array().unwrap();
        assert_eq!(found.len(), want.len(), "{what}: {which}");
        for (a, w) in found.iter().zip(want) {
            arrow(a, w, &format!("{what}: {which}"));
        }
    };
    rows(&b.arrows, &want["arrows"], "arrows");
    arrow(&b.net, &want["net"], &format!("{what}: net"));
    rows(&b.aside, &want["aside"], "aside");
    close(
        &[b.scale, b.aside_scale, b.turn],
        &[
            number(&want["scale"]),
            number(&want["aside_scale"]),
            number(&want["turn"]),
        ],
        &format!("{what}: scales"),
    );
    outline(b.outline.as_ref().unwrap(), &want["outline"], what);
}

const DISCS: [([f64; 4], f64, bool, bool); 4] = [
    ([0.02, 0.005, 0.0, 0.0], 0.0, false, false),
    ([0.01, -0.02, 0.1, -0.3], 0.3, false, false),
    ([0.01, -0.02, 0.0, -0.3], -0.2, true, false),
    ([0.01, -0.02, 0.0, 0.0], 0.0, false, true),
];
const BOBS: [([f64; 4], bool); 3] = [
    ([0.2, 0.3, 0.0, 0.0], false),
    ([2.0, 2.6, 1.5, -2.0], false),
    ([0.5, 0.8, 1.0, 1.0], true),
];

#[test]
fn each_states_numbers_derivations_and_free_bodies_are_the_pythons() {
    let cases = fixture()["cases"].as_object().unwrap().clone();
    let mut seen = 0;
    for (name, case) in &cases {
        if name.starts_with("live: ") {
            continue;
        }
        seen += 1;
        let s = state(&case["inputs"]["state"]);
        let want = &case["outputs"];
        let (d, pd) = (s.disc_block(), s.double_pendulum());
        text(&disc_info(&d), &want["disc_info"], &format!("{name}: disc info"));
        text(
            &pendulum_info(&pd),
            &want["pendulum_info"],
            &format!("{name}: pendulum info"),
        );
        for (i, c) in COORDINATES.iter().enumerate() {
            text(
                &disc_equations(&d, *c),
                &want["disc_equations"][i],
                &format!("{name}: disc equations {i}"),
            );
        }
        text(
            &disc_two_ways(&d),
            &want["disc_two_ways"],
            &format!("{name}: disc two ways"),
        );
        for (i, a) in ANGLES.iter().enumerate() {
            text(
                &pendulum_equations(&pd, *a),
                &want["pendulum_equations"][i],
                &format!("{name}: pendulum equations {i}"),
            );
        }
        text(
            &pendulum_two_ways(&pd),
            &want["pendulum_two_ways"],
            &format!("{name}: pendulum two ways"),
        );
        for (i, (z, f, st, h)) in DISCS.iter().enumerate() {
            let what = format!("{name}: disc state {i}");
            body(
                &block_body(&d, z, *f, *st, *h, None, 0.0),
                &want["block_bodies"][i],
                &format!("{what} block"),
            );
            body(
                &disc_body(&d, z, *f, *st, *h, None, None, 0.0),
                &want["disc_bodies"][i],
                &format!("{what} disc"),
            );
        }
        for (i, (z, h)) in BOBS.iter().enumerate() {
            let (one, two) = bob_bodies(&pd, z, *h, None, 0.0);
            body(&one, &want["bob_bodies"][i][0], &format!("{name}: bob state {i} one"));
            body(&two, &want["bob_bodies"][i][1], &format!("{name}: bob state {i} two"));
        }
        let mut scales: Vec<ArrowScale> = (0..5).map(|_| ArrowScale::new(1.0)).collect();
        for i in 0..8 {
            let (z0, f, st, h) = DISCS[i % 4];
            let z = z0.map(|v| v * (1.0 + 0.37 * i as f64));
            let t = 0.7 * i as f64;
            let what = format!("{name}: scaled {i}");
            let w = &want["scaled"][i];
            let [s0, s1, s2, s3, s4] = &mut scales[..] else {
                unreachable!()
            };
            body(
                &block_body(&d, &z, f, st, h, Some(s0), t),
                &w[0],
                &format!("{what} block"),
            );
            body(
                &disc_body(&d, &z, f, st, h, Some(s1), Some(s2), t),
                &w[1],
                &format!("{what} disc"),
            );
            let (bz, bh) = BOBS[i % 3];
            let (one, two) = bob_bodies(&pd, &bz, bh, Some((s3, s4)), t);
            body(&one, &w[2], &format!("{what} bob one"));
            body(&two, &w[3], &format!("{what} bob two"));
        }
    }
    assert_eq!(seen, 11, "the opening state, eight trials and two more");
}

fn constraint(v: &ConstraintView, want: &Value, what: &str) {
    text(&v.note, &want["note"], &format!("{what}: note"));
    let names: Vec<&str> = want["names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap())
        .collect();
    assert_eq!(v.names, names, "{what}: names");
    let curves = want["curves"].as_array().unwrap();
    assert_eq!(v.curves.len(), curves.len(), "{what}: curves");
    for (i, (c, w)) in v.curves.iter().zip(curves).enumerate() {
        assert_eq!(c.x.len() as u64, w["n"].as_u64().unwrap(), "{what} {i}: points");
        let x: Vec<f64> = c.x.iter().step_by(EVERY).copied().collect();
        let y: Vec<f64> = c.y.iter().step_by(EVERY).copied().collect();
        close(&x, &flat(&w["x"]), &format!("{what} {i}: t"));
        close(&y, &flat(&w["y"]), &format!("{what} {i}: force"));
    }
}

#[test]
fn the_constraint_forces_from_live_runs_are_the_pythons() {
    let cases = fixture()["cases"].as_object().unwrap().clone();
    let mut seen = 0;
    for (name, case) in &cases {
        if !name.starts_with("live: ") {
            continue;
        }
        seen += 1;
        let s = state(&case["inputs"]["state"]);
        let want = &case["outputs"];
        let frames: Vec<usize> = case["inputs"]["frames"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f.as_u64().unwrap() as usize)
            .collect();
        let check = |v: &ConstraintView, i: usize, t: f64, n: usize| {
            let w = &want["checkpoints"][i];
            close(&[t], &[number(&w["t"])], &format!("{name} {i}: t"));
            assert_eq!(n as u64, w["n"].as_u64().unwrap(), "{name} {i}: samples in the window");
            constraint(v, w, &format!("{name} {i}"));
        };
        if s.system == DISC {
            let mut live = LiveDiscBlock::new(s.disc_block(), vib_models::live_disc_block::CAPACITY);
            let empty = contact_view(&live.system, &[], &[]);
            text(&empty.note, &want["empty"]["note"], &format!("{name}: empty"));
            live.hold(s.pull1 / 1000.0, s.pull2 / 1000.0);
            live.let_go();
            for (i, n) in frames.iter().enumerate() {
                for _ in 0..*n {
                    live.advance(1.0 / 60.0);
                }
                let from = live.record.window_start(SECONDS);
                let t: Vec<f64> = live.record.t.range(from..).copied().collect();
                let y: Vec<_> = live.record.rows.range(from..).copied().collect();
                check(&contact_view(&live.system, &t, &y), i, live.t(), t.len());
            }
        } else {
            let mut live = LiveDoublePendulum::new(s.double_pendulum(), vib_models::live_double_pendulum::CAPACITY);
            let empty = pulls_view(&live.pendulum, &[], &[]);
            text(&empty.note, &want["empty"]["note"], &format!("{name}: empty"));
            live.hold(s.pull1.to_radians(), s.pull2.to_radians());
            live.let_go();
            for (i, n) in frames.iter().enumerate() {
                for _ in 0..*n {
                    live.advance(1.0 / 60.0);
                }
                let from = live.record.window_start(SECONDS);
                let t: Vec<f64> = live.record.t.range(from..).copied().collect();
                let y: Vec<_> = live.record.rows.range(from..).copied().collect();
                check(&pulls_view(&live.pendulum, &t, &y), i, live.t, t.len());
            }
        }
    }
    assert_eq!(seen, 8, "each trial's run");
}

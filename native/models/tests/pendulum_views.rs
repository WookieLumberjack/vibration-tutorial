//! Pendulums' views against the Python's numbers (`tests/golden/pendulum_views.json`; `tests/golden.py` says what
//! it holds): each trial's state, each pendulum's readout, pull, free-body diagram, moment, phase plane and Period
//! tab's theory, and live runs as the page makes them, swings landed on the Period tab through changes and a reset.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::free_body::{Arrow, ArrowScale, FreeBody, Outline};
use vib_models::live_pendulum::LivePendulum;
use vib_models::pendulum::{Kind, Pendulum};
use vib_models::pendulum_trials::PendulumTrial;
use vib_models::pendulum_views::{
    PeriodRecorder, PhaseView, free_body, info, key, longer, moment_view, period_view, phase_reach, phase_view,
    pivot_dragged, pull, theory,
};
use vib_models::plot::Curve;

const RTOL: f64 = 1e-6;
const EVERY: usize = 10;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "pendulum_views.json",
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

/// Each to RTOL of the largest finite one; NaN against NaN.
fn close(found: &[f64], want: &[f64], what: &str) {
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    let scale = want
        .iter()
        .filter(|w| w.is_finite())
        .fold(0.0f64, |m, w| m.max(w.abs()))
        .max(1e-12);
    for (i, (f, w)) in found.iter().zip(want).enumerate() {
        let same = if w.is_finite() {
            (f - w).abs() <= RTOL * scale
        } else {
            w.is_nan() && f.is_nan() || f == w
        };
        assert!(same, "{what}[{i}]: {f} against {w} (of {scale})");
    }
}

fn pendulum(v: &Value) -> Pendulum {
    let kind = match v["kind"].as_str().unwrap() {
        "SIMPLE" => Kind::Simple,
        "ROD" => Kind::Rod,
        "TORSION" => Kind::Torsion,
        "INVERTED" => Kind::Inverted,
        k => panic!("no kind {k}"),
    };
    Pendulum {
        kind,
        mass: number(&v["mass"]),
        length: number(&v["length"]),
        pivot: number(&v["pivot"]),
        spring: number(&v["spring"]),
        zeta: number(&v["zeta"]),
        gravity: number(&v["gravity"]),
    }
}

fn curve(c: &Curve, want: &Value, what: &str) {
    close(&c.x, &flat(&want["x"]), &format!("{what}.x"));
    close(&c.y, &flat(&want["y"]), &format!("{what}.y"));
}

/// A curve kept every `EVERY`th point (`thin`).
fn thin(c: &Curve, want: &Value, what: &str) {
    assert_eq!(c.x.len() as u64, want["n"].as_u64().unwrap(), "{what}: points");
    let x: Vec<f64> = c.x.iter().step_by(EVERY).copied().collect();
    let y: Vec<f64> = c.y.iter().step_by(EVERY).copied().collect();
    close(&x, &flat(&want["x"]), &format!("{what}.x"));
    close(&y, &flat(&want["y"]), &format!("{what}.y"));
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
    let pins: Vec<f64> = o.pins.iter().flat_map(|p| [p.0, p.1]).collect();
    close(&pins, &flat(&want["pins"]), &format!("{what}: pins"));
    assert_eq!(o.role, want["role"].as_str().unwrap());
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

fn phase(v: &PhaseView, want: &Value, orbits: bool, what: &str) {
    thin(&v.path, &want["path"], &format!("{what}: path"));
    pair(v.x_span, &want["x_span"], &format!("{what}: span"));
    assert_eq!(v.note, want["note"].as_str().unwrap(), "{what}: note");
    if orbits {
        thin(&v.orbits, &want["orbits"], &format!("{what}: orbits"));
        thin(&v.separatrix, &want["separatrix"], &format!("{what}: separatrix"));
    }
}

#[test]
fn every_trial_sets_up_the_pythons_pendulum() {
    let f = fixture();
    let trials = f["trials"].as_array().unwrap();
    assert_eq!(trials.len(), 8);
    for t in trials {
        let s = &t["setup"];
        let p = pendulum(s); // the setup carries the pendulum's fields
        let trial = PendulumTrial {
            kind: p.kind,
            mass: p.mass,
            length: p.length,
            pivot: p.pivot,
            spring: p.spring,
            zeta: p.zeta,
            gravity: p.gravity,
            ..PendulumTrial::default()
        };
        assert_eq!(trial.pendulum(), pendulum(&t["pendulum"]), "{}", s["name"]);
    }
}

#[test]
fn each_pendulums_views_are_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if name.starts_with("live: ") || !case["inputs"]["pendulum"].is_object() {
            continue;
        }
        seen += 1;
        let p = pendulum(&case["inputs"]["pendulum"]);
        let out = &case["outputs"];
        assert_eq!(info(&p), out["info"].as_str().unwrap(), "{name}: info");
        for (i, s) in case["inputs"]["states"].as_array().unwrap().iter().enumerate() {
            let (th, om, held) = (number(&s[0]), number(&s[1]), s[2].as_bool().unwrap());
            let (n, sym, v) = pull(&p, th, om);
            let w = &out["pull"][i];
            assert_eq!(
                (n, sym),
                (w[0].as_str().unwrap(), w[1].as_str().unwrap()),
                "{name}: pull"
            );
            close(&[v], &[number(&w[2])], &format!("{name}: pull"));
            body(
                &free_body(&p, th, om, held, None, None, 0.0),
                &out["free_body"][i],
                &format!("{name} {i}"),
            );
        }
        let m = moment_view(&p, 0.4, 1.1);
        thin(&m.moment, &out["moment"]["moment"], &format!("{name}: moment"));
        thin(&m.tangent, &out["moment"]["tangent"], &format!("{name}: tangent"));
        curve(&m.now, &out["moment"]["now"], &format!("{name}: now"));
        pair(m.x_span, &out["moment"]["x_span"], &format!("{name}: moment span"));
        close(
            &[phase_reach(&p, 0.1), phase_reach(&p, 1.0)],
            &flat(&out["phase_reach"]),
            name,
        );
        let v = phase_view(&p, &[0.1, 0.2], &[0.5, -0.3], phase_reach(&p, 1.0));
        phase(&v, &out["phase"], true, name);
        let pv = period_view(&p, &[], &[], true, &theory(&p));
        let w = &out["period"];
        for (c, k) in [
            (&pv.exact, "exact"),
            (&pv.duffing, "duffing"),
            (&pv.linear, "linear"),
            (&pv.points, "points"),
        ] {
            curve(c, &w[k], &format!("{name}: {k}"));
        }
        pair(pv.x_span, &w["x_span"], &format!("{name}: period x"));
        pair(pv.y_span, &w["y_span"], &format!("{name}: period y"));
        assert_eq!(pv.note, w["note"].as_str().unwrap(), "{name}: period note");
    }
    assert_eq!(seen, 17);
    let c = &f["cases"]["pivot_dragged"];
    for (i, args) in c["inputs"]["cases"].as_array().unwrap().iter().enumerate() {
        let a = flat(args);
        close(
            &[pivot_dragged(a[0], a[1], a[2])],
            &[number(&c["outputs"][i])],
            "pivot_dragged",
        );
    }
    let c = &f["cases"]["longer"];
    for (i, args) in c["inputs"]["cases"].as_array().unwrap().iter().enumerate() {
        let a = flat(args);
        assert_eq!(longer(a[0], a[1]), c["outputs"][i].as_str().unwrap(), "longer {a:?}");
    }
}

#[test]
fn live_runs_land_the_pythons_swings() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if !name.starts_with("live: ") {
            continue;
        }
        seen += 1;
        let mut live = LivePendulum::new(pendulum(&case["inputs"]["pendulum"]), 200_000);
        let mut recorder = PeriodRecorder::default();
        let (mut arrows, mut pulls) = (ArrowScale::new(1.0), ArrowScale::new(1.0));
        let checkpoints = case["outputs"]["checkpoints"].as_array().unwrap();
        let mut at = 0;
        let mut fb = FreeBody::default();
        for step in case["inputs"]["script"].as_array().unwrap() {
            if let Some(n) = step.as_u64() {
                for _ in 0..n {
                    live.advance(1.0 / 60.0);
                    if live.held.is_none() {
                        let (t, th) = live.since_change();
                        recorder.update(&t, &th, live.changed_at, &key(&live.pendulum));
                    }
                    let held = live.held.is_some();
                    fb = free_body(
                        &live.pendulum,
                        live.theta,
                        live.omega,
                        held,
                        Some(&mut arrows),
                        Some(&mut pulls),
                        live.t,
                    );
                }
                let want = &checkpoints[at];
                let what = format!("{name}, checkpoint {at}");
                at += 1;
                close(&[live.t], &[number(&want["t"])], &what);
                assert_eq!(
                    recorder.points.len() as u64,
                    want["landed"].as_u64().unwrap(),
                    "{what}: landed"
                );
                let k = key(&live.pendulum);
                let pv = period_view(
                    &live.pendulum,
                    &recorder.current(&k),
                    &recorder.earlier(&k),
                    false,
                    &theory(&live.pendulum),
                );
                curve(&pv.points, &want["period"]["points"], &format!("{what}: points"));
                curve(&pv.earlier, &want["period"]["earlier"], &format!("{what}: earlier"));
                pair(pv.y_span, &want["period"]["y_span"], &format!("{what}: y span"));
                assert_eq!(pv.note, want["period"]["note"].as_str().unwrap(), "{what}: note");
                body(&fb, &want["free_body"], &what);
                let from = live.record.window_start(30.0);
                let (th, om): (Vec<f64>, Vec<f64>) = live
                    .record
                    .t
                    .range(from..)
                    .zip(live.record.rows.range(from..))
                    .filter(|(t, _)| **t >= live.changed_at)
                    .map(|(_, r)| (r[0], r[1]))
                    .unzip();
                phase(&phase_view(&live.pendulum, &th, &om, 1.0), &want["phase"], false, &what);
                continue;
            }
            match step[0].as_str().unwrap() {
                "hold" => live.hold(number(&step[1])),
                "let_go" => live.let_go(),
                "set" => live.set_pendulum(pendulum(&step[1])),
                "reset" => {
                    live.reset();
                    recorder.restart();
                }
                s => panic!("no step {s}"),
            }
        }
        assert_eq!(at, checkpoints.len(), "{name}: checkpoints");
    }
    assert_eq!(seen, 4);
}

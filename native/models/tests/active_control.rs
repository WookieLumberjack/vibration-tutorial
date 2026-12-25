//! Active control against the Python's (`tests/golden/active_control.json` and `live_control.json`; `tests/golden.py`'s
//! `active_control` and `live_control` say what they hold): each loop's matrices, poles, receptance, root locus, the
//! damping tracked over the gain, the best gain, the absorber and the skyhook; and the live run scripted, its state,
//! the damping a tap lands, the dwell and the free body after each of the reader's changes.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::active_control::{self as ac, Controller, Law};
use vib_models::chain::ChainSystem;
use vib_models::live_control::{self as lc, Control, Disturbance, Kind, LiveControl};

/// The steps' round-off over a run of thousands, past the fixture's ten figures.
const RTOL: f64 = 1e-7;

fn fixture(name: &str) -> Value {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "..", "tests", "golden", name]
        .iter()
        .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {s}")),
        Value::Bool(b) => f64::from(u8::from(*b)),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        Value::Null => vec![],
        _ => vec![number(v)],
    }
}

/// Each within `rtol` of the largest finite value wanted; NaN where the Python's is.
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: {g}, the Python's NaN");
        } else {
            assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
        }
    }
}

fn joint(z: &[c64]) -> Vec<f64> {
    z.iter().map(|v| v.re).chain(z.iter().map(|v| v.im)).collect()
}

fn mat(m: &vib_kernels::linalg::Mat) -> Vec<f64> {
    (0..m.rows).flat_map(|i| (0..m.cols).map(move |j| m.at(i, j))).collect()
}

fn sorted_poles(lam: Vec<c64>) -> Vec<f64> {
    let mut up: Vec<c64> = lam.into_iter().filter(|l| l.im >= 0.0).collect();
    up.sort_by(|p, q| p.norm().total_cmp(&q.norm()).then(p.re.total_cmp(&q.re)));
    joint(&up)
}

fn system(v: &Value) -> ChainSystem {
    let m = flat(&v[0]);
    let n = m.len();
    ChainSystem::new(m, flat(&v[1]), flat(&v[2]), vec![0.0; n], 1.0).unwrap()
}

fn controller(v: &Value) -> Controller {
    Controller {
        sensor: v[0].as_u64().unwrap() as usize,
        actuator: v[1].as_u64().unwrap() as usize,
        gain: number(&v[2]),
        lag: number(&v[3]),
        law: Law::from_text(v[4].as_str().unwrap()).unwrap(),
    }
}

#[test]
fn each_loop_is_the_pythons() {
    let fx = fixture("active_control.json");
    let f = flat(&fx["f"]);
    let gains = flat(&fx["gains"]);
    for (sname, want) in fx["systems"].as_object().unwrap() {
        let s = system(&want["system"]);
        for (lname, case) in want["loops"].as_object().unwrap() {
            let what = format!("{sname} {lname}");
            let ctrl = controller(&case["controller"]);
            let tmd = case["ratio"]
                .as_f64()
                .map(|r| ac::tmd_for(&s, ctrl.actuator, r).unwrap());
            let lp = ac::control_loop(&s, Some(&ctrl), tmd.as_ref());
            close(&format!("{what}: A"), &mat(&lp.a), &flat(&case["A"]), 1e-10);
            close(&format!("{what}: B"), &mat(&lp.b), &flat(&case["B"]), 1e-10);
            close(&format!("{what}: b"), &lp.bu, &flat(&case["b"]), 1e-10);
            close(&format!("{what}: k"), &lp.k, &flat(&case["k"]), 1e-10);
            close(&format!("{what}: Cx"), &mat(&lp.cx), &flat(&case["Cx"]), 1e-10);
            let (a, b, cx) = ac::closed_loop(&s, Some(&ctrl), tmd.as_ref());
            close(
                &format!("{what}: poles"),
                &sorted_poles(ac::eigvals(&a)),
                &flat(&case["poles"]),
                1e-8,
            );
            let osc: Vec<f64> = ac::oscillating_poles(&a)
                .iter()
                .flat_map(|p| [p.freq_hz, p.zeta])
                .collect();
            close(&format!("{what}: oscillating"), &osc, &flat(&case["oscillating"]), 1e-8);
            let mr = number(&case["max_real"]);
            assert!(
                (ac::max_real(&a) - mr).abs() <= 1e-8 * mr.abs().max(1.0),
                "{what}: max real"
            );
            close(
                &format!("{what}: frf"),
                &joint(&ac::frf(&a, &b, &cx, 0, 3, &f)),
                &flat(&case["frf"]),
                1e-8,
            );
        }
        for (g, roots) in want["locus"].as_object().unwrap() {
            let (r, _) = ac::root_locus(&s, &Controller::default(), &[g.parse().unwrap()]);
            close(&format!("{sname} locus {g}"), &sorted_poles(r), &flat(roots), 1e-8);
        }
        let spill = Controller {
            sensor: 0,
            actuator: 3,
            ..Controller::default()
        };
        for (name, ctrl) in [("collocated", Controller::default()), ("spillover", spill)] {
            close(
                &format!("{sname} estimate {name}"),
                &ac::modal_damping_estimate(&s, &ctrl).unwrap(),
                &flat(&want["estimate"][name]),
                1e-9,
            );
            let tracked: Vec<f64> = ac::tracked_damping(&s, &ctrl, &gains).concat();
            close(
                &format!("{sname} tracked {name}"),
                &tracked,
                &flat(&want["tracked"][name]),
                1e-8,
            );
        }
        let mut best = Vec::new();
        for sensor in [3, 0] {
            for mode in [0, 1] {
                let c = Controller {
                    sensor,
                    actuator: 3,
                    ..Controller::default()
                };
                let (g, z) = ac::best_gain(&s, &c, mode, None).unwrap();
                best.extend([g, z]);
            }
        }
        close(&format!("{sname} best"), &best, &flat(&want["best"]), 1e-8);
        let tmd: Vec<f64> = [3, 0]
            .iter()
            .flat_map(|m| {
                let t = ac::tmd_for(&s, *m, 0.05).unwrap();
                [t.mass as f64, t.m, t.k, t.c]
            })
            .collect();
        close(&format!("{sname} tmd"), &tmd, &flat(&want["tmd"]), 1e-9);
    }
    let r = flat(&fx["skyhook"]["r"]);
    let (p, s, b) = ac::skyhook(&r, 0.1, 0.4);
    // r read back at ten figures: near the resonance that moves the curves by ~1e-9
    close("skyhook", &[p, s, b].concat(), &flat(&fx["skyhook"]["curves"]), 1e-8);
}

fn check(live: &LiveControl, want: &Value) {
    let what = want["action"].as_str().unwrap();
    close(
        &format!("{what}: t"),
        &[live.t, live.h, live.changed_at],
        &[number(&want["t"]), number(&want["h"]), number(&want["changed_at"])],
        1e-9,
    );
    close(&format!("{what}: edits"), &live.edits, &flat(&want["edits"]), 1e-9);
    close(&format!("{what}: z"), &live.z, &flat(&want["z"]), RTOL);
    let force = number(&want["force"]);
    assert!(
        (live.force() - force).abs() <= RTOL * force.abs().max(1e-3),
        "{what}: force {}, {force}",
        live.force()
    );
    assert_eq!(
        live.saturated(),
        want["saturated"].as_bool().unwrap(),
        "{what}: saturated"
    );
    assert_eq!(live.stable(), want["stable"].as_bool().unwrap(), "{what}: stable");
    assert_eq!(
        live.record.len() as u64,
        want["records"].as_u64().unwrap(),
        "{what}: records"
    );
    let len = live.record.len();
    let tail: Vec<f64> = (len.saturating_sub(3)..len)
        .flat_map(|i| live.record.row(i).to_vec())
        .collect();
    close(
        &format!("{what}: record tail"),
        &tail,
        &flat(&want["record_tail"]),
        RTOL,
    );
    assert_eq!(
        lc::ring_ready(live).unwrap(),
        want["ready"].as_bool().unwrap(),
        "{what}: ready"
    );
    match (lc::damping_point(live), &want["point"]) {
        (None, Value::Null) => {}
        (Some(p), w) if !w.is_null() => {
            assert!((p.gain - number(&w[0])).abs() < 1e-12, "{what}: gain");
            close(&format!("{what}: point's f"), &p.freq_hz, &flat(&w[1]), 1e-6);
            // ζ to the frequencies' scale: a nearly undamped ring's is round-off
            let z = flat(&w[2]);
            assert_eq!(p.zeta.len(), z.len(), "{what}: point's ζ");
            for (g, w) in p.zeta.iter().zip(&z) {
                assert!((g - w).abs() < 1e-6, "{what}: point's ζ {g}, the Python's {w}");
            }
        }
        (got, w) => panic!("{what}: point {got:?}, the Python's {w}"),
    }
    let ctrl = live.control.on.then(|| live.control.controller());
    for o in [3usize, 0] {
        let w = &want["response"][o.to_string()];
        match lc::response_measurement(live, o) {
            None => assert!(w.is_null(), "{what}: response {o}"),
            Some(m) => {
                let got = [m.freq_hz, m.response.re, m.response.im, f64::from(u8::from(m.steady))];
                close(&format!("{what}: response {o}"), &got, &flat(&w["measured"]), 1e-6);
                let exact = lc::steady_response(
                    &live.system,
                    ctrl.as_ref(),
                    live.tmd.as_ref(),
                    &live.disturbance,
                    o,
                    &[m.freq_hz],
                );
                close(&format!("{what}: exact {o}"), &joint(&exact), &flat(&w["exact"]), 1e-9);
            }
        }
    }
    let fb = lc::free_body(live, None);
    let names: Vec<&str> = fb.arrows.iter().chain([&fb.net]).map(|a| a.name.as_str()).collect();
    let values: Vec<f64> = fb.arrows.iter().chain([&fb.net]).map(|a| a.value).collect();
    let want_fb = want["free_body"].as_array().unwrap();
    let want_names: Vec<&str> = want_fb.iter().map(|a| a[0].as_str().unwrap()).collect();
    assert_eq!(names, want_names, "{what}: free body");
    let want_values: Vec<f64> = want_fb.iter().map(|a| number(&a[1])).collect();
    close(&format!("{what}: free body"), &values, &want_values, 1e-6);
}

#[test]
fn a_scripted_run_is_the_pythons() {
    let fx = fixture("live_control.json");
    let steps = fx["steps"].as_array().unwrap();
    let chain = ChainSystem::uniform(4, 1.0, 400.0, 2.0).unwrap();
    let mut live = LiveControl::new(
        &chain,
        Control {
            gain: 20.0,
            lag: 0.02,
            ..Control::default()
        },
        Disturbance::default(),
        None,
        lc::CAPACITY,
    )
    .unwrap();
    let ring = |live: &mut LiveControl| {
        live.tap(Some(3));
        while !lc::ring_ready(live).unwrap() {
            live.advance(0.25, lc::MAX_STEPS);
        }
    };
    let mut at = steps.iter();
    let mut next = |live: &LiveControl| check(live, at.next().unwrap());
    ring(&mut live);
    next(&live);
    live.set_control(Control {
        gain: 200.0,
        ..Control::default()
    });
    ring(&mut live);
    next(&live);
    live.set_control(Control {
        sensor: 0,
        actuator: 3,
        gain: 20.0,
        limit: 2.0,
        ..Control::default()
    });
    live.tap(Some(3));
    live.advance(6.0, lc::MAX_STEPS);
    next(&live);
    live.set_control(Control {
        gain: 20.0,
        limit: 0.05,
        ..Control::default()
    });
    live.advance(4.0, lc::MAX_STEPS);
    live.tap(Some(3));
    live.advance(0.5, lc::MAX_STEPS);
    next(&live);
    while !lc::ring_ready(&live).unwrap() {
        live.advance(0.25, lc::MAX_STEPS);
    }
    next(&live);
    live.set_control(Control {
        gain: 5.0,
        ..Control::default()
    });
    live.set_disturbance(Disturbance {
        kind: Kind::Sine,
        mass: 3,
        freq: 1.5,
        ..Disturbance::default()
    });
    live.advance(20.0, lc::MAX_STEPS);
    next(&live);
    let heavier = ChainSystem::new(
        vec![1.0, 1.0, 2.0, 1.0],
        chain.stiffness().to_vec(),
        chain.damping().to_vec(),
        vec![0.0; 4],
        1.0,
    )
    .unwrap();
    live.set_system(&heavier).unwrap();
    live.advance(1.0, lc::MAX_STEPS);
    next(&live);
    live.set_absorber(Some(0.05)).unwrap();
    live.advance(2.0, lc::MAX_STEPS);
    next(&live);
    live.set_disturbance(Disturbance {
        kind: Kind::Floor,
        freq: 1.0,
        ..Disturbance::default()
    });
    live.advance(10.0, lc::MAX_STEPS);
    next(&live);
    live.set_control(Control {
        gain: 5.0,
        lag: 0.01,
        on: false,
        ..Control::default()
    });
    live.advance(1.0, lc::MAX_STEPS);
    next(&live);
    live.reset().unwrap();
    live.advance(0.5, lc::MAX_STEPS);
    next(&live);
}

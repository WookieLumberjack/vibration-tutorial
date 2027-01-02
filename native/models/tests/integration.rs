//! Numerical integration's core and live run against the Python's numbers (`tests/golden/integration.json`;
//! `tests/golden.py` says what it holds): each model's matrices, first-order form and frequencies, the closed form
//! and `exact`, every scheme simulated free and driven at a fine and a coarse step, the amplification matrices,
//! `spectral`, its curves and the stable limits; and live runs scripted through Δt changed, live changes, schemes
//! swapped, α, the drive, a pluck, a reset and a run blowing up.

use crate::helpers::{flat_nan, golden, number};
use serde_json::Value;
use vib_kernels::linalg::Mat;
use vib_models::integration::{self as ci, Load, Model, SCHEMES, Scheme};
use vib_models::live_integration::{Drive, LiveIntegration, period};

const RTOL: f64 = 1e-6;
const FLOOR: f64 = 1e-12; // round-off: two numbers this close are the same

/// Each number to RTOL of the largest finite one in its array, or to `floor` if that's looser.
fn close_to(found: &[f64], want: &[f64], floor: f64, what: &str) {
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    let scale = want
        .iter()
        .filter(|w| w.is_finite())
        .fold(0.0f64, |m, w| m.max(w.abs()));
    let tol = (RTOL * scale).max(floor);
    for (i, (f, w)) in found.iter().zip(want).enumerate() {
        let same = if w.is_finite() {
            (f - w).abs() <= tol
        } else {
            w.is_nan() && f.is_nan() || f == w
        };
        assert!(same, "{what}[{i}]: {f} against {w} (of {scale})");
    }
}

fn close(found: &[f64], want: &Value, what: &str) {
    close_to(found, &flat_nan(want), 0.0, what);
}

fn model(v: &Value) -> Model {
    let f = |k: &str| number(&v[k]);
    Model {
        mass: f("mass"),
        stiffness: f("stiffness"),
        damping: f("damping"),
        stiff_hz: f("stiff_hz"),
    }
}

fn mat(m: &Mat, want: &Value, what: &str) {
    close(&m.data, want, what);
}

#[test]
fn the_models_match_the_python() {
    let fx = golden("integration.json");
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        if !name.starts_with("model: ") {
            continue;
        }
        seen += 1;
        let (inp, out) = (&case["inputs"], &case["outputs"]);
        let m = model(&inp["model"]);
        let w = |k: &str| format!("{name}: {k}");
        let (mm, c, k) = m.matrices();
        mat(&mm, &out["M"], &w("M"));
        mat(&c, &out["C"], &w("C"));
        mat(&k, &out["K"], &w("K"));
        let (a, b) = m.state_space();
        mat(&a, &out["A"], &w("A"));
        mat(&b, &out["B"], &w("B"));
        close(&m.frequencies_hz(), &out["frequencies_hz"], &w("frequencies"));
        close(&[period(&m)], &out["period"], &w("period"));
        let (z0, taus) = (flat_nan(&inp["z0"]), flat_nan(&inp["taus"]));
        let cf: Vec<f64> = ci::closed_form(&m, &z0, 2.0, 3.5, 0.7, &taus).concat();
        close(&cf, &out["closed_form"], &w("closed form"));
        let cf: Vec<f64> = ci::closed_form(&m, &z0, 0.0, 3.5, 0.0, &taus).concat();
        close(&cf, &out["closed_form_free"], &w("closed form, free"));
        let load = Load {
            x0: 0.01,
            force: 1.5,
            freq_hz: 2.5,
        };
        close(&ci::exact(&m, &load, &taus), &out["exact"], &w("exact"));
        let t = period(&m);
        for scheme in SCHEMES {
            for (label, h, steps) in [("fine", t / 40.0, 120), ("coarse", t / 2.5, 40)] {
                for (load_name, load) in [
                    ("free", Load::default()),
                    (
                        "driven",
                        Load {
                            x0: 0.0,
                            force: 2.0,
                            freq_hz: 1.3,
                        },
                    ),
                ] {
                    let key = format!("{} {label} {load_name}", scheme.key());
                    let x = ci::simulate(scheme, &m, &load, h, steps, -0.1, 1e3);
                    close(&x, &out["simulate"][&key], &w(&key));
                }
            }
        }
    }
    assert_eq!(seen, 4);
}

#[test]
fn the_spectral_properties_match_the_python() {
    let fx = golden("integration.json");
    let case = &fx["cases"]["spectral"];
    let omegas = flat_nan(&case["inputs"]["omegas"]);
    let mut seen = 0;
    for (key, out) in case["outputs"].as_object().unwrap() {
        seen += 1;
        let mut parts = key.split(' ');
        let scheme = Scheme::from_key(parts.next().unwrap()).unwrap();
        let zeta: f64 = parts.next().unwrap().trim_start_matches("zeta=").parse().unwrap();
        let alpha: f64 = parts.next().unwrap().trim_start_matches("alpha=").parse().unwrap();
        for (i, &o) in omegas.iter().enumerate() {
            let w = format!("{key} Ω={o}");
            mat(
                &ci::amplification(scheme, o, zeta, alpha),
                &out["amplification"][i],
                &format!("{w}: map"),
            );
            let s = ci::spectral(scheme, o, zeta, alpha);
            let want = &out["spectral"][i];
            close_to(&[s.radius], &[number(&want["radius"])], FLOOR, &format!("{w}: ρ"));
            close_to(
                &[s.period_error],
                &[number(&want["period_error"])],
                FLOOR,
                &format!("{w}: period"),
            );
            close_to(
                &[s.damping],
                &[number(&want["damping"])],
                FLOOR,
                &format!("{w}: damping"),
            );
        }
        let grid: Vec<f64> = (0..25).map(|i| 0.01 * (3000f64).powf(i as f64 / 24.0)).collect();
        let curves = ci::spectral_curves(scheme, &grid, zeta, alpha);
        for (c, (curve, what)) in curves.iter().zip(["ρ", "period", "damping"]).enumerate() {
            close_to(
                curve,
                &flat_nan(&out["curves"][c]),
                FLOOR,
                &format!("{key}: {what} curve"),
            );
        }
        close(
            &[ci::stable_limit(scheme, zeta, alpha)],
            &out["stable_limit"],
            &format!("{key}: stable limit"),
        );
        let (a, g, b) = ci::newmark_parameters(scheme, alpha);
        close(&[a, g, b], &out["newmark"], &format!("{key}: Newmark's parameters"));
    }
    assert_eq!(seen, 16);
    for (key, want) in fx["cases"]["stable limits"]["outputs"].as_object().unwrap() {
        let scheme = Scheme::from_key(key).unwrap();
        close(&[scheme.stable_limit()], want, &format!("STABLE_LIMIT {key}"));
    }
}

fn scheme(v: &Value) -> Scheme {
    Scheme::from_key(v.as_str().unwrap()).unwrap()
}

#[test]
fn the_live_runs_match_the_python() {
    let fx = golden("integration.json");
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        if !name.starts_with("live: ") {
            continue;
        }
        seen += 1;
        let (inp, out) = (&case["inputs"], &case["outputs"]);
        let h = match &inp["h"] {
            Value::Null => None,
            v => Some(number(v)),
        };
        let mut live = LiveIntegration::new(
            model(&inp["model"]),
            h,
            [Scheme::Central, Scheme::Average],
            -0.1,
            Drive::default(),
            0.01,
            200_000,
        );
        for step in inp["script"].as_array().unwrap() {
            if let Some(frames) = step.as_u64() {
                for _ in 0..frames {
                    live.advance(1.0 / 60.0);
                }
                continue;
            }
            let s = step.as_array().unwrap();
            match s[0].as_str().unwrap() {
                "step" => live.set_step(number(&s[1])),
                "model" => live.set_model(model(&s[1])),
                "schemes" => live.set_schemes([scheme(&s[1]), scheme(&s[2])]),
                "alpha" => live.set_alpha(number(&s[1])),
                "drive" => live.set_drive(Drive {
                    force: number(&s[1]),
                    freq_hz: number(&s[2]),
                }),
                "hold" => live.hold(number(&s[1])),
                "let_go" => live.let_go(),
                "reset" => live.reset(),
                other => panic!("{name}: no step {other}"),
            }
        }
        let w = |k: &str| format!("{name}: {k}");
        let rec = &out["record"];
        let every = rec["every"].as_u64().unwrap() as usize;
        let ts: Vec<f64> = live.record.t.iter().copied().step_by(every).collect();
        close(&ts, &rec["t"], &w("record t"));
        let rows: Vec<f64> = live.record.rows.iter().step_by(every).flatten().copied().collect();
        close_to(&rows, &flat_nan(&rec["columns"]), FLOOR, &w("record"));
        for (i, want) in out["steps"].as_array().unwrap().iter().enumerate() {
            let b = &live.steps[i];
            let wi = |k: &str| format!("{name}: slot {i} {k}");
            assert_eq!(b.len() as u64, want["size"].as_u64().unwrap(), "{}", wi("size"));
            assert_eq!(
                (b.len() - live.since_change(i)) as u64,
                want["since_change"].as_u64().unwrap(),
                "{}",
                wi("since its change")
            );
            let ts: Vec<f64> = b.t.iter().copied().step_by(every).collect();
            close(&ts, &want["t"], &wi("t"));
            let wanted = want["columns"].as_array().unwrap();
            for c in 0..3 {
                let found: Vec<f64> = b.rows.iter().step_by(every).map(|r| r[c]).collect();
                let col: Vec<f64> = wanted.iter().map(|r| number(&r[c])).collect();
                close_to(&found, &col, FLOOR, &wi(&format!("column {c}")));
            }
            match (&live.runs[i], &want["x"]) {
                (None, Value::Null) => {}
                (Some(run), x) => {
                    close_to(run.x(), &flat_nan(x), FLOOR, &wi("x"));
                    close_to(&run.v(), &flat_nan(&want["v"]), FLOOR, &wi("v"));
                }
                (None, x) => panic!("{}: blown up, the Python's at {x}", wi("run")),
            }
        }
        let books = &out["books"];
        close(
            &[live.t, live.h, live.swing],
            &Value::Array(vec![books["t"].clone(), books["h"].clone(), books["swing"].clone()]),
            &w("t, h, swing"),
        );
        close_to(
            &live.true_state(live.t),
            &flat_nan(&books["true_state"]),
            FLOOR,
            &w("true state"),
        );
        close_to(&[live.x()], &[number(&books["x"])], FLOOR, &w("x"));
        assert_eq!(live.held.is_none(), books["held"].is_null(), "{}", w("held"));
        close(&live.edits, &books["edits"], &w("edits"));
        close(&live.changed_at, &books["changed_at"], &w("changed at"));
        let blew: Vec<f64> = live.blew_at.iter().map(|b| b.unwrap_or(f64::NAN)).collect();
        close(&blew, &books["blew_at"], &w("blew at"));
        assert_eq!(
            live.record.len() as u64,
            books["size"].as_u64().unwrap(),
            "{}",
            w("samples")
        );
    }
    assert_eq!(seen, 6);
}

/// The stiff-explicit problem's numbers (#1073 PRB-3): the stiff mode at 500 steps per slow period has ωΔt = 4.3,
/// still past central difference's 2; staying stable needs π f_fast / f_slow, over 1000 steps a period.
#[test]
fn the_stiff_mode_at_500_steps_a_period_is_still_past_central_differences_limit() {
    let f = Model {
        stiff_hz: 1000.0,
        ..Model::default()
    }
    .frequencies_hz();
    let (slow, fast) = (f[0], f[f.len() - 1]);
    let w_dt = std::f64::consts::TAU * fast / (slow * 500.0);
    assert_eq!(format!("{w_dt:.1}"), "4.3");
    assert!(std::f64::consts::PI * fast / slow > 1000.0);
    assert_eq!(
        (format!("{slow:.2}"), format!("{fast:.0}")),
        ("3.03".into(), "1049".into())
    );
}

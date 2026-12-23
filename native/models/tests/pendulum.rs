//! Pendulums' pendulum and live pendulum against the Python's numbers (`tests/golden/pendulum.json`;
//! `tests/golden.py` says what it holds): each pendulum's properties, periods, moments, orbits and tilted rest; RK4
//! runs; and live runs scripted through plucks, live changes, a grab mid-swing and a reset.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::live_pendulum::{LivePendulum, energy_view, ghost_angle};
use vib_models::pendulum::{
    Kind, Pendulum, conjugate_pivot, duffing_period, orbit, period, phase_curve, rk4, step_size,
};

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "pendulum.json",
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

/// Each number to RTOL of the largest finite one in its array; NaN against NaN, ∞ against ∞.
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

fn one(found: f64, want: &Value, what: &str) {
    close(&[found], &[number(want)], what);
}

pub fn pendulum(v: &Value) -> Pendulum {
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

#[test]
fn each_pendulum_is_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if name.contains(": ") {
            continue;
        }
        seen += 1;
        let p = pendulum(&case["inputs"]["pendulum"]);
        let grid = flat(&case["inputs"]["grid"]);
        let energies = flat(&case["inputs"]["energies"]);
        let out = &case["outputs"];
        let w = |k: &str| format!("{name}: {k}");
        for (k, v) in [
            ("inertia", p.inertia()),
            ("arm", p.arm()),
            ("weight_moment", p.weight_moment()),
            ("torsion", p.torsion()),
            ("stiffness", p.stiffness()),
            ("cubic", p.cubic()),
            ("omega0", p.omega0()),
            ("natural_hz", p.natural_hz()),
            ("period0", p.period0()),
            ("damping", p.damping()),
            ("equivalent_length", p.equivalent_length()),
            ("leaning", p.leaning()),
            ("step_size", step_size(&p)),
        ] {
            one(v, &out[k], &w(k));
        }
        assert_eq!(p.stable(), out["stable"].as_bool().unwrap(), "{name}: stable");
        let amplitudes = [0.0, 0.05, 0.3, 1.0, 1.5, 2.2, 2.8, 3.1];
        let periods: Vec<f64> = amplitudes
            .iter()
            .map(|a| if p.stable() { period(&p, *a) } else { f64::NAN })
            .collect();
        close(&periods, &flat(&out["period"]), &w("period"));
        let duffing: Vec<f64> = amplitudes
            .iter()
            .map(|a| if p.stable() { duffing_period(&p, *a) } else { f64::NAN })
            .collect();
        close(&duffing, &flat(&out["duffing_period"]), &w("duffing_period"));
        let moment: Vec<f64> = grid.iter().map(|t| p.moment(*t)).collect();
        close(&moment, &flat(&out["moment"]), &w("moment"));
        let potential: Vec<f64> = grid.iter().map(|t| p.potential(*t)).collect();
        close(&potential, &flat(&out["potential"]), &w("potential"));
        for (i, e) in energies.iter().enumerate() {
            close(
                &phase_curve(&p, *e, &grid),
                &flat(&out["phase_curve"][i]),
                &w("phase_curve"),
            );
            let (x, y) = orbit(&p, *e, &grid);
            close(&x, &flat(&out["orbit"][i]["theta"]), &w("orbit θ"));
            close(&y, &flat(&out["orbit"][i]["omega"]), &w("orbit θ'"));
        }
        if p.kind == Kind::Rod {
            one(
                conjugate_pivot(p.length, p.pivot),
                &out["conjugate_pivot"],
                &w("conjugate_pivot"),
            );
        }
    }
    assert_eq!(seen, 9);
}

#[test]
fn rk4_runs_are_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if !name.starts_with("rk4: ") {
            continue;
        }
        seen += 1;
        let i = &case["inputs"];
        let p = pendulum(&i["pendulum"]);
        let s = flat(&i["state"]);
        let rows = rk4(
            &p,
            [s[0], s[1], s[2], s[3]],
            number(&i["h"]),
            i["n"].as_u64().unwrap() as usize,
        );
        let kept: Vec<f64> = rows.iter().step_by(10).flatten().copied().collect();
        let want = flat(&case["outputs"]["rows"]);
        // compared column by column, each on its own scale
        for c in 0..5 {
            let f: Vec<f64> = kept.iter().skip(c).step_by(5).copied().collect();
            let w: Vec<f64> = want.iter().skip(c).step_by(5).copied().collect();
            close(&f, &w, &format!("{name}: column {c}"));
        }
    }
    assert_eq!(seen, 4);
}

#[test]
fn live_runs_are_the_pythons() {
    let f = fixture();
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if !name.starts_with("live: ") {
            continue;
        }
        seen += 1;
        let i = &case["inputs"];
        let mut live = LivePendulum::new(pendulum(&i["pendulum"]), 200_000);
        for step in i["script"].as_array().unwrap() {
            if let Some(n) = step.as_u64() {
                for _ in 0..n {
                    live.advance(1.0 / 60.0);
                }
                continue;
            }
            match step[0].as_str().unwrap() {
                "hold" => live.hold(number(&step[1])),
                "let_go" => live.let_go(),
                "set" => live.set_pendulum(pendulum(&step[1])),
                "reset" => live.reset(),
                s => panic!("no step {s}"),
            }
        }
        let out = &case["outputs"];
        let rec = &out["record"];
        let every = rec["every"].as_u64().unwrap() as usize;
        let t: Vec<f64> = live.record.t.iter().step_by(every).copied().collect();
        close(&t, &flat(&rec["t"]), &format!("{name}: t"));
        let want: Vec<Vec<f64>> = rec["columns"].as_array().unwrap().iter().map(flat).collect();
        for c in 0..vib_models::live_pendulum::N_COLUMNS {
            let found: Vec<f64> = live.record.rows.iter().step_by(every).map(|r| r[c]).collect();
            let w: Vec<f64> = want.iter().map(|r| r[c]).collect();
            close(&found, &w, &format!("{name}: column {c}"));
        }
        let b = &out["books"];
        let w = |k: &str| format!("{name}: {k}");
        for (k, v) in [
            ("t", live.t),
            ("theta", live.theta),
            ("omega", live.omega),
            ("ghost", live.ghost),
            ("ghost_omega", live.ghost_omega),
            ("changed_at", live.changed_at),
            ("dissipated", live.dissipated),
            ("released", live.released),
            ("changes", live.changes),
            ("stored", live.stored()),
            ("acceleration", live.acceleration()),
        ] {
            one(v, &b[k], &w(k));
        }
        assert_eq!(live.held.is_none(), b["held"].is_null(), "{name}: held");
        close(&live.edits, &flat(&b["edits"]), &w("edits"));
        match (ghost_angle(live.ghost), &out["ghost_angle"]) {
            (None, Value::Null) => {}
            (Some(g), v) => one(g, v, &w("ghost_angle")),
            (None, v) => panic!("{name}: no ghost, the Python's {v}"),
        }
        let (t, rows): (Vec<f64>, Vec<_>) = (
            live.record.t.iter().copied().collect(),
            live.record.rows.iter().copied().collect(),
        );
        let view = energy_view(&t, &rows);
        match (&view, &out["energy"]) {
            (None, Value::Null) => {}
            (Some(v), e) => {
                for (r, want) in v.rows.iter().zip(e["rows"].as_array().unwrap()) {
                    assert_eq!(r.name, want["name"].as_str().unwrap());
                    assert_eq!(r.role, want["role"].as_str().unwrap());
                    one(r.value, &want["value"], &w(&r.name));
                }
                // the text to its residual, which is round-off
                let cut = |s: &str| s.split(" It closes").next().unwrap().to_string();
                assert_eq!(cut(&v.text), cut(e["text"].as_str().unwrap()), "{name}: text");
                assert!(v.residual.abs() < 1e-6, "{name}: the books close");
            }
            (None, e) => panic!("{name}: no energy view, the Python's {e}"),
        }
    }
    assert_eq!(seen, 5);
}

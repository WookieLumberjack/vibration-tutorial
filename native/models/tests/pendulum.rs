//! Pendulums' pendulum and live pendulum against the Python's numbers (`tests/golden/pendulum.json`;
//! `tests/golden.py` says what it holds): each pendulum's properties, periods, moments, orbits and tilted rest; RK4
//! runs; and live runs scripted through plucks, live changes, a grab mid-swing and a reset.

use crate::helpers::{close, flat_nan, golden, number};
use serde_json::Value;
use vib_models::live_pendulum::{LivePendulum, energy_view, ghost_angle};
use vib_models::pendulum::{
    Kind, Pendulum, conjugate_pivot, duffing_period, orbit, period, phase_curve, rk4, step_size,
};

const RTOL: f64 = 1e-6;

fn one(found: f64, want: &Value, what: &str) {
    close(what, &[found], &[number(want)], RTOL);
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
    let f = golden("pendulum.json");
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if name.contains(": ") {
            continue;
        }
        seen += 1;
        let p = pendulum(&case["inputs"]["pendulum"]);
        let grid = flat_nan(&case["inputs"]["grid"]);
        let energies = flat_nan(&case["inputs"]["energies"]);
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
        close(&w("period"), &periods, &flat_nan(&out["period"]), RTOL);
        let duffing: Vec<f64> = amplitudes
            .iter()
            .map(|a| if p.stable() { duffing_period(&p, *a) } else { f64::NAN })
            .collect();
        close(&w("duffing_period"), &duffing, &flat_nan(&out["duffing_period"]), RTOL);
        let moment: Vec<f64> = grid.iter().map(|t| p.moment(*t)).collect();
        close(&w("moment"), &moment, &flat_nan(&out["moment"]), RTOL);
        let potential: Vec<f64> = grid.iter().map(|t| p.potential(*t)).collect();
        close(&w("potential"), &potential, &flat_nan(&out["potential"]), RTOL);
        for (i, e) in energies.iter().enumerate() {
            close(
                &w("phase_curve"),
                &phase_curve(&p, *e, &grid),
                &flat_nan(&out["phase_curve"][i]),
                RTOL,
            );
            let (x, y) = orbit(&p, *e, &grid);
            close(&w("orbit θ"), &x, &flat_nan(&out["orbit"][i]["theta"]), RTOL);
            close(&w("orbit θ'"), &y, &flat_nan(&out["orbit"][i]["omega"]), RTOL);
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
    let f = golden("pendulum.json");
    let mut seen = 0;
    for (name, case) in f["cases"].as_object().unwrap() {
        if !name.starts_with("rk4: ") {
            continue;
        }
        seen += 1;
        let i = &case["inputs"];
        let p = pendulum(&i["pendulum"]);
        let s = flat_nan(&i["state"]);
        let rows = rk4(
            &p,
            [s[0], s[1], s[2], s[3]],
            number(&i["h"]),
            i["n"].as_u64().unwrap() as usize,
        );
        let kept: Vec<f64> = rows.iter().step_by(10).flatten().copied().collect();
        let want = flat_nan(&case["outputs"]["rows"]);
        // compared column by column, each on its own scale
        for c in 0..5 {
            let f: Vec<f64> = kept.iter().skip(c).step_by(5).copied().collect();
            let w: Vec<f64> = want.iter().skip(c).step_by(5).copied().collect();
            close(&format!("{name}: column {c}"), &f, &w, RTOL);
        }
    }
    assert_eq!(seen, 4);
}

#[test]
fn live_runs_are_the_pythons() {
    let f = golden("pendulum.json");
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
        close(&format!("{name}: t"), &t, &flat_nan(&rec["t"]), RTOL);
        let want: Vec<Vec<f64>> = rec["columns"].as_array().unwrap().iter().map(flat_nan).collect();
        for c in 0..vib_models::live_pendulum::N_COLUMNS {
            let found: Vec<f64> = live.record.rows.iter().step_by(every).map(|r| r[c]).collect();
            let w: Vec<f64> = want.iter().map(|r| r[c]).collect();
            close(&format!("{name}: column {c}"), &found, &w, RTOL);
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
        close(&w("edits"), &live.edits, &flat_nan(&b["edits"]), RTOL);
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

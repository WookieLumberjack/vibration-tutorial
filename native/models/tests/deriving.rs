//! Deriving the equations' core and live models against the Python's numbers (`tests/golden/deriving.json`;
//! `tests/golden.py` says what it holds): the disc on the block's matrices in both coordinates, modes,
//! accelerations, contact, pull and exact steps through stick and slip; the double pendulum's positions, energies,
//! matrices, free-body rows, damping and modes in both angles, accelerations, RK4 steps, momenta and speeds; and
//! both live models scripted through plucks, live changes, holds and resets.

use crate::helpers::{close, flat_nan, golden, number};
use serde_json::Value;
use vib_models::disc_block::{self as db, COORDINATES, DiscBlock, Shape, Steps};
use vib_models::double_pendulum::{self as dp, ANGLES, DoublePendulum};
use vib_models::live_disc_block::{self as ldb, LiveDiscBlock};
use vib_models::live_double_pendulum::{self as ldp, LiveDoublePendulum};
use vib_models::live_run::EnergyView;

const RTOL: f64 = 1e-6;

fn one(found: f64, want: &Value, what: &str) {
    close(what, &[found], &[number(want)], RTOL);
}

fn m2(m: [[f64; 2]; 2]) -> Vec<f64> {
    vec![m[0][0], m[0][1], m[1][0], m[1][1]]
}

pub fn disc_block(v: &Value) -> DiscBlock {
    let f = |k: &str| number(&v[k]);
    DiscBlock {
        block: f("block"),
        disc: f("disc"),
        radius: f("radius"),
        shape: Shape::from_name(v["shape"].as_str().unwrap()).unwrap(),
        k1: f("k1"),
        c1: f("c1"),
        k2: f("k2"),
        c2: f("c2"),
        friction: f("friction"),
        gravity: f("gravity"),
    }
}

pub fn double_pendulum(v: &Value) -> DoublePendulum {
    let f = |k: &str| number(&v[k]);
    DoublePendulum {
        upper: f("upper"),
        lower: f("lower"),
        upper_length: f("upper_length"),
        lower_length: f("lower_length"),
        gravity: f("gravity"),
        pivot_damping: f("pivot_damping"),
        elbow_damping: f("elbow_damping"),
    }
}

fn energy(view: Option<EnergyView>, want: &Value, name: &str) {
    match (&view, want) {
        (None, Value::Null) => {}
        (Some(v), e) => {
            for (r, want) in v.rows.iter().zip(e["rows"].as_array().unwrap()) {
                assert_eq!(r.name, want["name"].as_str().unwrap());
                assert_eq!(r.role, want["role"].as_str().unwrap());
                one(r.value, &want["value"], &format!("{name}: {}", r.name));
            }
            // the text to its residual, which is round-off
            let cut = |s: &str| s.split(" It closes").next().unwrap().to_string();
            assert_eq!(cut(&v.text), cut(e["text"].as_str().unwrap()), "{name}: text");
            assert!(v.residual.abs() < 1e-6, "{name}: the books close");
        }
        (None, e) => panic!("{name}: no energy view, the Python's {e}"),
    }
}

fn record<const N: usize>(t: &[f64], rows: &[[f64; N]], want: &Value, columns: &[&str], name: &str) {
    let every = want["every"].as_u64().unwrap() as usize;
    let ts: Vec<f64> = t.iter().copied().step_by(every).collect();
    close(&format!("{name}: record t"), &ts, &flat_nan(&want["t"]), RTOL);
    let wanted = want["columns"].as_array().unwrap();
    assert_eq!(wanted.len(), ts.len(), "{name}: rows");
    for (c, column) in columns.iter().enumerate() {
        let found: Vec<f64> = rows.iter().step_by(every).map(|r| r[c]).collect();
        let w: Vec<f64> = wanted.iter().map(|r| number(&r[c])).collect();
        close(&format!("{name}: record {column}"), &found, &w, RTOL);
    }
}

#[test]
fn the_disc_on_the_block_matches_the_python() {
    let fx = golden("deriving.json");
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        if !name.starts_with("disc: ") {
            continue;
        }
        seen += 1;
        let (inp, out) = (&case["inputs"], &case["outputs"]);
        let p = disc_block(&inp["system"]);
        let z = flat_nan(&inp["z"]);
        let w = |k: &str| format!("{name}: {k}");
        for (k, v) in [
            ("spin", p.spin()),
            ("inertia", p.inertia()),
            ("normal", p.normal()),
            ("sliding", p.sliding()),
        ] {
            one(v, &out[k], &w(k));
        }
        for c in COORDINATES {
            let (m, cc, k) = p.matrices(c);
            let want = &out[format!("matrices {}", c.name()).as_str()];
            close(&w("M"), &m2(m), &flat_nan(&want["M"]), RTOL);
            close(&w("C"), &m2(cc), &flat_nan(&want["C"]), RTOL);
            close(&w("K"), &m2(k), &flat_nan(&want["K"]), RTOL);
        }
        close(
            &w("energies"),
            &p.energies(z[0], z[1], z[2], z[3]),
            &flat_nan(&out["energies"]),
            RTOL,
        );
        close(
            &w("frequencies"),
            &p.frequencies(),
            &flat_nan(&out["frequencies"]),
            RTOL,
        );
        let (f, shapes) = p.modes();
        close(
            &w("mode frequencies"),
            &f,
            &flat_nan(&out["modes"]["frequencies"]),
            RTOL,
        );
        close(&w("mode shapes"), &m2(shapes), &flat_nan(&out["modes"]["shapes"]), RTOL);
        let (a, b) = p.separate_frequencies();
        close(&w("separate"), &[a, b], &flat_nan(&out["separate_frequencies"]), RTOL);
        let (a, b) = db::accelerations(&p, &z, -p.sliding(), false);
        close(&w("sliding"), &[a, b], &flat_nan(&out["accelerations sliding"]), RTOL);
        let (a, b) = db::accelerations(&p, &z, 0.0, true);
        close(&w("stuck"), &[a, b], &flat_nan(&out["accelerations stuck"]), RTOL);
        one(db::contact(&p, 1.5), &out["contact"], &w("contact"));
        one(db::pull(&p, &z), &out["pull"], &w("pull"));

        let mut steps = Steps::new(p, Some([0.02, -0.01, 0.0, 0.0]), 0.0);
        one(steps.step_size(), &out["step_size"], &w("step_size"));
        let want = &out["steps"];
        for (i, (duration, run)) in [0.3, 0.7, 1.0 / 60.0]
            .into_iter()
            .zip(want["runs"].as_array().unwrap())
            .enumerate()
        {
            let s = steps.advance(duration);
            let every = |v: &[f64]| v.iter().copied().step_by(10).collect::<Vec<f64>>();
            let zs: Vec<f64> = s.z.iter().step_by(10).flat_map(|z| *z).collect();
            close(&w(&format!("run {i} t")), &every(&s.t), &flat_nan(&run["t"]), RTOL);
            close(&w(&format!("run {i} z")), &zs, &flat_nan(&run["z"]), RTOL);
            close(
                &w(&format!("run {i} force")),
                &every(&s.force),
                &flat_nan(&run["force"]),
                RTOL,
            );
            close(
                &w(&format!("run {i} lost")),
                &every(&s.lost),
                &flat_nan(&run["lost"]),
                RTOL,
            );
            close(
                &w(&format!("run {i} heat")),
                &every(&s.heat),
                &flat_nan(&run["heat"]),
                RTOL,
            );
        }
        close(&w("z"), &steps.z, &flat_nan(&want["z"]), RTOL);
        one(steps.t, &want["t"], &w("t"));
        assert_eq!(steps.stuck, want["stuck"].as_bool().unwrap(), "{name}: stuck");
        one(steps.way, &want["way"], &w("way"));
        one(steps.dissipated, &want["dissipated"], &w("dissipated"));
        one(steps.heat, &want["heat"], &w("heat"));
    }
    assert_eq!(seen, 6);
}

#[test]
fn the_double_pendulum_matches_the_python() {
    let fx = golden("deriving.json");
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        if !name.starts_with("pendulum: ") {
            continue;
        }
        seen += 1;
        let (inp, out) = (&case["inputs"], &case["outputs"]);
        let p = double_pendulum(&inp["pendulum"]);
        let s = flat_nan(&inp["state"]);
        let w = |k: &str| format!("{name}: {k}");
        close(
            &w("positions"),
            &p.positions(s[0], s[1]),
            &flat_nan(&out["positions"]),
            RTOL,
        );
        let (k, v) = p.energies(s[0], s[1], s[2], s[3]);
        close(&w("energies"), &[k, v], &flat_nan(&out["energies"]), RTOL);
        let (a, b) = p.separate_frequencies();
        close(&w("separate"), &[a, b], &flat_nan(&out["separate_frequencies"]), RTOL);
        for a in ANGLES {
            let (m, n) = (dp::matrices(&p, a), dp::newton(&p, a));
            let key = |k: &str| format!("{k} {}", a.name());
            close(&w("M"), &m2(m.m), &flat_nan(&out[key("matrices").as_str()]["M"]), RTOL);
            close(&w("K"), &m2(m.k), &flat_nan(&out[key("matrices").as_str()]["K"]), RTOL);
            close(
                &w("newton M"),
                &m2(n.m),
                &flat_nan(&out[key("newton").as_str()]["M"]),
                RTOL,
            );
            close(
                &w("newton K"),
                &m2(n.k),
                &flat_nan(&out[key("newton").as_str()]["K"]),
                RTOL,
            );
            close(
                &w("damping"),
                &m2(dp::damping(&p, a)),
                &flat_nan(&out[key("damping").as_str()]),
                RTOL,
            );
            let modes = out[key("modes").as_str()].as_array().unwrap();
            for (md, want) in dp::modes(&p, a).iter().zip(modes) {
                one(md.frequency, &want["frequency"], &w("mode frequency"));
                close(&w("mode shape"), &md.shape, &flat_nan(&want["shape"]), RTOL);
                one(md.ratio, &want["ratio"], &w("mode ratio"));
            }
        }
        let (a, b) = dp::accelerations(&p, s[0], s[1], s[2], s[3]);
        close(&w("accelerations"), &[a, b], &flat_nan(&out["accelerations"]), RTOL);
        let h = dp::step_size(&p);
        one(h, &out["step_size"], &w("step_size"));
        let rows: Vec<f64> = dp::rk4(&p, [s[0], s[1], s[2], s[3]], h, 300)
            .iter()
            .step_by(10)
            .flat_map(|r| *r)
            .collect();
        close(&w("rk4"), &rows, &flat_nan(&out["rk4"]), RTOL);
        close(
            &w("linear_system"),
            &dp::linear_system(&p).data,
            &flat_nan(&out["linear_system"]),
            RTOL,
        );
        let m = dp::momenta(&p, s[0], s[1], s[2], s[3]);
        close(&w("momenta"), &m, &flat_nan(&out["momenta"]), RTOL);
        let (a, b) = dp::speeds(&p, s[0], s[1], [1.5 * m[0], 1.5 * m[1]]);
        close(&w("speeds"), &[a, b], &flat_nan(&out["speeds"]), RTOL);
    }
    assert_eq!(seen, 4);
}

#[test]
fn the_live_disc_on_the_block_matches_the_python() {
    let fx = golden("deriving.json");
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        if !name.starts_with("live disc: ") {
            continue;
        }
        seen += 1;
        let (inp, out) = (&case["inputs"], &case["outputs"]);
        let mut live = LiveDiscBlock::new(disc_block(&inp["system"]), ldb::CAPACITY);
        for step in inp["script"].as_array().unwrap() {
            if let Some(n) = step.as_u64() {
                for _ in 0..n {
                    live.advance(1.0 / 60.0);
                }
                continue;
            }
            match step[0].as_str().unwrap() {
                "set" => live.set_system(disc_block(&step[1])),
                "hold" => live.hold(number(&step[1]), number(&step[2])),
                "let_go" => live.let_go(),
                "reset" => live.reset(),
                other => panic!("{other}"),
            }
        }
        let (t, rows): (Vec<f64>, Vec<_>) = (
            live.record.t.iter().copied().collect(),
            live.record.rows.iter().copied().collect(),
        );
        record(&t, &rows, &out["record"], &ldb::COLUMNS, name);
        let b = &out["books"];
        let w = |k: &str| format!("{name}: {k}");
        one(live.t(), &b["t"], &w("t"));
        close(&w("z"), &live.z(), &flat_nan(&b["z"]), RTOL);
        assert_eq!(live.held.is_none(), b["held"].is_null(), "{name}: held");
        one(live.changed_at, &b["changed_at"], &w("changed_at"));
        close(&w("edits"), &live.edits, &flat_nan(&b["edits"]), RTOL);
        let books = &b["books"];
        for (k, v) in [
            ("released", live.books.released),
            ("spring_work", live.books.spring_work),
            ("capture_loss", live.books.capture_loss),
            ("carried_off", live.books.carried_off),
        ] {
            one(v, &books[k], &w(k));
        }
        assert_eq!(live.stuck(), b["stuck"].as_bool().unwrap(), "{name}: stuck");
        one(live.floor_force(), &b["floor_force"], &w("floor_force"));
        one(live.angle(), &b["angle"], &w("angle"));
        let (a, c) = live.accelerations();
        close(&w("accelerations"), &[a, c], &flat_nan(&b["accelerations"]), RTOL);
        one(live.contact(), &b["contact"], &w("contact"));
        one(live.stored(), &b["stored"], &w("stored"));
        energy(ldb::energy_view(&t, &rows), &out["energy"], name);
    }
    assert_eq!(seen, 4);
}

#[test]
fn the_live_double_pendulum_matches_the_python() {
    let fx = golden("deriving.json");
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        if !name.starts_with("live pendulum: ") {
            continue;
        }
        seen += 1;
        let (inp, out) = (&case["inputs"], &case["outputs"]);
        let mut live = LiveDoublePendulum::new(double_pendulum(&inp["pendulum"]), ldp::CAPACITY);
        for step in inp["script"].as_array().unwrap() {
            if let Some(n) = step.as_u64() {
                for _ in 0..n {
                    live.advance(1.0 / 60.0);
                }
                continue;
            }
            match step[0].as_str().unwrap() {
                "set" => live.set_pendulum(double_pendulum(&step[1])),
                "hold" => live.hold(number(&step[1]), number(&step[2])),
                "let_go" => live.let_go(),
                "reset" => live.reset(),
                other => panic!("{other}"),
            }
        }
        let (t, rows): (Vec<f64>, Vec<_>) = (
            live.record.t.iter().copied().collect(),
            live.record.rows.iter().copied().collect(),
        );
        record(&t, &rows, &out["record"], &ldp::COLUMNS, name);
        let b = &out["books"];
        let w = |k: &str| format!("{name}: {k}");
        for (k, v) in [
            ("t", live.t),
            ("changed_at", live.changed_at),
            ("dissipated", live.dissipated),
            ("released", live.released),
            ("changes", live.changes),
            ("stored", live.stored()),
            ("apart", live.apart()),
        ] {
            one(v, &b[k], &w(k));
        }
        for (k, v) in [("z", live.z), ("ghost", live.ghost), ("twin", live.twin)] {
            close(&w(k), &v, &flat_nan(&b[k]), RTOL);
        }
        assert_eq!(live.held.is_none(), b["held"].is_null(), "{name}: held");
        close(&w("edits"), &live.edits, &flat_nan(&b["edits"]), RTOL);
        energy(ldp::energy_view(&t, &rows), &out["energy"], name);
    }
    assert_eq!(seen, 4);
}

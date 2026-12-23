//! Deriving the equations' core and live models against the Python's numbers (`tests/golden/deriving.json`;
//! `tests/golden.py` says what it holds): the disc on the block's matrices in both coordinates, modes,
//! accelerations, contact, pull and exact steps through stick and slip; the double pendulum's positions, energies,
//! matrices, free-body rows, damping and modes in both angles, accelerations, RK4 steps, momenta and speeds; and
//! both live models scripted through plucks, live changes, holds and resets.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::disc_block::{self as db, COORDINATES, DiscBlock, Shape, Steps};
use vib_models::double_pendulum::{self as dp, ANGLES, DoublePendulum};
use vib_models::live_disc_block::{self as ldb, LiveDiscBlock};
use vib_models::live_double_pendulum::{self as ldp, LiveDoublePendulum};
use vib_models::live_run::EnergyView;

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "deriving.json",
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
        Value::Bool(b) => f64::from(u8::from(*b)),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

/// Each number to RTOL of the largest finite one in its array.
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
    close(&ts, &flat(&want["t"]), &format!("{name}: record t"));
    let wanted = want["columns"].as_array().unwrap();
    assert_eq!(wanted.len(), ts.len(), "{name}: rows");
    for (c, column) in columns.iter().enumerate() {
        let found: Vec<f64> = rows.iter().step_by(every).map(|r| r[c]).collect();
        let w: Vec<f64> = wanted.iter().map(|r| number(&r[c])).collect();
        close(&found, &w, &format!("{name}: record {column}"));
    }
}

#[test]
fn the_disc_on_the_block_matches_the_python() {
    let fx = fixture();
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        if !name.starts_with("disc: ") {
            continue;
        }
        seen += 1;
        let (inp, out) = (&case["inputs"], &case["outputs"]);
        let p = disc_block(&inp["system"]);
        let z = flat(&inp["z"]);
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
            close(&m2(m), &flat(&want["M"]), &w("M"));
            close(&m2(cc), &flat(&want["C"]), &w("C"));
            close(&m2(k), &flat(&want["K"]), &w("K"));
        }
        close(
            &p.energies(z[0], z[1], z[2], z[3]),
            &flat(&out["energies"]),
            &w("energies"),
        );
        close(&p.frequencies(), &flat(&out["frequencies"]), &w("frequencies"));
        let (f, shapes) = p.modes();
        close(&f, &flat(&out["modes"]["frequencies"]), &w("mode frequencies"));
        close(&m2(shapes), &flat(&out["modes"]["shapes"]), &w("mode shapes"));
        let (a, b) = p.separate_frequencies();
        close(&[a, b], &flat(&out["separate_frequencies"]), &w("separate"));
        let (a, b) = db::accelerations(&p, &z, -p.sliding(), false);
        close(&[a, b], &flat(&out["accelerations sliding"]), &w("sliding"));
        let (a, b) = db::accelerations(&p, &z, 0.0, true);
        close(&[a, b], &flat(&out["accelerations stuck"]), &w("stuck"));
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
            close(&every(&s.t), &flat(&run["t"]), &w(&format!("run {i} t")));
            close(&zs, &flat(&run["z"]), &w(&format!("run {i} z")));
            close(&every(&s.force), &flat(&run["force"]), &w(&format!("run {i} force")));
            close(&every(&s.lost), &flat(&run["lost"]), &w(&format!("run {i} lost")));
            close(&every(&s.heat), &flat(&run["heat"]), &w(&format!("run {i} heat")));
        }
        close(&steps.z, &flat(&want["z"]), &w("z"));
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
    let fx = fixture();
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        if !name.starts_with("pendulum: ") {
            continue;
        }
        seen += 1;
        let (inp, out) = (&case["inputs"], &case["outputs"]);
        let p = double_pendulum(&inp["pendulum"]);
        let s = flat(&inp["state"]);
        let w = |k: &str| format!("{name}: {k}");
        close(&p.positions(s[0], s[1]), &flat(&out["positions"]), &w("positions"));
        let (k, v) = p.energies(s[0], s[1], s[2], s[3]);
        close(&[k, v], &flat(&out["energies"]), &w("energies"));
        let (a, b) = p.separate_frequencies();
        close(&[a, b], &flat(&out["separate_frequencies"]), &w("separate"));
        for a in ANGLES {
            let (m, n) = (dp::matrices(&p, a), dp::newton(&p, a));
            let key = |k: &str| format!("{k} {}", a.name());
            close(&m2(m.m), &flat(&out[key("matrices").as_str()]["M"]), &w("M"));
            close(&m2(m.k), &flat(&out[key("matrices").as_str()]["K"]), &w("K"));
            close(&m2(n.m), &flat(&out[key("newton").as_str()]["M"]), &w("newton M"));
            close(&m2(n.k), &flat(&out[key("newton").as_str()]["K"]), &w("newton K"));
            close(
                &m2(dp::damping(&p, a)),
                &flat(&out[key("damping").as_str()]),
                &w("damping"),
            );
            let modes = out[key("modes").as_str()].as_array().unwrap();
            for (md, want) in dp::modes(&p, a).iter().zip(modes) {
                one(md.frequency, &want["frequency"], &w("mode frequency"));
                close(&md.shape, &flat(&want["shape"]), &w("mode shape"));
                one(md.ratio, &want["ratio"], &w("mode ratio"));
            }
        }
        let (a, b) = dp::accelerations(&p, s[0], s[1], s[2], s[3]);
        close(&[a, b], &flat(&out["accelerations"]), &w("accelerations"));
        let h = dp::step_size(&p);
        one(h, &out["step_size"], &w("step_size"));
        let rows: Vec<f64> = dp::rk4(&p, [s[0], s[1], s[2], s[3]], h, 300)
            .iter()
            .step_by(10)
            .flat_map(|r| *r)
            .collect();
        close(&rows, &flat(&out["rk4"]), &w("rk4"));
        close(
            &dp::linear_system(&p).data,
            &flat(&out["linear_system"]),
            &w("linear_system"),
        );
        let m = dp::momenta(&p, s[0], s[1], s[2], s[3]);
        close(&m, &flat(&out["momenta"]), &w("momenta"));
        let (a, b) = dp::speeds(&p, s[0], s[1], [1.5 * m[0], 1.5 * m[1]]);
        close(&[a, b], &flat(&out["speeds"]), &w("speeds"));
    }
    assert_eq!(seen, 4);
}

#[test]
fn the_live_disc_on_the_block_matches_the_python() {
    let fx = fixture();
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
        close(&live.z(), &flat(&b["z"]), &w("z"));
        assert_eq!(live.held.is_none(), b["held"].is_null(), "{name}: held");
        one(live.changed_at, &b["changed_at"], &w("changed_at"));
        close(&live.edits, &flat(&b["edits"]), &w("edits"));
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
        close(&[a, c], &flat(&b["accelerations"]), &w("accelerations"));
        one(live.contact(), &b["contact"], &w("contact"));
        one(live.stored(), &b["stored"], &w("stored"));
        energy(ldb::energy_view(&t, &rows), &out["energy"], name);
    }
    assert_eq!(seen, 4);
}

#[test]
fn the_live_double_pendulum_matches_the_python() {
    let fx = fixture();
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
            close(&v, &flat(&b[k]), &w(k));
        }
        assert_eq!(live.held.is_none(), b["held"].is_null(), "{name}: held");
        close(&live.edits, &flat(&b["edits"]), &w("edits"));
        energy(ldp::energy_view(&t, &rows), &out["energy"], name);
    }
    assert_eq!(seen, 4);
}

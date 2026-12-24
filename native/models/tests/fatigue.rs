//! Fatigue's core and live run against the Python's (`tests/golden/fatigue.json` and `live_fatigue.json`;
//! `tests/golden.py`'s `fatigue` and `live_fatigue` say what they hold): the rates, the S–N curves, the narrow-band
//! and Dirlik estimates, the rainflow count whole and as it arrives, Miner's sum; and the bracket's run, changed as it
//! goes, its count and damage, and the notes' seeded minute.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::fatigue::{
    Curve, Rainflow, dirlik_parameters_of, dirlik_pdf_of, dirlik_rate, histogram, miner, narrow_band_rate, rainflow,
    rates_of, rayleigh_pdf_of, reversals,
};
use vib_models::live_fatigue::{Bracket, LiveFatigue, OPENING, Spectral, spectral};
use vib_models::numeric::gamma;

const FIGURES: f64 = 1e-9; // the fixture's 10 significant figures
const RUN: f64 = 1e-7; // a run of thousands of exact steps, against NumPy's matrix exponential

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

/// Each value within `rtol` of the largest of `want`.
fn close(what: &str, got: &[f64], want: &Value, rtol: f64) {
    let want = flat(want);
    let rtol = rtol.max(FIGURES);
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn every<T: Clone>(v: &[T], n: usize) -> Vec<T> {
    v.iter().step_by(n).cloned().collect()
}

fn tail(v: &[f64], n: usize) -> Vec<f64> {
    v[v.len().saturating_sub(n)..].to_vec()
}

fn curve(v: &Value) -> Curve {
    let c = flat(v);
    Curve {
        b: c[0],
        s_ref: c[1],
        n_ref: c[2],
    }
}

#[test]
fn gamma_is_maths() {
    for (x, want) in [
        (1.0, 1.0),
        (2.5, 1.329_340_388_179_137),
        (4.0, 6.0),
        (3.5, 3.323_350_970_447_843),
        (0.5, std::f64::consts::PI.sqrt()),
        (6.0, 120.0),
    ] {
        assert!((gamma(x) / want - 1.0).abs() < 1e-14, "Γ({x}) = {}", gamma(x));
    }
}

#[test]
fn the_core_is_the_pythons() {
    let g = fixture("fatigue.json");
    let s = flat(&g["S"]);
    let curves: Vec<Curve> = g["curves"].as_array().unwrap().iter().map(curve).collect();
    for (c, want) in curves.iter().zip(g["curves"].as_array().unwrap()) {
        close(
            "K, N(50)",
            &[c.K(), c.cycles(50.0)],
            &Value::Array(want.as_array().unwrap()[3..].to_vec()),
            0.0,
        );
    }
    for (k, want) in g["rates"].as_array().unwrap().iter().enumerate() {
        let m = flat(&want["moments"]);
        let r = rates_of([m[0], m[1], m[2], m[3]]);
        close(
            &format!("{k}: rates"),
            &[r.sigma, r.nu0, r.nup, r.alpha2, r.xm],
            &want["rates"],
            0.0,
        );
        let (d1, d2, d3, q, rr) = dirlik_parameters_of(&r);
        close(
            &format!("{k}: Dirlik's parameters"),
            &[d1, d2, d3, q, rr],
            &want["dirlik_parameters"],
            0.0,
        );
        close(
            &format!("{k}: Dirlik's density"),
            &dirlik_pdf_of(&r, &s),
            &want["dirlik_pdf"],
            0.0,
        );
        close(
            &format!("{k}: Rayleigh's"),
            &rayleigh_pdf_of(r.sigma, &s),
            &want["rayleigh_pdf"],
            0.0,
        );
        let nb: Vec<f64> = curves.iter().map(|c| narrow_band_rate(&r, c)).collect();
        let dk: Vec<f64> = curves.iter().map(|c| dirlik_rate(&r, c)).collect();
        close(&format!("{k}: narrow band"), &nb, &want["narrow_band"], 0.0);
        close(&format!("{k}: Dirlik"), &dk, &want["dirlik"], 0.0);
    }
    let x = flat(&g["record"]);
    close("reversals", &reversals(&x), &g["reversals"], 0.0);
    let (ranges, counts) = rainflow(&x);
    close("rainflow's ranges", &ranges, &g["rainflow"]["ranges"], 0.0);
    close("rainflow's counts", &counts, &g["rainflow"]["counts"], 0.0);
    let mut live = Rainflow::new();
    for (a, b) in [(0, 1), (1, 7), (7, 120), (120, 121), (121, 333), (333, 400)] {
        live.add(&x[a..b]);
    }
    let l = &g["live"];
    close("live ranges", &live.ranges, &l["ranges"], 0.0);
    close("live counts", &live.counts, &l["counts"], 0.0);
    close("live stack", &live.stack, &l["stack"], 0.0);
    let ids: Vec<f64> = live.ids.iter().map(|i| *i as f64).collect();
    close("live ids", &ids, &l["ids"], 0.0);
    assert_eq!(live.read as f64, number(&l["read"]));
    let recent: Vec<f64> = live.recent.iter().flat_map(|(i, v)| [*i as f64, *v]).collect();
    close("recent", &recent, &l["recent"], 0.0);
    let closed: Vec<f64> = live
        .closed
        .iter()
        .flat_map(|(a, b, r, c)| [*a as f64, *b as f64, *r, *c])
        .collect();
    close("closed", &closed, &l["closed"], 0.0);
    let (rr, rc) = live.residue();
    close("residue's ranges", &rr, &l["residue"]["ranges"], 0.0);
    close("residue's counts", &rc, &l["residue"]["counts"], 0.0);
    let mined: Vec<f64> = curves.iter().map(|c| miner(&ranges, &counts, c)).collect();
    close("Miner's", &mined, &g["miner"], 0.0);
    close(
        "histogram",
        &histogram(&ranges, &counts, &flat(&g["edges"])),
        &g["histogram"],
        0.0,
    );
}

fn check_spectral(what: &str, sp: &Spectral, want: &Value) {
    assert_eq!(sp.f.len() as f64, number(&want["lines"]), "{what}: lines");
    close(&format!("{what}: f"), &every(&sp.f, 37), &want["f"], 0.0);
    close(&format!("{what}: psd"), &every(&sp.psd, 37), &want["psd"], 1e-8);
    let r = sp.rates;
    close(
        &format!("{what}: rates"),
        &[r.sigma, r.nu0, r.nup, r.alpha2, r.xm],
        &want["rates"],
        1e-8,
    );
    close(
        &format!("{what}: damage rates"),
        &[sp.narrow_band, sp.dirlik],
        &Value::Array(vec![want["narrow_band"].clone(), want["dirlik"].clone()]),
        1e-8,
    );
}

fn check(what: &str, run: &LiveFatigue, want: &Value) {
    let near = |name: &str, got: &[f64], w: &Value, rtol: f64| close(&format!("{what}: {name}"), got, w, rtol);
    near(
        "t, h",
        &[run.t(), run.step_size()],
        &Value::Array(vec![want["t"].clone(), want["h"].clone()]),
        0.0,
    );
    assert_eq!(run.cycles(), number(&want["cycles"]), "{what}: cycles");
    assert_eq!(
        run.rainflow.read as f64,
        number(&want["read"]),
        "{what}: reversals read"
    );
    near("damage", &[run.damage()], &want["damage"], RUN);
    near("rate", &[run.damage_rate()], &want["rate"], RUN);
    near("counted for", &[run.counted_for()], &want["counted_for"], 0.0);
    let (ranges, counts) = run.counted(true);
    near("ranges", &tail(&ranges, 12), &want["ranges"], RUN);
    near("counts", &tail(&counts, 12), &want["counts"], 0.0);
    near("stack", &tail(&run.rainflow.stack, 8), &want["stack"], RUN);
    let edges: Vec<f64> = (0..=12).map(|i| 10.0 * i as f64).collect();
    near("histogram", &run.histogram(&edges), &want["histogram"], 0.0);
    let (t, d) = run.damage_history();
    near("history's t", &every(&t, 5), &want["history"]["t"], 0.0);
    near("history's damage", &every(&d, 5), &want["history"]["d"], RUN);
    near(
        "history's last",
        &[*t.last().unwrap(), *d.last().unwrap()],
        &want["history"]["last"],
        RUN,
    );
    let (st, sy) = run.stress_trace(0.02);
    near("trace's t", &every(&st, 9), &want["trace"]["t"], 0.0);
    near("trace's stress", &every(&sy, 9), &want["trace"]["stress"], RUN);
    near("state", &run.state(), &want["state"], RUN);
    near("acceleration", &run.acceleration(), &want["acceleration"], RUN);
    near("edits", &run.edits, &want["edits"], 0.0);
    let jumps = want["jumps"].as_array().unwrap();
    assert_eq!(run.jumps().len(), jumps.len(), "{what}: jumps");
    for (j, w) in run.jumps().iter().zip(jumps) {
        near(
            "jump",
            &[j.t, j.energy],
            &Value::Array(w.as_array().unwrap()[..2].to_vec()),
            RUN,
        );
        assert_eq!(j.cause, w[2].as_str().unwrap(), "{what}: the jump's cause");
    }
}

#[test]
fn the_run_is_the_pythons() {
    let g = fixture("live_fatigue.json");
    let curve0 = Curve::default();
    check_spectral(
        "spectral",
        &spectral(&Bracket::default(), &OPENING, &curve0).unwrap(),
        &g["spectral"],
    );
    let mut run = LiveFatigue::new(Bracket::default(), OPENING, curve0, 1).unwrap();
    check("rest", &run, &g["rest"]);
    for _ in 0..3 {
        run.advance(1.0, usize::MAX);
    }
    check("run", &run, &g["run"]);
    check_spectral("prediction", &run.prediction(), &g["prediction"]);
    run.set_bracket(Bracket {
        payload: 1.5,
        ..run.bracket
    })
    .unwrap();
    run.advance(1.0, usize::MAX);
    check("payload", &run, &g["payload"]);
    run.set_input(&vib_models::random_vibration::RandomInput { level: 0.04, ..OPENING });
    run.advance(1.0, usize::MAX);
    check("level", &run, &g["level"]);
    run.set_curve(Curve {
        b: 5.0,
        s_ref: 100.0,
        n_ref: 1e6,
    });
    check("curve", &run, &g["curve"]);
    run.settle();
    run.advance(1.0, usize::MAX);
    check("settled", &run, &g["settled"]);
    run.reset();
    check("reset", &run, &g["reset"]);
}

#[test]
fn the_notes_minute_is_the_pythons() {
    let g = fixture("live_fatigue.json");
    let mut run = LiveFatigue::new(Bracket::default(), OPENING, Curve::default(), 1).unwrap();
    for _ in 0..60 {
        run.advance(1.0, usize::MAX);
    }
    let m = &g["minute"];
    assert_eq!(run.cycles(), number(&m["cycles"]), "the minute's cycles");
    close(
        "the minute's damage and rate",
        &[run.damage(), run.damage_rate()],
        &Value::Array(vec![m["damage"].clone(), m["rate"].clone()]),
        1e-6,
    );
}

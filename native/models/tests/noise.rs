//! The band-limited random inputs against the Python's numbers (`tests/golden/noise.json`; `tests/golden.py` says
//! what it holds): Butterworth bands as states (scipy's realization) and their gains, the knots' PSD, and the chain
//! driven by streams through a filter or straight in. The knots' draws are the app's own generator's, so they're
//! checked by what they must do: linear between samples `per` steps apart, each stream drawn alike, unit variance.

use std::path::PathBuf;

use serde_json::Value;
use vib_kernels::linalg::Mat;
use vib_models::chain::ChainSystem;
use vib_models::noise::{BASE, Knots, butterworth, driven_chain, knot_psd};
use vib_models::practice::Rng;

fn fixture() -> Value {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "..", "tests", "golden", "noise.json"]
        .iter()
        .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn number(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

/// Each of `got` within `rtol` of the largest of `want`.
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= rtol * scale.max(1e-300),
            "{what}[{i}]: {g}, the Python's {w}"
        );
    }
}

/// Each of `got` within `rtol` of its own `want`: a companion matrix's entries span dozens of decades.
fn each_close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= rtol * w.abs().max(1e-300),
            "{what}[{i}]: {g}, the Python's {w}"
        );
    }
}

fn entries(m: &Mat) -> Vec<f64> {
    (0..m.rows).flat_map(|i| m.row(i).to_vec()).collect()
}

#[test]
fn the_bands_are_scipys_states_and_gains() {
    let fx = fixture();
    let f = flat(&fx["f"]);
    for (name, want) in fx["bands"].as_object().unwrap() {
        let order = want["order"].as_u64().unwrap() as usize;
        let b = butterworth(order, number(&want["f_hi"]), number(&want["f_lo"])).unwrap();
        each_close(&format!("{name}: A"), &entries(&b.a), &flat(&want["A"]), 1e-9);
        each_close(&format!("{name}: b"), &b.b, &flat(&want["b"]), 1e-9);
        each_close(&format!("{name}: c"), &b.c, &flat(&want["c"]), 1e-9);
        let gain: Vec<f64> = f.iter().map(|&x| b.gain(x)).collect();
        close(&format!("{name}: gain"), &gain, &flat(&want["gain"]), 1e-9);
        assert!((b.gain(0.0) - if number(&want["f_lo"]) > 0.0 { 0.0 } else { 1.0 }).abs() < 1e-12);
    }
    assert!(butterworth(0, 10.0, 0.0).is_err(), "a flat band has no filter");
    let kp = &fx["knot_psd"];
    let got: Vec<f64> = f
        .iter()
        .map(|&x| knot_psd(x, number(&kp["rms"]), number(&kp["spacing"])))
        .collect();
    close("knot PSD", &got, &flat(&kp["psd"]), 1e-9);
}

#[test]
fn the_driven_chain_is_the_pythons() {
    let fx = fixture();
    let ch = &fx["chain"];
    let n = flat(&ch["masses"]).len();
    let chain = ChainSystem::new(
        flat(&ch["masses"]),
        flat(&ch["stiffness"]),
        flat(&ch["damping"]),
        vec![0.0; n],
        1.0,
    )
    .unwrap();
    let sh = &fx["shaping"];
    let shaping = butterworth(
        sh["order"].as_u64().unwrap() as usize,
        number(&sh["f_hi"]),
        number(&sh["f_lo"]),
    )
    .unwrap();
    for (name, want) in fx["driven"].as_object().unwrap() {
        let targets: Vec<i64> = want["targets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let forces: Vec<usize> = want["forces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let shaped = want["shaped"].as_bool().unwrap();
        let d = driven_chain(
            &chain,
            &targets,
            shaped.then_some(&shaping),
            &forces,
            want["base"].as_bool().unwrap(),
        );
        each_close(&format!("{name}: A"), &entries(&d.a), &flat(&want["A"]), 1e-9);
        each_close(&format!("{name}: B"), &entries(&d.b), &flat(&want["B"]), 1e-9);
        each_close(
            &format!("{name}: rows"),
            &entries(&d.stream_rows),
            &flat(&want["rows"]),
            1e-9,
        );
        assert_eq!(d.filters as u64, want["filters"].as_u64().unwrap(), "{name}: filters");
        assert_eq!(d.base, want["is_base"].as_bool().unwrap(), "{name}: base");
    }
    assert!(driven_chain(&chain, &[BASE], None, &[], false).base);
}

#[test]
fn the_knots_are_linear_between_their_samples_and_unit_normal() {
    let mut knots = Knots::new(2, 1.0, Rng::new(7), 4);
    let first = knots.with_last(3);
    assert_eq!(first[0], vec![0.0, 0.0], "0 at the start");
    let mut rows = first[1..].to_vec();
    for _ in 0..50 {
        let more = knots.next(7);
        assert_eq!(knots.last, *more.last().unwrap());
        rows.extend(more);
    }
    // steps 1… : on each sample (every 4th step) its draw, linear between
    for s in 0..2 {
        for (i, w) in rows.windows(5).enumerate() {
            let step = i + 1;
            if step % 4 == 0 {
                for j in 1..4 {
                    let want = w[0][s] + (w[4][s] - w[0][s]) * j as f64 / 4.0;
                    assert!((w[j][s] - want).abs() < 1e-12, "step {step}+{j}");
                }
            }
        }
    }
    // the samples themselves: unit normal, a stream's independent of the other's
    let mut long = Knots::new(2, 2.0, Rng::new(11), 1);
    let draws = long.next(40_000);
    let mean = |s: usize| draws.iter().map(|r| r[s]).sum::<f64>() / draws.len() as f64;
    let var = |s: usize| draws.iter().map(|r| (r[s] - mean(s)).powi(2)).sum::<f64>() / draws.len() as f64;
    for s in 0..2 {
        assert!(mean(s).abs() < 0.04, "mean {}", mean(s));
        assert!((var(s) / 4.0 - 1.0).abs() < 0.03, "variance {}", var(s));
    }
    let cross = draws.iter().map(|r| r[0] * r[1]).sum::<f64>() / draws.len() as f64 / 4.0;
    assert!(cross.abs() < 0.03, "the streams correlate: {cross}");
    // forgetting draws afresh from here; a new rms applies from the next step
    let mut k = Knots::new(1, 1.0, Rng::new(3), 2);
    k.next(3);
    k.rms = 0.0;
    k.forget();
    assert!(k.next(4).iter().all(|r| r[0] == 0.0));
}

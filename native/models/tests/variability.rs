//! Variability's core against the Python's (`tests/golden/variability.json`; `tests/golden.py`'s `variability` says
//! what it holds): the chain's scattered samples and Monte Carlo, the first-order spreads, rings tuned and mistuned
//! (their patterns, modes, participation, engine-order responses and amplification), and the amplification curve.

use std::path::PathBuf;

use serde_json::Value;
use vib_kernels::linalg::Mat;
use vib_models::chain::ChainSystem;
use vib_models::variability::{
    Ring, Scatter, amplification, amplification_curve, forced, monte_carlo, participation, ring_modes, samples,
    sensitivity_sigma, sweep_grid, tuned_band, whitehead,
};

const RTOL: f64 = 1e-9;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "variability.json",
    ]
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

fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.abs() < 1e299)
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn entries(m: &Mat) -> Vec<f64> {
    (0..m.rows)
        .flat_map(|i| (0..m.cols).map(move |j| (i, j)))
        .map(|(i, j)| m.at(i, j))
        .collect()
}

fn chain(v: &Value) -> ChainSystem {
    let n = flat(&v["masses"]).len();
    ChainSystem::new(
        flat(&v["masses"]),
        flat(&v["springs"]),
        flat(&v["dampers"]),
        vec![0.0; n],
        1.0,
    )
    .unwrap()
}

#[test]
fn the_chains_scatter_matches_the_python() {
    let data = fixture();
    let system = chain(&data["chain"]);
    let f = flat(&data["f"]);
    for (name, want) in data["chains"].as_object().unwrap() {
        let s = flat(&want["scatter"]);
        let sc = Scatter {
            mass: s[0],
            stiffness: s[1],
            damping: s[2],
        };
        let seed = want["seed"].as_u64().unwrap();
        let draws = samples(&system, sc, 3, seed).unwrap();
        let got: Vec<f64> = draws
            .iter()
            .flat_map(|d| [d.masses(), d.stiffness(), d.damping()].concat())
            .collect();
        close(&format!("{name}: samples"), &got, &flat(&want["samples"]), RTOL);
        let mc = monte_carlo(&system, sc, 25, &f, 3, 1, seed).unwrap();
        close(
            &format!("{name}: freqs"),
            &mc.freqs.concat(),
            &flat(&want["freqs"]),
            RTOL,
        );
        // near a lightly damped peak the solve's round-off grows past ten figures
        close(&format!("{name}: frf"), &mc.frf.concat(), &flat(&want["frf"]), 1e-7);
        close(
            &format!("{name}: nominal"),
            &mc.nominal_freqs,
            &flat(&want["nominal_freqs"]),
            RTOL,
        );
        close(
            &format!("{name}: nominal frf"),
            &mc.nominal_frf,
            &flat(&want["nominal_frf"]),
            RTOL,
        );
        let (low, high) = mc.band(5.0, 95.0);
        close(
            &format!("{name}: band"),
            &[low, high].concat(),
            &flat(&want["band"]),
            1e-7,
        );
        close(
            &format!("{name}: sigma"),
            &sensitivity_sigma(&system, sc).unwrap(),
            &flat(&want["sigma"]),
            RTOL,
        );
    }
}

#[test]
fn the_rings_match_the_python() {
    let data = fixture();
    for (name, want) in data["rings"].as_object().unwrap() {
        let r = flat(&want["ring"]);
        let ring = Ring {
            blades: r[0] as usize,
            mass: r[1],
            stiffness: r[2],
            coupling: r[3],
            zeta: r[4],
            mistuning: r[5],
            seed: r[6] as u64,
        };
        let d = ring.deltas();
        close(&format!("{name}: deltas"), &d, &flat(&want["deltas"]), RTOL);
        close(
            &format!("{name}: K"),
            &entries(&ring.matrices(&d).2),
            &flat(&want["K"]),
            RTOL,
        );
        let (hz, phi) = ring_modes(&ring, &d).unwrap();
        close(&format!("{name}: hz"), &hz, &flat(&want["hz"]), RTOL);
        // a shape's entries near 0 are round-off: held to the shape's scale
        close(&format!("{name}: phi"), &entries(&phi), &flat(&want["phi"]), 1e-7);
        close(
            &format!("{name}: participation"),
            &participation(&phi),
            &flat(&want["participation"]),
            1e-7,
        );
        let (lo, hi) = tuned_band(&ring);
        close(&format!("{name}: band"), &[lo, hi], &flat(&want["band"]), RTOL);
        let grid = sweep_grid(&ring, 30);
        close(&format!("{name}: grid"), &grid, &flat(&want["grid"]), RTOL);
        for e in [3, 0] {
            let x = forced(&ring, e, &grid, &d);
            close(
                &format!("{name}: forced {e}"),
                &x.concat(),
                &flat(&want["forced"][e.to_string()]),
                1e-8,
            );
        }
        close(
            &format!("{name}: amplification"),
            &[amplification(&ring, 3, &d), whitehead(ring.blades)],
            &[number(&want["amplification"]), number(&want["whitehead"])],
            1e-8,
        );
    }
}

#[test]
fn the_amplification_curve_matches_the_python() {
    let data = fixture();
    let want = &data["curve"];
    let levels = flat(&want["levels"]);
    let (mean, top) = amplification_curve(&Ring::default(), 3, &levels, want["seeds"].as_u64().unwrap());
    close("mean", &mean, &flat(&want["mean"]), 1e-8);
    close("top", &top, &flat(&want["top"]), 1e-8);
}

#[test]
fn a_tuned_rings_pairs_are_cosine_and_sine_waves() {
    let ring = Ring::default();
    let (hz, phi) = ring_modes(&ring, &[0.0; 12]).unwrap();
    // modes 2 and 3 share one frequency (one nodal diameter): the first largest on blade 1, the second 0 there
    assert!((hz[1] - hz[2]).abs() < 1e-9 * hz[2]);
    let top = (0..12).fold(0.0f64, |a, j| a.max(phi.at(j, 1).abs()));
    assert!((phi.at(0, 1) - top).abs() < 1e-12 && phi.at(0, 2).abs() < 1e-12);
}

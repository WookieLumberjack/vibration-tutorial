//! Operational modal analysis against the Python's (`tests/golden/oma.json`; `tests/golden.py`'s `oma` says what it
//! holds): on the records the Python wrote, Welch's cross-spectra, FDD's singular values, first shapes and peaks,
//! EFDD's modes (the bell, the autocorrelation, the extremes and crossings, fₙ and ζ), the kurtosis and the
//! harmonics, and SSI-cov's stabilization with the poles picked and their shapes.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::identification::auto_select;
use vib_models::oma::{
    MAC_MIN, WelchSums, correlations, cross_spectra, fdd, harmonic_flags, harmonics, identify, pick_peaks, real_shape,
    ssi_cov, ssi_modes,
};

/// The record is kept to 10 figures, which the fits carry: past that the Rust and NumPy round apart.
const RTOL: f64 = 1e-7;

fn fixture() -> Value {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "..", "tests", "golden", "oma.json"]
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

fn indices(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}

/// Each of `got` within `rtol` of the largest of `want` (NaN where the Python's is).
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: {g}, the Python's NaN");
            continue;
        }
        assert!(
            (g - w).abs() <= rtol * scale.max(1e-300),
            "{what}[{i}]: {g}, the Python's {w}"
        );
    }
}

/// Complex numbers as the fixture's joint [re…, im…].
fn joint(z: &[c64]) -> Vec<f64> {
    z.iter().map(|v| v.re).chain(z.iter().map(|v| v.im)).collect()
}

fn record(v: &Value) -> Vec<Vec<f64>> {
    v.as_array().unwrap().iter().map(flat).collect()
}

#[test]
fn oma_matches_the_python_on_its_records() {
    let data = fixture();
    for case in data["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let what = |s: &str| format!("{name}: {s}");
        let (fs, block) = (number(&case["fs"]), case["block"].as_u64().unwrap() as usize);
        let y = record(&case["y"]);
        let n = y[0].len();

        let sp = cross_spectra(&y, fs, block, 0.5);
        assert_eq!(sp.blocks as u64, case["blocks"].as_u64().unwrap(), "{name}: blocks");
        close(&what("freqs"), &sp.freqs, &flat(&case["freqs"]), RTOL);
        let lines = sp.freqs.len();
        let diag: Vec<f64> = (0..lines)
            .flat_map(|k| (0..n).map(move |i| (k, i)))
            .map(|(k, i)| sp.at(k, i, i).re)
            .collect();
        close(&what("G's diagonal"), &diag, &flat(&case["G_diag"]), RTOL);
        let g01: Vec<c64> = (0..lines).map(|k| sp.at(k, 0, 1)).collect();
        close(&what("G₀₁"), &joint(&g01), &flat(&case["G_01"]), RTOL);

        // the sums added block by block as a record grows read the same
        let mut sums = WelchSums::new(block, n, 0.5);
        for end in [block / 2, 3 * block, y.len()] {
            sums.add(&y[..end]);
        }
        assert_eq!(sums.spectra(fs).unwrap(), sp, "{name}: grown block by block");

        let result = fdd(&sp);
        let s: Vec<f64> = result.s.iter().flatten().copied().collect();
        close(&what("s"), &s, &flat(&case["s"]), RTOL);
        for (j, want) in case["first"].as_array().unwrap().iter().enumerate() {
            let k = 16 * j;
            if result.s[k][0] <= 1e3 * f64::EPSILON * result.s[k].iter().sum::<f64>().max(1e-300)
                || (n > 1 && result.s[k][0] - result.s[k][1] < 1e-6 * result.s[k][0])
            {
                continue; // no first vector to speak of: s₁ nil, or as large as s₂
            }
            close(
                &what(&format!("the first shape at line {k}")),
                &joint(&real_shape(result.first(k))),
                &flat(want),
                1e-6,
            );
        }

        let band = (0.0, 0.4 * fs);
        let peaks = pick_peaks(&result, band, n + 1);
        assert_eq!(peaks, indices(&case["peaks"]), "{name}: peaks");
        let modes = identify(&result, &peaks, MAC_MIN);
        let want = case["modes"].as_array().unwrap();
        assert_eq!(modes.len(), want.len(), "{name}: modes");
        for (k, (m, w)) in modes.iter().zip(want).enumerate() {
            let w_ = |s: &str| what(&format!("mode {k}'s {s}"));
            assert_eq!(m.line as u64, w["line"].as_u64().unwrap(), "{}", w_("line"));
            close(&w_("peak"), &[m.peak_hz], &[number(&w["peak_hz"])], RTOL);
            close(&w_("shape"), &joint(&m.shape), &flat(&w["shape"]), 1e-6);
            let bell: Vec<usize> = (0..lines).filter(|&i| m.bell[i]).collect();
            assert_eq!(bell, indices(&w["bell"]), "{}", w_("bell"));
            close(
                &w_("autocorrelation"),
                &m.correlation[..200.min(m.correlation.len())],
                &flat(&w["correlation"]),
                RTOL,
            );
            assert_eq!(m.extremes, indices(&w["extremes"]), "{}", w_("extremes"));
            close(&w_("crossings"), &m.crossings, &flat(&w["crossings"]), RTOL);
            close(&w_("fₙ"), &[m.fn_hz], &[number(&w["fn_hz"])], RTOL);
            close(&w_("ζ"), &[m.zeta], &[number(&w["zeta"])], 1e-6);
        }
        let kurt = harmonic_flags(&y, fs, &result, &modes);
        close(&what("kurtosis"), &kurt, &flat(&case["kurtosis"]), 1e-6);
        let flags: Vec<bool> = case["harmonics"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b.as_bool().unwrap())
            .collect();
        let zetas: Vec<f64> = modes.iter().map(|m| m.zeta).collect();
        assert_eq!(harmonics(&zetas, &kurt), flags, "{name}: harmonics");

        let ssi = ssi_cov(&y, fs, 10, 20, band);
        assert_eq!(ssi.stab.orders, indices(&case["ssi_orders"]), "{name}: SSI's orders");
        for (k, (poles, want)) in ssi
            .stab
            .poles
            .iter()
            .zip(case["ssi_poles"].as_array().unwrap())
            .enumerate()
        {
            close(
                &what(&format!("SSI's poles at order {}", ssi.stab.orders[k])),
                &joint(poles),
                &flat(want),
                1e-6,
            );
        }
        let status: Vec<Vec<String>> = ssi
            .stab
            .status
            .iter()
            .map(|st| st.iter().map(|s| format!("{s:?}").to_uppercase()).collect())
            .collect();
        let want_status: Vec<Vec<String>> = case["ssi_status"]
            .as_array()
            .unwrap()
            .iter()
            .map(|st| {
                st.as_array()
                    .unwrap()
                    .iter()
                    .map(|s| s.as_str().unwrap().to_string())
                    .collect()
            })
            .collect();
        assert_eq!(status, want_status, "{name}: SSI's status");
        let picked = auto_select(&ssi.stab);
        let want_picked: Vec<(usize, usize)> = case["picked"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].as_u64().unwrap() as usize, p[1].as_u64().unwrap() as usize))
            .collect();
        assert_eq!(picked, want_picked, "{name}: the poles picked");
        let found = ssi_modes(&ssi, &picked);
        for (k, (m, w)) in found.iter().zip(case["ssi_modes"].as_array().unwrap()).enumerate() {
            close(
                &what(&format!("SSI mode {k}'s pole")),
                &joint(&[m.pole]),
                &flat(&w["pole"]),
                1e-6,
            );
            close(
                &what(&format!("SSI mode {k}'s shape")),
                &joint(&m.shape()),
                &flat(&w["shape"]),
                1e-6,
            );
        }
    }
}

#[test]
fn correlations_are_the_lagged_products() {
    let y: Vec<Vec<f64>> = (0..300)
        .map(|k| {
            let t = k as f64;
            vec![(0.37 * t).sin() + 0.1 * (1.9 * t).cos(), (0.11 * t).cos()]
        })
        .collect();
    let r = correlations(&y, 3);
    let means: Vec<f64> = (0..2).map(|c| y.iter().map(|r| r[c]).sum::<f64>() / 300.0).collect();
    let z: Vec<Vec<f64>> = y.iter().map(|r| vec![r[0] - means[0], r[1] - means[1]]).collect();
    let want: f64 = (0..298).map(|k| z[k + 2][0] * z[k][1]).sum::<f64>() / 298.0;
    assert!((r[2][1] - want).abs() < 1e-14);
    assert!((r[0][1] - r[0][2]).abs() < 1e-14, "R₀ symmetric");
}

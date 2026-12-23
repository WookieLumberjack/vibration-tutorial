//! Random vibration's core against the Python's numbers (`tests/golden/random_vibration.json`; `tests/golden.py`
//! says what it holds): the input's PSD, reach and RMS, the transfer, the exact response PSD on its grid, its RMS,
//! Miles' estimates, Rice's rates and moments, the statistical bandwidth and scatter, the peak factors and the
//! settling time; and Davenport, Vanmarcke, the Gaussian exceedances and Rice's peak distribution.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::modal::modal_analysis;
use vib_models::numeric::{erf, erfc};
use vib_models::random_vibration::{
    Input, Output, Quantity, RandomInput, davenport, gaussian_exceedance, linear, narrowest, peak_pdf, predict, rice,
    rms_scatter, settle_time, spectral_moments, statistical_bandwidth, transfer, vanmarcke,
};

const RTOL: f64 = 1e-9;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "random_vibration.json",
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

fn one(what: &str, got: f64, want: &Value) {
    close(what, &[got], &[number(want)], RTOL);
}

fn chain(v: &Value) -> ChainSystem {
    let masses = flat(&v["masses"]);
    let n = masses.len();
    ChainSystem::new(masses, flat(&v["stiffness"]), flat(&v["damping"]), vec![0.0; n], 1.0).unwrap()
}

fn input(v: &Value) -> RandomInput {
    RandomInput {
        kind: match v["kind"].as_str().unwrap() {
            "FORCE_ONE" => Input::ForceOne,
            "FORCE_ALL" => Input::ForceAll,
            _ => Input::Base,
        },
        level: number(&v["level"]),
        f_lo: number(&v["f_lo"]),
        f_hi: number(&v["f_hi"]),
        mass: v["mass"].as_u64().unwrap() as usize,
        edges: v["edges"].as_u64().unwrap() as usize,
        step: number(&v["step"]),
    }
    .checked()
    .unwrap()
}

fn output(v: &Value) -> Output {
    Output {
        quantity: match v["quantity"].as_str().unwrap() {
            "DISPLACEMENT" => Quantity::Displacement,
            "SPRING" => Quantity::Spring,
            _ => Quantity::Acceleration,
        },
        index: v["index"].as_u64().unwrap() as usize,
    }
}

fn every<T: Copy>(v: &[T], k: usize) -> Vec<T> {
    v.iter().step_by(k).copied().collect()
}

#[test]
fn each_case_is_the_pythons() {
    let fx = fixture();
    let lines = flat(&fx["lines"]);
    for (name, want) in fx["cases"].as_object().unwrap() {
        let system = chain(&fx["chains"][want["chain"].as_str().unwrap()]);
        let (inp, out) = (input(&want["input"]), output(&want["output"]));
        one(&format!("{name}: SI level"), inp.si_level(), &want["si_level"]);
        one(&format!("{name}: input RMS"), inp.rms(), &want["rms_in"]);
        let reach = flat(&want["reach"]);
        close(&format!("{name}: reach"), &[inp.reach().0, inp.reach().1], &reach, RTOL);
        close(
            &format!("{name}: input PSD"),
            &inp.psd(&lines),
            &flat(&want["psd_in"]),
            RTOL,
        );
        let t = transfer(&system, &inp, &out, &lines).unwrap();
        let re: Vec<f64> = t.iter().flatten().map(|h| h.re).collect();
        let im: Vec<f64> = t.iter().flatten().map(|h| h.im).collect();
        close(
            &format!("{name}: transfer re"),
            &re,
            &flat(&want["transfer"]["re"]),
            RTOL,
        );
        close(
            &format!("{name}: transfer im"),
            &im,
            &flat(&want["transfer"]["im"]),
            RTOL,
        );

        let result = modal_analysis(&linear(&system)).unwrap();
        let p = predict(&system, &inp, &out, Some(&result)).unwrap();
        let g = &want["grid"];
        assert_eq!(p.f.len() as f64, number(&g["n"]), "{name}: the grid's lines");
        let k = (p.f.len() / 60).max(1);
        close(&format!("{name}: grid"), &every(&p.f, k), &flat(&g["f"]), RTOL);
        close(&format!("{name}: PSD"), &every(&p.psd, k), &flat(&g["psd"]), RTOL);
        close(
            &format!("{name}: cumulative"),
            &every(&p.cumulative, k),
            &flat(&want["cumulative"]),
            RTOL,
        );
        one(&format!("{name}: RMS"), p.rms(), &want["rms"]);
        let miles: Vec<f64> = p
            .miles
            .iter()
            .flat_map(|m| [m.mode as f64, m.fn_hz, m.zeta, m.rms])
            .collect();
        let want_miles = flat(&want["miles"]);
        assert_eq!(miles.len(), want_miles.len(), "{name}: the modes in the band");
        for (i, (a, b)) in miles.iter().zip(&want_miles).enumerate() {
            assert!(
                (a - b).abs() <= RTOL * b.abs().max(1e-300),
                "{name}: Miles [{i}] {a}, the Python's {b}"
            );
        }
        if !p.miles.is_empty() {
            one(&format!("{name}: Miles' RMS"), p.miles_rms(), &want["miles_rms"]);
        }
        let r = rice(&p);
        let w = &want["rice"];
        for (what, got) in [
            ("σ", r.sigma),
            ("ν₀", r.nu0),
            ("ν_p", r.nu_peak),
            ("δ", r.delta),
            ("α", r.alpha()),
        ] {
            let key = match what {
                "σ" => "sigma",
                "ν₀" => "nu0",
                "ν_p" => "nu_peak",
                "δ" => "delta",
                _ => "alpha",
            };
            one(&format!("{name}: Rice's {what}"), got, &w[key]);
        }
        let moments = spectral_moments(&p.f, &p.psd);
        for (i, (g, w)) in moments.iter().zip(flat(&want["moments"])).enumerate() {
            assert!((g - w).abs() <= RTOL * w.abs(), "{name}: m[{i}] {g}, the Python's {w}");
        }
        one(
            &format!("{name}: bandwidth"),
            statistical_bandwidth(&p),
            &want["bandwidth"],
        );
        one(&format!("{name}: scatter"), rms_scatter(&p, 10.0), &want["scatter"]);
        let pf = flat(&want["peak_factors"]);
        one(&format!("{name}: Davenport"), r.peak_factor(60.0), &Value::from(pf[0]));
        one(
            &format!("{name}: Vanmarcke"),
            r.clumped_peak_factor(60.0),
            &Value::from(pf[1]),
        );
        one(&format!("{name}: settling"), settle_time(&result), &want["settle"]);
        match narrowest(&inp, &result) {
            Some(w) => one(&format!("{name}: narrowest"), w, &want["narrowest"]),
            None => assert!(want["narrowest"].is_null(), "{name}: narrowest"),
        }
    }
}

#[test]
fn the_peak_statistics_are_the_pythons() {
    let fx = fixture();
    for row in fx["davenport"].as_array().unwrap() {
        let r = flat(row);
        one(&format!("Davenport {}", r[0]), davenport(r[0]), &Value::from(r[1]));
    }
    for row in fx["vanmarcke"].as_array().unwrap() {
        let r = flat(row);
        one(
            &format!("Vanmarcke {} {}", r[0], r[1]),
            vanmarcke(r[0], r[1]),
            &Value::from(r[2]),
        );
    }
    let ks = [0.5, 1.0, 2.0, 3.0, 4.5];
    let got: Vec<f64> = ks.iter().map(|&k| gaussian_exceedance(k)).collect();
    for (i, (g, w)) in got.iter().zip(flat(&fx["exceedance"])).enumerate() {
        assert!((g - w).abs() <= RTOL * w, "exceedance {}: {g}, the Python's {w}", ks[i]);
    }
    let eta = flat(&fx["eta"]);
    for (alpha, want) in fx["peak_pdf"].as_object().unwrap() {
        close(
            &format!("peak pdf α = {alpha}"),
            &peak_pdf(&eta, alpha.parse().unwrap()),
            &flat(want),
            RTOL,
        );
    }
}

#[test]
fn erf_is_scipys() {
    // scipy.special.erf and math.erfc's values, to their last digits
    for (x, want) in [
        (0.0, 0.0),
        (0.1, 0.1124629160182849),
        (0.5, 0.5204998778130465),
        (1.0, 0.8427007929497148),
        (2.0, 0.9953222650189527),
        (2.49, 0.9995707121322661),
        (2.5, 0.999593047982555),
        (3.0, 0.9999779095030014),
        (-1.7, -0.9837904585907745),
    ] {
        assert!(
            (erf(x) - want).abs() < 2e-16 + 1e-15 * want.abs(),
            "erf({x}) = {}, scipy's {want}",
            erf(x)
        );
    }
    for (x, want) in [
        (2.5, 0.0004069520174449589),
        (3.0, 2.209049699858544e-05),
        (6.0, 2.1519736712498913e-17),
        (10.0, 2.088487583762545e-45),
    ] {
        assert!(
            (erfc(x) / want - 1.0).abs() < 1e-13,
            "erfc({x}) = {}, the Python's {want}",
            erfc(x)
        );
    }
}

#[test]
fn a_bad_input_is_refused() {
    let base = RandomInput {
        edges: 8,
        ..RandomInput::default()
    };
    assert!(base.checked().is_err(), "a shaken base needs a band above 0 Hz");
    assert!(
        RandomInput {
            level: 0.0,
            ..RandomInput::default()
        }
        .checked()
        .is_err()
    );
    assert!(
        RandomInput {
            f_lo: 20.0,
            ..RandomInput::default()
        }
        .checked()
        .is_err()
    );
}

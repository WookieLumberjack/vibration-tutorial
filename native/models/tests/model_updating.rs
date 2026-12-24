//! Model updating against the Python's (`tests/golden/model_updating.json`; `tests/golden.py`'s `model_updating` says
//! what it holds): the elliptic anti-alias filter and the Jacobian elliptic functions, the batch hammer test on the
//! app's draws (its blocks, H1, the modes found), the exact modes plus noise, the correlation of a wrong model with
//! each test, the sensitivities, the residuals and the updating's steps.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::filters::ellip_sos;
use vib_models::measurement::{
    Estimator, ImpactTest, Processing, Response, Window, estimate_blocks, impact_blocks, impact_draws, oversampling,
    settle_time,
};
use vib_models::modal::modal_analysis;
use vib_models::model_updating::{
    Errors, Kind, MIN_MAC, Residuals, Source, correlate, frequency_sensitivity, measure, pair, parameters, residual,
    sample_rate, update,
};
use vib_models::numeric::{ellipj, ellipkm1};
use vib_models::oma::{HAMMER_AVERAGES, HAMMER_BLOCK, HAMMER_NOISE, hammer_modes};

/// The hammer test's signals and fits pass through an FOH update, an 8-pole filter and LSCF, which round apart
/// from the Python's in the last digits; what's derived from the fixture's own numbers is held closer.
const SIGNAL: f64 = 1e-7;
const FIT: f64 = 1e-6;
const TIGHT: f64 = 1e-8; // the fixture keeps ten figures
const DRAWS: f64 = 1e-9;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "model_updating.json",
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

fn chain(v: &Value) -> ChainSystem {
    let n = flat(&v["m"]).len();
    ChainSystem::new(flat(&v["m"]), flat(&v["k"]), flat(&v["c"]), vec![0.0; n], 1.0).unwrap()
}

fn errors(v: &Value) -> Errors {
    Errors {
        mass: flat(&v["m"]),
        stiffness: flat(&v["k"]),
        damping: flat(&v["c"]),
    }
}

#[test]
fn the_elliptic_filter_and_functions_match_scipy() {
    let data = fixture();
    for f in data["filters"].as_array().unwrap() {
        let fs = number(&f["fs"]);
        let sos = ellip_sos(
            f["order"].as_u64().unwrap() as usize,
            number(&f["rp"]),
            number(&f["rs"]),
            number(&f["edge"]),
            fs,
        );
        let h: Vec<c64> = flat(&f["freqs"])
            .iter()
            .map(|&freq| {
                let zi = c64::from_polar(1.0, -std::f64::consts::TAU * freq / fs);
                sos.iter()
                    .map(|s| (s[0] + s[1] * zi + s[2] * zi * zi) / (1.0 + s[4] * zi + s[5] * zi * zi))
                    .product()
            })
            .collect();
        close(
            "the filter's response, re",
            &h.iter().map(|v| v.re).collect::<Vec<_>>(),
            &flat(&f["h"]["re"]),
            TIGHT,
        );
        close(
            "the filter's response, im",
            &h.iter().map(|v| v.im).collect::<Vec<_>>(),
            &flat(&f["h"]["im"]),
            TIGHT,
        );
    }
    let (us, ms) = (flat(&data["us"]), flat(&data["ms"]));
    let want = flat(&data["ellipj"]);
    let got: Vec<f64> = us
        .iter()
        .flat_map(|&u| {
            ms.iter().flat_map(move |&m| {
                let (sn, cn, dn, ph) = ellipj(u, m);
                [sn, cn, dn, ph]
            })
        })
        .collect();
    close("ellipj", &got, &want, TIGHT);
    let got: Vec<f64> = [1e-12, 1e-6, 0.01, 0.3, 0.9].iter().map(|&p| ellipkm1(p)).collect();
    close("ellipkm1", &got, &flat(&data["ellipkm1"]), TIGHT);
}

#[test]
fn the_batch_hammer_test_matches_the_python() {
    let data = fixture();
    let structure = chain(&data["structure"]);
    let result = modal_analysis(&structure).unwrap();
    let h = &data["hammer"];
    let fs = sample_rate(&result);
    assert_eq!(fs, number(&h["fs"]), "the sample rate");
    let seed = h["seed"].as_u64().unwrap();
    let test = ImpactTest {
        fs,
        block: HAMMER_BLOCK,
        averages: HAMMER_AVERAGES,
        input_dof: 0,
        tip_width: 0.05,
        force_level: 1.0,
    };
    assert_eq!(
        oversampling(&result, &test) as u64,
        h["oversample"].as_u64().unwrap(),
        "R"
    );
    close("the settling", &[settle_time(&result)], &[number(&h["settle"])], TIGHT);
    let mut draws = impact_draws(seed);
    let blocks = impact_blocks(&structure, &result, &test, &mut draws);
    for b in h["blocks"].as_array().unwrap() {
        let k = b["b"].as_u64().unwrap() as usize;
        let block = &blocks[k];
        let f: Vec<f64> = block.f.iter().step_by(37).copied().collect();
        let x: Vec<f64> = block.x.iter().step_by(37).flatten().copied().collect();
        close(&format!("block {k}'s force"), &f, &flat(&b["f"]), SIGNAL);
        close(&format!("block {k}'s displacements"), &x, &flat(&b["x"]), SIGNAL);
        close(
            &format!("block {k}'s force noise"),
            &block.nf[..8],
            &flat(&b["nf"]),
            DRAWS,
        );
        let nx: Vec<f64> = block.nx[..4].iter().flatten().copied().collect();
        close(&format!("block {k}'s sensors' noise"), &nx, &flat(&b["nx"]), DRAWS);
    }
    let processing = Processing {
        window: Window::ForceExponential,
        exp_end: 0.05,
        estimator: Estimator::H1,
        force_noise: 0.0,
        response_noise: HAMMER_NOISE,
    };
    let est = estimate_blocks(&blocks, &test.settings(), &processing, Response::Displacement).unwrap();
    for (row, line) in h["lines"].as_array().unwrap().iter().enumerate() {
        let k = line.as_u64().unwrap() as usize;
        close(
            &format!("H at line {k}"),
            &joint(&est.h[k]),
            &flat(&h["H"][row]),
            SIGNAL,
        );
        close(
            &format!("the coherence at line {k}"),
            &est.coherence[k],
            &flat(&h["coherence"][row]),
            SIGNAL,
        );
    }
    let mut draws = impact_draws(seed);
    let (modes, tau) = hammer_modes(&structure, &result, fs, &mut draws).unwrap();
    close("τ", &[tau], &[number(&h["tau"])], TIGHT);
    let want = h["modes"].as_array().unwrap();
    assert_eq!(modes.len(), want.len(), "the modes found");
    for (m, w) in modes.iter().zip(want) {
        close("a found fₙ", &[m.fn_hz()], &[number(&w["fn_hz"])], FIT);
        close("a found ζ", &[m.zeta()], &[number(&w["zeta"])], 1e-4);
        close("a found shape", &joint(&m.shape()), &flat(&w["shape"]), 1e-4);
    }
}

#[test]
fn correlation_and_updating_match_the_python() {
    let data = fixture();
    let structure = chain(&data["structure"]);
    let wrong = errors(&data["wrong"]);
    let sensors = vec![true, false, true];
    for (name, source, seed) in [("hammer", Source::Hammer, 3), ("exact", Source::Exact, 5)] {
        let w = &data["tests"][name];
        let test = measure(&structure, source, sensors.clone(), seed, None).unwrap();
        let tol = if source == Source::Hammer { 1e-4 } else { TIGHT };
        let modes = w["modes"].as_array().unwrap();
        assert_eq!(test.modes.len(), modes.len(), "{name}: the modes");
        for (m, want) in test.modes.iter().zip(modes) {
            close(
                &format!("{name}: fₙ"),
                &[m.fn_hz],
                &[number(&want["fn_hz"])],
                if source == Source::Hammer { FIT } else { TIGHT },
            );
            close(&format!("{name}: ζ"), &[m.zeta], &[number(&want["zeta"])], tol);
            close(
                &format!("{name}: a shape"),
                &joint(&m.shape),
                &flat(&want["shape"]),
                tol,
            );
        }
        let corr = correlate(&structure, &wrong, &test, MIN_MAC).unwrap();
        close(&format!("{name}: MACs"), &corr.macs.concat(), &flat(&w["macs"]), tol);
        close(
            &format!("{name}: auto-MAC"),
            &corr.auto_mac.concat(),
            &flat(&w["auto_mac"]),
            tol,
        );
        close(&format!("{name}: COMAC"), &corr.comac, &flat(&w["comac"]), tol);
        let pairs = w["pairs"].as_array().unwrap();
        assert_eq!(corr.pairs.len(), pairs.len(), "{name}: the pairs");
        for (p, want) in corr.pairs.iter().zip(pairs) {
            assert_eq!(
                (p.test as u64, p.model as u64),
                (want["test"].as_u64().unwrap(), want["model"].as_u64().unwrap())
            );
            close(
                &format!("{name}: a pair's error"),
                &[p.mac, p.f_model, p.error()],
                &[number(&want["mac"]), number(&want["f_model"]), number(&want["error"])],
                tol,
            );
        }
        let full = test.with_sensors(vec![true; 3]);
        let pairs: Vec<(usize, usize)> = corr.pairs.iter().map(|p| (p.test, p.model)).collect();
        for (label, what) in [
            (
                "frequencies",
                Residuals {
                    shapes: false,
                    ..Residuals::default()
                },
            ),
            ("shapes", Residuals::default()),
            (
                "damping",
                Residuals {
                    shapes: true,
                    damping: true,
                    shape_weight: 0.5,
                },
            ),
        ] {
            let r = residual(&structure, &wrong, &full, &pairs, &what).unwrap();
            close(
                &format!("{name}: residual, {label}"),
                &r,
                &flat(&w["residuals"][label]),
                tol,
            );
        }
        for (label, up) in w["updates"].as_object().unwrap() {
            let kinds: Vec<Kind> = up["kinds"]
                .as_array()
                .unwrap()
                .iter()
                .map(|k| match k.as_str().unwrap() {
                    "m" => Kind::Mass,
                    "k" => Kind::Spring,
                    _ => Kind::Damper,
                })
                .collect();
            let what = Residuals {
                shapes: up["shapes"].as_bool().unwrap(),
                damping: up["damping"].as_bool().unwrap(),
                ..Residuals::default()
            };
            let got = update(
                &structure,
                &wrong,
                &full,
                &parameters(3, &kinds),
                &what,
                number(&up["regularization"]),
                6,
            )
            .unwrap();
            let want_cost = flat(&up["cost"]);
            assert_eq!(got.history.len(), want_cost.len(), "{name}, {label}: the steps");
            // J by finite differences of 1e-6 carries the eigensolver's round-off a million times over
            let step_tol = if source == Source::Hammer { 1e-4 } else { 1e-5 };
            close(
                &format!("{name}, {label}: cost"),
                &got.history.iter().map(|i| i.cost).collect::<Vec<_>>(),
                &want_cost,
                step_tol,
            );
            close(
                &format!("{name}, {label}: θ"),
                &got.history.iter().flat_map(|i| i.theta.clone()).collect::<Vec<_>>(),
                &flat(&up["theta"]),
                step_tol,
            );
            close(
                &format!("{name}, {label}: singular values"),
                &got.history.iter().flat_map(|i| i.singular.clone()).collect::<Vec<_>>(),
                &flat(&up["singular"]),
                step_tol,
            );
            close(
                &format!("{name}, {label}: factors"),
                &got.factors(None),
                &flat(&up["factors"]),
                step_tol,
            );
        }
    }
    let model = wrong.model(&structure).unwrap();
    let params = parameters(3, &[Kind::Mass, Kind::Spring, Kind::Damper]);
    let s = frequency_sensitivity(&model, &modal_analysis(&model).unwrap(), &params);
    close("the sensitivities", &s.concat(), &flat(&data["sensitivity"]), TIGHT);
    let ties = pair(&[vec![0.9, 0.9], vec![0.9, 0.4]], &[1.0, 2.0], &[1.5, 2.5], MIN_MAC);
    let want = data["pair_ties"].as_array().unwrap();
    assert_eq!(ties.len(), want.len(), "tied pairs");
    for (p, w) in ties.iter().zip(want) {
        assert_eq!(
            (p.test as u64, p.model as u64),
            (w["test"].as_u64().unwrap(), w["model"].as_u64().unwrap()),
            "a tie"
        );
    }
}

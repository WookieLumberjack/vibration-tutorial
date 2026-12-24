//! Test planning's core against the Python's (`tests/golden/test_planning.json`; `tests/golden.py`'s `test_planning`
//! says what it holds): on four chains, the modes, each target count's shares and driving-point residues, every
//! placement with EfI's steps and its quality, and the ODS, its parts, spectrum and phase, and the spectrum's grid.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::test_planning as tp;

/// An eigensolve's and a solve's round-off against LAPACK's, past the fixture's ten figures.
const RTOL: f64 = 1e-8;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "test_planning.json",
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

fn indices(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}

fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

/// Complex rows as the fixture's [re…, im…] (`_joint`).
fn joint(z: &[Vec<c64>]) -> Vec<f64> {
    let re = z.iter().flat_map(|r| r.iter().map(|v| v.re));
    let im = z.iter().flat_map(|r| r.iter().map(|v| v.im));
    re.chain(im).collect()
}

#[test]
fn every_placement_and_the_ods_match_the_python() {
    let data = fixture();
    for (name, case) in data["cases"].as_object().unwrap() {
        let c = &case["chain"];
        let system = ChainSystem::new(
            flat(&c["masses"]),
            flat(&c["springs"]),
            flat(&c["dampers"]),
            vec![0.0; flat(&c["masses"]).len()],
            1.0,
        )
        .unwrap();
        let n = system.n();
        let (hz, phi) = tp::modes(&system).unwrap();
        close(&format!("{name}: hz"), &hz, &flat(&case["hz"]), RTOL);
        close(&format!("{name}: Φ"), &phi.concat(), &flat(&case["phi"]), RTOL);
        for (m, t) in case["targets"].as_object().unwrap() {
            let m: usize = m.parse().unwrap();
            let what = format!("{name}, {m} targets");
            let targets = tp::targets(&phi, m);
            close(
                &format!("{what}: shares"),
                &tp::shares(&targets),
                &flat(&t["shares"]),
                RTOL,
            );
            close(
                &format!("{what}: DPR"),
                &tp::driving_point_residue(&targets, &hz[..m]),
                &flat(&t["dpr"]),
                RTOL,
            );
            for p in t["placements"].as_array().unwrap() {
                let method = tp::Method::from_key(p["method"].as_str().unwrap()).unwrap();
                let keep = p["keep"].as_u64().unwrap() as usize;
                let hand = indices(&p["hand"]);
                let what = format!("{what}, {} keeping {keep} {hand:?}", method.name());
                let got = tp::place(&targets, &hz[..m], method, keep, &hand).unwrap();
                assert_eq!(got.sensors, indices(&p["sensors"]), "{what}: sensors");
                let steps = p["steps"].as_array().unwrap();
                assert_eq!(got.steps.len(), steps.len(), "{what}: steps");
                for (s, w) in got.steps.iter().zip(steps) {
                    assert_eq!(s.candidates, indices(&w[0]), "{what}: candidates");
                    close(&format!("{what}: a step's scores"), &s.score, &flat(&w[1]), RTOL);
                    assert_eq!(s.dropped as u64, w[2].as_u64().unwrap(), "{what}: dropped");
                }
                close(&format!("{what}: final"), &got.final_score, &flat(&p["final"]), RTOL);
                let q = tp::quality(&targets, &got.sensors);
                let wq = &p["quality"];
                // the information is a ratio of determinants: round-off where it's 0
                let info = number(&wq["information"]);
                assert!(
                    (q.information - info).abs() <= RTOL * info || (info < tp::SINGULAR && q.singular()),
                    "{what}: information {}, {info}",
                    q.information
                );
                let noise: Vec<f64> = q
                    .noise
                    .iter()
                    .map(|v| if v.is_infinite() { 1e300 } else { *v })
                    .collect();
                if info >= tp::SINGULAR * 10.0 {
                    close(&format!("{what}: noise"), &noise, &flat(&wq["noise"]), 1e-6);
                }
                close(
                    &format!("{what}: auto-MAC"),
                    &q.auto_mac.concat(),
                    &flat(&wq["auto_mac"]),
                    RTOL,
                );
                // a MAC is 0 … 1: held to that scale (orthogonal shapes' are round-off)
                let worst = number(&wq["worst"]);
                assert!((q.worst - worst).abs() <= RTOL, "{what}: worst {}, {worst}", q.worst);
            }
        }
        let o = &case["ods"];
        let (force, f) = (o["force"].as_u64().unwrap() as usize, number(&o["hz"]));
        let x = tp::ods(&system, force, f);
        close(
            &format!("{name}: ODS"),
            &joint(std::slice::from_ref(&x)),
            &flat(&o["x"]),
            RTOL,
        );
        close(
            &format!("{name}: parts"),
            &joint(&tp::ods_parts(&system, force, f).unwrap()),
            &flat(&o["parts"]),
            RTOL,
        );
        let at_mode = tp::ods_parts(&system, 0, hz[0] * 1.001).unwrap();
        close(
            &format!("{name}: parts at a mode"),
            &joint(&at_mode),
            &flat(&o["parts_at_mode"]),
            RTOL,
        );
        let sum: Vec<c64> = (0..n).map(|i| at_mode[i].iter().sum()).collect();
        let whole = tp::ods(&system, 0, hz[0] * 1.001);
        close(
            &format!("{name}: the parts add up"),
            &joint(&[sum]),
            &joint(&[whole]),
            1e-10,
        );
        let freqs = flat(&o["spectrum"]["freqs"]);
        close(
            &format!("{name}: spectrum"),
            &joint(&tp::ods_spectrum(&system, 0, &freqs)),
            &flat(&o["spectrum"]["x"]),
            RTOL,
        );
        close(
            &format!("{name}: at its phase"),
            &tp::at_phase(&x),
            &flat(&o["at_phase"]),
            RTOL,
        );
        close(
            &format!("{name}: grid"),
            &tp::spectrum_grid(&hz, 50),
            &flat(&case["grid"]),
            1e-9,
        );
    }
}

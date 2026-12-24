//! The Virtual modal test's identification against the Python's numbers (`tests/golden/identification.json`;
//! `tests/golden.py` says what it holds): on three FRF columns, the peaks, peak picking, the circle fit, LSCF's and
//! LSRF's stabilization, the automatic choice, LSFD (real and complex), the fitted FRF, the match with the exact
//! modes, the MACs, complexity and real-mode LSFD; SciPy's peaks and prominences; `%.3g`.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::identification::{
    Complexity, Identification, IdentifiedMode, Method, Stabilization, auto_select, circle_fit, complexity, find_peaks,
    find_peaks_prominent, g3, lscf, lsfd, lsrf, mac_matrix, match_modes, mode_indicator, peak_picking, real_mode_lsfd,
};
use vib_models::modal::modal_analysis;

const RTOL: f64 = 1e-6; // the fixture's own (tests/golden.py): LSFD sits on order-24 poles, its least squares no better
const CIRCLE_RTOL: f64 = 1e-5; // SciPy's trust region against Levenberg–Marquardt: the same minimum, to its tolerance
const NEAR_EXACT: f64 = 0.01; // a circle fit's mode this near an exact one is a mode, not a noise peak

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "identification.json",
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

fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

/// A complex array kept as {"re": …, "im": …}, flattened.
fn complex(v: &Value) -> Vec<c64> {
    flat(&v["re"])
        .into_iter()
        .zip(flat(&v["im"]))
        .map(|(a, b)| c64::new(a, b))
        .collect()
}

/// Each of `got` within `rtol` of the largest |want| (both parts scaled by the modulus: a residue's real part is
/// often tiny beside its imaginary one).
fn close_c(what: &str, got: &[c64], want: &Value, rtol: f64) {
    let want = complex(want);
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f64, |m, z| m.max(z.norm())).max(1e-300);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).norm() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn rows(v: &Value) -> Vec<Vec<c64>> {
    let re = v["re"].as_array().unwrap();
    let im = v["im"].as_array().unwrap();
    re.iter()
        .zip(im)
        .map(|(r, i)| flat(r).into_iter().zip(flat(i)).map(|(a, b)| c64::new(a, b)).collect())
        .collect()
}

fn chain(c: &Value) -> ChainSystem {
    let friction = if c["friction"].is_null() {
        vec![0.0; flat(&c["masses"]).len()]
    } else {
        flat(&c["friction"])
    };
    ChainSystem::new(
        flat(&c["masses"]),
        flat(&c["stiffness"]),
        flat(&c["damping"]),
        friction,
        c["static_ratio"].as_f64().unwrap_or(1.0),
    )
    .unwrap()
}

fn method(name: &str) -> Method {
    Method::from_name(name).unwrap_or_else(|| panic!("no method {name}"))
}

fn check_mode(what: &str, got: &IdentifiedMode, want: &Value, rtol: f64) {
    close_c(&format!("{what}.pole"), &[got.pole], &want["pole"], rtol);
    close_c(&format!("{what}.plus"), &got.plus, &want["plus"], rtol);
    close_c(&format!("{what}.minus"), &got.minus, &want["minus"], rtol);
}

fn check_identification(what: &str, got: &Identification, want: &Value, rtol: f64) {
    assert_eq!(got.method, method(want["method"].as_str().unwrap()), "{what}: method");
    let modes = want["modes"].as_array().unwrap();
    assert_eq!(got.modes.len(), modes.len(), "{what}: modes");
    for (k, (g, w)) in got.modes.iter().zip(modes).enumerate() {
        check_mode(&format!("{what}.modes[{k}]"), g, w, rtol);
    }
    close_c(&format!("{what}.upper"), &got.upper, &want["upper"], rtol);
    close_c(&format!("{what}.lower"), &got.lower, &want["lower"], rtol);
    let notes: Vec<String> = want["notes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap().to_string())
        .collect();
    assert_eq!(got.notes, notes, "{what}: notes");
}

/// The circle fit: its modes near an exact one to CIRCLE_RTOL; a noise peak's (its angles' fit with no clear
/// minimum, where SciPy and this stop apart) only there, and in the band.
fn check_circle(what: &str, got: &Identification, want: &Value, result: &vib_models::modal::ModalResult) {
    let modes = want["modes"].as_array().unwrap();
    assert_eq!(got.modes.len(), modes.len(), "{what}: modes");
    let exact: Vec<f64> = result
        .modes
        .iter()
        .filter_map(|m| m.damped.as_ref())
        .map(|d| d.fn_hz())
        .collect();
    for (k, (g, w)) in got.modes.iter().zip(modes).enumerate() {
        let fw = complex(&w["pole"])[0].norm() / std::f64::consts::TAU;
        if exact.iter().any(|f| (fw - f).abs() <= NEAR_EXACT * f) {
            check_mode(&format!("{what}.modes[{k}]"), g, w, CIRCLE_RTOL);
        } else {
            assert!(
                g.fn_hz() > 0.0 && g.zeta() > 0.0,
                "{what}.modes[{k}]: a noise peak's mode"
            );
        }
    }
    let notes: Vec<String> = want["notes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap().to_string())
        .collect();
    assert_eq!(got.notes, notes, "{what}: notes");
}

fn check_stab(what: &str, got: &Stabilization, want: &Value) {
    let orders: Vec<usize> = want["orders"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o.as_u64().unwrap() as usize)
        .collect();
    assert_eq!(got.orders, orders, "{what}: orders");
    for (k, order) in orders.iter().enumerate() {
        let w = &want["poles"][k];
        assert_eq!(got.poles[k].len(), complex(w).len(), "{what}: order {order}'s poles");
        close_c(&format!("{what}.poles[{order}]"), &got.poles[k], w, RTOL);
        let status: Vec<String> = got.status[k].iter().map(|s| format!("{s:?}").to_uppercase()).collect();
        let want_status: Vec<String> = want["status"][k]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap().to_string())
            .collect();
        assert_eq!(status, want_status, "{what}: order {order}'s stability");
        let runs: Vec<usize> = want["runs"][k]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(got.runs[k], runs, "{what}: order {order}'s runs");
    }
}

#[test]
fn identification_matches_the_python() {
    let fx = fixture();
    for name in ["chain", "close", "noisy"] {
        let case = &fx["cases"][name];
        let (i, o) = (&case["inputs"], &case["outputs"]);
        let system = chain(&i["chain"]);
        let freqs = flat(&i["freqs"]);
        let h = rows(&i["H"]);
        let band = (number(&i["band"][0]), number(&i["band"][1]));
        let order = i["order"].as_u64().unwrap() as usize;
        let what = |w: &str| format!("{name}.{w}");

        close(&what("indicator"), &mode_indicator(&h), &flat(&o["indicator"]), RTOL);
        let peaks = find_peaks(&freqs, &h, band, 6);
        let want = o["peaks"].as_array().unwrap();
        assert_eq!(peaks.len(), want.len(), "{name}: peaks");
        for (p, w) in peaks.iter().zip(want) {
            assert_eq!(p.index as u64, w["index"].as_u64().unwrap(), "{name}: a peak's line");
            assert_eq!(
                p.channel as u64,
                w["channel"].as_u64().unwrap(),
                "{name}: a peak's channel"
            );
            close(&what("peak zeta"), &[p.zeta], &[number(&w["zeta"])], RTOL);
        }
        check_identification(&what("peak"), &peak_picking(&freqs, &h, band, 6), &o["peak"], RTOL);
        let result = modal_analysis(&system).unwrap();
        check_circle(&what("circle"), &circle_fit(&freqs, &h, band, 6), &o["circle"], &result);

        let stab = lscf(&freqs, &h, band, order, true);
        check_stab(&what("lscf"), &stab, &o["lscf"]);
        check_stab(&what("lsrf"), &lsrf(&freqs, &h, band, 12, true), &o["lsrf"]);
        let chosen = auto_select(&stab);
        let want: Vec<(usize, usize)> = o["chosen"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| (c[0].as_u64().unwrap() as usize, c[1].as_u64().unwrap() as usize))
            .collect();
        assert_eq!(chosen, want, "{name}: the poles chosen");
        let poles: Vec<c64> = chosen.iter().map(|&(o, i)| stab.pole(o, i)).collect();
        let fitted = lsfd(&freqs, &h, band, &poles, true);
        check_identification(&what("lsfd"), &fitted, &o["lsfd"], RTOL);
        check_identification(
            &what("complex_lsfd"),
            &lsfd(&freqs, &h, band, &poles, false),
            &o["complex_lsfd"],
            RTOL,
        );
        let at: Vec<f64> = freqs.iter().skip(1).step_by(7).copied().collect();
        close_c(
            &what("synthesized"),
            &fitted.synthesize(&at).concat(),
            &o["synthesized"],
            RTOL,
        );
        check_identification(&what("shifted"), &fitted.shifted(0.3), &o["shifted"], RTOL);

        let matches = match_modes(&fitted.modes, &result, band.1, None);
        let want = o["matches"].as_array().unwrap();
        assert_eq!(matches.len(), want.len(), "{name}: matches");
        for (m, w) in matches.iter().zip(want) {
            assert_eq!(m.mode.map(|v| v as u64), w["mode"].as_u64(), "{name}: a match's mode");
            assert_eq!(
                m.identified.is_some(),
                !w["identified"].is_null(),
                "{name}: a match found"
            );
            close(&what("match mac"), &[m.mac], &[number(&w["mac"])], RTOL);
            if let Some(found) = &m.identified {
                check_mode(&what("match"), found, &w["identified"], RTOL);
            }
        }
        close(
            &what("mac"),
            &mac_matrix(&fitted.modes, &result, None).concat(),
            &flat(&o["mac"]),
            RTOL,
        );
        let at_two: Vec<IdentifiedMode> = fitted
            .modes
            .iter()
            .map(|m| IdentifiedMode {
                pole: m.pole,
                plus: vec![m.plus[0], m.plus[2]],
                minus: vec![m.minus[0], m.minus[2]],
            })
            .collect();
        close(
            &what("mac_at"),
            &mac_matrix(&at_two, &result, Some(&[0, 2])).concat(),
            &flat(&o["mac_at"]),
            RTOL,
        );
        for (k, (m, w)) in fitted.modes.iter().zip(o["complexity"].as_array().unwrap()).enumerate() {
            let Complexity { mpc, mpd, angle } = complexity(&m.shape());
            close(
                &what(&format!("complexity[{k}]")),
                &[mpc, mpd, angle],
                &[number(&w["mpc"]), number(&w["mpd"]), number(&w["angle"])],
                RTOL,
            );
        }
        let sel: Vec<usize> = (0..freqs.len())
            .filter(|&k| freqs[k] > 0.0 && freqs[k] >= band.0 && freqs[k] <= band.1)
            .collect();
        let f: Vec<f64> = sel.iter().map(|&k| freqs[k]).collect();
        let hs: Vec<Vec<c64>> = sel.iter().map(|&k| h[k].clone()).collect();
        let (modes, fit) = real_mode_lsfd(&f, &hs, &poles);
        for (k, (m, w)) in modes.iter().zip(o["real_modes"].as_array().unwrap()).enumerate() {
            check_mode(&what(&format!("real_modes[{k}]")), m, w, RTOL);
        }
        close_c(&what("real_fit"), &fit.concat(), &o["real_fit"], RTOL);
    }
}

#[test]
fn scipys_peaks_and_python_g() {
    let fx = fixture();
    let p = &fx["cases"]["peaks"];
    let (found, proms) = find_peaks_prominent(&flat(&p["inputs"]["x"]), 0.05);
    let want: Vec<usize> = p["outputs"]["peaks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    assert_eq!(found, want);
    close("prominences", &proms, &flat(&p["outputs"]["prominences"]), RTOL);
    let g = &fx["cases"]["g3"];
    for (v, t) in flat(&g["inputs"]["values"])
        .iter()
        .zip(g["outputs"]["text"].as_array().unwrap())
    {
        assert_eq!(g3(*v), t.as_str().unwrap(), "{v}");
    }
}

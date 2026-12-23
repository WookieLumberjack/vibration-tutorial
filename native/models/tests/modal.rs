//! Simulation & modal analysis's core against the Python's (`tests/golden/modal.json`; `tests/golden.py` says what it
//! holds): for each chain the undamped and exact damped modes, coupling, both modal coordinate maps, friction's
//! decay, the FRF and transmissibility, modal energies, element forces, a pluck and a drag; friction's
//! describing-function responses; the comparison with the approximation and two sweeps; pole matching; and the
//! presets. Texts exactly; numbers to RTOL of the largest in their array (a lone number, of itself or 1).

use std::path::PathBuf;

use faer::c64;
use serde_json::{Value, json};
use vib_kernels::linalg::Mat;
use vib_models::chain::{ChainSystem, drag_shape, element_forces, pluck_shape};
use vib_models::complex_modes::{Parameter, compare, complexity, match_poles, sweep, sweep_values};
use vib_models::describing::{friction_frf, friction_transmissibility};
use vib_models::modal::{
    complexified, frf, friction_decay, friction_zeta, log_decrement, mac, modal_analysis, modal_coordinate_map,
    modal_energies, transmissibility,
};
use vib_models::presets::{den_hartog, modal_mass, presets, without_absorber};

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "..", "tests", "golden", "modal.json"]
        .iter()
        .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

/// A number as the fixture writes it: a string where it isn't finite.
fn num(x: f64) -> Value {
    if x.is_nan() {
        json!("nan")
    } else if x.is_infinite() {
        json!(if x > 0.0 { "inf" } else { "-inf" })
    } else {
        json!(x)
    }
}

fn nums(xs: &[f64]) -> Value {
    Value::Array(xs.iter().map(|x| num(*x)).collect())
}

fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) if ["inf", "-inf", "nan"].contains(&s.as_str()) => s.parse().ok(),
        _ => None,
    }
}

fn leaves(v: &Value, out: &mut Vec<f64>) -> bool {
    match v {
        Value::Array(a) => a.iter().all(|x| leaves(x, out)),
        _ => number(v).map(|x| out.push(x)).is_some(),
    }
}

fn same_number(f: f64, w: f64, scale: f64) -> bool {
    if w.is_finite() {
        (f - w).abs() <= RTOL * scale
    } else {
        f == w || (f.is_nan() && w.is_nan())
    }
}

fn same(found: &Value, want: &Value, path: &str) {
    let (mut fw, mut ww) = (Vec::new(), Vec::new());
    if matches!(want, Value::Array(_)) && leaves(want, &mut ww) {
        assert!(leaves(found, &mut fw), "{path}: not numbers: {found}");
        assert_eq!(fw.len(), ww.len(), "{path}: lengths");
        let scale = ww
            .iter()
            .filter(|w| w.is_finite())
            .fold(0.0f64, |m, w| m.max(w.abs()))
            .max(1e-300);
        for (i, (f, w)) in fw.iter().zip(&ww).enumerate() {
            assert!(same_number(*f, *w, scale), "{path}[{i}]: {f} against {w} (of {scale})");
        }
        return;
    }
    if let Some(w) = number(want) {
        let f = number(found).unwrap_or_else(|| panic!("{path}: {found} against {w}"));
        assert!(same_number(f, w, w.abs().max(1.0)), "{path}: {f} against {w}");
        return;
    }
    match want {
        Value::Array(w) => {
            let f = found.as_array().unwrap_or_else(|| panic!("{path}: {found}"));
            assert_eq!(f.len(), w.len(), "{path}: lengths");
            for (i, (a, b)) in f.iter().zip(w).enumerate() {
                same(a, b, &format!("{path}[{i}]"));
            }
        }
        Value::Object(w) => {
            for (k, b) in w {
                let a = found.get(k).unwrap_or_else(|| panic!("{path}.{k}: missing"));
                same(a, b, &format!("{path}.{k}"));
            }
        }
        _ => assert_eq!(found, want, "{path}"),
    }
}

fn arr(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| number(x).unwrap()).collect()
}

fn pairs(xs: &[c64]) -> Value {
    Value::Array(xs.iter().map(|x| json!([num(x.re), num(x.im)])).collect())
}

fn pair(x: c64) -> Value {
    json!([num(x.re), num(x.im)])
}

fn rows(xs: &[Vec<c64>]) -> Value {
    Value::Array(xs.iter().map(|r| pairs(r)).collect())
}

fn mat(m: &Mat) -> Value {
    Value::Array((0..m.rows).map(|i| nums(m.row(i))).collect())
}

fn table(xs: &[Vec<f64>]) -> Value {
    Value::Array(xs.iter().map(|r| nums(r)).collect())
}

fn chain(c: &Value) -> ChainSystem {
    ChainSystem::new(
        arr(&c["masses"]),
        arr(&c["stiffness"]),
        arr(&c["damping"]),
        arr(&c["friction"]),
        number(&c["static_ratio"]).unwrap(),
    )
    .unwrap()
}

fn modal_case(s: &ChainSystem, c: &Value, free: bool) -> Value {
    let r = modal_analysis(s).unwrap();
    let n = s.n();
    let (x, v) = (arr(&c["x"]), arr(&c["v"]));
    let freqs = arr(&c["freqs"]);
    let (spring, damper) = element_forces(s, &x, &v);
    let mut case = json!({
        "modes": r.modes.iter().map(|m| json!({
            "omega_n": num(m.omega_n),
            "shape": nums(&m.shape),
            "mass_normalized": nums(&m.shape_mass_normalized),
            "zeta_modal": num(m.zeta_modal),
            "damped": m.damped.as_ref().map(|d| d.index),
        })).collect::<Vec<_>>(),
        "coupling": num(r.coupling),
        "proportional": r.is_proportional(),
        "classical_map": mat(&modal_coordinate_map(s, &r, false)),
        "friction_decay": nums(&friction_decay(s, &r)),
        "friction_zeta": nums(&friction_zeta(s, &r, 0.01)),
        "modal_energies": nums(&modal_energies(s, &r, &x, &v)),
        "element_forces": [nums(&spring), nums(&damper)],
        "pluck": nums(&pluck_shape(s, n - 1, 0.02)),
        "drag": nums(&drag_shape(s, &x, 0, 0.03)),
        "frf": rows(&frf(s, &freqs, n - 1)),
        "transmissibility": rows(&transmissibility(s, &freqs)),
    });
    if !free {
        case["complex_modes"] = Value::Array(
            r.complex_modes
                .iter()
                .map(|m| {
                    json!({
                        "index": m.index,
                        "eigenvalue": pair(m.eigenvalue),
                        "shape": pairs(&m.shape),
                        "state_vector": pairs(&m.state_vector),
                        "conjugate": m.conjugate,
                        "zeta": num(if m.zeta().abs() < 1e-12 { 0.0 } else { m.zeta() }),
                        "fd_hz": num(m.fd_hz()),
                    })
                })
                .collect(),
        );
        case["overdamped_roots"] = nums(&r.overdamped_roots());
        case["complex_map"] = mat(&modal_coordinate_map(s, &r, true));
    }
    case
}

#[test]
fn every_chain_s_modes_responses_and_shapes() {
    let f = fixture();
    for (name, c) in f["chains"].as_object().unwrap() {
        let s = chain(c);
        let mut found = modal_case(&s, c, name == "free");
        for input in [
            "masses",
            "stiffness",
            "damping",
            "friction",
            "static_ratio",
            "x",
            "v",
            "freqs",
        ] {
            found[input] = c[input].clone(); // what the case was given
        }
        same(&found, c, name);
    }
}

#[test]
fn friction_s_describing_function_responses() {
    let f = fixture();
    let s = chain(&f["chains"]["friction"]);
    let freqs = arr(&f["chains"]["friction"]["freqs"]);
    for amplitude in [2.0, 6.0] {
        for (name, resp) in [
            ("frf", friction_frf(&s, &freqs, 2, amplitude)),
            (
                "transmissibility",
                friction_transmissibility(&s, &freqs, amplitude * 0.005),
            ),
        ] {
            let key = format!("{name} {amplitude:.1}");
            let found = json!({"X": rows(&resp.x), "stuck": resp.stuck, "converged": resp.converged});
            same(&found, &f["describing"][&key], &key);
        }
    }
}

#[test]
fn the_exact_modes_against_the_approximation_and_the_sweeps() {
    let f = fixture();
    let graded = chain(&f["chains"]["graded"]);
    let over = chain(&f["chains"]["overdamped"]);
    let mut compared = Vec::new();
    for s in [&graded, &over] {
        for c in compare(&modal_analysis(s).unwrap()) {
            compared.push(json!({
                "index": c.index,
                "fn_hz": num(c.fn_hz),
                "zeta_approx": num(c.zeta_approx),
                "approx": pair(c.approx()),
                "exact": c.exact.map(pair),
                "mac": num(c.mac),
                "mpc": c.measures.map(|m| num(m.mpc)),
                "mpd": c.measures.map(|m| num(m.mpd)),
            }));
        }
    }
    same(&Value::Array(compared), &f["compare"], "compare");
    for (label, parameter, element, points) in [
        ("damper", Parameter::Damper, 1, 161),
        ("spring", Parameter::Spring, 0, 21),
    ] {
        let values = sweep_values(&graded, parameter, element, points);
        let sw = sweep(&graded, parameter, element, values).unwrap();
        let found = json!({
            "values": nums(&sw.values),
            "poles": rows(&sw.poles),
            "roots": table(&sw.roots),
            "fn": table(&sw.fn_hz),
            "zeta_exact": table(&sw.zeta_exact),
            "zeta_approx": table(&sw.zeta_approx),
            "mpc": table(&sw.mpc),
            "mpd": table(&sw.mpd),
            "peaks": (0..graded.n()).map(|k| { let (a, b) = sw.peak(k); json!([num(a), num(b)]) }).collect::<Vec<_>>(),
        });
        same(&found, &f["sweeps"][label], label);
    }
}

#[test]
fn matching_complexity_and_the_small_formulas() {
    let f = fixture();
    let poles = [c64::new(-1.0, 10.0), c64::new(-0.5, 31.0), c64::new(-3.0, 20.0)];
    let reference = [
        c64::new(-0.4, 30.0),
        c64::new(-1.2, 9.0),
        c64::new(-2.0, 21.0),
        c64::new(-9.0, 50.0),
    ];
    let (a, b) = match_poles(&poles, &reference);
    let (c, d) = match_poles(&reference, &poles);
    assert_eq!(json!([[a, b], [c, d]]), f["match_poles"]);
    let shape = [
        c64::new(1.0, 0.0),
        c64::new(0.4, -0.2),
        c64::new(-0.7, 0.05),
        c64::new(0.0, 0.1),
    ];
    let k = complexity(&shape);
    same(
        &json!({"mpc": num(k.mpc), "mpd": num(k.mpd), "angle": num(k.angle)}),
        &json!({
        "mpc": f["complexity"]["mpc"], "mpd": f["complexity"]["mpd"], "angle": f["complexity"]["angle"]}),
        "complexity",
    );
    let other = complexified(&[0.9, 0.5, -0.6, 0.0]);
    same(&num(mac(&shape, &other)), &f["mac"], "mac");
    let decrements: Vec<f64> = [0.0, 0.02, 0.5, 1.0, 1.5, -0.1]
        .iter()
        .map(|z| log_decrement(*z))
        .collect();
    same(&nums(&decrements), &f["log_decrement"], "log_decrement");
    let dh: Vec<Value> = [0.01, 0.05, 0.2]
        .iter()
        .map(|mu| {
            let (a, b) = den_hartog(*mu);
            json!([a, b])
        })
        .collect();
    same(&Value::Array(dh), &f["den_hartog"], "den_hartog");
    let uniform = chain(&f["chains"]["uniform"]);
    let mm: Vec<f64> = (0..4).map(|r| modal_mass(&uniform, r, 3).unwrap()).collect();
    same(&nums(&mm), &f["modal_mass"], "modal_mass");
}

#[test]
fn the_presets() {
    let f = fixture();
    let found: Vec<Value> = presets()
        .unwrap()
        .iter()
        .map(|p| {
            json!({
                "name": p.name,
                "summary": p.summary,
                "masses": nums(p.system.masses()),
                "stiffness": nums(p.system.stiffness()),
                "damping": nums(p.system.damping()),
                "force": {
                    "target": p.force.target,
                    "kind": format!("{:?}", p.force.kind).to_uppercase(),
                    "amplitude": num(p.force.amplitude),
                    "freq_hz": num(p.force.freq_hz),
                    "base": p.force.base,
                    "base_amplitude": num(p.force.base_amplitude),
                },
                "absorber": p.absorber,
                "without": without_absorber(&p.system).unwrap().map(|s| nums(s.masses())),
            })
        })
        .collect();
    same(&Value::Array(found), &f["presets"], "presets");
}

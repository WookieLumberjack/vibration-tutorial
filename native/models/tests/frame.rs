//! The Frame builder's model and forced response against the Python's numbers (`tests/golden/frame.json`;
//! `tests/golden.py` says what it holds): each frame's matrices, its first element's local matrices, its modes and
//! their energy shares, the member forces and a member's curve under mode 1; Rayleigh's α, β; both models' modes, the
//! real roots, whether it's proportional; the FRF and the three loads' responses; the frames that can't be solved;
//! the editing. The exact poles come from a general eigensolver on a stiff state matrix, good to ~1e-8 of the
//! largest in NumPy as in faer: what comes of them is compared to 1e-6.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::frame::{
    self as fr, Element, Frame, Kind, Material, Node, Section, Shape, Support, Theory, assemble, local, member_curve,
    member_forces, modes,
};
use vib_models::frame_response::{self as frr, Load, LoadKind};

fn fixture() -> Value {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "..", "tests", "golden", "frame.json"]
        .iter()
        .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {s}")),
        Value::Null => f64::NAN,
        Value::Bool(b) => f64::from(*b),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

fn complex(v: &Value) -> Vec<c64> {
    let (re, im) = (flat(&v["re"]), flat(&v["im"]));
    re.iter().zip(&im).map(|(r, i)| c64::new(*r, *i)).collect()
}

/// Close to `want` within `rtol` of the largest |want| (NaN matching NaN).
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(
        got.len(),
        want.len(),
        "{what}: {} values, the Python has {}",
        got.len(),
        want.len()
    );
    let scale = want
        .iter()
        .filter(|x| x.is_finite())
        .fold(0.0f64, |m, x| m.max(x.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: {g}, the Python's NaN");
            continue;
        }
        assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn close_c(what: &str, got: &[c64], want: &[c64], rtol: f64) {
    let scale = want.iter().fold(0.0f64, |m, x| m.max(x.norm())).max(1e-300);
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).norm() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn material(v: &Value) -> Material {
    let name = v["name"].as_str().unwrap();
    let m = fr::MATERIALS
        .into_iter()
        .find(|m| m.name == name)
        .expect("a material of the page's");
    assert_eq!(
        (m.e, m.nu, m.rho),
        (number(&v["E"]), number(&v["nu"]), number(&v["rho"]))
    );
    m
}

fn section(v: &Value) -> Section {
    Section {
        shape: if v["shape"] == "TUBE" {
            Shape::Tube
        } else {
            Shape::Rectangle
        },
        depth: number(&v["depth"]),
        width: number(&v["width"]),
        wall: number(&v["wall"]),
    }
}

/// A frame from its plain form (`core/plain.py`).
fn frame(v: &Value) -> Frame {
    let nodes = v["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| {
            Node::new(
                number(&n["x"]),
                number(&n["y"]),
                Support::from_key(n["support"].as_str().unwrap()).unwrap(),
            )
        })
        .collect();
    let elements = v["elements"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| Element {
            kind: Kind::from_key(e["kind"].as_str().unwrap()).unwrap(),
            i: e["i"].as_u64().unwrap() as usize,
            j: e["j"].as_u64().map(|j| j as usize),
            material: material(&e["material"]),
            section: section(&e["section"]),
            value: number(&e["value"]),
            inertia: number(&e["inertia"]),
            anchor: e["anchor"].as_array().map(|a| (number(&a[0]), number(&a[1]))),
        })
        .collect();
    Frame {
        nodes,
        elements,
        lumped: v["lumped"].as_bool().unwrap(),
        theory: if v["theory"] == "TIMOSHENKO" {
            Theory::Timoshenko
        } else {
            Theory::Euler
        },
        zeta: number(&v["zeta"]),
    }
}

/// The same frame, its numbers to the fixture's ten digits.
fn same(what: &str, got: &Frame, want: &Frame) {
    let round = |f: &Frame| {
        let r = |x: f64| {
            if x == 0.0 {
                0.0
            } else {
                format!("{x:.9e}").parse::<f64>().unwrap()
            }
        };
        let mut f = f.clone();
        for n in &mut f.nodes {
            (n.x, n.y) = (r(n.x), r(n.y));
        }
        for e in &mut f.elements {
            e.value = r(e.value);
            e.anchor = e.anchor.map(|(x, y)| (r(x), r(y)));
        }
        f
    };
    assert_eq!(round(got), round(want), "{what}");
}

fn bools(v: &Value) -> Vec<bool> {
    v.as_array().unwrap().iter().map(|b| b.as_bool().unwrap()).collect()
}

fn columns(m: &vib_kernels::linalg::Mat, cols: std::ops::Range<usize>) -> Vec<f64> {
    (0..m.rows)
        .flat_map(|i| cols.clone().map(move |c| (i, c)))
        .map(|(i, c)| m.at(i, c))
        .collect()
}

#[test]
fn every_frame_matches_the_python() {
    let fx = fixture();
    let cases = fx["cases"]["frames"].as_object().unwrap();
    assert!(cases.len() >= 15);
    for (name, case) in cases {
        let f = frame(&case["frame"]);
        let a = assemble(&f);
        let trace = |m: &vib_kernels::linalg::Mat| (0..m.rows).map(|i| m.at(i, i)).sum::<f64>();
        close(
            &format!("{name}: traces"),
            &[trace(&a.m), trace(&a.c), trace(&a.k)],
            &flat(&case["traces"]),
            1e-9,
        );
        assert_eq!(a.fixed, bools(&case["fixed"]), "{name}: fixed");
        assert_eq!(a.unused, bools(&case["unused"]), "{name}: unused");
        let part = local(&f, 0);
        let l = &case["local"];
        assert_eq!(
            part.dofs,
            l["dofs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_u64().unwrap() as usize)
                .collect::<Vec<_>>()
        );
        close(&format!("{name}: local k"), &part.k.data, &flat(&l["k"]), 1e-9);
        close(&format!("{name}: local m"), &part.m.data, &flat(&l["m"]), 1e-9);
        close(&format!("{name}: local T"), &part.t.data, &flat(&l["T"]), 1e-9);
        close(&format!("{name}: φ"), &[part.phi], &[number(&l["phi"])], 1e-9);

        let m = modes(&f, Some(&a)).unwrap();
        close(&format!("{name}: Hz"), &m.hz, &flat(&case["hz"]), 1e-8);
        assert_eq!(
            m.mechanisms as u64,
            case["mechanisms"].as_u64().unwrap(),
            "{name}: mechanisms"
        );
        assert_eq!(
            m.condensed as u64,
            case["condensed"].as_u64().unwrap(),
            "{name}: condensed"
        );
        let shown = m.hz.len().min(6);
        // a mechanism's shares are round-off over round-off: written as 0
        let share = |k: usize, row: &[f64]| if k < m.mechanisms { 0.0 } else { row[k] };
        let energy: Vec<f64> = m
            .energy
            .iter()
            .flat_map(|row| (0..shown).map(|k| share(k, row)).collect::<Vec<_>>())
            .collect();
        close(&format!("{name}: energy"), &energy, &flat(&case["energy"]), 1e-7);
        let first = m.mechanisms;
        let last = (first + 3).min(m.hz.len());
        close(
            &format!("{name}: shapes"),
            &columns(&m.shapes, first..last),
            &flat(&case["shapes"]),
            1e-6,
        );
        let q: Vec<f64> = (0..f.n_dof()).map(|i| m.shapes.at(i, first) * 1e-3).collect();
        let forces: Vec<f64> = member_forces(&a, &q).into_iter().flatten().collect();
        close(&format!("{name}: forces"), &forces, &flat(&case["forces"]), 1e-6);
        if let Some(curve) = case.get("curve") {
            let k = f.elements.iter().position(|e| e.kind.member()).unwrap();
            let (x, y) = member_curve(&f, k, &q, 9);
            close(&format!("{name}: curve"), &[x, y].concat(), &flat(curve), 1e-9);
        }
        let (alpha, beta) = frr::rayleigh(f.zeta, &m.hz);
        close(
            &format!("{name}: Rayleigh"),
            &[alpha, beta],
            &flat(&case["rayleigh"]),
            1e-9,
        );

        let fm = frr::formulations(&f, Some(&a), Some(&m)).unwrap();
        for (r, want) in case["modes"].as_array().unwrap().iter().enumerate() {
            let d = &fm.modes[r];
            let zc = if d.zeta_conventional.abs() < 1e-12 {
                0.0
            } else {
                d.zeta_conventional
            };
            let wc = number(&want["zeta"]);
            assert!(
                (zc.is_nan() && wc.is_nan()) || (zc - wc).abs() <= 1e-7 * wc.abs().max(1e-12),
                "{name}: mode {r} ζ {zc}, the Python's {wc}"
            );
            close(
                &format!("{name}: mode {r} f exact"),
                &[d.hz_exact()],
                &[number(&want["hz_exact"])],
                1e-6,
            );
            let z = d.zeta_exact();
            let z = if z.abs() < 1e-6 { 0.0 } else { z };
            let wz = number(&want["zeta_exact"]);
            assert!(
                (z.is_nan() && wz.is_nan()) || (z - wz).abs() <= 1e-6,
                "{name}: mode {r} ζ exact {z}, the Python's {wz}"
            );
            match d.measures {
                Some(c) => close(
                    &format!("{name}: mode {r} MPC"),
                    &[c.mpc],
                    &[number(&want["mpc"])],
                    1e-6,
                ),
                None => assert!(want["mpc"].is_null(), "{name}: mode {r} has no pair"),
            }
        }
        close(&format!("{name}: roots"), &fm.roots, &flat(&case["roots"]), 1e-6);
        assert_eq!(
            fm.proportional,
            case["proportional"].as_bool().unwrap(),
            "{name}: proportional"
        );
        assert_eq!(
            vec![fm.exact.size() as f64, fm.conventional.size() as f64],
            flat(&case["states"]),
            "{name}: states"
        );

        let ld = &case["load"];
        let load = Load {
            node: ld["node"].as_u64().unwrap() as usize,
            dof: ld["dof"].as_u64().unwrap() as usize,
            kind: LoadKind::Impulse,
            size: number(&ld["size"]),
            hz: number(&ld["hz"]),
        };
        let out = case["out"].as_u64().unwrap() as usize;
        let grid = frr::frf_grid(&m.hz, frr::FRF_POINTS);
        let g = &case["grid"];
        assert_eq!(grid.len() as f64, number(&g[0]), "{name}: grid size");
        let every: Vec<f64> = grid.iter().step_by(97).copied().collect();
        close(&format!("{name}: grid"), &every, &flat(&g[3]), 1e-9);
        let sample = flat(&case["frf"]["freqs"]);
        let got = frr::frf(&fm.exact, &sample, load.index(), out).unwrap();
        close_c(
            &format!("{name}: FRF exact"),
            &got,
            &complex(&case["frf"]["exact"]),
            1e-6,
        );
        let got = frr::frf(&fm.conventional, &sample, load.index(), out).unwrap();
        close_c(
            &format!("{name}: FRF conventional"),
            &got,
            &complex(&case["frf"]["conventional"]),
            1e-6,
        );
        for kind in frr::LOAD_KINDS {
            let run = &case["responses"][kind.key()];
            let ld = Load {
                kind,
                hz: m.hz[m.mechanisms] * 0.8,
                ..load
            };
            let t: Vec<f64> = frr::record(&m.hz, &ld).into_iter().take(601).collect();
            close(
                &format!("{name}: {kind:?} times"),
                &[t[0], t[600]],
                &flat(&run["t"])[..2],
                1e-9,
            );
            for (model, key) in [(&fm.exact, "exact"), (&fm.conventional, "conventional")] {
                let x = frr::response(model, &ld, &t);
                let got: Vec<f64> = x.iter().step_by(100).map(|row| row[out]).collect();
                close(&format!("{name}: {kind:?} {key}"), &got, &flat(&run[key]), 1e-6);
            }
        }
    }
}

#[test]
fn the_frames_that_cant_be_solved_say_why() {
    let fx = fixture();
    for (name, case) in fx["cases"]["errors"].as_object().unwrap() {
        let f = frame(&case["frame"]);
        let got = frr::formulations(&f, None, None).err();
        assert_eq!(got.as_deref(), case["error"].as_str(), "{name}");
    }
}

#[test]
fn editing_matches_the_python() {
    let fx = fixture();
    let e = &fx["cases"]["editing"];
    let p = frame(&e["frame"]);
    same(
        "portal",
        &p,
        &fr::portal(2.0, 1.5, 1, fr::SQUARE_50, fr::SQUARE_50, Support::Clamped),
    );
    same("divided", &p.divide(1, 3), &frame(&e["divided"]));
    same(
        "without node",
        &p.divide(1, 3).without_node(4),
        &frame(&e["without node"]),
    );
    let at = e["node at"].as_array().unwrap();
    assert_eq!(p.node_at(2.0, 1.5, 1e-9), at[0].as_u64().map(|i| i as usize));
    assert_eq!(p.node_at(1.0, 1.0, 1e-9), at[1].as_u64().map(|i| i as usize));
    let x = fr::storeys(2, 1.5, 1.0, fr::COLUMN, fr::FLOOR, 100.0, 2).extent();
    close("extent", &[x.0, x.1, x.2, x.3], &flat(&e["extent"]), 1e-9);
    let labels: Vec<String> = [0, 4, 8, 11].into_iter().map(fr::dof_label).collect();
    let want: Vec<String> = e["labels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect();
    assert_eq!(labels, want);
}

#[test]
fn the_presets_are_the_pythons() {
    let fx = fixture();
    let cases = &fx["cases"]["frames"];
    let tube = Section {
        shape: Shape::Tube,
        depth: 0.06,
        width: 0.06,
        wall: 0.005,
    };
    same(
        "cantilever",
        &fr::cantilever(1.0, 4, fr::SQUARE_50, fr::STEEL),
        &frame(&cases["cantilever"]["frame"]),
    );
    same(
        "tube",
        &fr::cantilever(1.2, 3, tube, fr::ALUMINIUM),
        &frame(&cases["tube aluminum"]["frame"]),
    );
    same(
        "simply supported",
        &fr::simply_supported(2.0, 5, fr::SQUARE_50, fr::STEEL),
        &frame(&cases["simply supported"]["frame"]),
    );
    same(
        "portal",
        &fr::portal(2.0, 1.5, 2, fr::SQUARE_50, Section::rect(0.08, 0.05), Support::Clamped),
        &frame(&cases["portal"]["frame"]),
    );
    same(
        "warren",
        &fr::warren(4, 1.0, 0.8, fr::SQUARE_50),
        &frame(&cases["warren"]["frame"]),
    );
    same(
        "storeys",
        &fr::storeys(2, 1.5, 1.0, fr::COLUMN, fr::FLOOR, 100.0, 2),
        &frame(&cases["storeys"]["frame"]),
    );
}

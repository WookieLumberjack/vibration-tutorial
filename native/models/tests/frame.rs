//! The Frame builder's model and forced response against the Python's numbers (`tests/golden/frame.json`;
//! `tests/golden.py` says what it holds): each frame's matrices, its first element's local matrices, its modes and
//! their energy shares, the member forces and a member's curve under mode 1; Rayleigh's α, β; both models' modes, the
//! real roots, whether it's proportional; the FRF and the three loads' responses; the frames that can't be solved;
//! the editing. The exact poles come from a general eigensolver on a stiff state matrix, good to ~1e-8 of the
//! largest in NumPy as in faer: what comes of them is compared to 1e-6.

use crate::frame_plain;

use frame_plain::{bools, close, close_c, complex, fixture, flat, frame, number, same};
use vib_models::frame::{self as fr, Section, Shape, Support, assemble, local, member_curve, member_forces, modes};
use vib_models::frame_response::{self as frr, Load, LoadKind};

fn columns(m: &vib_kernels::linalg::Mat, cols: std::ops::Range<usize>) -> Vec<f64> {
    (0..m.rows)
        .flat_map(|i| cols.clone().map(move |c| (i, c)))
        .map(|(i, c)| m.at(i, c))
        .collect()
}

#[test]
fn every_frame_matches_the_python() {
    let fx = fixture("frame.json");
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
    let fx = fixture("frame.json");
    for (name, case) in fx["cases"]["errors"].as_object().unwrap() {
        let f = frame(&case["frame"]);
        let got = frr::formulations(&f, None, None).err();
        assert_eq!(got.as_deref(), case["error"].as_str(), "{name}");
    }
}

#[test]
fn editing_matches_the_python() {
    let fx = fixture("frame.json");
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
    let fx = fixture("frame.json");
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

/// The square problem's case (#1073 PRB-3): the Things to try's square of bars braced by a diagonal from a pinned
/// corner has no mechanism left, its first mode at 277 Hz; unbraced it folds (one at 0 Hz).
#[test]
fn the_braced_square_has_no_mechanism_and_its_first_mode_at_277_hz() {
    use vib_models::frame::{Element, Kind};
    let square = vib_models::frame_problems::square();
    assert_eq!(modes(&square, None).unwrap().mechanisms, 1);
    let braced = square.with_element(Element::new(Kind::Bar, 0, Some(2)));
    let m = modes(&braced, None).unwrap();
    assert_eq!(m.mechanisms, 0);
    assert_eq!(format!("{:.0}", m.hz[0]), "277");
}

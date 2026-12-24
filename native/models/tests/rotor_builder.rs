//! The Rotor builder's model against the Python's numbers (`tests/golden/rotor_builder_model.json`; `tests/golden.py`
//! says what it holds): every trial's rotor's mesh, matrices, loads and parts, its modes at three speeds in full and
//! in the Ritz basis, its slowest mode, a sweep with its criticals and onset, the unbalance response and the
//! deflection; the edits; and what the check says of a rotor it can't work out.

use std::path::PathBuf;

use faer::Mat;
use serde_json::Value;
use vib_models::fluid_bearing::JournalBearing;
use vib_models::frame::{MATERIALS, Material};
use vib_models::magnetic_bearing::MagneticBearing;
use vib_models::rotor_builder::{
    self as rb, AnyPart, Bearing, BearingKind, DISC_LIBRARY, Disc, Pedestal, RPM, Rotor, Seal, Section, Theory,
    WhirlModes,
};
use vib_models::rotor_builder_sweep as rs;

const RTOL: f64 = 1e-6;

fn fixture(name: &str) -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        &format!("{name}.json"),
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

fn close_to(found: &[f64], want: &[f64], scale: f64, rtol: f64, what: &str) {
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    for (i, (f, w)) in found.iter().zip(want).enumerate() {
        let same = (f.is_nan() && w.is_nan()) || f == w || (f - w).abs() <= rtol * scale;
        assert!(same, "{what}[{i}]: {f} against {w} (of {scale})");
    }
}

fn close(found: &[f64], want: &[f64], what: &str) {
    let scale = want
        .iter()
        .filter(|w| w.is_finite())
        .fold(0.0_f64, |m, w| m.max(w.abs()));
    close_to(found, want, scale, RTOL, what);
}

/// Damping ratios, kept to 1e-6 in the fixture: to 2e-6 absolute.
fn ratio_close(found: &[f64], want: &[f64], what: &str) {
    close_to(found, want, 1.0, 2e-6, what);
}

/// Whirl ratios, in [-1, 1], to 1e-5 of 1 (as `tests/rotor.rs`' `whirl_close`): a close pair's shapes, so its
/// whirls, are to about 1e-6 from either solver.
fn whirl_close(found: &[f64], want: &[f64], what: &str) {
    close_to(found, want, 1.0, 1e-5, what);
}

fn mat(m: &Mat<f64>) -> Vec<f64> {
    (0..m.nrows())
        .flat_map(|i| (0..m.ncols()).map(move |j| m[(i, j)]))
        .collect()
}

fn material(v: &Value) -> Material {
    let name = v["name"].as_str().unwrap();
    let m = MATERIALS
        .iter()
        .find(|m| m.name == name)
        .unwrap_or_else(|| panic!("no material {name}"));
    assert_eq!(m.e, number(&v["E"]));
    *m
}

fn film(j: &Value) -> JournalBearing {
    JournalBearing {
        length: number(&j["length"]),
        diameter: number(&j["diameter"]),
        clearance: number(&j["clearance"]),
        viscosity: number(&j["viscosity"]),
        load: number(&j["load"]),
    }
}

fn magnet(j: &Value) -> MagneticBearing {
    MagneticBearing {
        gap: number(&j["gap"]),
        bias: number(&j["bias"]),
        area: number(&j["area"]),
        turns: number(&j["turns"]) as u32,
        kp: number(&j["kp"]),
        ki: number(&j["ki"]),
        kd: number(&j["kd"]),
        filter_hz: number(&j["filter_hz"]),
        amplifier_hz: number(&j["amplifier_hz"]),
    }
}

/// The Python's `Rotor`, from its plain form.
fn rotor(v: &Value) -> Rotor {
    let list = |k: &str| v[k].as_array().unwrap().clone();
    let f = |o: &Value, k: &str| number(&o[k]);
    Rotor {
        sections: list("sections")
            .iter()
            .map(|s| {
                Section::new(
                    f(s, "length"),
                    f(s, "outer"),
                    f(s, "inner"),
                    material(&s["material"]),
                    f(s, "elements") as usize,
                )
            })
            .collect(),
        discs: list("discs")
            .iter()
            .map(|d| Disc {
                z: f(d, "z"),
                mass: f(d, "mass"),
                ip: f(d, "ip"),
                id: f(d, "id"),
                diameter: f(d, "diameter"),
                thickness: f(d, "thickness"),
                name: d["name"].as_str().unwrap().into(),
                unbalance: f(d, "unbalance"),
                unbalance_angle: f(d, "unbalance_angle"),
            })
            .collect(),
        bearings: list("bearings")
            .iter()
            .map(|b| Bearing {
                z: f(b, "z"),
                kind: match b["kind"].as_str().unwrap() {
                    "SPRINGS" => BearingKind::Springs,
                    "FILM" => BearingKind::Film,
                    "MAGNET" => BearingKind::Magnet,
                    k => panic!("{k}"),
                },
                kxx: f(b, "kxx"),
                kyy: f(b, "kyy"),
                kxy: f(b, "kxy"),
                kyx: f(b, "kyx"),
                cxx: f(b, "cxx"),
                cyy: f(b, "cyy"),
                film: film(&b["film"]),
                magnet: magnet(&b["magnet"]),
                pedestal: (!b["pedestal"].is_null()).then(|| {
                    let p = &b["pedestal"];
                    Pedestal {
                        mx: f(p, "mx"),
                        my: f(p, "my"),
                        kx: f(p, "kx"),
                        ky: f(p, "ky"),
                        cx: f(p, "cx"),
                        cy: f(p, "cy"),
                    }
                }),
            })
            .collect(),
        seals: list("seals")
            .iter()
            .map(|s| Seal {
                z: f(s, "z"),
                k: f(s, "k"),
                c: f(s, "c"),
                swirl: f(s, "swirl"),
                mass: f(s, "mass"),
            })
            .collect(),
        theory: match v["theory"].as_str().unwrap() {
            "TIMOSHENKO" => Theory::Timoshenko,
            _ => Theory::Rayleigh,
        },
        gravity: number(&v["gravity"]),
        internal: number(&v["internal"]),
    }
}

fn same_rotor(found: &Rotor, want: &Value, what: &str) {
    let w = rotor(want);
    assert_eq!(found.sections.len(), w.sections.len(), "{what}: sections");
    for (a, b) in found.sections.iter().zip(&w.sections) {
        close(
            &[a.length, a.outer, a.inner],
            &[b.length, b.outer, b.inner],
            &format!("{what}: a section"),
        );
        assert_eq!(
            (a.elements, a.material.name),
            (b.elements, b.material.name),
            "{what}: a section's elements"
        );
    }
    for kind in rb::PART_KINDS {
        close(
            &found.part_zs(kind),
            &w.part_zs(kind),
            &format!("{what}: the {kind}s' places"),
        );
    }
}

fn same_modes(m: &WhirlModes, w: &Value, what: &str) {
    let k = flat(&w["hz"]).len();
    assert_eq!(m.hz.len(), number(&w["count"]) as usize, "{what}: how many");
    close(&m.hz[..k], &flat(&w["hz"]), &format!("{what}: f"));
    ratio_close(&m.zeta[..k], &flat(&w["zeta"]), &format!("{what}: ζ"));
    whirl_close(&m.whirl[..k], &flat(&w["whirl"]), &format!("{what}: whirl"));
    assert_eq!(m.rigid, number(&w["rigid"]) as usize, "{what}: rigid roots");
    let roots = flat(&w["roots"]);
    assert_eq!(m.roots.len(), roots.len(), "{what}: real roots");
    close(&m.roots, &roots, &format!("{what}: real roots"));
}

#[test]
fn every_trials_rotor_is_the_pythons() {
    let data = fixture("rotor_builder_model");
    let cases = data["cases"].as_object().unwrap();
    assert_eq!(cases.len(), 12);
    for (name, c) in cases {
        let (inputs, out) = (&c["inputs"], &c["outputs"]);
        let r = rotor(&inputs["rotor"]);
        let top = number(&inputs["top_rpm"]);
        let what = |k: &str| format!("{name}: {k}");
        close(&r.nodes(), &flat(&out["nodes"]), &what("nodes"));
        let owners: Vec<f64> = r.element_sections().iter().map(|k| *k as f64).collect();
        assert_eq!(owners, flat(&out["element_sections"]), "{name}: the elements' sections");
        assert_eq!(r.n_dof() as f64, number(&out["n_dof"]), "{name}: DOFs");
        let (tx, ty) = r.translations();
        let t: Vec<f64> = tx.iter().chain(&ty).map(|d| *d as f64).collect();
        assert_eq!(t, flat(&out["translations"]), "{name}: translations");
        let (px, py) = r.planes();
        let p: Vec<f64> = px.iter().chain(&py).map(|d| *d as f64).collect();
        assert_eq!(p, flat(&out["planes"]), "{name}: planes");
        close(&[r.mass()], &[number(&out["mass"])], &what("mass"));
        let labels: Vec<String> = (0..r.n_dof()).map(|d| rb::dof_label(&r, d)).collect();
        let want: Vec<String> = out["labels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap().into())
            .collect();
        assert_eq!(labels, want, "{name}: labels");
        let a = rb::assemble(&r).unwrap();
        close(&a.loads, &flat(&out["loads"]), &what("loads"));
        let parts = out["parts"].as_array().unwrap();
        assert_eq!(a.parts.len(), parts.len(), "{name}: parts");
        for (p, w) in a.parts.iter().zip(parts) {
            assert_eq!(p.owner.0, w[0].as_str().unwrap(), "{name}: a part's owner");
            assert_eq!(p.owner.1 as f64, number(&w[1]));
            assert_eq!(p.label, w[2].as_str().unwrap());
            let dofs: Vec<f64> = p.dofs.iter().map(|d| *d as f64).collect();
            assert_eq!(dofs, flat(&w[3]), "{name}: {}'s DOFs", p.label);
            close(
                &[p.phi, p.length],
                &[number(&w[4]), number(&w[5])],
                &format!("{name}: {}'s φ and L", p.label),
            );
        }
        assert_eq!(a.n_states() as f64, number(&out["n_states"]), "{name}: states");
        let speeds = [0.0, 0.5 * top * RPM, top * RPM];
        let w = speeds[1];
        for (key, m) in [
            ("K", a.stiffness(w)),
            ("C", a.damping(w)),
            ("M", a.m.clone()),
            ("G", a.g.clone()),
            ("H", a.h.clone()),
        ] {
            let want = &out["matrices"][key];
            if want.is_object() {
                let n = m.nrows();
                let diag: Vec<f64> = (0..n).map(|i| m[(i, i)]).collect();
                let rows: Vec<f64> = (0..n).map(|i| (0..n).map(|j| m[(i, j)]).sum()).collect();
                let scale = mat(&m).iter().fold(0.0_f64, |s, v| s.max(v.abs()));
                close_to(
                    &diag,
                    &flat(&want["diag"]),
                    scale,
                    RTOL,
                    &what(&format!("{key}'s diagonal")),
                );
                close_to(
                    &rows,
                    &flat(&want["rows"]),
                    scale,
                    RTOL,
                    &what(&format!("{key}'s rows")),
                );
            } else {
                close(&mat(&m), &flat(want), &what(key));
            }
        }
        let basis = a.basis(w, rb::REDUCED, &[]);
        let size = basis.as_ref().map(|b| b.t.ncols() as f64);
        assert_eq!(size, out["basis_size"].as_f64(), "{name}: the basis");
        for (i, s) in speeds.iter().enumerate() {
            same_modes(
                &rb::modes(&a, *s, None).unwrap(),
                &out["modes"][i],
                &what(&format!("modes at {s}")),
            );
            same_modes(
                &rb::modes(&a, *s, basis.as_ref()).unwrap(),
                &out["basis_modes"][i],
                &what(&format!("the basis' modes at {s}")),
            );
        }
        close(
            &[a.lowest_frequency(w, None)],
            &[number(&out["lowest"])],
            &what("slowest"),
        );
        close(
            &[a.lowest_frequency(w, basis.as_ref())],
            &[number(&out["lowest_basis"])],
            &what("slowest in the basis"),
        );
        if !out["sweep"].is_null() {
            let ws = &out["sweep"];
            let sw = rs::sweep(&a, top, 31, rs::N_BRANCHES).unwrap();
            close(&sw.rpm, &flat(&ws["rpm"]), &what("sweep rpm"));
            close(&sw.hz.concat(), &flat(&ws["hz"]), &what("Campbell"));
            ratio_close(&sw.zeta.concat(), &flat(&ws["zeta"]), &what("sweep ζ"));
            whirl_close(&sw.whirl.concat(), &flat(&ws["whirl"]), &what("sweep whirl"));
            ratio_close(&sw.least, &flat(&ws["least"]), &what("least ζ"));
            let crit = ws["criticals"].as_array().unwrap();
            assert_eq!(sw.criticals.len(), crit.len(), "{name}: criticals");
            for (c, wc) in sw.criticals.iter().zip(crit) {
                close(&[c.rpm], &[number(&wc[0])], &what("a critical"));
                whirl_close(&[c.whirl], &[number(&wc[1])], &what("a critical's whirl"));
                ratio_close(&[c.zeta], &[number(&wc[2])], &what("a critical's ζ"));
                assert_eq!(c.branch as f64, number(&wc[3]));
            }
            match (sw.onset, ws["onset"].as_f64()) {
                (None, None) => {}
                (Some(f), Some(w)) => close(&[f], &[w], &what("onset")),
                (f, w) => panic!("{name}: onset {f:?} against {w:?}"),
            }
        }
        let rpm = flat(&out["response_rpm"]);
        let q = rs::unbalance_response(&a, &rpm);
        let node = number(&out["node"]) as usize;
        close(&rs::orbit(&q, node), &flat(&out["orbit"]), &what("orbit"));
        let lags = rs::lag(&q, node, &r);
        let want_lag = flat(&out["lag"]);
        for (f, w) in lags.iter().zip(&want_lag) {
            let d = (f - w).rem_euclid(360.0);
            assert!(d.min(360.0 - d) < 1e-6, "{name}: lag {f} against {w}");
        }
        let qv: Vec<f64> = (0..r.n_dof()).map(|i| 1e-3 * (0.7 * i as f64).sin()).collect();
        let (z, x, y) = rb::deflection(&r, &qv, 4);
        close(&z, &flat(&out["deflection"]["z"]), &what("deflection z"));
        close(&x, &flat(&out["deflection"]["x"]), &what("deflection x"));
        close(&y, &flat(&out["deflection"]["y"]), &what("deflection y"));
    }
}

#[test]
fn the_edits_and_the_checks_complaints_are_the_pythons() {
    let data = fixture("rotor_builder_model");
    let e = &data["edits"];
    let r = rotor(&e["rotor"]);
    let out = &e["out"];
    let mut longer = r.sections[1];
    longer.length = 0.2;
    for (name, found) in [
        ("split", r.split(2, 0.45)),
        ("split at an end", r.split(2, 0.25)),
        ("longer", r.replace_section(1, longer)),
        ("without the first", r.without_section(0)),
        ("without the middle", r.without_section(2)),
        ("without the last", r.without_section(4)),
        ("with a section", r.with_section(None)),
        ("without a disk", r.without_part("disc", 1)),
        (
            "with a seal",
            r.with_part(AnyPart::Seal(Seal {
                z: 0.6,
                ..Seal::default()
            })),
        ),
    ] {
        same_rotor(&found, &out[name], name);
    }
    let part_at = [
        r.part_at("disc", 0.36, 0.02),
        r.part_at("disc", 0.45, 0.02),
        r.part_at("bearing", 0.7, rb::GAP),
    ];
    let want: Vec<Option<u64>> = e["part_at"].as_array().unwrap().iter().map(Value::as_u64).collect();
    assert_eq!(part_at.map(|p| p.map(|i| i as u64)).to_vec(), want);
    let section_at: Vec<Option<u64>> = [-0.1, 0.0, 0.15, 0.2, 0.62, 1.0, 1.1]
        .iter()
        .map(|z| r.section_at(*z).map(|k| k as u64))
        .collect();
    let want: Vec<Option<u64>> = e["section_at"].as_array().unwrap().iter().map(Value::as_u64).collect();
    assert_eq!(section_at, want);
    let outer: Vec<f64> = [0.0, 0.15, 0.2, 0.62, 1.0, 1.1]
        .iter()
        .map(|z| r.outer_at(*z))
        .collect();
    close(&outer, &flat(&e["outer_at"]), "outer");
    for (name, b) in data["broken"].as_object().unwrap() {
        let got = rb::assemble(&rotor(&b["rotor"])).err();
        assert_eq!(got.as_deref(), b["error"].as_str(), "{name}");
    }
    for (t, w) in DISC_LIBRARY.iter().zip(data["library"].as_array().unwrap()) {
        let d = t.at(0.5);
        close(
            &[d.mass, d.ip, d.id, d.unbalance],
            &[
                number(&w["mass"]),
                number(&w["ip"]),
                number(&w["id"]),
                number(&w["unbalance"]),
            ],
            t.name,
        );
        assert_eq!(d.name, w["name"].as_str().unwrap());
    }
}

//! Continuous systems' live bodies against the Python's numbers (`tests/golden/continuum_bodies.json`;
//! `tests/golden.py` says what it holds): each medium's unit shapes, ω, support and static shapes; the continuum,
//! the meshes and the plates run from a held shape, driven, the drive changed; each mesh's matrices; the waveguide
//! stepped; `wavenumber` on made-up patterns. Shapes and eigenvectors are the eigensolver's in sign and scale, so
//! what's compared is what they move.

use std::f64::consts::PI;
use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::beams_plates::{Material, Plate, Theory};
use vib_models::continuum::{Continuum, End, Kind, Scheme};
use vib_models::continuum_bodies::{
    self as cb, Body, Forcing, Mesh, MeshBody, MeshSpec, S_POINTS, Waveguide, continuum_body, continuum_coords,
    continuum_forcing, continuum_omega, mesh_body, mesh_coords, mesh_field_from, mesh_forcing, plate_body,
    plate_coords, plate_forcing, plate_grid, plate_static, s_grid, static_shape, support_shape, unit_shapes,
};
use vib_models::periodic::interp;

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "continuum_bodies.json",
    ]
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

fn indices(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}

/// Each number to RTOL of the largest in its array, or to `floor` if that's looser.
fn close_to(found: &[f64], want: &[f64], floor: f64, what: &str) {
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    let scale = want.iter().fold(0.0f64, |m, w| m.max(w.abs()));
    let tol = (RTOL * scale).max(floor);
    for (i, (f, w)) in found.iter().zip(want).enumerate() {
        assert!((f - w).abs() <= tol, "{what}[{i}]: {f} against {w} (of {scale})");
    }
}

fn close(found: &[f64], want: &Value, what: &str) {
    close_to(found, &flat(want), 1e-12, what);
}

fn close_up_to_sign(found: &[f64], want: &Value, what: &str) {
    let w = flat(want);
    let flip = found.iter().zip(&w).map(|(f, w)| f * w).sum::<f64>() < 0.0;
    let f: Vec<f64> = found.iter().map(|x| if flip { -x } else { *x }).collect();
    close_to(&f, &w, 1e-9, what);
}

fn medium(v: &Value) -> Continuum {
    let s = |k: &str| v[k].as_str().unwrap();
    let f = |k: &str| number(&v[k]);
    Continuum {
        kind: Kind::from_name(s("kind")).unwrap(),
        length: f("length"),
        left: End::from_name(s("left")).unwrap(),
        right: End::from_name(s("right")).unwrap(),
        tension: f("tension"),
        line_density: f("line_density"),
        modulus: f("modulus"),
        density: f("density"),
        width: f("width"),
        depth: f("depth"),
    }
}

fn every(v: &[f64], step: usize) -> Vec<f64> {
    v.iter().step_by(step).copied().collect()
}

fn pick(v: &[f64], cols: &[usize]) -> Vec<f64> {
    cols.iter().map(|j| v[*j]).collect()
}

/// The fixture's script (`continuum_bodies`' `run`): started at 0 from `coords`, driven from 0.2 s by `drives[0]`,
/// `drives[1]` from 0.5 s with the phase running on.
fn run(
    body: &mut dyn Body,
    coords: (Vec<f64>, Vec<f64>),
    drives: [Forcing; 2],
    cols: &[usize],
    want: &Value,
    what: &str,
) {
    body.start(0.0, &coords.0, &coords.1);
    let free = body.outputs_many(&[0.0, 0.01, 0.05, 0.2], Some(cols));
    close(&free.concat(), &want["free"], &format!("{what}: free"));
    let [first, second] = drives;
    body.set_drive(0.2, first, 0.0);
    let (u, w) = body.outputs(0.35);
    close(
        &[pick(&u, cols), pick(&w, cols)].concat(),
        &want["driven"],
        &format!("{what}: driven"),
    );
    let theta = body.theta(0.5);
    body.set_drive(0.5, second, theta);
    let (u, w) = body.outputs(0.6);
    close(
        &[pick(&u, cols), pick(&w, cols)].concat(),
        &want["doubled"],
        &format!("{what}: doubled"),
    );
    let later = body.outputs_many(&[0.7, 0.9], Some(cols));
    close(&later.concat(), &want["later"], &format!("{what}: later"));
}

fn first_positive(omega: &[f64]) -> f64 {
    *omega.iter().find(|w| **w > 0.0).unwrap()
}

#[test]
fn the_continua_match_the_python() {
    let fx = fixture();
    let cols: Vec<usize> = (0..S_POINTS).step_by(40).collect();
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        if !name.starts_with("continuum: ") {
            continue;
        }
        let c = medium(&case["inputs"]["medium"]);
        let o = &case["outputs"];
        let u = unit_shapes(c.kind, c.left, c.right, cb::MODES_1D);
        close(&every(&u.roots, 20), &o["roots"], &format!("{name}: roots"));
        assert_eq!(u.rigid as u64, o["rigid"].as_u64().unwrap(), "{name}: rigid");
        for (k, row) in u.shapes.iter().step_by(40).enumerate() {
            close_up_to_sign(&every(row, 40), &o["shapes"][k], &format!("{name}: shape {k}"));
        }
        match support_shape(&c) {
            Some(sh) => close(&every(&sh, 40), &o["support"], &format!("{name}: support")),
            None => assert!(o["support"].is_null(), "{name}: no support"),
        }
        close(
            &[cb::impedance(&c, 10.0), cb::impedance(&c, 300.0)],
            &o["impedance"],
            &format!("{name}: Z"),
        );
        for at in [0.0, 0.3, 1.0] {
            let key = format!("{at:?}"); // as Python writes it: 0.0, 0.3, 1.0
            let st: Vec<f64> = every(&static_shape(&c, at, Theory::Euler), 40)
                .iter()
                .map(|x| if x.abs() < 1e-12 { 0.0 } else { *x })
                .collect();
            close_to(&st, &flat(&o["static"][&key]), 1e-9, &format!("{name}: static at {at}"));
        }
        for (key, theory) in [
            ("EULER", Theory::Euler),
            ("TIMOSHENKO", Theory::Timoshenko),
            ("RAYLEIGH", Theory::Rayleigh),
        ] {
            if o["omega"].get(key).is_some() {
                let w = continuum_omega(&c, theory, cb::POISSON, cb::MODES_1D);
                close(&every(&w, 20), &o["omega"][key], &format!("{name}: ω {key}"));
            }
        }
        let theory = if c.kind == Kind::Beam {
            Theory::Timoshenko
        } else {
            Theory::Euler
        };
        let mut body = continuum_body(&c, 0.02, theory, cb::POISSON, cb::MODES_1D);
        let f1 = first_positive(&body.omega);
        let held: Vec<f64> = static_shape(&c, 0.3, Theory::Euler).iter().map(|x| 0.01 * x).collect();
        let coords = continuum_coords(&body, &c, &held, &vec![0.0; held.len()], 0.0);
        let drives = [
            continuum_forcing(&body, &c, 0.002, 1.3 * f1),
            continuum_forcing(&body, &c, 0.004, 1.3 * f1),
        ];
        run(&mut body, coords, drives, &cols, &o["run"], name);
        seen += 1;
    }
    assert_eq!(seen, 8);
}

#[test]
fn the_meshes_match_the_python() {
    let fx = fixture();
    let s = s_grid(S_POINTS);
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        if !name.starts_with("mesh: ") {
            continue;
        }
        let c = medium(&case["inputs"]["medium"]);
        let sp = &case["inputs"]["spec"];
        let spec = MeshSpec {
            elements: sp["elements"].as_u64().unwrap() as usize,
            scheme: Scheme::from_name(sp["scheme"].as_str().unwrap()).unwrap(),
            cell_ratio: number(&sp["cell_ratio"]),
            joint_at: sp["joint_at"].as_f64(),
            joint_ratio: number(&sp["joint_ratio"]),
            matched: sp["matched"].as_bool().unwrap(),
        };
        let o = &case["outputs"];
        let mesh = Mesh::new(&c, &spec);
        assert_eq!(mesh.a, indices(&o["a"]), "{name}: a");
        assert_eq!(mesh.o, indices(&o["o"]), "{name}: o");
        close(&mesh.k.data, &o["K"], &format!("{name}: K"));
        close(&mesh.m.data, &o["M"], &format!("{name}: M"));
        close(&mesh.c.data, &o["C"], &format!("{name}: C"));
        close(&mesh.ta.concat(), &o["ta"], &format!("{name}: ta"));
        close(&mesh.ty, &o["ty"], &format!("{name}: ty"));
        close(
            &mesh.support_force(40.0),
            &o["support_force"],
            &format!("{name}: support force"),
        );
        if o.get("push_force").is_some() {
            let f = mesh.push_force(40.0);
            let want = complex(&o["push_force"]);
            close_to(
                &f.iter().flat_map(|z| [z.re, z.im]).collect::<Vec<_>>(),
                &want.iter().flat_map(|z| [z.re, z.im]).collect::<Vec<_>>(),
                1e-12,
                &format!("{name}: push"),
            );
        }
        let held: Vec<f64> = static_shape(&c, 0.3, Theory::Euler).iter().map(|x| 0.01 * x).collect();
        let full = mesh_field_from(&c, &mesh, &s, &held);
        close(&full, &o["field"], &format!("{name}: field"));
        close(
            &cb::dof_curve(&mesh, &full, &every(&s, 40)),
            &o["curve"],
            &format!("{name}: curve"),
        );
        let mut body = mesh_body(&mesh, 0.02);
        let omega = match &body {
            MeshBody::Modal(b) => {
                let w: Vec<f64> = b.omega.iter().map(|w| if w.abs() < 1e-6 { 0.0 } else { *w }).collect();
                close(&w, &o["omega"], &format!("{name}: ω"));
                first_positive(&b.omega)
            }
            MeshBody::Complex(b) => b
                .lam
                .iter()
                .map(|l| l.im.abs())
                .filter(|w| *w > 1e-9)
                .fold(f64::INFINITY, f64::min),
        };
        let coords = mesh_coords(&body, &mesh, &full, &vec![0.0; full.len()]);
        let drives = [
            mesh_forcing(&body, &mesh, 0.002, 1.3 * omega),
            mesh_forcing(&body, &mesh, 0.004, 1.3 * omega),
        ];
        let cols: Vec<usize> = (0..mesh.size).collect();
        run(body.body_mut(), coords, drives, &cols, &o["run"], name);
        seen += 1;
    }
    assert_eq!(seen, 10);
}

#[test]
fn the_waveguides_match_the_python() {
    let fx = fixture();
    let s = s_grid(S_POINTS);
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        if !name.starts_with("waveguide: ") {
            continue;
        }
        let c = medium(&case["inputs"]["medium"]);
        let sp = &case["inputs"]["spec"];
        let spec = MeshSpec {
            joint_at: sp["joint_at"].as_f64(),
            joint_ratio: number(&sp["joint_ratio"]),
            matched: sp["matched"].as_bool().unwrap(),
            ..MeshSpec::new(sp["elements"].as_u64().unwrap() as usize)
        };
        let o = &case["outputs"];
        let mut g = Waveguide::new(&c, &spec);
        close(&[g.tau], &o["tau"], &format!("{name}: τ"));
        assert_eq!(g.x.len() as u64, o["cells"].as_u64().unwrap(), "{name}: cells");
        assert_eq!(g.junction.map(|j| j as u64), o["junction"].as_u64(), "{name}: junction");
        close(&every(&g.x, 50), &o["x"], &format!("{name}: x"));
        let shape: Vec<f64> = static_shape(&c, 0.3, Theory::Euler).iter().map(|x| 0.01 * x).collect();
        let u0: Vec<f64> = g.x.iter().map(|x| interp(x / c.length, &s, &shape)).collect();
        g.start(0.0, &u0, &vec![0.0; u0.len()]);
        let support = c.left != End::Free;
        let drive = |a: f64, f: f64| Forcing {
            amplitude: a,
            omega: 2.0 * PI * f,
            p: Some(vec![c64::new(0.0, 0.0)]),
            support,
        };
        g.set_drive(0.0, drive(0.002, 30.0), 0.0);
        g.steps(0.013);
        let (u, v) = g.fields();
        close(
            &[every(&u, 50), every(&v, 50)].concat(),
            &o["first"],
            &format!("{name}: first"),
        );
        let (t, theta) = (g.t, g.theta(g.t));
        g.set_drive(t, drive(0.004, 45.0), theta);
        g.steps(0.031);
        close(&[g.t], &o["t"], &format!("{name}: t"));
        let (u, v) = g.fields();
        close(
            &[every(&u, 50), every(&v, 50)].concat(),
            &o["second"],
            &format!("{name}: second"),
        );
        seen += 1;
    }
    assert_eq!(seen, 3);
}

#[test]
fn the_plates_match_the_python() {
    let fx = fixture();
    for (name, case) in fx["cases"].as_object().unwrap() {
        if !name.starts_with("plate: ") {
            continue;
        }
        let i = &case["inputs"];
        let plate = Plate {
            a: number(&i["a"]),
            b: number(&i["b"]),
            thickness: number(&i["thickness"]),
            material: Material::default(),
            circular: i["circular"].as_bool().unwrap(),
        };
        let at = (number(&i["at"][0]), number(&i["at"][1]));
        let o = &case["outputs"];
        let grid = plate_grid(&plate, cb::PLATE_POINTS);
        close(&grid.x, &o["x"], &format!("{name}: x"));
        close(&grid.y, &o["y"], &format!("{name}: y"));
        let inside: Vec<f64> = grid.inside.iter().map(|b| f64::from(*b)).collect();
        close(&inside, &o["inside"], &format!("{name}: inside"));
        let mut body = plate_body(&plate, 0.02, cb::PLATE_POINTS, cb::PLATE_MODES);
        close(&every(&body.omega, 10), &o["omega"], &format!("{name}: ω"));
        close(
            &[cb::drive_force(&body, &grid, at.0, at.1)],
            &o["drive_force"],
            &format!("{name}: drive force"),
        );
        let shape = plate_static(&body, &grid, at.0, at.1);
        let cols: Vec<usize> = (0..shape.len()).step_by(37).collect();
        let st: Vec<f64> = pick(&shape, &cols)
            .iter()
            .map(|x| if x.abs() < 1e-12 { 0.0 } else { *x })
            .collect();
        close_to(&st, &flat(&o["static"]), 1e-9, &format!("{name}: static"));
        let held: Vec<f64> = shape.iter().map(|x| 0.003 * x).collect();
        let other = Plate {
            a: plate.a * 1.3,
            b: plate.b * 0.9,
            ..plate
        };
        let moved = cb::plate_resample(&held, &grid, &plate, &plate_grid(&other, cb::PLATE_POINTS), &other);
        let moved: Vec<f64> = every(&moved, 23)
            .iter()
            .map(|x| if x.abs() < 1e-12 { 0.0 } else { *x })
            .collect();
        close_to(&moved, &flat(&o["resampled"]), 1e-9, &format!("{name}: resampled"));
        let coords = plate_coords(&body, &plate, &grid, &held, &vec![0.0; held.len()]);
        let f1 = body.omega[0];
        let drives = [
            plate_forcing(&body, &grid, at, 0.001, 1.3 * f1),
            plate_forcing(&body, &grid, at, 0.002, 1.3 * f1),
        ];
        run(&mut body, coords, drives, &cols, &o["run"], name);
    }
}

#[test]
fn the_wavenumbers_match_the_python() {
    let fx = fixture();
    let o = &fx["cases"]["wavenumbers"]["outputs"];
    for (name, p) in o["patterns"].as_object().unwrap() {
        let a = complex(&p["amplitudes"]);
        let terms = p["terms"].as_u64().unwrap() as usize;
        let stride = p["stride"].as_u64().unwrap() as usize;
        let found = cb::wavenumber(&a, 0.05, terms, stride);
        match (found, p["found"].as_array()) {
            (None, None) => {}
            (Some(w), Some(want)) => {
                close_to(&[w.kappa], &[number(&want[0])], 1e-9, name);
                assert_eq!(w.travels, want[1].as_bool().unwrap(), "{name}: travels");
            }
            (f, w) => panic!("{name}: {f:?} against {w:?}"),
        }
    }
    let c = medium(&o["far_side"][0]);
    let string = Continuum {
        line_density: c.line_density / 4.0,
        ..c
    };
    let q: Vec<f64> = (0..9).map(|i| PI / (2.0 * 0.05) * i as f64 / 8.0).collect();
    let d: Vec<f64> = q
        .iter()
        .flat_map(|q| cb::diatomic_dispersion(&string, 0.05, 3.0, *q))
        .collect();
    close(&d, &o["diatomic"], "diatomic");
    assert_eq!(cb::far_side(&string, 2.0), c, "a string's far side");
    let bar = medium(&o["far_side"][1]);
    let near = Continuum {
        width: bar.width / 2.0,
        ..bar
    };
    assert_eq!(cb::far_side(&near, 2.0), bar, "a bar's far side");
}

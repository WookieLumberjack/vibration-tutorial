//! `radiation` against the Python's (`tests/golden/radiation.json`; `tests/golden.py`'s `radiation` says what it
//! holds): two plates' critical frequency, efficiencies, losses, transmission and mass law; the half-wave
//! transforms, the plane wave's forces, the radiated power of three velocity patterns and a pressure slice.

use std::path::PathBuf;

use faer::c64;
use serde_json::Value;
use vib_models::beams_plates::{Material, Plate};
use vib_models::radiation::{
    AIR, FIELD_LIMIT, band_edges, bending_wavenumber, critical_frequency, half_wave_transform, incident_power,
    low_frequency_efficiency, maidanik, mass_law, modal_efficiency, oblique_transmission, plane_wave_forces,
    pressure_slice, radiated_power, radiation_loss_factor, third_octaves, transmission_loss, wave_efficiency,
};

const FIGURES: f64 = 1e-9; // the fixture's 10 significant figures

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "radiation.json",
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

/// Each value within `rtol` of its own size (or of the largest's, `scaled`).
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64, scaled: bool) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let top = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let scale = if scaled { top } else { w.abs() }.max(1e-300);
        assert!(
            (g - w).abs() <= rtol.max(FIGURES) * scale,
            "{what}[{i}]: {g}, the Python's {w}"
        );
    }
}

fn complex(what: &str, got: &[c64], want: &Value, rtol: f64) {
    let re: Vec<f64> = got.iter().map(|z| z.re).collect();
    let im: Vec<f64> = got.iter().map(|z| z.im).collect();
    let mut both = re.clone();
    both.extend(&im);
    let mut want_both = flat(&want["re"]);
    want_both.extend(flat(&want["im"]));
    close(what, &both, &want_both, rtol, true);
}

fn plates() -> [(&'static str, Plate); 2] {
    [
        (
            "steel",
            Plate {
                a: 0.6,
                b: 0.4,
                thickness: 0.003,
                material: Material::default(),
                circular: false,
            },
        ),
        (
            "aluminium",
            Plate {
                a: 0.9,
                b: 0.7,
                thickness: 0.006,
                material: Material {
                    e: 70e9,
                    nu: 0.33,
                    rho: 2700.0,
                },
                circular: false,
            },
        ),
    ]
}

/// The fixture's modes, (1..=5) × (1..=4) in rows, and its three velocity patterns on them.
/// The modes' orders along a and b, and the named velocity patterns on them.
type Modes = (Vec<usize>, Vec<usize>, Vec<(&'static str, Vec<c64>)>);

fn modes() -> Modes {
    let (mut mm, mut nn) = (Vec::new(), Vec::new());
    for m in 1..=5 {
        for n in 1..=4 {
            mm.push(m);
            nn.push(n);
        }
    }
    let one = mm
        .iter()
        .zip(&nn)
        .map(|(m, n)| c64::new(if (*m, *n) == (1, 1) { 1.0 } else { 0.0 }, 0.0))
        .collect();
    let two = mm
        .iter()
        .zip(&nn)
        .map(|(m, n)| match (*m, *n) {
            (2, 1) => c64::new(1.0, 0.0),
            (3, 2) => c64::new(0.0, 0.4),
            _ => c64::new(0.0, 0.0),
        })
        .collect();
    let many = mm
        .iter()
        .zip(&nn)
        .map(|(m, n)| {
            let ph = 0.7 * *m as f64 - 0.3 * *n as f64;
            c64::new(ph.cos(), ph.sin()) / ((*m * *n) as f64).powf(1.2)
        })
        .collect();
    (mm, nn, vec![("one", one), ("two", two), ("many", many)])
}

#[test]
fn the_plates_are_the_pythons() {
    let g = fixture();
    let freqs = [50.0, 400.0, 2000.0, 6000.0];
    let (mm, nn, patterns) = modes();
    for (name, plate) in plates() {
        let w = &g[name];
        let fc = critical_frequency(&plate, &AIR);
        close(&format!("{name}: f_c"), &[fc], &[number(&w["fc"])], 1e-12, false);
        let kb: Vec<f64> = freqs.iter().map(|f| bending_wavenumber(&plate, *f)).collect();
        close(&format!("{name}: k_b"), &kb, &flat(&w["kb"]), 1e-12, false);
        let sweep: Vec<f64> = [0.2, 0.45, 0.8, 1.0, 1.3, 4.0].iter().map(|r| r * fc).collect();
        close(&format!("{name}: the sweep"), &sweep, &flat(&w["sweep"]), 1e-12, false);
        let each = |f: &dyn Fn(f64) -> f64| sweep.iter().map(|x| f(*x)).collect::<Vec<_>>();
        close(
            &format!("{name}: wave"),
            &each(&|f| wave_efficiency(f, fc)),
            &flat(&w["wave"]),
            1e-12,
            false,
        );
        close(
            &format!("{name}: Maidanik"),
            &each(&|f| maidanik(&plate, f, &AIR)),
            &flat(&w["maidanik"]),
            1e-12,
            false,
        );
        close(
            &format!("{name}: η_rad"),
            &each(&|f| radiation_loss_factor(&plate, f, &AIR)),
            &flat(&w["loss"]),
            1e-12,
            false,
        );
        close(
            &format!("{name}: τ(0.4)"),
            &each(&|f| oblique_transmission(&plate, 0.01, f, 0.4, &AIR)),
            &flat(&w["oblique"]),
            1e-12,
            false,
        );
        for eta in [0.01, 0.1] {
            close(
                &format!("{name}: TL at η {eta}"),
                &each(&|f| transmission_loss(&plate, eta, f, &AIR, FIELD_LIMIT)),
                &flat(&w["tl"][eta.to_string()]),
                1e-10,
                false,
            );
        }
        close(
            &format!("{name}: TL to 60°"),
            &each(&|f| transmission_loss(&plate, 0.01, f, &AIR, 60f64.to_radians())),
            &flat(&w["tl_normal"]),
            1e-10,
            false,
        );
        close(
            &format!("{name}: mass law"),
            &each(&|f| mass_law(&plate, f, &AIR)),
            &flat(&w["mass_law"]),
            1e-12,
            false,
        );
        for f in freqs {
            let key = format!("{f:.1}");
            let sigma: Vec<f64> = modal_efficiency(&plate, &[1, 2, 3, 4], &[1, 2, 3], f, &AIR).concat();
            close(
                &format!("{name}: σ_mn at {f} Hz"),
                &sigma,
                &flat(&w["modal"][&key]),
                1e-10,
                false,
            );
        }
        let low: Vec<f64> = freqs
            .iter()
            .map(|f| low_frequency_efficiency(&plate, 3, 1, *f, &AIR))
            .collect();
        close(&format!("{name}: σ_31 low"), &low, &flat(&w["low"]), 1e-12, false);
        for ang in [0.0, 0.6] {
            complex(
                &format!("{name}: forces at {ang}"),
                &plane_wave_forces(&plate, &mm, &nn, ang, 700.0, &AIR),
                &w["forces"][format!("{ang:.1}")],
                1e-11,
            );
        }
        close(
            &format!("{name}: incident"),
            &[incident_power(&plate, 0.6, &AIR)],
            &[number(&w["incident"])],
            1e-12,
            false,
        );
        for (key, u) in &patterns {
            let power: Vec<f64> = freqs
                .iter()
                .map(|f| radiated_power(&plate, &mm, &nn, u, *f, &AIR))
                .collect();
            close(
                &format!("{name}: W of {key}"),
                &power,
                &flat(&w["power"][*key]),
                1e-9,
                false,
            );
        }
        let xs: Vec<f64> = (0..7).map(|i| -0.1 + (plate.a + 0.2) * i as f64 / 6.0).collect();
        let slice = pressure_slice(
            &plate,
            &mm,
            &nn,
            &patterns[2].1,
            900.0,
            &xs,
            &[0.02, 0.3],
            0.5 * plate.b,
            &AIR,
        );
        complex(&format!("{name}: slice"), &slice.concat(), &w["slice"], 1e-9);
    }
    let kappa = flat(&g["transform"]["kappa"]);
    complex(
        "the transforms",
        &half_wave_transform(&[1, 2, 3], 0.6, &kappa).concat(),
        &g["transform"]["x"],
        1e-11,
    );
    let octaves = third_octaves(45.0, 5100.0);
    close("third octaves", &octaves, &flat(&g["octaves"]), 1e-12, false);
    let (lo, hi) = band_edges(&octaves);
    close("their edges", &[lo, hi].concat(), &flat(&g["edges"]), 1e-12, false);
}

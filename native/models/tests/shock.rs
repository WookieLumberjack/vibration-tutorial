//! Shock's and Seismic's cores against the Python's (`tests/golden/shock.json` and `seismic.json`; `tests/golden.py`'s
//! `shock` and `seismic` say what they hold): the classical pulses and their spectra, an oscillator, the measured
//! and synthesized records, the chain on a shaken base; the buildings, the design spectrum, the modes and their
//! combinations, and the ground motions matched to the spectrum.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::live_shock::{LiveShock, MAX_STEPS, Peaks, Shot};
use vib_models::modal::modal_analysis;
use vib_models::seismic::{
    Design, GROUND, RULES, accelerogram, building, combine, correlation, design_sa, geomspace, modal, on_bearings,
    records, with_tank,
};
use vib_models::shock::{
    PER_OCTAVE, Pulse, SHAPES, Shape, Spectrum, bank, chain_response, oscillator, record, sample_rate, srs, target,
};

const RTOL: f64 = 1e-8;
const FIGURES: f64 = 1e-9; // the fixture's 10 significant figures

fn fixture(name: &str) -> Value {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "..", "tests", "golden", name]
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

/// Each value within `rtol` of the largest of `want` (NaN where the Python's is NaN).
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    let rtol = rtol.max(FIGURES); // the fixture keeps 10 significant figures
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-300);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: {g}, the Python's NaN");
        } else {
            assert!((g - w).abs() <= rtol * scale, "{what}[{i}]: {g}, the Python's {w}");
        }
    }
}

fn one(what: &str, got: f64, want: &Value, rtol: f64) {
    let rtol = rtol.max(FIGURES);
    let w = number(want);
    assert!(
        (got - w).abs() <= rtol * w.abs().max(1e-300),
        "{what}: {got}, the Python's {w}"
    );
}

/// `_thin`: the length, every `every`th value, the last.
fn thin(what: &str, got: &[f64], want: &Value, every: usize, rtol: f64) {
    assert_eq!(got.len() as u64, want["n"].as_u64().unwrap(), "{what}: length");
    let picked: Vec<f64> = got.iter().step_by(every).copied().collect();
    let mut all = flat(&want["every"]);
    all.push(number(&want["last"]));
    let mut mine = picked;
    mine.push(*got.last().unwrap());
    close(what, &mine, &all, rtol);
}

fn spectrum(what: &str, sp: &Spectrum, want: &Value, rtol: f64) {
    thin(&format!("{what}: f"), &sp.f, &want["f"], 7, RTOL);
    for k in 0..2 {
        thin(
            &format!("{what}: primary {k}"),
            &sp.primary[k],
            &want["primary"][k],
            7,
            rtol,
        );
        thin(
            &format!("{what}: residual {k}"),
            &sp.residual[k],
            &want["residual"][k],
            7,
            rtol,
        );
    }
    thin(
        &format!("{what}: displacement"),
        &sp.displacement,
        &want["displacement"],
        7,
        rtol,
    );
}

fn the_chain() -> ChainSystem {
    ChainSystem::new(
        vec![1.0, 1.5, 0.8],
        vec![4000.0, 2500.0, 3000.0],
        vec![4.0, 2.0, 6.0],
        vec![0.0; 3],
        1.0,
    )
    .unwrap()
}

#[test]
fn the_classical_pulses_and_their_spectra_match_the_python() {
    let g = fixture("shock.json");
    for shape in SHAPES.into_iter().filter(|s| !s.measured() && !s.synthesized()) {
        let want = &g["classical"][shape.name()];
        let pulse = Pulse {
            shape,
            peak: 12.0,
            duration: 0.011,
            ..Pulse::default()
        };
        let f = bank(&pulse, None, PER_OCTAVE);
        let rec = record(&pulse, sample_rate(&pulse, *f.last().unwrap()), None).unwrap();
        let what = shape.name();
        one(&format!("{what}: fs"), rec.fs, &want["fs"], 1e-12);
        one(&format!("{what}: end"), rec.end.unwrap(), &want["end"], 1e-12);
        thin(&format!("{what}: a"), &rec.a, &want["a"], 23, 1e-12);
        one(
            &format!("{what}: Δv"),
            rec.velocity_change(),
            &want["velocity_change"],
            1e-9,
        );
        one(
            &format!("{what}: end displacement"),
            *rec.displacement().last().unwrap(),
            &want["displacement_end"],
            1e-9,
        );
        let sp = srs(&rec, &f, 0.05).unwrap();
        spectrum(what, &sp, &want["srs"], RTOL);
        thin(&format!("{what}: maximax"), &sp.maximax(), &want["maximax"], 7, RTOL);
        one(&format!("{what}: at 300 Hz"), sp.at(300.0), &want["at"], RTOL);
    }
    let half = Pulse::default();
    let f = bank(&half, None, PER_OCTAVE);
    let rec = record(&half, sample_rate(&half, *f.last().unwrap()), None).unwrap();
    spectrum("undamped", &srs(&rec, &f, 0.0).unwrap(), &g["undamped"], RTOL);
    let osc = oscillator(&rec, 7.5, 0.05, 0.3);
    let want = &g["oscillator"];
    thin("oscillator: t", &osc.t, &want["t"], 41, 1e-12);
    thin(
        "oscillator: acceleration",
        &osc.acceleration,
        &want["acceleration"],
        41,
        RTOL,
    );
    thin(
        "oscillator: displacement",
        &osc.displacement,
        &want["displacement"],
        41,
        RTOL,
    );
    one("oscillator: end", osc.end, &want["end"], 1e-12);
}

#[test]
fn the_measured_and_synthesized_records_and_the_chain_match_the_python() {
    let g = fixture("shock.json");
    let chain = the_chain();
    let result = modal_analysis(&chain).unwrap();
    for (name, pulse) in [
        (
            "at a mass",
            Pulse {
                shape: Shape::AtAMass,
                peak: 5.0,
                duration: 0.02,
                mass: 1,
                ..Pulse::default()
            },
        ),
        (
            "transient",
            Pulse {
                shape: Shape::Transient,
                peak: 50.0,
                duration: 0.01,
                noise: 0.02,
                offset: 0.01,
                seed: 3,
                ..Pulse::default()
            },
        ),
    ] {
        let want = &g["measured"][name];
        let f = bank(&pulse, Some(&result), PER_OCTAVE);
        thin(&format!("{name}: bank"), &f, &want["bank"], 5, 1e-12);
        let rec = record(&pulse, sample_rate(&pulse, *f.last().unwrap()), Some(&chain)).unwrap();
        one(&format!("{name}: fs"), rec.fs, &want["fs"], 1e-12);
        thin(&format!("{name}: a"), &rec.a, &want["a"], 29, RTOL);
        one(
            &format!("{name}: Δv"),
            rec.velocity_change(),
            &want["velocity_change"],
            1e-6,
        );
        spectrum(name, &srs(&rec, &f, 0.05).unwrap(), &want["srs"], RTOL);
    }
    for shape in [Shape::Sines, Shape::Wavelets] {
        let want = &g["synthesized"][shape.name()];
        let pulse = Pulse {
            shape,
            peak: 20.0,
            knee: 8.0,
            seed: 2,
            ..Pulse::default()
        };
        let rec = record(&pulse, 1500.0, None).unwrap();
        let syn = rec.synthesis.as_ref().unwrap();
        let what = shape.name();
        one(&format!("{what}: length"), pulse.length(), &want["length"], 1e-12);
        close(
            &format!("{what}: band"),
            &[pulse.band().0, pulse.band().1],
            &flat(&want["band"]),
            1e-12,
        );
        one(&format!("{what}: fs"), rec.fs, &want["fs"], 1e-12);
        close(
            &format!("{what}: components"),
            &syn.f,
            &flat(&want["components"]),
            1e-12,
        );
        close(&format!("{what}: delay"), &syn.delay, &flat(&want["delay"]), 1e-12);
        assert_eq!(
            syn.iterations as u64,
            want["iterations"].as_u64().unwrap(),
            "{what}: rounds"
        );
        close(
            &format!("{what}: amplitude"),
            &syn.amplitude,
            &flat(&want["amplitude"]),
            1e-7,
        );
        close(&format!("{what}: error"), &syn.error, &flat(&want["error"]), 1e-6);
        close(
            &format!("{what}: half-cycles"),
            syn.half_cycles.as_deref().unwrap_or(&[]),
            &flat(&want["half_cycles"]),
            0.0,
        );
        close(
            &format!("{what}: ζ"),
            syn.zeta.as_deref().unwrap_or(&[]),
            &flat(&want["zeta"]),
            1e-12,
        );
        thin(&format!("{what}: a"), &rec.a, &want["a"], 31, 1e-7);
        close(
            &format!("{what}: target"),
            &target(&pulse, &bank(&pulse, None, PER_OCTAVE)),
            &flat(&want["target"]),
            1e-12,
        );
    }
    let base = record(
        &Pulse {
            shape: Shape::Haversine,
            peak: 3.0,
            duration: 0.05,
            ..Pulse::default()
        },
        2000.0,
        None,
    )
    .unwrap();
    let mut a = base.a.clone();
    a.extend([0.0; 300]);
    let r = chain_response(&chain, &a, base.fs).unwrap();
    let want = &g["chain"];
    one("chain: fs", base.fs, &want["fs"], 1e-12);
    let rows = |m: &[Vec<f64>]| -> Vec<f64> { m.iter().step_by(13).flatten().copied().collect() };
    close(
        "chain: displacement",
        &rows(&r.displacement),
        &flat(&want["displacement"]),
        RTOL,
    );
    close(
        "chain: acceleration",
        &rows(&r.acceleration),
        &flat(&want["acceleration"]),
        RTOL,
    );
}

#[test]
fn the_buildings_spectrum_and_modes_match_the_python() {
    let g = fixture("seismic.json");
    let b = building(5, 1e4, 5e6, 0.05).unwrap();
    let systems = [
        ("building", b.clone()),
        ("tank", with_tank(&b, 0.02).unwrap()),
        ("bearings", on_bearings(&b, 1e4, 3e5, 0.15).unwrap()),
    ];
    for (name, s) in &systems {
        let want = &g["systems"][name];
        close(&format!("{name}: masses"), s.masses(), &flat(&want[0]), 1e-12);
        close(&format!("{name}: springs"), s.stiffness(), &flat(&want[1]), 1e-12);
        close(&format!("{name}: dampers"), s.damping(), &flat(&want[2]), 1e-9);
    }
    let t = geomspace(0.02, 5.0, 60);
    close("periods", &t, &flat(&g["T"]), 1e-12);
    for (i, (ground, _)) in GROUND.iter().enumerate() {
        for (k, zeta) in [0.05, 0.15].into_iter().enumerate() {
            let d = Design {
                pga_g: 0.3,
                ground: i,
                zeta,
            };
            let sa: Vec<f64> = t.iter().map(|t| design_sa(&d, *t)).collect();
            close(
                &format!("{ground} at ζ {zeta}"),
                &sa,
                &flat(&g["spectra"][ground][k]),
                1e-12,
            );
        }
    }
    let eta: Vec<f64> = [0.02, 0.05, 0.3]
        .into_iter()
        .map(|zeta| {
            Design {
                zeta,
                ..Design::default()
            }
            .eta()
        })
        .collect();
    close("η", &eta, &flat(&g["eta"]), 1e-12);
    for (name, s) in &systems {
        let want = &g["modal"][name];
        let m = modal(s, &Design::default()).unwrap();
        let n = m.f.len();
        close(&format!("{name}: f"), &m.f, &flat(&want["f"]), 1e-9);
        close(&format!("{name}: T"), &m.period, &flat(&want["T"]), 1e-9);
        let g2: Vec<f64> = m.gamma.iter().map(|g| g * g).collect();
        close(&format!("{name}: Γ²"), &g2, &flat(&want["gamma2"]), 1e-8);
        let gphi: Vec<f64> = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| m.phi.at(i, j) * m.gamma[j])
            .collect();
        close(&format!("{name}: Γφ"), &gphi, &flat(&want["gamma_phi"]), 1e-8);
        close(
            &format!("{name}: effective mass"),
            &m.effective_mass,
            &flat(&want["effective_mass"]),
            1e-8,
        );
        close(&format!("{name}: S_a"), &m.sa, &flat(&want["sa"]), 1e-9);
        let abs = |v: &[Vec<f64>]| -> Vec<f64> { v.iter().flatten().map(|x| x.abs()).collect() };
        close(
            &format!("{name}: floors"),
            &abs(&m.displacement),
            &flat(&want["displacement"]),
            1e-8,
        );
        close(&format!("{name}: drifts"), &abs(&m.drift), &flat(&want["drift"]), 1e-8);
        close(&format!("{name}: shears"), &abs(&m.shear), &flat(&want["shear"]), 1e-8);
        let rho = correlation(&m.f, &vec![0.05; n]);
        close(&format!("{name}: ρ"), &rho.concat(), &flat(&want["rho"]), 1e-9);
        for rule in RULES {
            let shear = combine(&m.shear, rule, Some(&rho)).unwrap();
            close(
                &format!("{name}: shear by {}", rule.name()),
                &shear,
                &flat(&want["combined"][rule.name()]),
                1e-8,
            );
            let floors = combine(&m.displacement, rule, Some(&rho)).unwrap();
            close(
                &format!("{name}: floors by {}", rule.name()),
                &floors,
                &flat(&want["floors"][rule.name()]),
                1e-8,
            );
        }
    }
}

#[test]
fn the_ground_motions_match_the_python() {
    let g = fixture("seismic.json");
    let a = accelerogram(&Design::default(), 1).unwrap();
    thin("accelerogram", &a.a, &g["accelerogram"]["a"], 17, 1e-7);
    close("accelerogram: f", &a.f, &flat(&g["accelerogram"]["f"]), 1e-12);
    close(
        "accelerogram: spectrum",
        &a.spectrum,
        &flat(&g["accelerogram"]["spectrum"]),
        1e-7,
    );
    let recs = records(
        &Design {
            pga_g: 0.25,
            ground: 3,
            ..Design::default()
        },
        2,
    )
    .unwrap();
    for (i, r) in recs.iter().enumerate() {
        thin(&format!("record {}", i + 1), &r.a, &g["records"][i]["a"], 19, 1e-7);
        close(
            &format!("record {}: spectrum", i + 1),
            &r.spectrum,
            &flat(&g["records"][i]["spectrum"]),
            1e-7,
        );
    }
}

fn peaks_close(what: &str, p: &Peaks, want: &Value) {
    let tol = 1e-7;
    close(&format!("{what}: primary"), &p.primary, &flat(&want["primary"]), tol);
    close(&format!("{what}: residual"), &p.residual, &flat(&want["residual"]), tol);
    close(&format!("{what}: when"), &p.when, &flat(&want["when"]), 1e-9);
    let reached: Vec<bool> = want["reached"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_bool().unwrap())
        .collect();
    assert_eq!(p.reached, reached, "{what}: reached");
    close(&format!("{what}: floors"), &p.floor, &flat(&want["floor"]), tol);
    close(&format!("{what}: drifts"), &p.drift, &flat(&want["drift"]), tol);
    close(&format!("{what}: shears"), &p.shear, &flat(&want["shear"]), tol);
    one(&format!("{what}: base shear"), p.base_shear, &want["base_shear"], tol);
}

fn now_close(what: &str, run: &LiveShock, want: &Value) {
    one(&format!("{what}: t"), run.t, &want["t"], 1e-12);
    one(&format!("{what}: h"), run.h, &want["h"], 1e-12);
    close(&format!("{what}: state"), &run.s, &flat(&want["s"]), 1e-7);
    close(&format!("{what}: marks"), &run.edits, &flat(&want["edits"]), 1e-12);
    peaks_close(what, &run.peaks, &want["peaks"]);
}

#[test]
fn the_live_run_matches_the_python() {
    let g = fixture("live_shock.json");
    let b = building(3, 1e4, 2e6, 0.05).unwrap();
    let mut run = LiveShock::new(&b, None, 0.05, None).unwrap();
    one("rest: h", run.h, &g["rest"]["h"], 1e-12);
    close("rest: row", &run.freqs, &flat(&g["rest"]["freqs"]), 1e-12);
    assert_eq!(run.s.len() as u64, g["rest"]["size"].as_u64().unwrap());
    run.fire(Shot {
        pulse: Pulse {
            shape: Shape::HalfSine,
            peak: 30.0,
            duration: 0.05,
            ..Pulse::default()
        },
        ..Shot::default()
    })
    .unwrap();
    one("fired: h", run.h, &g["fired"]["h"], 1e-12);
    one("fired: end", run.end(), &g["fired"]["end"], 1e-12);
    for _ in 0..3 {
        run.advance(0.1, MAX_STEPS);
    }
    let want = &g["run"];
    let rows: Vec<usize> = (0..run.record.len()).step_by(9).collect();
    let t: Vec<f64> = rows.iter().map(|i| run.record.t[*i]).collect();
    let y: Vec<f64> = rows.iter().flat_map(|i| run.record.row(*i).to_vec()).collect();
    close("run: record t", &t, &flat(&want["record_t"]), 1e-12);
    close("run: record", &y, &flat(&want["y"]), 1e-7);
    now_close("run", &run, want);
    for want in g["changes"].as_array().unwrap() {
        let name = want["change"].as_str().unwrap();
        match name {
            "zeta" => run.set_row(&run.freqs.clone(), Some(0.1)).unwrap(),
            "one" => {
                let mut f = run.freqs.clone();
                *f.last_mut().unwrap() = 40.0;
                run.set_row(&f, None).unwrap();
            }
            "mount" => run.set_mount(Some(2)).unwrap(),
            "heavier" => {
                let mut m = b.masses().to_vec();
                m[1] *= 2.0;
                let heavier =
                    ChainSystem::new(m, b.stiffness().to_vec(), b.damping().to_vec(), vec![0.0; 3], 1.0).unwrap();
                run.set_building(&heavier).unwrap();
            }
            "floors" => run.set_building(&building(4, 1e4, 2e6, 0.05).unwrap()).unwrap(),
            _ => panic!("{name}"),
        }
        run.advance(0.2, MAX_STEPS);
        now_close(name, &run, want);
    }
    let mut quake = LiveShock::new(&b, None, 0.05, None).unwrap();
    quake
        .fire(Shot {
            quake: true,
            design: Design {
                pga_g: 0.2,
                ground: 1,
                ..Design::default()
            },
            seed: 2,
            ..Shot::default()
        })
        .unwrap();
    for _ in 0..15 {
        quake.advance(0.1, MAX_STEPS);
    }
    let want = &g["quake"];
    one("quake: end", quake.end(), &want["end"], 1e-12);
    now_close("quake", &quake, want);
}

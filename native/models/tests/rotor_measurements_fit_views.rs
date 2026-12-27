//! Rotor measurements' fit and MAC views against the Python's (`tests/golden/rotor_measurements_fit_views.json`;
//! `tests/golden.py`'s `rotor_measurements_fit_views` says what it holds), and `fit_from`'s LSCF, LSRF and swept
//! branches against the Rust's own `rotor_fits` and `rotor_swept_fit` (on a run their poles are the machine's BLAS's
//! to say, so the Python's can't be matched; those modules' own fixtures check them against the Python).

use crate::builder_plain;
use crate::measure_plain;

use builder_plain::{close, close_to, fixture, flat, number, rotor};
use faer::c64;
use measure_plain::{state, text};
use serde_json::Value;
use vib_models::live_measurement::{LiveMeasurement, Stage};
use vib_models::rotor_builder_sweep::Critical;
use vib_models::rotor_fits::{self as rf, Found, Method, Prepared, Weight};
use vib_models::rotor_measurements_trials::{self as rt, MeasureState};
use vib_models::rotor_measurements_views::{self as v, Curve, FitData, FitRow, FitView, Mark, Progress};
use vib_models::rotor_swept_fit::Forcing;

fn cases() -> Value {
    fixture("rotor_measurements_fit_views")["cases"].clone()
}

fn complex_rows(v: &Value) -> Vec<Vec<c64>> {
    let (re, im) = (&v["re"], &v["im"]);
    re.as_array()
        .unwrap()
        .iter()
        .zip(im.as_array().unwrap())
        .map(|(r, i)| flat(r).into_iter().zip(flat(i)).map(|(a, b)| c64::new(a, b)).collect())
        .collect()
}

fn complex_flat(v: &Value) -> Vec<f64> {
    let mut out = flat(&v["re"]);
    out.extend(flat(&v["im"]));
    out
}

fn split(values: &[c64]) -> Vec<f64> {
    let mut out: Vec<f64> = values.iter().map(|z| z.re).collect();
    out.extend(values.iter().map(|z| z.im));
    out
}

fn stage(key: &str) -> Stage {
    Stage::ALL.into_iter().find(|s| s.key() == key).unwrap()
}

fn data(d: &Value) -> FitData {
    FitData {
        legs: d["legs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| {
                let p = &g["prepared"];
                let weight = Weight::ALL.into_iter().find(|w| w.key() == text(&p["weight"])).unwrap();
                let prepared = Prepared {
                    rpm: flat(&p["rpm"]),
                    vectors: complex_rows(&p["vectors"]),
                    weight,
                };
                (stage(text(&g["stage"])), prepared, number(&g["rate"]))
            })
            .collect(),
        band: (number(&d["band"][0]), number(&d["band"][1])),
        sensors: flat(&d["sensors"]).iter().map(|x| *x as usize).collect(),
        criticals: d["criticals"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| Critical {
                rpm: number(&c["rpm"]),
                whirl: number(&c["whirl"]),
                zeta: number(&c["zeta"]),
                branch: number(&c["branch"]) as usize,
            })
            .collect(),
        settling: number(&d["settling"]),
        labels: d["labels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| text(s).to_string())
            .collect(),
        angles: flat(&d["angles"]),
    }
}

/// The Rust's own fit data off its own run, against the Python's stored: to ten digits.
fn same_data(found: &FitData, want: &FitData, what: &str) {
    assert_eq!(found.legs.len(), want.legs.len(), "{what}: legs");
    for ((s, p, r), (ws, wp, wr)) in found.legs.iter().zip(&want.legs) {
        assert_eq!((s, p.weight), (ws, wp.weight), "{what}: a leg");
        close(&[*r], &[*wr], &format!("{what}: rate"));
        close(&p.rpm, &wp.rpm, &format!("{what}: rpm"));
        let flat = |v: &[Vec<c64>]| split(&v.iter().flatten().copied().collect::<Vec<_>>());
        close(&flat(&p.vectors), &flat(&wp.vectors), &format!("{what}: vectors"));
    }
    close(
        &[found.band.0, found.band.1],
        &[want.band.0, want.band.1],
        &format!("{what}: band"),
    );
    assert_eq!(found.sensors, want.sensors, "{what}: sensors");
    assert_eq!(found.labels, want.labels, "{what}: labels");
    close(&found.angles, &want.angles, &format!("{what}: angles"));
    close(&[found.settling], &[want.settling], &format!("{what}: settling"));
    let crit = |c: &[Critical]| c.iter().flat_map(|x| [x.rpm, x.zeta]).collect::<Vec<_>>();
    close(
        &crit(&found.criticals),
        &crit(&want.criticals),
        &format!("{what}: criticals"),
    );
}

/// `close` at a tolerance of its own: the circle fit's ζ agrees to 1e-5 (`identification`'s docstring).
fn near(found: &[f64], want: &[f64], rtol: f64, what: &str) {
    let scale = want
        .iter()
        .filter(|w| w.is_finite())
        .fold(0.0_f64, |m, w| m.max(w.abs()));
    close_to(found, want, scale, rtol, what);
}

fn same_curves(found: &[Curve], want: &Value, what: &str, rtol: f64) {
    let want = want.as_array().unwrap();
    assert_eq!(found.len(), want.len(), "{what}: how many curves");
    for (c, w) in found.iter().zip(want) {
        let what = format!("{what}, {}", c.label);
        assert_eq!(c.label, text(&w["label"]), "{what}");
        assert_eq!(c.role, text(&w["role"]), "{what}: role");
        assert_eq!(
            (c.dashed, c.steady),
            (w["dashed"].as_bool().unwrap(), w["steady"].as_bool().unwrap()),
            "{what}: dashed, steady"
        );
        near(&c.rpm, &flat(&w["rpm"]), rtol, &format!("{what}: rpm"));
        near(
            &split(&c.values),
            &complex_flat(&w["values"]),
            rtol,
            &format!("{what}: values"),
        );
    }
}

fn same_marks(found: &[Mark], want: &Value, what: &str, rtol: f64) {
    let want = want.as_array().unwrap();
    assert_eq!(found.len(), want.len(), "{what}: how many marks");
    for (m, w) in found.iter().zip(want) {
        let what = format!("{what}, {}", m.label);
        assert_eq!(m.label, text(&w["label"]), "{what}");
        assert_eq!(
            (m.role.as_str(), m.dashed, m.dots),
            (
                text(&w["role"]),
                w["dashed"].as_bool().unwrap(),
                w["dots"].as_bool().unwrap()
            ),
            "{what}"
        );
        near(&m.x, &flat(&w["x"]), rtol, &format!("{what}: x"));
        near(&m.y, &flat(&w["y"]), rtol, &format!("{what}: y"));
    }
}

fn same_rows(found: &[FitRow], want: &Value, what: &str, rtol: f64) {
    let want = want.as_array().unwrap();
    assert_eq!(found.len(), want.len(), "{what}: how many rows");
    for (r, w) in found.iter().zip(want) {
        assert_eq!(
            (r.who.as_str(), r.leg.as_str()),
            (text(&w["who"]), text(&w["leg"])),
            "{what}: a row"
        );
        let numbers = [r.rpm, r.zeta, r.rpm_error, r.zeta_error];
        let want: Vec<f64> = ["rpm", "zeta", "rpm_error", "zeta_error"]
            .iter()
            .map(|k| number(&w[*k]))
            .collect();
        for (i, (f, x)) in numbers.iter().zip(&want).enumerate() {
            // an error is a share, (ζ − ζ_crit)/ζ_crit: a ζ off by rtol moves it by rtol (1 + share)
            let scale = if i < 2 { x.abs() } else { 1.0 + x.abs() };
            close_to(&[*f], &[*x], scale, rtol, &format!("{what}: {} {}", r.who, r.leg));
        }
        assert_eq!(
            (r.orders, r.damped),
            (number(&w["orders"]) as usize, number(&w["damped"]) as usize),
            "{what}: orders, damped"
        );
    }
}

fn found(v: &Value) -> Vec<Found> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|f| Found {
            rpm: number(&f["rpm"]),
            zeta: number(&f["zeta"]),
            shape: flat(&f["shape"]["re"])
                .into_iter()
                .zip(flat(&f["shape"]["im"]))
                .map(|(a, b)| c64::new(a, b))
                .collect(),
            sensor: f["sensor"].as_u64().map(|s| s as usize),
        })
        .collect()
}

fn same_found(f: &[Found], want: &Value, what: &str, rtol: f64) {
    let want = found(want);
    assert_eq!(f.len(), want.len(), "{what}: how many found");
    for (a, b) in f.iter().zip(&want) {
        near(&[a.rpm, a.zeta], &[b.rpm, b.zeta], rtol, &format!("{what}: found"));
        near(&split(&a.shape), &split(&b.shape), rtol, &format!("{what}: shape"));
        assert_eq!(a.sensor, b.sensor, "{what}: sensor");
    }
}

fn same_view(fv: &FitView, w: &Value, what: &str, rtol: f64) {
    assert_eq!(
        fv.sensors,
        flat(&w["sensors"]).iter().map(|x| *x as usize).collect::<Vec<_>>(),
        "{what}"
    );
    same_curves(&fv.data, &w["data"], &format!("{what}: data"), rtol);
    same_curves(&fv.fits, &w["fits"], &format!("{what}: fits"), rtol);
    same_rows(&fv.rows, &w["rows"], &format!("{what}: rows"), rtol);
    assert!(
        fv.stabilization.is_empty() && w["stabilization"].as_array().unwrap().is_empty(),
        "{what}"
    );
    near(
        &[fv.band.0, fv.band.1],
        &flat(&w["band"]),
        rtol,
        &format!("{what}: band"),
    );
    same_found(&fv.found, &w["found"], what, rtol);
    assert_eq!(fv.note, text(&w["note"]), "{what}: note");
    near(&[fv.misfit], &[number(&w["misfit"])], rtol, &format!("{what}: misfit"));
    same_marks(&fv.marks, &w["marks"], &format!("{what}: marks"), rtol);
    match (&fv.method, w["method"].is_null()) {
        (None, true) => {}
        (Some(m), false) => {
            let mw = &w["method"];
            assert_eq!(
                (m.kind, m.title.as_str()),
                (text(&mw["kind"]), text(&mw["title"])),
                "{what}"
            );
            same_curves(&m.curves, &mw["curves"], &format!("{what}: method"), rtol);
            same_marks(&m.marks, &mw["marks"], &format!("{what}: method"), rtol);
            match (&m.grid, mw["grid"].is_null()) {
                (None, true) => {}
                (Some(g), false) => near(&g.rings, &flat(&mw["grid"]["rings"]), rtol, &format!("{what}: rings")),
                _ => panic!("{what}: a grid on one side only"),
            }
        }
        _ => panic!("{what}: a method view on one side only"),
    }
    let names: Vec<String> = w["found_names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| text(s).to_string())
        .collect();
    assert_eq!(fv.found_names, names, "{what}: found names");
}

/// Each run the cases fit, finished as the Python's was, on the app's own draws.
fn runs(c: &Value) -> Vec<(String, LiveMeasurement, MeasureState)> {
    c["runs"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(key, r)| {
            let s = state(&r["state"]);
            let r_ = rotor(&r["rotor"]);
            let top = rt::run_top(&s, s.top_rpm.unwrap_or(3600.0));
            let mut run = rt::live(&s, &r_, top).unwrap().expect("a rotor it can measure");
            while !run.finished() {
                run.advance(0.5);
            }
            close(&[run.live.t()], &[number(&r["t"])], &format!("{key}: t"));
            (key.clone(), run, s)
        })
        .collect()
}

#[test]
fn every_fit_and_mac_shows_what_the_pythons_does() {
    let c = cases();
    let runs = runs(&c);
    let run_of = |key: &str| &runs.iter().find(|r| r.0 == key).unwrap().1;
    for (name, case) in c["fits"].as_object().unwrap() {
        let run = run_of(text(&case["run"]));
        let s = state(&case["state"]);
        let stored = data(&case["data"]);
        same_data(&v::fit_data(run, &s), &stored, name);
        let mut steps = vec![];
        let fv = v::fit_from(&stored, &s, None, &mut |p| {
            steps.push(v::step_text(&p));
            true
        })
        .unwrap();
        assert!(
            case["steps"].as_array().unwrap().is_empty() && steps.is_empty(),
            "{name}: steps"
        );
        let rtol = if s.method == Method::Circle { 1e-5 } else { 1e-6 };
        same_view(&fv, &case["view"], name, rtol);
        let kept = v::keep(run, &s, &fv, 2);
        let kw = &case["kept"];
        assert_eq!(kept.label, text(&kw["label"]), "{name}: kept");
        assert_eq!(kept.setup, text(&kw["setup"]), "{name}: kept's setup");
        same_rows(&kept.rows, &kw["rows"], &format!("{name}: kept"), rtol);
        assert_eq!(v::kept_text(&kept), text(&kw["text"]), "{name}: kept's text");
    }
    for (key, m) in c["macs"].as_object().unwrap() {
        let (_, run, s) = runs.iter().find(|r| &r.0 == key).unwrap();
        let s = MeasureState {
            checked: (0..run.sensors.len()).collect(),
            ..s.clone()
        };
        let grid = v::exact_grid(&run.live.rotor, &run.sensors, run.top);
        let names: Vec<String> = m["names"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| text(s).to_string())
            .collect();
        let mv = v::mac_view(run, &s, &grid, &found(&m["found"]), &names);
        same_curves(&mv.curves, &m["curves"], &format!("{key}: MAC"), 1e-6);
        let shapes = m["shapes"].as_array().unwrap();
        assert_eq!(mv.shapes.len(), shapes.len(), "{key}: shapes");
        for ((n, values), w) in mv.shapes.iter().zip(shapes) {
            assert_eq!(n, text(&w[0]), "{key}: a shape");
            close(values, &flat(&w[1]), &format!("{key}: {n}"));
        }
        let modes: Vec<String> = m["modes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| text(s).to_string())
            .collect();
        assert_eq!(mv.modes, modes, "{key}: modes");
        assert_eq!(mv.note, text(&m["note"]), "{key}: note");
        assert_eq!(mv.sensors, text(&m["sensors"]), "{key}: sensors");
        let at = m["found_at"].as_array().unwrap();
        assert_eq!(mv.found_at.len(), at.len(), "{key}: found at");
        for ((rpm, n), w) in mv.found_at.iter().zip(at) {
            close(&[*rpm], &[number(&w[0])], &format!("{key}: found at"));
            assert_eq!(n, text(&w[1]), "{key}: found at");
        }
        match (&mv.auto, m["auto"].is_null()) {
            (None, true) => {}
            (Some(a), false) => close(&a.concat(), &flat(&m["auto"]), &format!("{key}: AutoMAC")),
            _ => panic!("{key}: an AutoMAC on one side only"),
        }
        let kept = v::keep_mac(&mv, &s);
        assert_eq!(kept.layout, text(&m["kept"]["layout"]), "{key}: kept MAC");
        let labels: Vec<String> = m["kept"]["labels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| text(s).to_string())
            .collect();
        assert_eq!(
            kept.curves.iter().map(|c| c.label.clone()).collect::<Vec<_>>(),
            labels,
            "{key}: kept MAC"
        );
        assert_eq!(v::fit_axis(&s), text(&m["fit axis"]), "{key}: fit axis");
        assert_eq!(v::band_text(s.settling), text(&m["band text"]), "{key}: band text");
    }
}

/// The fast run of the fixture, the Rust's own.
fn fast_run() -> (LiveMeasurement, MeasureState) {
    let c = cases();
    let mut runs = runs(&c);
    let i = runs.iter().position(|r| r.0 == "fast").unwrap();
    let (_, run, s) = runs.swap_remove(i);
    (run, s)
}

#[test]
fn lscf_and_lsrf_rows_and_diagram_are_rotor_fits_own() {
    let (run, s) = fast_run();
    for method in [Method::Lscf, Method::Lsrf] {
        let s = MeasureState {
            method,
            checked: vec![0, 1, 2, 3],
            ..s.clone()
        };
        let data = v::fit_data(&run, &s);
        let fv = v::fit_from(&data, &s, None, &mut |_| true).unwrap();
        let (lo, hi) = data.band;
        let mut points = 0;
        for (stage, p, _) in &data.legs {
            let f = rf::fit(p, method, &data.sensors, lo, hi, None);
            let stab = f.stabilization.as_ref().expect("a diagram");
            let mine: Vec<&v::StabPoint> = fv.stabilization.iter().filter(|x| x.leg == *stage).collect();
            assert_eq!(
                mine.len(),
                stab.poles.iter().map(Vec::len).sum::<usize>(),
                "{method:?}: the diagram"
            );
            points += mine.len();
            for x in &mine {
                assert_eq!(
                    x.used,
                    f.chosen.contains(&(x.order, x.index)),
                    "{method:?}: a pole used"
                );
            }
            // the together rows: every mode used, the steadiest first
            let rows: Vec<&FitRow> = fv
                .rows
                .iter()
                .filter(|r| r.who == "4 together" && r.leg == stage.label())
                .collect();
            assert_eq!(rows.len(), f.found.len().max(1), "{method:?}: rows");
            let most = f.damped.iter().copied().max().unwrap_or(0);
            assert_eq!(rows[0].damped, most, "{method:?}: the steadiest first");
            for col in fv.pole_table.iter().filter(|c| c.leg == *stage) {
                assert!(col.orders >= 1 && col.cells.iter().any(|(o, i, _)| (*o, *i) == col.middle));
                let orders: std::collections::BTreeSet<usize> = col.cells.iter().map(|c| c.0).collect();
                assert!(
                    orders.len() >= v::POLE_ROW_ORDERS,
                    "{method:?}: a short column in the table"
                );
            }
        }
        assert_eq!(points, fv.stabilization.len());
        // then each sensor alone, its reading only
        for k in &data.sensors {
            let label = &data.labels[*k];
            assert!(fv.rows.iter().filter(|r| &r.who == label).count() <= data.legs.len() + 1);
        }
    }
}

#[test]
fn the_swept_fit_is_rotor_swept_fits_own_and_stops_when_asked() {
    let (run, s) = fast_run();
    let s = MeasureState {
        method: Method::Swept,
        forcing: Forcing::Unbalance,
        checked: vec![1],
        legs: rt::Legs::Up,
        ..s
    };
    let data = v::fit_data(&run, &s);
    let mut heard = vec![];
    let fv = v::fit_from(&data, &s, None, &mut |p| {
        heard.push(p);
        true
    })
    .unwrap();
    let Some(Progress::Start(start)) = heard.first() else {
        panic!("it says where it starts first")
    };
    // the same fit, run directly from the same start
    let (begin, _) = v::starts(&data, None, &mut |_| true).unwrap();
    assert_eq!(start.modes, begin);
    let (direct, _) = v::swept_fit(&data, s.forcing, None, &mut |_| true).unwrap();
    assert_eq!(fv.found.len(), direct.found.len());
    for (a, b) in fv.found.iter().zip(&direct.found) {
        assert_eq!((a.rpm, a.zeta), (b.rpm, b.zeta));
    }
    assert_eq!(fv.misfit, direct.misfit);
    assert!(fv.note.contains("The model misses the vectors by"), "{}", fv.note);
    assert!(heard.iter().skip(1).all(|p| matches!(p, Progress::Step(_))));
    assert!(heard.iter().all(|p| !v::step_text(p).is_empty()));
    // asked to stop at its first step, it stops
    let mut asked = 0;
    let stopped = v::fit_from(&data, &s, None, &mut |_| {
        asked += 1;
        asked < 2
    });
    assert!(stopped.is_err() && asked == 2);
}

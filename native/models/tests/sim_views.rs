//! Simulation & modal analysis's views against the Python's (`tests/golden/sim_views.json`; `tests/golden.py` says
//! what it holds): each state's setup, its modes, table and note both ways, the Frequency response tab and
//! friction's curves, the strip chart's curves and rows, the energy, a release, the stride and the clock; and the
//! Damping tab through landed values, a changed chain and the curves. Texts exactly; numbers to RTOL of the largest
//! in their array (a lone number, of itself or 1).

use std::path::PathBuf;

use faer::c64;
use serde_json::{Value, json};
use vib_models::chain::ChainSystem;
use vib_models::damper_sweep::{DamperRecord, DampingView, Sweeps, damping_view, locked_hz, update};
use vib_models::forcing::{ForceKind, ForceSettings};
use vib_models::modal::{friction_zeta, modal_analysis, modal_coordinate_map};
use vib_models::presets::without_absorber;
use vib_models::sim_trials::{COORDS, SimTrial, kind_from_key, kind_key, setup, state_of};
use vib_models::sim_views::{
    Curves, FrfCurve, Method, clock_text, drive_hz, energy_state, frf_view, friction_view, modal_note, mode_entries,
    plot_curves, plot_row, release_state, rotate, store_stride, table_view,
};

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "sim_views.json",
    ]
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

fn every<T: Clone>(xs: &[T], k: usize) -> Vec<T> {
    xs.iter().step_by(k).cloned().collect()
}

const EVERY: usize = 10;

/// A state from its plain JSON (`plain(SimTrial)`).
pub fn trial(v: &Value) -> SimTrial {
    let opt_f = |k: &str| number(&v[k]);
    SimTrial {
        name: v["name"].as_str().unwrap_or("").into(),
        note: v["note"].as_str().unwrap_or("").into(),
        masses: v["masses"].as_array().map(|_| arr(&v["masses"])).unwrap_or_default(),
        springs: v["springs"].as_array().map(|_| arr(&v["springs"])).unwrap_or_default(),
        dampers: v["dampers"].as_array().map(|_| arr(&v["dampers"])).unwrap_or_default(),
        preset: v["preset"].as_str().unwrap_or("").into(),
        n: v["n"].as_u64().unwrap_or(4) as usize,
        damping: v["damping"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|p| (p[0].as_u64().unwrap() as usize, number(&p[1]).unwrap()))
                    .collect()
            })
            .unwrap_or_default(),
        friction: opt_f("friction").unwrap_or(0.0),
        state_space: v["state_space"].as_bool().unwrap_or(false),
        coords: COORDS.iter().position(|c| v["coords"].as_str() == Some(c)).unwrap_or(0),
        by_mode: v["by_mode"].as_bool().unwrap_or(false),
        speed: opt_f("speed").unwrap_or(1.0),
        window: opt_f("window").unwrap_or(10.0),
        release: v["release"].as_u64().map(|r| r as usize),
        amplitude: opt_f("amplitude").unwrap_or(20.0),
        animate: v["animate"].as_bool().unwrap_or(false),
        tune: v["tune"].as_u64().unwrap_or(0) as usize,
        kind: v["kind"].as_str().and_then(kind_from_key),
        sweep: v["sweep"]
            .as_array()
            .map(|a| (number(&a[0]).unwrap(), number(&a[1]).unwrap(), number(&a[2]).unwrap())),
        base: v["base"]
            .as_array()
            .map(|a| (number(&a[0]).unwrap(), number(&a[1]).unwrap())),
        apply: v["apply"].as_bool().unwrap_or(false),
        frf_tab: v["frf_tab"].as_bool().unwrap_or(false),
        damping_tab: v["damping_tab"].as_bool().unwrap_or(false),
        swept: v["swept"].as_u64().unwrap_or(0) as usize,
        curves: v["curves"].as_bool().unwrap_or(false),
        target: v["target"].as_u64().map(|r| r as usize),
        freq_hz: opt_f("freq_hz"),
        force: opt_f("force"),
    }
}

fn plain_trial(t: &SimTrial) -> Value {
    json!({
        "masses": nums(&t.masses), "springs": nums(&t.springs), "dampers": nums(&t.dampers), "preset": t.preset,
        "n": t.n, "damping": t.damping.iter().map(|(i, c)| json!([i, c])).collect::<Vec<_>>(),
        "friction": num(t.friction), "state_space": t.state_space, "coords": COORDS[t.coords], "by_mode": t.by_mode,
        "speed": t.speed, "window": t.window, "release": t.release, "amplitude": t.amplitude, "animate": t.animate,
        "tune": t.tune, "kind": t.kind.map(kind_key), "sweep": t.sweep.map(|(a, b, c)| json!([a, b, c])),
        "base": t.base.map(|(a, b)| json!([a, b])), "apply": t.apply, "frf_tab": t.frf_tab,
        "damping_tab": t.damping_tab, "swept": t.swept, "curves": t.curves, "target": t.target,
        "freq_hz": t.freq_hz, "force": t.force,
    })
}

fn frf_plain(curves: &[FrfCurve]) -> Value {
    Value::Array(
        curves
            .iter()
            .map(|c| {
                json!({
                    "magnitude": nums(&every(&c.magnitude, EVERY)),
                    "phase": c.phase.as_ref().map(|p| nums(&every(p, EVERY))),
                    "color": c.color, "style": c.style, "name": c.name,
                })
            })
            .collect(),
    )
}

fn curves_plain(c: &Curves) -> Value {
    json!({"title": c.title, "curves": c.curves.iter().map(|(a, b)| json!([a, b])).collect::<Vec<_>>(),
           "units": c.units, "min_span": num(c.min_span)})
}

fn damping_plain(v: &DampingView) -> Value {
    let pair = |p: &(Vec<f64>, Vec<f64>)| json!([nums(&p.0), nums(&p.1)]);
    json!({
        "title": v.title, "x_label": v.x_label, "y_label": v.y_label, "marker": v.marker.map(num),
        "x_range": [num(v.x_range.0), num(v.x_range.1)], "y_range": [num(v.y_range.0), num(v.y_range.1)],
        "note": v.note, "empty": v.empty,
        "modes": v.modes.iter().map(|m| json!({
            "label": m.label, "role": m.role, "now": pair(&m.now), "earlier": pair(&m.earlier),
            "exact": m.exact.as_ref().map(pair), "approx": m.approx.as_ref().map(pair),
        })).collect::<Vec<_>>(),
    })
}

#[test]
fn every_state_s_panels() {
    let f = fixture();
    for (name, c) in f["cases"].as_object().unwrap() {
        if c.get("state").is_none() {
            continue;
        }
        let t = trial(&c["state"]);
        let (system, force) = setup(&t).unwrap();
        let result = modal_analysis(&system).unwrap();
        let n = system.n();
        let zf = system.has_friction().then(|| friction_zeta(&system, &result, 0.02));
        let less = without_absorber(&system).unwrap();
        let frf = frf_view(&system, &result, force.target, force.base, less.as_ref(), Some(0.5)).unwrap();
        let (x, v, e, s_el, g) = (arr(&c["x"]), arr(&c["v"]), arr(&c["e"]), arr(&c["s_el"]), arr(&c["g"]));
        let energy = energy_state(&system, &result, &x, &v, g[0], g[1], (0.1, 0.2, 0.03, 0.01));
        let mut found = json!({
            "state": c["state"].clone(),
            "x": c["x"].clone(), "v": c["v"].clone(), "e": c["e"].clone(), "s_el": c["s_el"].clone(), "g": c["g"].clone(),
            "system": {"masses": nums(system.masses()), "stiffness": nums(system.stiffness()),
                       "damping": nums(system.damping()), "friction": nums(system.friction())},
            "force": {"target": force.target, "kind": kind_key(force.kind), "amplitude": num(force.amplitude),
                      "freq_hz": num(force.freq_hz), "sweep": [force.sweep_start_hz, force.sweep_end_hz, force.sweep_time],
                      "base": force.base, "base_amplitude": num(force.base_amplitude)},
            "frf": {"freqs": nums(&every(&frf.freqs, EVERY)), "count": frf.freqs.len(), "curves": frf_plain(&frf.curves),
                    "mode_lines": frf.mode_lines.iter().map(|(a, b)| json!([num(*a), b])).collect::<Vec<_>>(),
                    "label": frf.label, "title": frf.title, "span": [num(frf.span.0), num(frf.span.1)]},
            "energy": {"kinetic": num(energy.kinetic), "potential": num(energy.potential), "modal": nums(&energy.modal),
                       "added": num(energy.added), "work": num(energy.work), "dissipated": num(energy.dissipated),
                       "friction": num(energy.friction), "relative": energy.relative},
            "stride": [store_stride(1e-4, 6.0, &force), store_stride(1e-3, 6.0, &force)],
        });
        let back = state_of(&system, &force, &t);
        let mut want_back = c["read_back"].clone();
        let found_back = plain_trial(&back);
        for k in ["name", "note", "predict"] {
            want_back.as_object_mut().unwrap().remove(k);
        }
        same(&found_back, &want_back, &format!("{name}.read_back"));
        found["read_back"] = c["read_back"].clone(); // compared above, less the texts
        if let Some(args) = &frf.friction {
            let (fr, curves) = friction_view(args);
            found["friction"] = json!({"freqs": nums(&every(&fr, EVERY)), "curves": frf_plain(&curves)});
        }
        for (method, key) in [(Method::Classical, "CLASSICAL"), (Method::StateSpace, "STATE_SPACE")] {
            let entries = mode_entries(&result, method);
            let table = table_view(&result, method, zf.as_deref());
            let map = modal_coordinate_map(&system, &result, method == Method::StateSpace);
            let mut curves = Vec::new();
            let mut rows = Vec::new();
            for coords in 0..4 {
                for k in 0..3 {
                    curves.push(curves_plain(&plot_curves(coords, k, n, &entries)));
                    rows.push(nums(&plot_row(coords, k, &map, &x, &v, 0.4, &e, &s_el, [g[0], g[1]])));
                }
            }
            found[key] = json!({
                "entries": entries.iter().map(|en| json!({
                    "key": en.key, "shape": pairs(&en.shape), "spin": en.spin, "freq_hz": num(en.freq_hz),
                    "color": en.color, "legend": en.legend, "state0": nums(&en.state0), "listed": en.listed(),
                })).collect::<Vec<_>>(),
                "table": {"headers": table.headers, "rows": table.rows, "colors": table.colors, "hidden": table.hidden},
                "note": modal_note(&system, &result, method),
                "release": nums(&release_state(&entries[0], 20.0)),
                "rotated": pairs(&rotate(&entries[0], 0.7)),
                "curves": curves,
                "rows": rows,
            });
        }
        same(&found, c, name);
    }
}

#[test]
fn the_damping_tab_clock_and_drive() {
    let f = fixture();
    let tab = &f["cases"]["damping tab"];
    let base = ChainSystem::uniform(4, 1.0, 400.0, 2.0).unwrap();
    let mut sweeps = Sweeps::default();
    let mut record = DamperRecord::new(0);
    for want in tab["steps"].as_array().unwrap() {
        let element = want["element"].as_u64().unwrap() as usize;
        let mut k = base.stiffness().to_vec();
        if let Some(changed) = number(&want["changed"]) {
            k[1] = changed;
        }
        let landing: Vec<ChainSystem> = arr(&want["values"])
            .into_iter()
            .map(|c| {
                let mut d = base.damping().to_vec();
                d[element] = c;
                ChainSystem::new(base.masses().to_vec(), k.clone(), d, vec![0.0; 4], 1.0).unwrap()
            })
            .collect();
        let last = landing.last().unwrap().clone();
        let (r, view) = update(&mut sweeps, &record, &landing, &last, element, false).unwrap();
        record = r;
        let shown = damping_view(&mut sweeps, &record, &last, element, true).unwrap();
        let found = json!({
            "label": want["label"], "element": element, "values": want["values"], "changed": want["changed"],
            "zeta": record.points.iter().map(|p| nums(&p.zeta)).collect::<Vec<_>>(), "points": record.points.len(),
            "hidden": damping_plain(&view), "shown": damping_plain(&shown),
        });
        same(&found, want, want["label"].as_str().unwrap());
    }
    let locked: Vec<Value> = (0..4).map(|k| nums(&locked_hz(&base, k).unwrap())).collect();
    same(&Value::Array(locked), &tab["locked_hz"], "locked_hz");
    assert_eq!(
        json!([clock_text(1.5, 1e-3, None), clock_text(12.25, 5e-4, Some(3.125))]),
        f["cases"]["clock"]
    );
    let mut drives = Vec::new();
    for kind in [ForceKind::Harmonic, ForceKind::Chirp, ForceKind::Step] {
        for on in [false, true] {
            let s = ForceSettings {
                kind,
                ..ForceSettings::default()
            };
            drives.push(drive_hz(&s, on, Some(2.5)).map(num));
        }
    }
    same(&json!(drives), &f["cases"]["drive_hz"], "drive_hz");
}

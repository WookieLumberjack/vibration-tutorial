//! Coordinates & bases' views against the Python's numbers (`tests/golden/bases_views.json`; `tests/golden.py` says
//! what it holds): for each state the plane's still parts, the matrices, the readouts, the weights and the modes'
//! angle, arrows dragged and snapped, the parallelogram; and from a live run plucked as the page plucks it, the
//! coordinates, the energy along each arrow, its bars and triangles, and the One arrow tab with rails landed.

use std::path::PathBuf;

use serde_json::Value;
use vib_models::bases::{self as b, M2, TwoMass};
use vib_models::bases_trials::{self as bt, BasesTrial};
use vib_models::bases_views::{self as bv, Matrix, RailRecorder};
use vib_models::live_bases::{self as lb, LiveBases};

const RTOL: f64 = 1e-6;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "bases_views.json",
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
        Value::Bool(b) => f64::from(u8::from(*b)),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

/// Each number to RTOL of the largest finite one in its array.
fn close(found: &[f64], want: &[f64], what: &str) {
    assert_eq!(found.len(), want.len(), "{what}: lengths");
    let scale = want
        .iter()
        .filter(|w| w.is_finite())
        .fold(0.0f64, |m, w| m.max(w.abs()))
        .max(1e-300);
    for (i, (f, w)) in found.iter().zip(want).enumerate() {
        let same = if w.is_finite() {
            (f - w).abs() <= RTOL * scale
        } else {
            w.is_nan() && f.is_nan() || f == w
        };
        assert!(same, "{what}[{i}]: {f} against {w} (of {scale})");
    }
}

fn one(found: f64, want: &Value, what: &str) {
    close(&[found], &[number(want)], what);
}

fn pair(v: &Value) -> [f64; 2] {
    let a = flat(v);
    [a[0], a[1]]
}

fn state(v: &Value) -> BasesTrial {
    let f = |k: &str| number(&v[k]);
    BasesTrial {
        m1: f("m1"),
        m2: f("m2"),
        k1: f("k1"),
        k2: f("k2"),
        k3: f("k3"),
        c: f("c"),
        v1: pair(&v["v1"]),
        v2: pair(&v["v2"]),
        rail: v["rail"].as_bool().unwrap(),
        modes: v["modes"].as_bool().unwrap(),
        weighted: v["weighted"].as_bool().unwrap(),
        theory: v["theory"].as_bool().unwrap(),
        pluck: pair(&v["pluck"]),
        tab: v["tab"].as_u64().unwrap() as usize,
        ..BasesTrial::default()
    }
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect()
}

fn same_matrix(m: &Matrix, want: &Value, what: &str) {
    assert_eq!(m.symbol, want["symbol"].as_str().unwrap(), "{what}: symbol");
    assert_eq!(m.unit, want["unit"].as_str().unwrap(), "{what}: unit");
    let entries: Vec<Vec<String>> = want["entries"].as_array().unwrap().iter().map(strs).collect();
    assert_eq!(m.entries, entries, "{what}: entries");
    assert_eq!(m.coupled, want["coupled"].as_bool().unwrap(), "{what}: coupled");
    assert_eq!(m.rows, strs(&want["rows"]), "{what}: rows");
    assert_eq!(m.cols, strs(&want["cols"]), "{what}: cols");
    assert_eq!(m.row_groups, strs(&want["row_groups"]), "{what}: row groups");
    assert_eq!(m.col_groups, strs(&want["col_groups"]), "{what}: col groups");
}

fn curve(found: &(Vec<f64>, Vec<f64>), want: &Value, what: &str) {
    close(&found.0, &flat(&want[0]), &format!("{what} x"));
    close(&found.1, &flat(&want[1]), &format!("{what} y"));
}

#[test]
fn the_views_match_the_python() {
    let fx = fixture();
    let tips = [
        [0.03, 0.031],
        [-0.01, 0.0405],
        [0.0, 0.0],
        [0.2, -0.001],
        [0.004, 0.0002],
        [-0.05, -0.049],
    ];
    let mut seen = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        seen += 1;
        let (st, out) = (state(&case["inputs"]["state"]), &case["outputs"]);
        let w = |k: &str| format!("{name}: {k}");
        let (s, v): (TwoMass, M2) = (st.system(), st.basis());
        let wt = bt::weights(&s, st.weighted);
        // the plane
        let p = bv::plane_view(&s, &v, st.rail, st.modes, st.weighted);
        let pw = &out["plane"];
        close(&p.arrows.concat(), &flat(&pw["arrows"]), &w("arrows"));
        assert_eq!(p.labels, strs(&pw["labels"]), "{name}: labels");
        curve(&p.grid, &pw["grid"], &w("grid"));
        assert_eq!(p.modes.len(), pw["modes"].as_array().unwrap().len(), "{name}: modes");
        for (i, m) in p.modes.iter().enumerate() {
            curve(m, &pw["modes"][i], &w("mode line"));
        }
        close(&p.mode_tips.concat(), &flat(&pw["mode_tips"]), &w("mode tips"));
        curve(&p.rail, &pw["rail"], &w("rail"));
        one(p.span, &pw["span"], &w("span"));
        assert_eq!(p.note, pw["note"].as_str().unwrap(), "{name}: plane note");
        assert_eq!(p.axes.to_vec(), strs(&pw["axes"]), "{name}: axes");
        // the matrices
        let m = bv::matrices_view(&s, &v, st.rail);
        let mw = &out["matrices"];
        for (key, found) in [("given", &m.given), ("basis", &m.basis), ("matrices", &m.matrices)] {
            let want = mw[key].as_array().unwrap();
            assert_eq!(found.len(), want.len(), "{name}: {key}");
            for (f, x) in found.iter().zip(want) {
                same_matrix(f, x, &w(key));
            }
        }
        close(&m.hz, &flat(&mw["hz"]), &w("hz"));
        close(&m.alone, &flat(&mw["alone"]), &w("alone"));
        assert_eq!(m.sums, strs(&mw["sums"]), "{name}: sums");
        assert_eq!(m.note, mw["note"].as_str().unwrap(), "{name}: matrices note");
        // the small things
        close(&wt, &flat(&out["weights"]), &w("weights"));
        close(
            &[bt::mode_angle(&s, false), bt::mode_angle(&s, true)],
            &flat(&out["mode_angle"]),
            &w("mode angle"),
        );
        let targets = bt::snap_targets(&s);
        close(&targets.concat(), &flat(&out["snap_targets"]), &w("snap targets"));
        for (key, with) in [("dragged", &targets[..]), ("dragged free", &[][..])] {
            for (tip, want) in tips.iter().zip(out[key].as_array().unwrap()) {
                let (arrow, snapped) = bt::arrow_dragged(*tip, with);
                close(&arrow, &flat(&want[0]), &w(key));
                assert_eq!(snapped.map(|i| i as u64), want[1].as_u64(), "{name}: {key} snapped");
            }
        }
        close(
            &bt::unweighted(&wt, [0.01, -0.02]),
            &flat(&out["unweighted"]),
            &w("unweighted"),
        );
        let mut i = 0;
        for x in [[0.02, 0.01], [-0.013, 0.027]] {
            for weights in [None, Some(&wt)] {
                curve(
                    &bv::projection(&v, st.rail, &x, weights),
                    &out["projection"][i],
                    &w("projection"),
                );
                i += 1;
            }
        }
        let n = v[0][0].hypot(v[1][0]);
        let u = [v[0][0] / n, v[1][0] / n];
        let readouts = [
            bt::readout(&[0.0123, -0.0045], &v, true, false, None, None),
            bt::readout(&[0.0, 0.0], &v, false, false, None, None),
            bt::readout(&[0.0123, -0.0045], &v, false, true, None, None),
            bt::readout(&[0.0123, 0.0071], &v, false, true, Some(&u), None),
            bt::readout(&[0.0123, 0.0071], &v, false, true, Some(&u), Some(3.4567)),
        ];
        assert_eq!(readouts.to_vec(), strs(&out["readouts"]), "{name}: readouts");
        // a live run, plucked
        let lw = &out["live"];
        let mut live = LiveBases::new(s, lb::CAPACITY);
        if st.rail {
            live.set_rail(Some([v[0][0], v[1][0]]));
        }
        live.hold(if st.pluck != [0.0, 0.0] {
            st.pluck
        } else {
            [0.03, -0.01]
        });
        live.let_go();
        for _ in 0..90 {
            live.advance(1.0 / 60.0);
        }
        assert_eq!(live.record.len() as u64, lw["n"].as_u64().unwrap(), "{name}: samples");
        let x: Vec<[f64; 2]> = live.record.rows.iter().map(|r| [r[0], r[1]]).collect();
        let vel: Vec<[f64; 2]> = live.record.rows.iter().map(|r| [r[2], r[3]]).collect();
        let every = 10;
        let q = bv::coordinates(&v, st.rail, &x);
        let qs: Vec<f64> = q.iter().step_by(every).flatten().copied().collect();
        close(&qs, &flat(&lw["q"]), &w("q"));
        let sh = bv::shares(&s, &v, st.rail, &x, &vel);
        for (e, want) in sh.own.iter().zip(lw["own"].as_array().unwrap()) {
            let thin: Vec<f64> = e.iter().copied().step_by(every).collect();
            close(&thin, &flat(want), &w("own"));
        }
        let thin: Vec<f64> = sh.coupling.iter().copied().step_by(every).collect();
        close(&thin, &flat(&lw["coupling"]), &w("coupling"));
        assert_eq!(sh.note, lw["note"].as_str().unwrap(), "{name}: shares note");
        let sum = bv::energy_sum(&sh);
        let bars = lw["sum"]["bars"].as_array().unwrap();
        assert_eq!(sum.bars.len(), bars.len(), "{name}: bars");
        let scale = sum.y_top;
        for (bar, want) in sum.bars.iter().zip(bars) {
            assert_eq!(bar.name, want["name"].as_str().unwrap());
            assert_eq!(bar.role, want["role"].as_str().unwrap());
            for (f, k) in [(bar.bottom, "bottom"), (bar.top, "top")] {
                let x = number(&want[k]);
                let same = f == x || (f.is_nan() && x.is_nan()) || (f - x).abs() <= RTOL * scale;
                assert!(same, "{name}: bar {}", bar.name);
            }
        }
        one(sum.y_top, &lw["sum"]["y_top"], &w("y top"));
        for (t, want) in bv::energy_triangles(&s, &v, st.rail, &x, &vel)
            .iter()
            .zip(lw["triangles"].as_array().unwrap())
        {
            let what = |k: &str| w(&format!("{} {k}", t.title));
            assert_eq!(t.title, want["title"].as_str().unwrap());
            let tol = |found: &[f64], k: &str| {
                for (f, x) in found.iter().zip(flat(&want[k])) {
                    let same = (f.is_nan() && x.is_nan()) || (f - x).abs() <= RTOL * t.span;
                    assert!(same, "{}: {f} against {x}", what(k));
                }
            };
            tol(&t.a, "a");
            tol(&t.b, "b");
            let cross = number(&want["cross"]);
            let same = (t.cross.is_nan() && cross.is_nan()) || (t.cross - cross).abs() <= RTOL * t.span * t.span;
            assert!(same, "{}", what("cross"));
            match t.apart {
                None => assert!(want["apart"].is_null(), "{}", what("apart")),
                Some(a) => one(a, &want["apart"], &what("apart")),
            }
            one(t.span, &want["span"], &what("span"));
            close(&t.lines.concat(), &flat(&want["lines"]), &what("lines"));
        }
        match live.rail_hz() {
            None => assert!(lw["rail_hz"].is_null(), "{name}: rail hz"),
            Some(f) => one(f, &lw["rail_hz"], &w("rail hz")),
        }
        // the One arrow tab
        let rw = &out["rails"];
        let (mm, _, kk) = s.matrices();
        let key = bt::key(&s);
        let other = bt::key(&TwoMass { k2: s.k2 + 50.0, ..s });
        let mut rec = RailRecorder::default();
        let mut landed: Vec<bool> = [0.0, 30.0, 30.3, 45.0, 100.0]
            .iter()
            .enumerate()
            .map(|(i, a)| rec.update(*a, b::rayleigh_hz(&b::direction(*a), &mm, &kk), key, i as f64))
            .collect();
        landed.push(rec.update(30.3, b::rayleigh_hz(&b::direction(30.3), &mm, &kk), key, 9.0));
        landed.push(rec.update(60.0, 4.5, other, 10.0));
        let want: Vec<bool> = rw["landed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_bool().unwrap())
            .collect();
        assert_eq!(landed, want, "{name}: landed");
        let points: Vec<f64> = rec.points.iter().flat_map(|p| [p.angle, p.hz, p.t]).collect();
        close(&points, &flat(&rw["points"]), &w("points"));
        let (current, earlier) = (rec.current(key), rec.earlier(key));
        let cases = [
            (0, false, None),
            (1, false, Some(30.0)),
            (2, true, None),
            (4, false, Some(45.0)),
            (4, true, Some(100.0)),
        ];
        for ((n, theory, now), want) in cases.iter().zip(rw["views"].as_array().unwrap()) {
            let r = bv::rail_view(&s, &current[..*n], &earlier, *theory, *now);
            curve(&r.points, &want["points"], &w("rail points"));
            curve(&r.earlier, &want["earlier"], &w("rail earlier"));
            curve(&r.quotient, &want["quotient"], &w("quotient"));
            close(&r.levels, &flat(&want["levels"]), &w("levels"));
            close(&r.mode_angles, &flat(&want["mode_angles"]), &w("mode angles"));
            match r.now {
                None => assert!(want["now"].is_null()),
                Some(a) => one(a, &want["now"], &w("now")),
            }
            close(&[r.x_span.0, r.x_span.1], &flat(&want["x_span"]), &w("x span"));
            close(&[r.y_span.0, r.y_span.1], &flat(&want["y_span"]), &w("y span"));
            assert_eq!(r.note, want["note"].as_str().unwrap(), "{name}: rail note");
        }
    }
    assert_eq!(seen, 13);
}

/// #910: v₁ turned toward v₂, each family's lines crowd together, and twelve a side filled only a band down the
/// middle. At 80° every corner of the widest view (±109 × ±62 mm) lies between two lines of each family, and every
/// line crosses the whole view.
#[test]
fn the_grid_reaches_the_planes_corners_however_skewed_the_arrows() {
    let (a, c) = (b::direction(80.0), b::direction(90.0));
    let v: M2 = [[a[0], c[0]], [a[1], c[1]]];
    let det = v[0][0] * v[1][1] - v[0][1] * v[1][0];
    let q = |p: [f64; 2], i: usize| {
        if i == 0 {
            (v[1][1] * p[0] - v[0][1] * p[1]) / det
        } else {
            (-v[1][0] * p[0] + v[0][0] * p[1]) / det
        }
    };
    let (xs, ys) = bv::plane_view(&TwoMass::default(), &v, false, false, false).grid;
    let lines: Vec<([f64; 2], [f64; 2])> = (0..xs.len())
        .step_by(3)
        .map(|j| ([xs[j], ys[j]], [xs[j + 1], ys[j + 1]]))
        .collect();
    let half = lines.len() / 2;
    let reach = 109f64.hypot(62.0);
    for (i, family) in [&lines[..half], &lines[half..]].into_iter().enumerate() {
        let qs: Vec<f64> = family
            .iter()
            .map(|(e, f)| q([0.5 * (e[0] + f[0]), 0.5 * (e[1] + f[1])], i))
            .collect();
        let (lo, hi) = qs
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| (l.min(*x), h.max(*x)));
        for corner in [[-109.0, -62.0], [-109.0, 62.0], [109.0, -62.0], [109.0, 62.0]] {
            let qc = q(corner, i);
            assert!(lo < qc && qc < hi, "family {i}: corner at q {qc}, lines {lo} to {hi}");
        }
        for (e, f) in family {
            assert!(
                0.5 * (f[0] - e[0]).hypot(f[1] - e[1]) > reach,
                "a line short of the view"
            );
        }
    }
}

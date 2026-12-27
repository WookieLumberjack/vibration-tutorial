//! The Frame builder's panels against the Python's (`tests/golden/frame_views.json`; `tests/golden.py` says what it
//! holds): each state's summary, modes' table, shaker, start, Assembly and Formulations tabs and Response tab after
//! a short run, and the canvas through scripts, its `Display` carried along. Texts match exactly; numbers to 1e-9
//! where worked directly, 1e-6 where they come through an eigensolver or a run.

use crate::frame_plain;

use frame_plain::{bools, close, close_c, close_floor, complex, fixture, flat, frame, number};
use serde_json::Value;
use vib_models::frame_views::{
    self as fv, Color, Display, FrameState, Matrix, Start, Worked, assembly_view, canvas_view, formulations_view,
    mode_rows, mode_start, response_view, summary, tap_impulse,
};
use vib_models::stepping::Stepper;

const RUN: f64 = 1e-6;

fn index(v: &Value) -> usize {
    v.as_u64().unwrap() as usize
}

fn maybe(v: &Value) -> Option<usize> {
    v.as_u64().map(|n| n as usize)
}

fn state(v: &Value) -> FrameState {
    FrameState {
        frame: frame(&v["frame"]),
        mode: index(&v["mode"]),
        start: Start::from_key(v["start"].as_str().unwrap()).unwrap(),
        tab: index(&v["tab"]),
        picked: maybe(&v["picked"]),
        matrix: Matrix::from_key(v["matrix"].as_str().unwrap()).unwrap(),
        free_only: v["free_only"].as_bool().unwrap(),
        grid: number(&v["grid"]),
        color: Color::from_key(v["color"].as_str().unwrap()).unwrap(),
        shake: v["shake"].as_bool().unwrap(),
        drive_node: maybe(&v["drive_node"]),
        drive_dof: index(&v["drive_dof"]),
        force: number(&v["force"]),
        freq_hz: number(&v["freq_hz"]),
        out: maybe(&v["out"]),
    }
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect()
}

fn table(v: &Value) -> Vec<Vec<String>> {
    v.as_array().unwrap().iter().map(strings).collect()
}

fn blocks(what: &str, view: &fv::AssemblyView, want: &Value) {
    assert_eq!(view.note, want["note"].as_str().unwrap(), "{what}: note");
    let want = want["blocks"].as_array().unwrap();
    assert_eq!(view.blocks.len(), want.len(), "{what}: blocks");
    for (k, (b, w)) in view.blocks.iter().zip(want).enumerate() {
        let what = format!("{what}, block {k}");
        assert_eq!(b.text, w["text"].as_str().unwrap(), "{what}: text");
        assert_eq!(b.title, w["title"].as_str().unwrap(), "{what}: title");
        assert_eq!(b.rows, strings(&w["rows"]), "{what}: rows");
        assert_eq!(b.cols, strings(&w["cols"]), "{what}: cols");
        match &b.matrix {
            Some(m) => close(&format!("{what}: matrix"), &m.data, &flat(&w["matrix"]), 1e-9),
            None => assert!(w["matrix"].is_null(), "{what}: a matrix"),
        }
        match &b.tint {
            Some(t) => assert_eq!(t.concat(), bools(&w["tint"]), "{what}: tint"),
            None => assert!(w["tint"].is_null(), "{what}: a tint"),
        }
        for (got, key) in [(&b.struck_rows, "struck_rows"), (&b.struck_cols, "struck_cols")] {
            match got {
                Some(s) => assert_eq!(*s, bools(&w[key]), "{what}: {key}"),
                None => assert!(w[key].is_null(), "{what}: {key}"),
            }
        }
    }
}

#[test]
fn every_panel_matches_the_python() {
    let fx = fixture("frame_views.json");
    let cases = fx["cases"].as_object().unwrap();
    assert!(cases.len() >= 20);
    for (name, case) in cases {
        let s = state(&case["state"]);
        let worked = Worked::new(&s.frame);
        assert_eq!(summary(&worked), case["summary"].as_str().unwrap(), "{name}: summary");
        assert_eq!(mode_rows(&worked), table(&case["rows"]), "{name}: the modes' table");
        let pair = |p: (usize, usize)| vec![p.0 as f64, p.1 as f64];
        assert_eq!(
            pair(fv::default_drive(&worked)),
            flat(&case["default_drive"]),
            "{name}: default drive"
        );
        assert_eq!(
            pair(fv::drive_at(&s, &worked)),
            flat(&case["drive_at"]),
            "{name}: drive at"
        );
        assert_eq!(fv::out_at(&s, &worked), index(&case["out_at"]), "{name}: out at");
        let d = fv::drive(&s, &worked);
        let want = &case["drive"];
        assert_eq!(
            (d.node, d.dof),
            (index(&want["node"]), index(&want["dof"])),
            "{name}: drive"
        );
        close(
            &format!("{name}: drive"),
            &[d.force, d.hz],
            &[number(&want["force"]), number(&want["hz"])],
            1e-12,
        );
        let span = fv::trace_span(&s, worked.result.as_ref());
        close(&format!("{name}: span"), &[span], &[number(&case["span"])], 1e-9);
        match mode_start(&s, &worked) {
            Some((q, v)) => {
                close(&format!("{name}: start q"), &q, &flat(&case["start"][0]), RUN);
                close(&format!("{name}: start v"), &v, &flat(&case["start"][1]), RUN);
            }
            None => assert!(case["start"].is_null(), "{name}: a start"),
        }
        let node = maybe(&case["node"]);
        blocks(
            &format!("{name}: assembly"),
            &assembly_view(&s, &worked, node),
            &case["assembly"],
        );

        let f = formulations_view(&s, &worked);
        let want = &case["formulations"];
        assert_eq!(f.rows, table(&want["rows"]), "{name}: formulations' rows");
        assert_eq!(f.note, want["note"].as_str().unwrap(), "{name}: formulations' note");
        assert_eq!(f.shape_note, want["shape_note"].as_str().unwrap(), "{name}: shape note");
        close_floor(&format!("{name}: shape x"), &f.x, &flat(&want["x"]), RUN, 1e-9);
        close_floor(&format!("{name}: shape y"), &f.y, &flat(&want["y"]), RUN, 1e-9);

        let mut run = fv::live(&s, &worked);
        run.advance((6.0 * span / fv::TRACE_PERIODS).min(0.05));
        let r = response_view(&s, &worked, &run);
        let want = &case["response"];
        let every = |v: &[f64], k: usize| v.iter().step_by(k).copied().collect::<Vec<_>>();
        let every_c = |v: &[faer::c64]| v.iter().step_by(37).copied().collect::<Vec<_>>();
        assert_eq!(r.freqs.len(), index(&want["points"]), "{name}: FRF points");
        close(
            &format!("{name}: freqs"),
            &every(&r.freqs, 37),
            &flat(&want["freqs"]),
            1e-9,
        );
        close_c(
            &format!("{name}: exact"),
            &every_c(&r.exact),
            &complex(&want["exact"]),
            RUN,
        );
        close_c(
            &format!("{name}: conventional"),
            &every_c(&r.conventional),
            &complex(&want["conventional"]),
            RUN,
        );
        assert_eq!(r.magnitude_label, want["label"].as_str().unwrap(), "{name}: label");
        assert_eq!(r.note, want["note"].as_str().unwrap(), "{name}: response note");
        assert_eq!(r.t.len(), index(&want["samples"]), "{name}: samples");
        close(&format!("{name}: trace t"), &every(&r.t, 50), &flat(&want["t"]), 1e-9);
        close(&format!("{name}: trace y"), &every(&r.y, 50), &flat(&want["y"]), RUN);
        assert_eq!(
            r.trace_label,
            want["trace_label"].as_str().unwrap(),
            "{name}: trace label"
        );
        assert_eq!(r.trace_unit, want["trace_unit"].as_str().unwrap(), "{name}: trace unit");
    }
}

#[test]
fn the_canvas_draws_as_the_pythons() {
    let fx = fixture("frame_views.json");
    for (name, case) in fx["canvases"].as_object().unwrap() {
        let mut s = state(&case["state"]);
        let worked = Worked::new(&s.frame);
        let mut run = fv::live(&s, &worked);
        let mut display = Display::default();
        for (k, want) in case["steps"].as_array().unwrap().iter().enumerate() {
            let op = want["op"].as_array().unwrap();
            let what = format!("{name}, step {k} ({})", op[0].as_str().unwrap());
            match op[0].as_str().unwrap() {
                "start" => {}
                "advance" => {
                    run.advance(number(&op[1]));
                }
                "tap" => {
                    let impulse = tap_impulse(&run, index(&op[1]));
                    close(
                        &format!("{what}: impulse"),
                        &[impulse.0, impulse.1],
                        &flat(&want["impulse"]),
                        RUN,
                    );
                    run.tap(index(&op[1]), impulse);
                    display.reset();
                }
                "hold" => {
                    run.hold(index(&op[1]), (number(&op[2]), number(&op[3])));
                    display.reset();
                }
                "let go" => {
                    run.let_go();
                    display.reset();
                }
                "color" => s.color = Color::from_key(op[1].as_str().unwrap()).unwrap(),
                other => panic!("{what}: no op {other}"),
            }
            let v = canvas_view(&s, &run, &mut display);
            assert_eq!(v.text, want["text"].as_str().unwrap(), "{what}: text");
            close(&format!("{what}: q"), &v.q, &flat(&want["q"]), RUN);
            close(&format!("{what}: gain"), &[v.gain], &[number(&want["gain"])], 1e-7);
            close(
                &format!("{what}: reach"),
                &[display.reach],
                &[number(&want["reach"])],
                RUN,
            );
            let top = &want["top"];
            let tops = [
                display.top.axial,
                display.top.bending,
                display.top.reaction,
                display.top.moment,
            ];
            for (got, key) in tops.iter().zip(["axial", "bending", "reaction", "moment"]) {
                let w = number(&top[key]);
                if w == 0.0 {
                    assert!(*got < 1e-5, "{what}: top {key} {got}, the Python's round-off");
                } else {
                    close(&format!("{what}: top {key}"), &[*got], &[w], RUN);
                }
            }
            let strokes = want["strokes"].as_array().unwrap();
            assert_eq!(v.strokes.len(), strokes.len(), "{what}: strokes");
            for (st, w) in v.strokes.iter().zip(strokes) {
                assert_eq!(
                    (st.role, st.level),
                    (w["role"].as_str().unwrap(), index(&w["level"])),
                    "{what}"
                );
                close(&format!("{what}: stroke x"), &st.x, &flat(&w["x"]), RUN);
                close(&format!("{what}: stroke y"), &st.y, &flat(&w["y"]), RUN);
            }
            let rs: Vec<f64> = v
                .reactions
                .iter()
                .flat_map(|r| [r.node as f64, r.fx, r.fy, r.moment])
                .collect();
            close(&format!("{what}: reactions"), &rs, &flat(&want["reactions"]), RUN);
        }
    }
}

#[test]
fn the_record_is_read_between_its_rows() {
    let mut r = vib_models::live_frame::FrameRecord::new(2);
    r.t = vec![0.0, 1.0, 2.0];
    r.y = vec![0.0, 10.0, 1.0, 20.0, 3.0, 40.0];
    assert_eq!(r.at(1.0, 2), Some(vec![1.0, 20.0]));
    assert_eq!(r.at(1.5, 1), Some(vec![2.0]));
    assert_eq!(r.at(0.0, 2), Some(vec![0.0, 10.0]));
    assert_eq!(r.at(2.5, 1), None, "outside it");
    assert_eq!(r.at(1.0, 3), None, "more columns than it keeps");
}

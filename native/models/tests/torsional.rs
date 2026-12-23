//! The drive train against the Python's numbers (`tests/golden/torsional.json`; `tests/golden.py` says what it holds):
//! the presets and edited trains (speeds, matrices, referred and rigid-geared trains, modes, Holzer walks, sources,
//! order lines, criticals, steady responses, response speeds), the motor's torques, the drag and the steady slip,
//! and `TrainSimulator` scripted (a start on the line, a drive's run-up, live changes, the hand, a synchronous
//! start), sample by sample, column by column.

use std::path::PathBuf;

use serde_json::Value;
use vib_kernels::linalg::Mat;
use vib_models::torsional::{
    Critical, Disc, DriveTrain, Excitation, Link, Mesh, Shaft, criticals, forced_response, holzer, modes, natural_hz,
    order_lines, presets, response_speeds, separation, sources, two_inertia_hz,
};
use vib_models::torsional_run::{TrainSimulator, pulses, same_shape, steady_slip};
use vib_models::torsional_startup::{Motor, MotorKind, compressor_start, drag, fan_start};

const RTOL: f64 = 1e-9;

fn fixture() -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "..",
        "tests",
        "golden",
        "torsional.json",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap_or_else(|_| panic!("not a number: {v}")),
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        _ => vec![number(v)],
    }
}

/// Each of `got` within `rtol` of the largest of `want`.
fn close(what: &str, got: &[f64], want: &[f64], rtol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if !w.is_finite() {
            assert!(
                g.is_nan() == w.is_nan() && (w.is_nan() || g == w),
                "{what}[{i}]: {g}, the Python's {w}"
            );
            continue;
        }
        assert!(
            (g - w).abs() <= rtol * scale.max(1e-300),
            "{what}[{i}]: {g}, the Python's {w}"
        );
    }
}

/// Each of `got` within `tol` of `want`.
fn close_on(what: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol, "{what}[{i}]: {g}, the Python's {w}");
    }
}

fn mat(m: &Mat) -> Vec<f64> {
    m.data.clone()
}

fn train(v: &Value) -> DriveTrain {
    let discs = v["discs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| {
            Disc::new(
                d["name"].as_str().unwrap(),
                number(&d["inertia"]),
                number(&d["damping"]),
            )
        })
        .collect();
    let links = v["links"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| {
            let name = l["name"].as_str().unwrap().to_string();
            if l.get("teeth_in").is_some() {
                Link::Mesh(Mesh {
                    teeth_in: l["teeth_in"].as_u64().unwrap() as u32,
                    teeth_out: l["teeth_out"].as_u64().unwrap() as u32,
                    base_radius: number(&l["base_radius"]),
                    stiffness: number(&l["stiffness"]),
                    damping: number(&l["damping"]),
                    error: number(&l["error"]),
                    name,
                })
            } else {
                Link::Shaft(Shaft {
                    stiffness: number(&l["stiffness"]),
                    damping: number(&l["damping"]),
                    name,
                })
            }
        })
        .collect();
    let excitation = match &v["excitation"] {
        Value::Null => None,
        e => Some(Excitation {
            disc: e["disc"].as_u64().unwrap() as usize,
            harmonics: e["harmonics"]
                .as_array()
                .unwrap()
                .iter()
                .map(|h| (number(&h[0]), number(&h[1])))
                .collect(),
            name: e["name"].as_str().unwrap().into(),
        }),
    };
    DriveTrain::new(discs, links, excitation).unwrap()
}

fn motor(v: &Value) -> Motor {
    Motor {
        kind: MotorKind::from_name(v["kind"].as_str().unwrap()).unwrap(),
        line_hz: number(&v["line_hz"]),
        pole_pairs: v["pole_pairs"].as_u64().unwrap() as u32,
        breakdown: number(&v["breakdown"]),
        breakdown_slip: number(&v["breakdown_slip"]),
        transient: number(&v["transient"]),
        time_constant: number(&v["time_constant"]),
        pulsating: number(&v["pulsating"]),
        field: number(&v["field"]),
        field_slip: number(&v["field_slip"]),
    }
}

fn option(v: &Value) -> Option<f64> {
    (!v.is_null()).then(|| number(v))
}

#[test]
fn the_presets_are_the_pythons() {
    let f = fixture();
    let ps = presets();
    for (p, want) in ps.iter().zip(f["presets"].as_array().unwrap()) {
        assert_eq!(p.name, want["name"].as_str().unwrap());
        assert_eq!(p.operating_rpm, number(&want["operating_rpm"]));
        assert_eq!(p.top_rpm, number(&want["top_rpm"]));
    }
    for (name, p) in [("fan", 0), ("compressor", 1), ("genset", 2)] {
        assert_eq!(ps[p].train, train(&f["trains"][name]["train"]), "{name}");
    }
    assert_eq!(fan_start().motor, motor(&f["starts"]["fan"]["motor"]));
    assert_eq!(compressor_start().motor, motor(&f["starts"]["compressor"]["motor"]));
    assert_eq!(fan_start().load, number(&f["starts"]["fan"]["load"]));
    assert_eq!(compressor_start().load, number(&f["starts"]["compressor"]["load"]));
}

#[test]
fn the_edits_make_the_pythons_trains() {
    let f = fixture();
    let t = &f["trains"];
    let (fan, comp, genset) = (
        train(&t["fan"]["train"]),
        train(&t["compressor"]["train"]),
        train(&t["genset"]["train"]),
    );
    assert_eq!(fan.inserted(0), train(&t["fan, a disk added"]["train"]));
    assert_eq!(
        comp.inserted(2),
        train(&t["compressor, a disk added past the mesh"]["train"])
    );
    assert_eq!(
        comp.removed(1).unwrap(),
        train(&t["compressor, the bull gear removed"]["train"])
    );
    assert_eq!(
        genset.removed(8).unwrap(),
        train(&t["genset, the last disk removed"]["train"])
    );
    let edited = fan
        .with_disc(1, Disc::new("Fan", 14.0, 3.0))
        .unwrap()
        .with_link(0, Link::Shaft(Shaft::new(2.4e5, 30.0, "Coupling")))
        .unwrap();
    assert_eq!(edited, train(&t["fan, stiffer and heavier"]["train"]));
    for case in f["same_shape"].as_array().unwrap() {
        assert_eq!(
            same_shape(&train(&case["a"]), &train(&case["b"])),
            case["same"].as_bool().unwrap()
        );
    }
}

#[test]
fn every_trains_model_is_the_pythons() {
    let f = fixture();
    for (name, want) in f["trains"].as_object().unwrap() {
        let tr = train(&want["train"]);
        close(&format!("{name} speeds"), &tr.speeds(), &flat(&want["speeds"]), RTOL);
        let (m, c, k) = tr.matrices();
        close(&format!("{name} M"), &mat(&m), &flat(&want["M"]), RTOL);
        close(&format!("{name} C"), &mat(&c), &flat(&want["C"]), RTOL);
        close(&format!("{name} K"), &mat(&k), &flat(&want["K"]), RTOL);
        let r = tr.referred();
        let wr = &want["referred"];
        close(
            &format!("{name} referred J"),
            &r.discs.iter().map(|d| d.inertia).collect::<Vec<_>>(),
            &wr["discs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| number(&d["inertia"]))
                .collect::<Vec<_>>(),
            RTOL,
        );
        close(
            &format!("{name} referred k"),
            &r.links.iter().map(Link::stiffness).collect::<Vec<_>>(),
            &wr["links"]
                .as_array()
                .unwrap()
                .iter()
                .map(|l| number(&l["stiffness"]))
                .collect::<Vec<_>>(),
            RTOL,
        );
        match tr.rigid_gears() {
            Ok(rg) => {
                let w = &want["rigid"];
                let names: Vec<&str> = w["discs"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|d| d["name"].as_str().unwrap())
                    .collect();
                assert_eq!(
                    rg.discs.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(),
                    names,
                    "{name}"
                );
                close(&format!("{name} rigid hz"), &natural_hz(&rg), &flat(&w["hz"]), RTOL);
            }
            Err(e) => assert_eq!(e, want["rigid"]["error"].as_str().unwrap()),
        }
        assert_eq!(
            tr.meshes(),
            want["meshes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect::<Vec<_>>()
        );
        let ms = modes(&tr);
        let wm = want["modes"].as_array().unwrap();
        assert_eq!(ms.len(), wm.len(), "{name} modes");
        for (j, (md, w)) in ms.iter().zip(wm).enumerate() {
            let what = format!("{name} mode {j}");
            close(&format!("{what} f"), &[md.freq_hz], &[number(&w["freq_hz"])], RTOL);
            close(&format!("{what} ζ"), &[md.zeta], &[number(&w["zeta"])], 1e-8);
            close(&format!("{what} shape"), &md.shape, &flat(&w["shape"]), 1e-8);
            close(&format!("{what} twist"), &md.twist, &flat(&w["twist"]), 1e-8);
            assert_eq!(md.link(), w["link"].as_u64().unwrap() as usize, "{what}");
        }
        for w in want["holzer"].as_array().unwrap() {
            let hw = holzer(&tr, number(&w["omega"]));
            let what = format!("{name} Holzer at {}", number(&w["omega"]));
            close(&format!("{what} angles"), &hw.angles, &flat(&w["angles"]), 1e-8);
            close(&format!("{what} torques"), &hw.torques, &flat(&w["torques"]), 1e-8);
            // the share is about 1 at most, and near zero at a mode: on that scale
            close(
                &format!("{what} share"),
                &[hw.share(), 1.0],
                &[number(&w["share"]), 1.0],
                1e-8,
            );
            close(
                &format!("{what} inertia"),
                &[hw.inertia],
                &[number(&w["inertia"])],
                RTOL,
            );
        }
        let srcs = sources(&tr);
        let ws = want["sources"].as_array().unwrap();
        assert_eq!(srcs.len(), ws.len(), "{name} sources");
        for (s, w) in srcs.iter().zip(ws) {
            assert_eq!(s.label, w["label"].as_str().unwrap());
            close(
                &format!("{name} {}", s.label),
                &[s.order, s.torque, s.error],
                &[number(&w["order"]), number(&w["torque"]), number(&w["error"])],
                RTOL,
            );
            assert_eq!(s.disc, w["disc"].as_u64().map(|v| v as usize));
            assert_eq!(s.mesh, w["mesh"].as_u64().map(|v| v as usize));
        }
        let lines = order_lines(&tr);
        let wl = want["order_lines"].as_array().unwrap();
        assert_eq!(
            lines.iter().map(|l| l.0.as_str()).collect::<Vec<_>>(),
            wl.iter().map(|l| l[0].as_str().unwrap()).collect::<Vec<_>>(),
            "{name}"
        );
        close(
            &format!("{name} orders"),
            &lines.iter().map(|l| l.1).collect::<Vec<_>>(),
            &wl.iter().map(|l| number(&l[1])).collect::<Vec<_>>(),
            RTOL,
        );
        let top = number(&want["top_rpm"]);
        let cs: Vec<Critical> = criticals(&tr, top, None);
        let wc = want["criticals"].as_array().unwrap();
        assert_eq!(cs.len(), wc.len(), "{name} criticals");
        for (c, w) in cs.iter().zip(wc) {
            assert_eq!(
                (c.mode, c.label.as_str()),
                (w["mode"].as_u64().unwrap() as usize, w["label"].as_str().unwrap()),
                "{name}"
            );
            close(
                &format!("{name} critical {}", c.label),
                &[c.rpm, c.freq_hz],
                &[number(&w["rpm"]), number(&w["freq_hz"])],
                RTOL,
            );
        }
        let rpm = flat(&want["rpm"]);
        let fr = forced_response(&tr, &rpm);
        let torque: Vec<f64> = fr.torque.iter().flatten().flatten().copied().collect();
        let angle: Vec<f64> = fr.angle.iter().flatten().flatten().copied().collect();
        close(
            &format!("{name} response torque"),
            &torque,
            &flat(&want["torque"]),
            1e-8,
        );
        close(&format!("{name} response angle"), &angle, &flat(&want["angle"]), 1e-8);
        let total: Vec<f64> = fr.total(tr.n() - 1).into_iter().flatten().collect();
        close(&format!("{name} response total"), &total, &flat(&want["total"]), 1e-8);
        close(
            &format!("{name} response speeds"),
            &response_speeds(&tr, top, 30),
            &flat(&want["response_speeds"]),
            RTOL,
        );
        let ps = pulses(&tr);
        let wp = want["pulses"].as_array().unwrap();
        assert_eq!(ps.len(), wp.len(), "{name} pulses");
        for (p, w) in ps.iter().zip(wp) {
            assert_eq!(
                (p.disc, p.name.as_str()),
                (w["disc"].as_u64().unwrap() as usize, w["name"].as_str().unwrap())
            );
            close(
                &format!("{name} {}", p.name),
                &[p.order, p.sine, p.rate],
                &[number(&w["order"]), number(&w["sine"]), number(&w["rate"])],
                RTOL,
            );
            let weights: Vec<f64> = p.weights.iter().flat_map(|(d, x)| [*d as f64, *x]).collect();
            close(
                &format!("{name} {} weights", p.name),
                &weights,
                &flat(&w["weights"]),
                RTOL,
            );
        }
    }
    close(
        "two inertias",
        &[two_inertia_hz(2.0, 10.0, 1.8e5)],
        &[number(&f["two_inertia_hz"])],
        RTOL,
    );
    close(
        "separation",
        &[separation(1569.0, 1480.0)],
        &[number(&f["separation"])],
        RTOL,
    );
}

#[test]
fn the_motors_torques_the_drag_and_the_slip_are_the_pythons() {
    let f = fixture();
    for (name, want) in f["motors"].as_object().unwrap() {
        let m = motor(&want["motor"]);
        close(
            &format!("{name} sync"),
            &[m.sync_speed(), m.sync_rpm()],
            &[number(&want["sync_speed"]), number(&want["sync_rpm"])],
            RTOL,
        );
        let slips = [0.0, 0.01, 0.2, 0.7, 1.0, -0.05];
        let cage: Vec<f64> = slips.iter().flat_map(|&s| <[f64; 2]>::from(m.cage(s))).collect();
        close(&format!("{name} cage"), &cage, &flat(&want["cage"]), RTOL);
        let pul: Vec<f64> = [0.0, 0.3, 1.0].iter().map(|&s| m.pulsation_hz(s)).collect();
        close(&format!("{name} pulsation"), &pul, &flat(&want["pulsation_hz"]), RTOL);
        for row in want["torques"].as_array().unwrap() {
            let (t, a, v) = m.torque(
                number(&row["t"]),
                number(&row["angle"]),
                number(&row["speed"]),
                row["field_on"].as_bool().unwrap(),
                option(&row["sync"]),
                option(&row["base"]),
            );
            close(
                &format!("{name} torque at {}", number(&row["t"])),
                &[t, a, v],
                &flat(&row["torque"]),
                RTOL,
            );
        }
    }
    let t = &f["trains"];
    for row in f["drags"].as_array().unwrap() {
        let tr = train(&t[row["train"].as_str().unwrap()]["train"]);
        let m = motor(&f["motors"][row["motor"].as_str().unwrap()]["motor"]);
        let (load, speed) = (number(&row["load"]), number(&row["speed"]));
        close("drag", &[drag(&tr, &m, load, speed)], &[number(&row["drag"])], RTOL);
        close(
            "slip",
            &[steady_slip(&tr, &m, load, speed)],
            &[number(&row["slip"])],
            RTOL,
        );
    }
}

/// Every `every`-th row, and the last (`_thin`).
fn thin(rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let every = (rows.len() / 25).max(1);
    let mut keep: Vec<usize> = (every - 1..rows.len()).step_by(every).collect();
    if keep.last() != Some(&(rows.len() - 1)) && !rows.is_empty() {
        keep.push(rows.len() - 1);
    }
    keep.iter().map(|&i| rows[i].clone()).collect()
}

#[test]
fn the_live_train_steps_as_the_pythons() {
    let f = fixture();
    for (name, run) in f["runs"].as_object().unwrap() {
        let mut sim = TrainSimulator::new(
            train(&run["train"]),
            motor(&run["motor"]),
            number(&run["load"]),
            option(&run["rpm"]),
        )
        .unwrap();
        for (k, step) in run["steps"].as_array().unwrap().iter().enumerate() {
            let what = format!("{name} step {k} ({})", step["op"].as_str().unwrap());
            match step["op"].as_str().unwrap() {
                "start" => {
                    close(&format!("{what} h"), &[sim.h], &[number(&step["h"])], RTOL);
                    let r = sim.ramp;
                    close(
                        &format!("{what} ramp"),
                        &[r.t0, r.start, r.rate, r.to],
                        &flat(&step["ramp"]),
                        RTOL,
                    );
                    continue;
                }
                "advance" => {
                    let s = sim.advance(number(&step["duration"]));
                    assert_eq!(s.t.len() as u64, step["count"].as_u64().unwrap(), "{what}");
                    let rows: Vec<Vec<f64>> = (0..s.t.len())
                        .map(|i| {
                            let mut r = vec![s.t[i]];
                            r.extend(&s.angles[i]);
                            r.extend(&s.speeds[i]);
                            r.extend(&s.links[i]);
                            r.extend([
                                s.motor[i],
                                s.load[i],
                                s.stored[i],
                                s.motor_work[i],
                                s.load_work[i],
                                s.pulse_work[i],
                                s.hand_work[i],
                                s.lost[i],
                                s.changes[i],
                            ]);
                            r
                        })
                        .collect();
                    let got = thin(&rows);
                    let want: Vec<Vec<f64>> = step["rows"].as_array().unwrap().iter().map(flat).collect();
                    assert_eq!(got.len(), want.len(), "{what} rows");
                    // the books (stored on) on the scale of the largest of them: ½θᵀKθ takes the whole turn's angles
                    // through K, which cancels the rigid turn, so its rounding is the work's, not its own
                    let books = want[0].len() - 7;
                    let scale = want
                        .iter()
                        .flat_map(|r| &r[books..])
                        .fold(0.0f64, |m, v| m.max(v.abs()));
                    let n = sim.n();
                    for col in 0..want[0].len() {
                        let g: Vec<f64> = got.iter().map(|r| r[col]).collect();
                        let w: Vec<f64> = want.iter().map(|r| r[col]).collect();
                        if (1 + 2 * n..3 * n).contains(&col) {
                            // a link's torque k (w·θ) w₀ cancels the whole turn's angles: its rounding is theirs
                            let i = col - 1 - 2 * n;
                            let (wi, ki, _) = sim.train.link_terms(i);
                            let scale = w.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                            for (r, (gv, wv)) in g.iter().zip(&w).enumerate() {
                                let turn = wi[0].abs() * want[r][1 + i].abs() + wi[1].abs() * want[r][2 + i].abs();
                                let tol = RTOL_RUN * scale + 1e-14 * ki * wi[0].abs() * turn;
                                assert!((gv - wv).abs() <= tol, "{what} link {i}[{r}]: {gv}, the Python's {wv}");
                            }
                        } else if col >= books {
                            close_on(&format!("{what} column {col}"), &g, &w, RTOL_RUN * scale);
                        } else {
                            close(&format!("{what} column {col}"), &g, &w, RTOL_RUN);
                        }
                    }
                }
                "hand" => sim
                    .hand(step["disc"].as_u64().unwrap() as usize, number(&step["torque"]))
                    .unwrap(),
                "speed" => sim.set_speed(number(&step["rpm"])),
                "train" => assert_eq!(
                    sim.set_train(train(&step["train"])),
                    step["kept"].as_bool().unwrap(),
                    "{what}"
                ),
                _ => sim.set_motor(motor(&step["motor"]), number(&step["load"])).unwrap(),
            }
            let a = &step["after"];
            close(&format!("{what} h"), &[sim.h], &[number(&a["h"])], RTOL);
            assert_eq!(sim.field_on, a["field_on"].as_bool().unwrap(), "{what} field");
            close(&format!("{what} t"), &[sim.t], &[number(&a["t"])], RTOL);
            close(&format!("{what} z"), &sim.z, &flat(&a["z"]), RTOL_RUN);
            close(
                &format!("{what} speeds"),
                &[sim.rpm(), sim.sync_rpm(), sim.set_rpm()],
                &[number(&a["rpm"]), number(&a["sync_rpm"]), number(&a["set_rpm"])],
                RTOL_RUN,
            );
            let r = sim.ramp;
            close(
                &format!("{what} ramp"),
                &[r.t0, r.start, r.rate, r.to],
                &flat(&a["ramp"]),
                RTOL,
            );
            let wn = flat(&a["now"]);
            let books = wn[wn.len() - 2].abs().max(number(&a["stored"]).abs()).max(1e-300);
            close_on(
                &format!("{what} stored"),
                &[sim.stored(), sim.changes()],
                &[number(&a["stored"]), number(&a["changes"])],
                RTOL_RUN * books,
            );
            let now = sim.now();
            close(
                &format!("{what} now"),
                &[
                    now.links[0].clone(),
                    vec![now.motor[0], now.load[0], now.motor_work[0], now.lost[0]],
                ]
                .concat(),
                &flat(&a["now"]),
                RTOL_RUN,
            );
            let d: Vec<f64> = sim.damped(None).discs.iter().map(|d| d.damping).collect();
            close(&format!("{what} damped"), &d, &flat(&a["damped"]), RTOL_RUN);
            let d: Vec<f64> = sim.damped(Some(900.0)).discs.iter().map(|d| d.damping).collect();
            close(&format!("{what} damped at 900 rpm"), &d, &flat(&a["damped_at"]), RTOL);
        }
    }
}

const RTOL_RUN: f64 = 1e-9;

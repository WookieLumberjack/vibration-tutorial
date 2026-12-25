//! The ported pages' practice problems against the Python's (`tests/golden/<page>_problems.json`, made by
//! `tests/golden.py`): every ported page's, each with its state's plain form (`<page>_plain`). From the
//! draws each seed made, every question's texts exactly, its numbers, its setup and design as the trials the page
//! loads, and how `check` marks each choice, a number right and out by each usual
//! slip, and a spec's setup and design.

use std::collections::{BTreeSet, VecDeque};
use std::path::PathBuf;

use serde_json::{Value, json};
use vib_models::bases_trials::BasesTrial;
use vib_models::cms_views::CmsTrial;
use vib_models::continuum_views::{self, ContinuumState};
use vib_models::coupling_views::CouplingTrial;
use vib_models::deriving_trials::DerivingTrial;
use vib_models::forcing_trials::{self, ForcingTrial};
use vib_models::frame::Frame;
use vib_models::frame_views::FrameState;
use vib_models::frf_views::FrfTrial;
use vib_models::gyroscope::{Launch, Shape};
use vib_models::gyroscope_views::{GyroState, Setting};
use vib_models::integration_views::IntegrationTrial;
use vib_models::isolation_trials::{IsolationTrial, Start};
use vib_models::live_isolation::Shaking;
use vib_models::live_mass::DriveKind;
use vib_models::live_signals::{Channel, Drive};
use vib_models::mounts_trials::{self, MountsTrial};
use vib_models::pendulum::Kind;
use vib_models::pendulum_trials::PendulumTrial;
use vib_models::practice::{Drawn, Problem, Question, Replay, Response, Verdict, check};
use vib_models::random_vibration::{Input, Quantity};
use vib_models::random_views::RandomState;
use vib_models::rigid_body_trials::RigidTrial;
use vib_models::sdof::SdofTrial;
use vib_models::signals::Window;
use vib_models::signals_views::{self, SignalsState};
use vib_models::sim_trials::{COORDS, SimTrial, kind_key};
use vib_models::stability_trials::StabilityTrial;
use vib_models::state_space_trials::StateTrial;
use vib_models::torsional::{DriveTrain, Link};
use vib_models::torsional_views::TorsionalState;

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

fn close(found: f64, want: &Value, what: &str) {
    let want = want.as_f64().unwrap_or_else(|| panic!("{what}: {want}"));
    assert!(
        (found - want).abs() <= 1e-6 * want.abs().max(1e-300),
        "{what}: {found} against the Python's {want}"
    );
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect()
}

fn draws(v: &Value) -> Replay {
    let draws = v
        .as_array()
        .unwrap()
        .iter()
        .map(|d| match d[0].as_str().unwrap() {
            "below" => Drawn::Below(d[1].as_u64().unwrap() as usize, d[2].as_u64().unwrap() as usize),
            "permutation" => Drawn::Permutation(
                d[2].as_array()
                    .unwrap()
                    .iter()
                    .map(|k| k.as_u64().unwrap() as usize)
                    .collect(),
            ),
            "uniform" => Drawn::Uniform(d[1].as_f64().unwrap(), d[2].as_f64().unwrap(), d[3].as_f64().unwrap()),
            "choice" => Drawn::Choice(
                d[1].as_u64().unwrap() as usize,
                d[2].as_array()
                    .unwrap()
                    .iter()
                    .map(|k| k.as_u64().unwrap() as usize)
                    .collect(),
            ),
            other => panic!("a draw not ported: {other}"),
        })
        .collect::<VecDeque<_>>();
    Replay { draws }
}

/// A trial as `core/plain.py` writes it, less its name, note and prediction.
fn sdof_plain(t: &SdofTrial) -> Value {
    json!({
        "mass": t.mass, "stiffness": t.stiffness, "damping": t.damping,
        "model": format!("{:?}", t.model).to_uppercase(), "friction_mm": t.friction_mm, "relax": t.relax,
        "ghost": t.ghost, "x0_mm": t.x0_mm, "drive": t.drive,
        "kind": match t.kind { DriveKind::Force => 0, DriveKind::Unbalance => 1 },
        "amplitude": t.amplitude, "freq_hz": t.freq_hz, "tune": t.tune, "sweep": t.sweep,
        "sweep_from": t.sweep_from, "sweep_to": t.sweep_to, "sweep_points": t.sweep_points,
        "damping_only": t.damping_only, "tab": t.tab,
    })
}

/// Rotor stability's state as `core/plain.py` writes it, less its name, note and whole rotor (no problem sets it).
fn stability_plain(t: &StabilityTrial) -> Value {
    assert!(
        t.rotor.is_none(),
        "a problem's setup is a preset and what's changed on it"
    );
    json!({
        "preset": t.preset, "length": t.length, "diameter": t.diameter, "position": t.position,
        "disc_mass": t.disc_mass, "internal_damping": t.internal_damping, "kx": t.kx, "ky": t.ky, "cx": t.cx,
        "target_rpm": t.target_rpm, "top_rpm": t.top_rpm, "seal_c": t.seal_c, "seal_swirl": t.seal_swirl,
        "seal_kxy": t.seal_kxy, "swirl": t.swirl, "element": t.element, "tab": t.tab, "theory": t.theory,
        "log": t.log, "playback": t.playback, "ramp": t.ramp,
    })
}

/// The Jeffcott page's state as `core/plain.py` writes it, less its name, note, whole rotor and prediction (no
/// problem sets them).
fn jeffcott_plain(t: &vib_models::jeffcott_trials::JeffcottTrial) -> Value {
    assert!(
        t.rotor.is_none(),
        "a problem's setup is a preset and what's changed on it"
    );
    json!({
        "preset": t.preset, "length": t.length, "diameter": t.diameter, "position": t.position,
        "disc_mass": t.disc_mass, "internal_damping": t.internal_damping, "kx": t.kx, "ky": t.ky, "cx": t.cx,
        "target_rpm": t.target_rpm, "top_rpm": t.top_rpm, "unbalance": t.unbalance,
        "unbalance_angle": t.unbalance_angle, "skew": t.skew, "element": t.element, "station": t.station,
        "direction": t.direction, "tab": t.tab, "theory": t.theory, "polar": t.polar, "playback": t.playback,
        "planes": t.planes, "ramp": t.ramp,
    })
}

fn bearings_plain(t: &vib_models::bearings_trials::BearingsTrial) -> Value {
    assert!(
        t.rotor.is_none(),
        "a problem's setup is a preset and what's changed on it"
    );
    json!({
        "preset": t.preset, "length": t.length, "diameter": t.diameter, "position": t.position,
        "disc_mass": t.disc_mass, "internal_damping": t.internal_damping, "kx": t.kx, "ky": t.ky, "cx": t.cx,
        "target_rpm": t.target_rpm, "top_rpm": t.top_rpm, "name": t.name, "note": t.note,
        "bearing_length": t.bearing_length, "bearing_diameter": t.bearing_diameter, "clearance": t.clearance,
        "viscosity": t.viscosity, "kp": t.kp, "ki": t.ki, "kd": t.kd, "bias": t.bias,
        "amplifier_hz": t.amplifier_hz, "element": t.element, "tab": t.tab, "theory": t.theory,
        "shaking": t.shaking, "shake_hz": t.shake_hz, "playback": t.playback, "ramp": t.ramp,
    })
}

/// The Rotor builder's state's own fields: its rotor is checked through the prompts and the goals worked from it.
fn builder_plain(t: &vib_models::rotor_builder_trials::BuilderState) -> Value {
    json!({
        "name": t.name, "note": t.note, "rpm": t.rpm, "ramp": t.ramp, "start": t.start.name(), "mode": t.mode,
        "tab": t.tab, "picked": t.picked.map(|(k, i)| json!([k, i])), "matrix": t.matrix.name(), "grid": t.grid,
        "top_rpm": t.top_rpm, "probe": t.probe,
    })
}

fn pendulum_plain(t: &PendulumTrial) -> Value {
    let kind = match t.kind {
        Kind::Simple => "SIMPLE",
        Kind::Rod => "ROD",
        Kind::Torsion => "TORSION",
        Kind::Inverted => "INVERTED",
    };
    json!({
        "kind": kind, "mass": t.mass, "length": t.length, "pivot": t.pivot, "spring": t.spring,
        "gravity": t.gravity, "zeta": t.zeta, "angle": t.angle, "theory": t.theory, "tab": t.tab,
    })
}

fn isolation_plain(t: &IsolationTrial) -> Value {
    json!({
        "deflection_mm": t.deflection_mm, "zeta": t.zeta, "mount": t.mount.name(),
        "stiffness_ratio": t.stiffness_ratio, "stage_mass": t.stage_mass, "block": t.block, "rpm": t.rpm,
        "ramp": t.ramp, "tab": t.tab, "mass": t.mass, "unbalance": t.unbalance,
        "shaking": match t.shaking { Shaking::Machine => 0, Shaking::Floor => 1 }, "target": t.target,
        "theory": t.theory,
        "start": match t.start { None => Value::Null, Some(Start::Run) => json!(0), Some(Start::RunUp) => json!(1) },
    })
}

fn forcing_plain(t: &ForcingTrial) -> Value {
    json!({
        "mass": t.mass, "stiffness": t.stiffness, "damping": t.damping, "kind": t.kind.name(),
        "amplitude": t.amplitude, "duration": t.duration, "wave": t.wave.name(),
        "wave_amplitude": t.wave_amplitude, "freq_hz": t.freq_hz, "duty": t.duty, "harmonics": t.harmonics,
        "tune": t.tune, "tab": t.tab, "theory": t.theory,
        "start": match t.start {
            None => Value::Null,
            Some(forcing_trials::Start::Apply) => json!(0),
            Some(forcing_trials::Start::Wave) => json!(1),
        },
    })
}

fn deriving_plain(t: &DerivingTrial) -> Value {
    json!({
        "system": t.system, "block": t.block, "disc": t.disc, "radius": t.radius, "shape": t.shape.name(),
        "k1": t.k1, "c1": t.c1, "k2": t.k2, "c2": t.c2, "friction": t.friction,
        "coordinates": t.coordinates.name(), "upper": t.upper, "lower": t.lower, "upper_length": t.upper_length,
        "lower_length": t.lower_length, "damping": t.damping, "gravity": t.gravity, "angles": t.angles.name(),
        "pull1": t.pull1, "pull2": t.pull2, "tab": t.tab,
    })
}

fn bases_plain(t: &BasesTrial) -> Value {
    json!({
        "m1": t.m1, "m2": t.m2, "k1": t.k1, "k2": t.k2, "k3": t.k3, "c": t.c, "v1": t.v1, "v2": t.v2,
        "rail": t.rail, "modes": t.modes, "weighted": t.weighted, "theory": t.theory, "pluck": t.pluck, "tab": t.tab,
    })
}

fn state_space_plain(t: &StateTrial) -> Value {
    json!({
        "m1": t.m1, "m2": t.m2, "k1": t.k1, "k2": t.k2, "k3": t.k3, "c": t.c, "basis": t.basis, "start": t.start,
        "tab": t.tab, "written": t.written, "own1": t.own1, "own2": t.own2,
    })
}

fn rigid_plain(t: &RigidTrial) -> Value {
    json!({
        "shape": t.shape.key(), "mass": t.mass, "a": t.a, "b": t.b, "c": t.c, "point": t.point,
        "point_x": t.point_x, "point_y": t.point_y, "point_z": t.point_z, "spin_axis": t.spin_axis, "rate": t.rate,
        "nudge": t.nudge, "pose_phi": t.pose_phi, "pose_theta": t.pose_theta, "pose_psi": t.pose_psi,
        "kick_axis": t.kick_axis, "kick_size": t.kick_size, "kicked": t.kicked, "tab": t.tab, "show": t.show,
        "frame": t.frame.key(), "vectors": t.vectors, "principal": t.principal, "path": t.path,
        "drift_step": t.drift_step, "drift_span": t.drift_span, "speed": t.speed,
    })
}

fn sim_plain(t: &SimTrial) -> Value {
    json!({
        "masses": t.masses, "springs": t.springs, "dampers": t.dampers, "preset": t.preset, "n": t.n,
        "damping": t.damping.iter().map(|(i, c)| json!([i, c])).collect::<Vec<_>>(), "friction": t.friction,
        "state_space": t.state_space, "coords": COORDS[t.coords], "by_mode": t.by_mode, "speed": t.speed,
        "window": t.window, "release": t.release, "amplitude": t.amplitude, "animate": t.animate, "tune": t.tune,
        "kind": t.kind.map(kind_key), "sweep": t.sweep.map(|(a, b, c)| json!([a, b, c])),
        "base": t.base.map(|(a, b)| json!([a, b])), "apply": t.apply, "frf_tab": t.frf_tab,
        "damping_tab": t.damping_tab, "swept": t.swept, "curves": t.curves, "target": t.target,
        "freq_hz": t.freq_hz, "force": t.force,
    })
}

fn frf_plain(t: &FrfTrial) -> Value {
    json!({
        "output": t.output, "inputs": t.inputs, "quantity": t.quantity.name(), "unticked": t.unticked,
        "damping": t.damping, "expansion": t.expansion.name(), "show_terms": t.show_terms, "stiffness": t.stiffness,
        "shape": t.shape.name(), "width": t.width, "measure": t.measure.name(), "noise": t.noise,
        "method": t.method.name(), "log_lam": t.log_lam, "keep": t.keep, "tab": t.tab,
    })
}

fn coupling_plain(t: &CouplingTrial) -> Value {
    json!({
        "masses": t.masses, "springs": t.springs, "dampers": t.dampers, "split": t.split, "mode_a": t.mode_a,
        "mode_b": t.mode_b, "a_mass": t.a_mass, "residual": t.residual, "sweep": t.sweep,
        "frf_point": t.frf_point, "tab": t.tab,
    })
}

fn cms_plain(t: &CmsTrial) -> Value {
    let force = |k: Option<vib_models::forcing::ForceKind>| match k {
        None => Value::Null,
        Some(k) => json!(format!("{k:?}").to_uppercase()),
    };
    json!({
        "masses": t.masses, "springs": t.springs, "dampers": t.dampers, "interfaces": t.interfaces, "kept": t.kept,
        "method": t.method, "tab": t.tab, "force": force(t.force), "tune": t.tune, "mode": t.mode,
    })
}

fn integration_plain(t: &IntegrationTrial) -> Value {
    json!({
        "per_period": t.per_period, "mass": t.mass, "stiffness": t.stiffness, "damping": t.damping,
        "stiff_hz": t.stiff_hz, "x0": t.x0, "force": t.force, "freq_hz": t.freq_hz, "scheme_a": t.scheme_a.key(),
        "scheme_b": t.scheme_b.key(), "alpha": t.alpha, "tab": t.tab, "theory": t.theory,
    })
}

/// A number as the fixtures write it: to 10 significant digits (`golden.finite`).
fn ten(x: f64) -> f64 {
    format!("{x:.9e}").parse().unwrap()
}

/// A frame as `core/plain.py` writes it, its numbers to the fixtures' ten digits.
fn frame_json(f: &Frame) -> Value {
    let nodes: Vec<Value> = f
        .nodes
        .iter()
        .map(|n| json!({"x": ten(n.x), "y": ten(n.y), "support": n.support.key()}))
        .collect();
    let elements: Vec<Value> = f
        .elements
        .iter()
        .map(|e| {
            json!({
                "kind": e.kind.key(), "i": e.i, "j": e.j,
                "material": {"name": e.material.name, "E": ten(e.material.e), "nu": ten(e.material.nu),
                             "rho": ten(e.material.rho)},
                "section": {"shape": e.section.shape.key(), "depth": ten(e.section.depth),
                            "width": ten(e.section.width), "wall": ten(e.section.wall)},
                "value": ten(e.value), "inertia": ten(e.inertia),
                "anchor": e.anchor.map(|(x, y)| vec![ten(x), ten(y)]),
            })
        })
        .collect();
    json!({"nodes": nodes, "elements": elements, "lumped": f.lumped, "theory": f.theory.key(), "zeta": ten(f.zeta)})
}

/// Frame builder's state as `core/plain.py` writes it, less its name, note and prediction.
fn frame_plain(t: &FrameState) -> Value {
    json!({
        "frame": frame_json(&t.frame), "mode": t.mode, "start": t.start.key(), "tab": t.tab, "picked": t.picked,
        "matrix": t.matrix.key(), "free_only": t.free_only, "grid": t.grid, "color": t.color.key(),
        "shake": t.shake, "drive_node": t.drive_node, "drive_dof": t.drive_dof, "force": t.force,
        "freq_hz": t.freq_hz, "out": t.out,
    })
}

fn continuum_plain(t: &ContinuumState) -> Value {
    let upper = |name: &str| name.to_uppercase();
    let medium = match t.medium {
        continuum_views::Medium::Rect => "RECT".to_string(),
        continuum_views::Medium::Circle => "CIRCLE".to_string(),
        m => upper(m.name()),
    };
    let masses = match t.masses {
        continuum_views::Masses::Two => "TWO".to_string(),
        m => upper(m.name()),
    };
    let start = match t.start {
        continuum_views::Start::Rest => "REST",
        continuum_views::Start::Pluck => "PLUCK",
        continuum_views::Start::Tap => "TAP",
    };
    json!({
        "medium": medium, "length": t.length, "left": upper(t.left.name()), "right": upper(t.right.name()),
        "matched": t.matched, "tension": t.tension, "line_density": t.line_density, "modulus": t.modulus,
        "density": t.density, "width": t.width, "depth": t.depth, "side": t.side, "thickness": t.thickness,
        "thick": t.thick, "elements": t.elements, "masses": masses, "cell_ratio": t.cell_ratio, "joint": t.joint,
        "joint_at": t.joint_at, "joint_ratio": t.joint_ratio, "damping": t.damping, "start": start,
        "start_at": t.start_at, "shake": t.shake, "amplitude": t.amplitude, "freq_hz": t.freq_hz,
        "drive_x": t.drive_x, "drive_y": t.drive_y, "mode": t.mode, "tab": t.tab, "theory": t.theory,
    })
}

fn signals_plain(t: &SignalsState) -> Value {
    let drive = match t.drive {
        Drive::None => "NONE",
        Drive::Tones => "TONES",
        Drive::Chirp => "CHIRP",
        Drive::Noise => "NOISE",
    };
    let window = match t.window {
        Window::Rectangular => "RECTANGULAR",
        Window::Hann => "HANN",
        Window::FlatTop => "FLAT_TOP",
    };
    let channel = match t.channel {
        Channel::Acceleration => "ACCELERATION",
        Channel::Force => "FORCE",
    };
    let scale = match t.scale {
        signals_views::Scale::Amplitude => "AMPLITUDE",
        signals_views::Scale::Psd => "PSD",
    };
    let start = match t.start {
        None => Value::Null,
        Some(signals_views::Start::Settled) => json!("SETTLED"),
        Some(signals_views::Start::Run) => json!("RUN"),
    };
    json!({
        "mass": t.mass, "stiffness": t.stiffness, "damping": t.damping, "sensor_mass": t.sensor_mass,
        "sensor_hz": t.sensor_hz, "sensor_zeta": t.sensor_zeta, "drive": drive, "f1": t.f1, "force1": t.force1,
        "f2": t.f2, "force2": t.force2, "sweep": t.sweep, "random": t.random, "hammer": t.hammer, "tip": t.tip,
        "auto_hit": t.auto_hit, "fs": t.fs, "filtered": t.filtered, "noise": t.noise, "block": t.block,
        "window": window, "overlap": t.overlap, "averages": t.averages, "channel": channel, "scale": scale,
        "zoom": t.zoom, "tab": t.tab, "start": start,
    })
}

fn random_plain(t: &RandomState) -> Value {
    let kind = match t.kind {
        Input::ForceOne => "FORCE_ONE",
        Input::ForceAll => "FORCE_ALL",
        Input::Base => "BASE",
    };
    let quantity = match t.quantity {
        Quantity::Displacement => "DISPLACEMENT",
        Quantity::Acceleration => "ACCELERATION",
        Quantity::Spring => "SPRING",
    };
    json!({
        "masses": t.masses, "springs": t.springs, "dampers": t.dampers, "kind": kind, "level": t.level,
        "f_lo": t.f_lo, "f_hi": t.f_hi, "mass": t.mass, "quantity": quantity, "index": t.index, "block": t.block,
        "stretch": t.stretch, "speed": t.speed, "tab": t.tab, "band": t.band.map(|(a, b)| vec![a, b]),
        "block_scale": t.block_scale, "settled": t.settled,
    })
}

fn gyro_plain(t: &GyroState) -> Value {
    let launch = match t.launch {
        Launch::Rest => "REST",
        Launch::Slow => "SLOW",
        Launch::Fast => "FAST",
        Launch::Set => "SET",
    };
    let setting = match t.setting {
        Setting::Cup => "CUP",
        Setting::Table => "TABLE",
        Setting::Tippe => "TIPPE",
    };
    let shape = match t.shape {
        Shape::Disc => "DISC",
        Shape::Square => "SQUARE",
        Shape::Rectangle => "RECTANGLE",
    };
    json!({
        "mass": t.mass, "radius": t.radius, "height": t.height, "gravity": t.gravity, "spin_rpm": t.spin_rpm,
        "tilt": t.tilt, "launch": launch, "precession": t.precession, "playback": t.playback, "tab": t.tab,
        "setting": setting, "tip_radius": t.tip_radius, "friction": t.friction, "low": t.low, "ratio": t.ratio,
        "shape": shape, "breadth": t.breadth,
    })
}

/// A float as the fixtures keep it: 10 significant digits (`tests/golden.py`'s `plain`).
fn g10(x: f64) -> f64 {
    format!("{x:.9e}").parse().unwrap()
}

fn train_plain(t: &DriveTrain) -> Value {
    let discs: Vec<Value> = t
        .discs
        .iter()
        .map(|d| json!({"name": d.name, "inertia": g10(d.inertia), "damping": g10(d.damping)}))
        .collect();
    let links: Vec<Value> = t
        .links
        .iter()
        .map(|l| match l {
            Link::Shaft(s) => json!({"stiffness": g10(s.stiffness), "damping": g10(s.damping), "name": s.name}),
            Link::Mesh(m) => json!({
                "teeth_in": m.teeth_in, "teeth_out": m.teeth_out, "base_radius": g10(m.base_radius),
                "stiffness": g10(m.stiffness), "damping": g10(m.damping), "error": g10(m.error), "name": m.name,
            }),
        })
        .collect();
    let excitation = t.excitation.as_ref().map_or(Value::Null, |e| {
        let h: Vec<Value> = e.harmonics.iter().map(|(o, a)| json!([g10(*o), g10(*a)])).collect();
        json!({"disc": e.disc, "harmonics": h, "name": e.name})
    });
    json!({"discs": discs, "links": links, "excitation": excitation})
}

fn diagnostics_plain(t: &vib_models::diagnostics_trials::DiagnosticsTrial) -> Value {
    use vib_models::diagnostics::{BearingFault, GearFault};
    use vib_models::live_machine::ShaftFault;
    let gear = match t.gear {
        GearFault::None => "NONE",
        GearFault::Eccentric => "ECCENTRIC",
        GearFault::Crack => "CRACK",
    };
    let bearing = match t.bearing {
        BearingFault::None => "NONE",
        BearingFault::Outer => "OUTER",
        BearingFault::Inner => "INNER",
        BearingFault::Ball => "BALL",
    };
    let shaft = match t.shaft {
        ShaftFault::None => "NONE",
        ShaftFault::Crack => "CRACK",
        ShaftFault::Rub => "RUB",
        ShaftFault::Morton => "MORTON",
    };
    json!({
        "name": t.name, "note": t.note, "rpm": t.rpm, "teeth": t.teeth, "gear": gear, "bearing": bearing,
        "shaft": shaft, "noise": t.noise, "run_to": t.run_to, "run_s": t.run_s, "run": t.run, "low": t.low,
        "high": t.high, "resonance": t.resonance, "mode": t.mode, "tab": t.tab, "view": t.view,
        "playback": t.playback, "predict": Value::Null,
    })
}

fn modal_test_plain(t: &vib_models::modal_test_trials::ModalTestState) -> Value {
    use vib_models::identification::Method;
    use vib_models::live_modal_test::Exciter;
    use vib_models::measurement::{Estimator, Window};
    let exciter = match t.exciter {
        Exciter::Hammer => "HAMMER",
        Exciter::Random => "RANDOM",
        Exciter::Burst => "BURST",
    };
    let window = t.window.map(|w| match w {
        Window::Rectangular => "RECTANGULAR",
        Window::Hann => "HANN",
        Window::FlatTop => "FLAT_TOP",
        Window::ForceExponential => "FORCE_EXPONENTIAL",
    });
    let estimator = match t.estimator {
        Estimator::H1 => "H1",
        Estimator::H2 => "H2",
    };
    let method = match t.method {
        Method::Peak => "PEAK",
        Method::Circle => "CIRCLE",
        Method::Lscf => "LSCF",
    };
    json!({
        "masses": t.masses, "springs": t.springs, "dampers": t.dampers, "name": t.name, "note": t.note,
        "exciter": exciter, "at": t.at, "sensors": t.sensors, "tip": t.tip, "blow": t.blow, "block": t.block,
        "averages": t.averages, "window": window, "exp_end": t.exp_end, "estimator": estimator,
        "force_noise": t.force_noise, "response_noise": t.response_noise, "shown": t.shown, "method": method,
        "order": t.order, "correct": t.correct, "real": t.real, "shape": t.shape, "friction": t.friction,
        "speed": t.speed, "tab": t.tab, "predict": Value::Null,
    })
}

fn oma_plain(t: &vib_models::oma_trials::OmaState) -> Value {
    use vib_models::oma::Colour;
    let colour = match t.colour {
        Colour::White => "WHITE",
        Colour::LowPass => "LOW_PASS",
    };
    json!({
        "masses": t.masses, "springs": t.springs, "dampers": t.dampers, "name": t.name, "note": t.note,
        "forces": t.forces, "colour": colour, "corner": t.corner, "machine_hz": t.machine_hz,
        "machine_force": t.machine_force, "sensors": t.sensors, "duration": t.duration, "block": t.block,
        "noise": t.noise, "mode": t.mode, "speed": t.speed, "tab": t.tab, "machine": t.machine,
        "predict": Value::Null,
    })
}

fn updating_plain(t: &vib_models::updating_trials::UpdatingState) -> Value {
    use vib_models::model_updating::{Kind, Source};
    let source = match t.source {
        Source::Hammer => "HAMMER",
        Source::Exact => "EXACT",
    };
    let kinds: Vec<&str> = t
        .kinds
        .iter()
        .map(|k| match k {
            Kind::Mass => "MASS",
            Kind::Spring => "SPRING",
            Kind::Damper => "DAMPER",
        })
        .collect();
    let changes: Vec<Value> = t.changes.iter().map(|(k, i, f)| json!([k, i, f])).collect();
    json!({
        "masses": t.masses, "springs": t.springs, "dampers": t.dampers, "name": t.name, "note": t.note,
        "source": source, "sensors": t.sensors, "mass_factors": t.mass_factors, "spring_factors": t.spring_factors,
        "damper_factors": t.damper_factors, "changes": changes, "scale_springs": t.scale_springs,
        "scale_dampers": t.scale_dampers, "mode": t.mode, "kinds": kinds, "shapes": t.shapes, "damping": t.damping,
        "regularization": t.regularization, "speed": t.speed, "tab": t.tab, "predict": Value::Null,
    })
}

fn planning_plain(t: &vib_models::planning_trials::PlanningState) -> Value {
    json!({
        "masses": t.masses, "springs": t.springs, "dampers": t.dampers, "name": t.name, "note": t.note,
        "targets": t.targets, "sensors": t.sensors, "method": t.method.key(), "hand": t.hand, "force": t.force,
        "hz": t.hz, "reference": t.reference, "speed": t.speed, "tab": t.tab, "predict": Value::Null,
    })
}

fn variability_plain(t: &vib_models::variability_trials::VariabilityState) -> Value {
    json!({
        "masses": t.masses, "springs": t.springs, "dampers": t.dampers, "name": t.name, "note": t.note,
        "mass": t.mass, "stiffness": t.stiffness, "damping": t.damping, "count": t.count, "blades": t.blades,
        "coupling": t.coupling, "mistuning": t.mistuning, "seed": t.seed, "pattern": t.pattern,
        "engine_order": t.engine_order, "hz": t.hz, "sweep": t.sweep, "blade": t.blade, "mode": t.mode,
        "tab": t.tab, "speed": t.speed, "predict": Value::Null,
    })
}

fn shock_plain(t: &vib_models::shock_trials::ShockState) -> Value {
    json!({
        "masses": t.masses, "springs": t.springs, "dampers": t.dampers, "name": t.name, "note": t.note,
        "shape": t.shape.key(), "quake": t.quake, "peak": t.peak, "duration": t.duration, "q": t.q, "pga": t.pga,
        "ground": t.ground, "zeta_design": t.zeta_design, "record": t.record, "mount": t.mount,
        "bearings": t.bearings, "rule": t.rule.name(), "picked": t.picked, "tab": t.tab, "speed": t.speed,
        "predict": Value::Null,
    })
}

fn quarter_car_plain(t: &vib_models::quarter_car_trials::CarState) -> Value {
    json!({
        "name": t.name, "note": t.note, "grade": t.grade, "kmh": t.kmh, "sprung": t.sprung, "unsprung": t.unsprung,
        "spring": t.spring, "damper": t.damper, "tyre": t.tyre, "half": t.half, "index": t.index, "rear": t.rear,
        "channel": t.channel, "theory": t.theory, "tab": t.tab, "speed": t.speed, "bump": t.bump,
        "predict": Value::Null,
    })
}

fn acoustics_plain(t: &vib_models::acoustics_trials::AcousticsState) -> Value {
    let kind = match t.kind {
        vib_models::live_acoustics::Kind::Shaker => "SHAKER",
        vib_models::live_acoustics::Kind::Sound => "SOUND",
    };
    json!({
        "name": t.name, "note": t.note, "kind": kind, "freq": t.freq, "at_x": t.at_x, "at_y": t.at_y,
        "angle": t.angle, "sweep": t.sweep, "thickness": t.thickness, "material": t.material, "loss": t.loss,
        "tab": t.tab, "speed": t.speed, "predict": Value::Null,
    })
}

fn duffing_plain(t: &vib_models::duffing_trials::DuffingState) -> Value {
    use vib_models::duffing::Sweep;
    let sweep = match t.sweep {
        Sweep::Hold => "HOLD",
        Sweep::Up => "UP",
        Sweep::Down => "DOWN",
        Sweep::UpDown => "UP_DOWN",
        Sweep::DownUp => "DOWN_UP",
    };
    json!({
        "name": t.name, "note": t.note, "mode": t.mode.text(), "mass": t.mass, "stiffness": t.stiffness,
        "damping": t.damping, "cubic": t.cubic, "force": t.force, "pump": t.pump, "freq_hz": t.freq_hz,
        "sweep": sweep, "pluck_mm": t.pluck_mm, "upper": t.upper, "theory": t.theory, "tab": t.tab,
        "predict": Value::Null,
    })
}

fn fluid_plain(t: &vib_models::fluid_trials::FluidState) -> Value {
    json!({
        "name": t.name, "note": t.note, "body": t.body.text(), "density": t.density, "stiffness": t.stiffness,
        "damping": t.damping, "fluid": t.fluid, "walled": t.walled, "ratio": t.ratio, "length": t.length,
        "depth": t.depth, "screens": t.screens, "structure_mass": t.structure_mass, "structure_hz": t.structure_hz,
        "mode": t.mode.text(), "freq_hz": t.freq_hz, "pluck_mm": t.pluck_mm, "tap_mm": t.tap_mm, "theory": t.theory,
        "tab": t.tab, "predict": Value::Null,
    })
}

fn self_plain(t: &vib_models::self_trials::SelfState) -> Value {
    json!({
        "name": t.name, "note": t.note, "body": t.body.text(), "speed": t.speed, "mass": t.mass,
        "stiffness": t.stiffness, "damping": t.damping, "static": t.static_mu, "kinetic": t.kinetic, "side": t.side,
        "diameter": t.diameter, "x_cg": t.x_cg, "start_mm": t.start_mm, "theory": t.theory, "tab": t.tab,
        "predict": Value::Null,
    })
}

fn control_plain(t: &vib_models::control_trials::ControlState) -> Value {
    json!({
        "masses": t.masses, "springs": t.springs, "dampers": t.dampers, "name": t.name, "note": t.note,
        "sensor": t.sensor, "actuator": t.actuator, "law": t.law.text(), "gain": t.gain, "lag_ms": t.lag_ms,
        "limit": t.limit, "on": t.on, "kind": t.kind.text(), "mass": t.mass, "hz": t.hz, "absorber": t.absorber,
        "ratio": t.ratio, "out": t.out, "speed": t.speed, "tab": t.tab, "predict": Value::Null,
    })
}

fn fatigue_plain(t: &vib_models::fatigue_trials::FatigueState) -> Value {
    json!({
        "name": t.name, "note": t.note, "level": t.level, "arm": t.arm, "payload": t.payload, "k_arm": t.k_arm,
        "k_mount": t.k_mount, "zeta": t.zeta, "b": t.b, "s_ref": t.s_ref, "tab": t.tab, "speed": t.speed,
        "predict": Value::Null,
    })
}

fn measure_plain(t: &vib_models::rotor_measurements_trials::MeasureState) -> Value {
    assert!(t.rotor.is_none(), "a problem's setup loads no rotor");
    json!({
        "name": t.name, "note": t.note, "system": t.system.key(), "fn": t.fn_, "zeta": t.zeta,
        "drive": t.drive.key(), "rotor": Value::Null, "top_rpm": t.top_rpm, "layout": t.layout.key(),
        "angles": t.angles.iter().map(|(a, b)| json!([a, b])).collect::<Vec<_>>(), "distance": t.distance,
        "bow": t.bow, "bow_angle": t.bow_angle, "runout": t.runout, "scratch": t.scratch, "noise": t.noise,
        "accel": t.accel, "decel": t.decel, "settling": t.settling, "tracking": t.tracking.key(),
        "legs": t.legs.key(), "checked": t.checked, "sensor": t.sensor, "compensate": t.compensate,
        "integrate": t.integrate, "weight": t.weight.key(), "method": t.method.key(), "forcing": t.forcing.key(),
        "band_lo": t.band_lo, "band_hi": t.band_hi, "tab": t.tab, "playback": t.playback, "predict": Value::Null,
    })
}

fn torsional_plain(t: &TorsionalState) -> Value {
    let motor = match t.motor {
        vib_models::torsional_startup::MotorKind::Drive => "DRIVE",
        vib_models::torsional_startup::MotorKind::Induction => "INDUCTION",
        vib_models::torsional_startup::MotorKind::Synchronous => "SYNCHRONOUS",
    };
    json!({
        "preset": t.preset, "train": t.train.as_ref().map_or(Value::Null, train_plain), "motor": motor,
        "rpm": t.rpm, "element": t.element, "harmonic": t.harmonic, "playback": t.playback, "tab": t.tab,
        "theory": t.theory,
    })
}

fn mounts_plain(t: &MountsTrial) -> Value {
    let start = |s: Option<mounts_trials::Start>| match s {
        None => Value::Null,
        Some(mounts_trials::Start::Run) => json!(0),
        Some(mounts_trials::Start::RunUp) => json!(1),
    };
    json!({
        "mass": t.mass, "length": t.length, "width": t.width, "height": t.height, "offset": t.offset,
        "span": t.span, "track": t.track, "drop": t.drop, "tilt": t.tilt, "stiffness": t.stiffness,
        "shear_ratio": t.shear_ratio, "zeta": t.zeta, "excitation": t.excitation.name(), "rpm": t.rpm,
        "unbalance": t.unbalance, "torque": t.torque, "at_x": t.at_x, "at_z": t.at_z, "crank": t.crank,
        "spin_inertia": t.spin_inertia, "ramp": t.ramp, "against": t.against.name(), "curves": t.curves,
        "theory": t.theory, "tab": t.tab, "start": start(t.start), "release": t.release,
    })
}

fn same_trial<S>(found: Option<&S>, want: &Value, plain: fn(&S) -> Value, what: &str) {
    let Some(t) = found else {
        assert!(want.is_null(), "{what}: none, the Python has one");
        return;
    };
    for (k, v) in plain(t).as_object().unwrap() {
        match v {
            Value::Number(n) if !want[k].is_boolean() => close(n.as_f64().unwrap(), &want[k], &format!("{what}.{k}")),
            Value::Array(a) if a.iter().all(Value::is_number) => {
                let w = want[k].as_array().unwrap_or_else(|| panic!("{what}.{k}: {}", want[k]));
                assert_eq!(a.len(), w.len(), "{what}.{k}");
                for (i, (f, x)) in a.iter().zip(w).enumerate() {
                    close(f.as_f64().unwrap(), x, &format!("{what}.{k}[{i}]"));
                }
            }
            _ => assert_eq!(v, &want[k], "{what}.{k}"),
        }
    }
}

fn same_verdict(found: &Verdict, want: &Value, what: &str) {
    assert_eq!(found.right, want["right"].as_bool().unwrap(), "{what}: right");
    assert_eq!(found.message, want["message"].as_str().unwrap(), "{what}: message");
    assert_eq!(found.details, want["details"].as_str().unwrap(), "{what}: details");
}

fn same_question<S>(q: &Question<S>, want: &Value, plain: fn(&S) -> Value, what: &str) {
    assert_eq!(q.prompt, want["prompt"].as_str().unwrap(), "{what}: prompt");
    assert_eq!(q.solution, want["solution"].as_str().unwrap(), "{what}: solution");
    assert_eq!(q.unit, want["unit"].as_str().unwrap(), "{what}: unit");
    assert_eq!(q.choices, strings(&want["choices"]), "{what}: choices");
    assert_eq!(q.why, strings(&want["why"]), "{what}: why");
    assert_eq!(q.predict, want["predict"].as_bool().unwrap(), "{what}: predict");
    if q.answer == 0.0 {
        assert_eq!(want["answer"].as_f64(), Some(0.0), "{what}: answer");
    } else {
        close(q.answer, &want["answer"], &format!("{what}: answer"));
    }
    close(q.tolerance, &want["tolerance"], &format!("{what}: tolerance"));
    same_trial(q.setup.as_ref(), &want["setup"], plain, &format!("{what}: setup"));
    same_trial(q.design.as_ref(), &want["design"], plain, &format!("{what}: design"));
}

/// Every problem of a page asks and marks as the Python's does, from the draws each seed made.
fn asks_and_marks<S>(problems: &[Problem<S>], fixture_name: &str, plain: fn(&S) -> Value) {
    let cases = fixture(fixture_name)["cases"].as_object().unwrap().clone();
    let keys: BTreeSet<&str> = problems.iter().map(|p| p.key).collect();
    assert_eq!(
        keys,
        cases.keys().map(String::as_str).collect(),
        "the problems are the Python's"
    );
    for problem in problems {
        for (seed, want) in cases[problem.key]["outputs"].as_array().unwrap().iter().enumerate() {
            let what = format!("{} (seed {seed})", problem.key);
            let mut replay = draws(&want["draws"]);
            let q = problem.ask(&mut replay);
            assert!(replay.draws.is_empty(), "{what}: drew less than the Python");
            same_question(&q, want, plain, &what);
            if q.is_spec() {
                for which in ["setup", "design"] {
                    let state = if which == "setup" { &q.setup } else { &q.design };
                    let found = check(&q, Response::State(state.as_ref().unwrap()));
                    same_verdict(&found, &want["goal"][which], &format!("{what}: goal on its {which}"));
                }
            } else {
                for pair in want["checks"].as_array().unwrap() {
                    let response = match &pair[0] {
                        Value::String(s) => Response::Text(s),
                        n => Response::Choice(n.as_u64().unwrap() as usize),
                    };
                    let found = check(&q, response);
                    same_verdict(&found, &pair[1], &format!("{what}: marking {}", pair[0]));
                }
            }
        }
    }
}

#[test]
fn every_problem_asks_and_marks_as_the_pythons_does() {
    asks_and_marks(&vib_models::sdof_problems::PROBLEMS, "sdof_problems", sdof_plain);
    asks_and_marks(
        &vib_models::stability_problems::PROBLEMS,
        "stability_problems",
        stability_plain,
    );
    asks_and_marks(
        &vib_models::pendulum_problems::PROBLEMS,
        "pendulum_problems",
        pendulum_plain,
    );
    asks_and_marks(
        &vib_models::isolation_problems::PROBLEMS,
        "isolation_problems",
        isolation_plain,
    );
    asks_and_marks(
        &vib_models::forcing_problems::PROBLEMS,
        "forcing_problems",
        forcing_plain,
    );
    asks_and_marks(
        &vib_models::deriving_problems::PROBLEMS,
        "deriving_problems",
        deriving_plain,
    );
    asks_and_marks(&vib_models::bases_problems::PROBLEMS, "bases_problems", bases_plain);
    asks_and_marks(
        &vib_models::state_space_problems::PROBLEMS,
        "state_space_problems",
        state_space_plain,
    );
    asks_and_marks(
        &vib_models::rigid_body_problems::PROBLEMS,
        "rigid_body_problems",
        rigid_plain,
    );
    asks_and_marks(&vib_models::sim_problems::PROBLEMS, "sim_problems", sim_plain);
    asks_and_marks(&vib_models::frf_problems::PROBLEMS, "frf_problems", frf_plain);
    asks_and_marks(&vib_models::mounts_problems::PROBLEMS, "mounts_problems", mounts_plain);
    asks_and_marks(
        &vib_models::coupling_problems::PROBLEMS,
        "coupling_problems",
        coupling_plain,
    );
    asks_and_marks(&vib_models::cms_problems::PROBLEMS, "cms_problems", cms_plain);
    asks_and_marks(
        &vib_models::integration_problems::PROBLEMS,
        "integration_problems",
        integration_plain,
    );
    asks_and_marks(
        &vib_models::continuum_problems::PROBLEMS,
        "continuum_problems",
        continuum_plain,
    );
    asks_and_marks(&vib_models::frame_problems::PROBLEMS, "frame_problems", frame_plain);
    asks_and_marks(
        &vib_models::signals_problems::PROBLEMS,
        "signals_problems",
        signals_plain,
    );
    asks_and_marks(&vib_models::random_problems::PROBLEMS, "random_problems", random_plain);
    asks_and_marks(
        &vib_models::gyroscope_problems::PROBLEMS,
        "gyroscope_problems",
        gyro_plain,
    );
    asks_and_marks(
        &vib_models::torsional_problems::PROBLEMS,
        "torsional_problems",
        torsional_plain,
    );
    asks_and_marks(
        &vib_models::jeffcott_problems::PROBLEMS,
        "jeffcott_problems",
        jeffcott_plain,
    );
    asks_and_marks(
        &vib_models::bearings_problems::PROBLEMS,
        "bearings_problems",
        bearings_plain,
    );
    asks_and_marks(
        &vib_models::rotor_builder_problems::PROBLEMS,
        "builder_problems",
        builder_plain,
    );
    asks_and_marks(
        &vib_models::diagnostics_problems::PROBLEMS,
        "diagnostics_problems",
        diagnostics_plain,
    );
    asks_and_marks(
        &vib_models::modal_test_problems::PROBLEMS,
        "modal_test_problems",
        modal_test_plain,
    );
    asks_and_marks(&vib_models::oma_problems::PROBLEMS, "oma_problems", oma_plain);
    asks_and_marks(
        &vib_models::rotor_measurements_problems::PROBLEMS,
        "rotor_measurements_problems",
        measure_plain,
    );
    asks_and_marks(
        &vib_models::updating_problems::PROBLEMS,
        "updating_problems",
        updating_plain,
    );
    asks_and_marks(
        &vib_models::planning_problems::PROBLEMS,
        "planning_problems",
        planning_plain,
    );
    asks_and_marks(
        &vib_models::variability_problems::PROBLEMS,
        "variability_problems",
        variability_plain,
    );
    asks_and_marks(&vib_models::shock_problems::PROBLEMS, "shock_problems", shock_plain);
    asks_and_marks(
        &vib_models::quarter_car_problems::PROBLEMS,
        "quarter_car_problems",
        quarter_car_plain,
    );
    asks_and_marks(
        &vib_models::fatigue_problems::PROBLEMS,
        "fatigue_problems",
        fatigue_plain,
    );
    asks_and_marks(
        &vib_models::acoustics_problems::PROBLEMS,
        "acoustics_problems",
        acoustics_plain,
    );
    asks_and_marks(
        &vib_models::duffing_problems::PROBLEMS,
        "duffing_problems",
        duffing_plain,
    );
    asks_and_marks(&vib_models::fluid_problems::PROBLEMS, "fluid_problems", fluid_plain);
    asks_and_marks(&vib_models::self_problems::PROBLEMS, "self_problems", self_plain);
    asks_and_marks(
        &vib_models::control_problems::PROBLEMS,
        "control_problems",
        control_plain,
    );
}

#[test]
fn every_problem_holds_over_50_seeds_of_the_apps_own_draws() {
    holds_over_50_seeds(&vib_models::sdof_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::stability_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::pendulum_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::isolation_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::forcing_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::deriving_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::bases_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::state_space_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::rigid_body_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::sim_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::frf_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::mounts_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::coupling_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::cms_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::integration_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::continuum_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::frame_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::signals_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::random_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::gyroscope_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::torsional_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::jeffcott_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::bearings_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::rotor_builder_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::diagnostics_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::modal_test_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::oma_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::rotor_measurements_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::updating_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::planning_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::variability_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::shock_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::quarter_car_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::fatigue_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::acoustics_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::duffing_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::fluid_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::self_problems::PROBLEMS);
    holds_over_50_seeds(&vib_models::control_problems::PROBLEMS);
}

/// As `tests/test_practice.py`: a number's answer finite and not zero, a choice's every wrong one with its why,
/// and a spec's setup failing it and its design meeting it.
fn holds_over_50_seeds<S>(problems: &[Problem<S>]) {
    for problem in problems {
        for seed in 0..50 {
            let what = format!("{} (seed {seed})", problem.key);
            let q = problem.ask(&mut vib_models::practice::Rng::new(seed));
            if q.is_spec() {
                assert!(
                    !check(&q, Response::State(q.setup.as_ref().unwrap())).right,
                    "{what}: the setup meets it"
                );
                assert!(
                    check(&q, Response::State(q.design.as_ref().unwrap())).right,
                    "{what}: the design fails it"
                );
            } else if q.is_choice() {
                let right = q.answer as usize;
                assert!(
                    q.why.iter().enumerate().all(|(i, w)| (i == right) == w.is_empty()),
                    "{what}: why"
                );
                assert!(check(&q, Response::Choice(right)).right, "{what}");
            } else {
                assert!(q.answer.is_finite() && q.answer != 0.0, "{what}: {}", q.answer);
                assert!(check(&q, Response::Text(&format!("{}", q.answer))).right, "{what}");
            }
        }
    }
}

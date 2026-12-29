//! What the Torsional vibration page shows (`view_models/torsional.py`), and its state (`course/torsional_trials.py`'s
//! `TorsionalTrial`), worked out from the live train: one function per panel.
//!
//! - `drawing`: the train side on, in a frame that turns with it: each disk on its shaft, a mark on its face turned by
//!   its twist magnified by `TwistScale`, each link colored by its torque, a mesh's far shaft lower by the gears'
//!   radii, and the motor's angle for the dial.
//! - `free_body`: the picked disk cut free, seen end on: the torques on it as arcs and their sum J θ''.
//! - `criticals`: the interference diagram built from the run (the tracker's points) and, asked for, the theory.
//! - `response`: the picked link's swing against speed, measured, and the steady response with the motor and the
//!   load as dampers (`steady_response`).
//! - `mode_shapes`: each mode's shape, with the gears made rigid beside it where there's a mesh.
//! - `holzer_view`: Holzer's walk by hand (`HolzerLog`) and, asked for, the whole curve.
//! - `strip`: the picked link's torque (its band) and the motor's speed against time.
//! - `readout`: what the run is doing now, in words.

use crate::free_body::{Arrow, ArrowScale, FreeBody, Outline, arrow_in, fsum, turn_scale};
use crate::live_train::LiveTrain;
use crate::text::{fmt_with, number};
use crate::torsional::{
    DriveTrain, Link, TWO_PI, compressor, criticals as crossings, fan, forced_response, genset, holzer, modes,
    order_lines,
};
use crate::torsional_run::TrainSimulator;
use crate::torsional_startup::{Motor, MotorKind, compressor_start, fan_start};
use crate::transient::linspace;

// ----------------------------------------------------------------- the state (`course/torsional_trials.py`)
pub const TAB_CRITICALS: usize = 0;
pub const TAB_MODES: usize = 1;
pub const TABS: [&str; 2] = ["Criticals", "Modes"];
pub const PLAYBACK: [f64; 8] = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0];
pub const REAL_TIME: usize = 6;
pub const MARGIN: f64 = 10.0; // % either side of the running speed a critical should stay out of (API 617's 10 %)
pub const MOTOR_KINDS: [MotorKind; 3] = [MotorKind::Drive, MotorKind::Induction, MotorKind::Synchronous];
pub const FAN_NAME: &str = "Motor and fan: two inertias";
pub const COMPRESSOR_NAME: &str = "Geared compressor";
pub const GENSET_NAME: &str = "Diesel generator set";
pub const PRESET_NAMES: [&str; 3] = [FAN_NAME, COMPRESSOR_NAME, GENSET_NAME];

/// The motor picker's item for a kind (`MOTOR_NAMES`).
pub fn motor_name(kind: MotorKind) -> &'static str {
    match kind {
        MotorKind::Drive => "A drive, set to a speed",
        MotorKind::Induction => "Induction, direct on line",
        MotorKind::Synchronous => "Synchronous, started on its cage",
    }
}

/// What a train runs on: its motor's breakdown torque and the load on its last disk at the motor's rated speed
/// (N·m, referred) (`DRIVES`).
pub fn drives(preset: &str) -> (f64, f64) {
    match preset {
        COMPRESSOR_NAME => (compressor_start().motor.breakdown, compressor_start().load),
        GENSET_NAME => (4000.0, 1000.0), // the engine's governor, a gentle curve: 3× met at its critical
        _ => (fan_start().motor.breakdown, fan_start().load),
    }
}

/// The motor a train runs on: a 4-pole one on 50 Hz, its breakdown the train's; direct on line with the fan's
/// switch-on torque in proportion, synchronous with the compressor's poles and field.
pub fn motor_for(preset: &str, kind: MotorKind) -> Motor {
    let b = drives(preset).0;
    match kind {
        MotorKind::Drive => Motor {
            kind: MotorKind::Drive,
            breakdown: b,
            ..Motor::default()
        },
        MotorKind::Induction => {
            let f = fan_start().motor;
            Motor {
                breakdown: b,
                transient: f.transient * b / f.breakdown,
                ..f
            }
        }
        MotorKind::Synchronous => {
            let c = compressor_start().motor;
            let s = b / c.breakdown;
            Motor {
                breakdown: b,
                pulsating: c.pulsating * s,
                field: c.field * s,
                ..c
            }
        }
    }
}

/// A preset's train by name (the first's, for a name it doesn't know).
pub fn preset_train(name: &str) -> DriveTrain {
    match name {
        COMPRESSOR_NAME => compressor(),
        GENSET_NAME => genset(),
        _ => fan(),
    }
}

/// A preset's speed range (`TorsionalPreset.top_rpm`).
pub fn preset_top_rpm(name: &str) -> f64 {
    match name {
        FAN_NAME => 3600.0,
        _ => 1800.0,
    }
}

/// The page's state (`TorsionalTrial`, its prediction left to the trial box): the train (a preset's, or `train`),
/// its motor and the speed a drive is set to, the element picked (2i a disk, 2i + 1 the link after it), the order
/// picked, the playback, the tab, and whether the theory shows.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct TorsionalState {
    pub name: String,
    pub note: String,
    pub preset: String,
    #[cfg_attr(feature = "serde", serde(deserialize_with = "crate::plain::ignored"))] // read by the page (`trial`)
    pub train: Option<DriveTrain>,
    pub motor: MotorKind,
    pub rpm: f64,
    pub element: usize,
    pub harmonic: usize,
    pub playback: usize,
    pub tab: usize,
    pub theory: bool,
}

impl Default for TorsionalState {
    fn default() -> Self {
        TorsionalState {
            name: String::new(),
            note: String::new(),
            preset: FAN_NAME.into(),
            train: None,
            motor: MotorKind::Drive,
            rpm: 1480.0,
            element: 1,
            harmonic: 0,
            playback: REAL_TIME,
            tab: TAB_CRITICALS,
            theory: false,
        }
    }
}

impl TorsionalState {
    pub fn drive_train(&self) -> DriveTrain {
        self.train.clone().unwrap_or_else(|| preset_train(&self.preset))
    }

    pub fn drive_motor(&self) -> Motor {
        motor_for(&self.preset, self.motor)
    }

    /// The speed it runs at: a drive's set speed; on the line, its synchronous speed.
    pub fn running_rpm(&self) -> f64 {
        if self.motor == MotorKind::Drive {
            self.rpm
        } else {
            self.drive_motor().sync_speed() * 60.0 / TWO_PI
        }
    }

    pub fn load(&self) -> f64 {
        drives(&self.preset).1
    }

    /// The speeds the Criticals tab shows: the preset's range, and past the running speed.
    pub fn top_rpm(&self) -> f64 {
        preset_top_rpm(&self.preset).max(1.25 * self.running_rpm())
    }
}

// ----------------------------------------------------------------- what the reader edits
pub const TWIST_ROOM: f64 = 0.6; // rad: the largest twist of the last seconds shows turned this far
pub const SPACING: f64 = 1.0; // between disks along the drawing
pub const LARGEST_DISK: f64 = 0.42; // the heaviest disk's radius, in the drawing's units
pub const HAND_REACH: f64 = 0.5; // drawing units: a disk dragged this far, the hand gives the motor's breakdown torque
pub const MOST_DISCS: usize = 12;

pub fn fmt_torque(t: f64) -> String {
    fmt_with(t, "N·m", 3, "k", "", false)
}

/// The hand's torque on a disk dragged `drag` up (drawing units; + with the turning).
pub fn hand_torque(breakdown: f64, drag: f64) -> f64 {
    breakdown * drag / HAND_REACH
}

/// The picker's items: 2i a disk, 2i + 1 the link after it.
pub fn element_names(train: &DriveTrain) -> Vec<String> {
    let mut out = Vec::new();
    for (i, d) in train.discs.iter().enumerate() {
        out.push(format!("Disk {}: {}", i + 1, d.name));
        if let Some(link) = train.links.get(i) {
            out.push(match link {
                Link::Mesh(m) => format!("  Gear mesh {}:{}", m.teeth_in, m.teeth_out),
                Link::Shaft(s) => format!("  Shaft: {}", s.name),
            });
        }
    }
    out
}

/// One of the picked element's two boxes: its label, unit, value as shown, the field's scale (SI = shown × scale),
/// range, decimals and its tooltip's key in `TIPS`.
#[derive(Clone, Debug, PartialEq)]
pub struct Box {
    pub label: &'static str,
    pub unit: &'static str,
    pub value: f64,
    pub scale: f64,
    pub low: f64,
    pub high: f64,
    pub decimals: usize,
    pub tip: &'static str,
}

#[allow(clippy::too_many_arguments)]
fn field(
    label: &'static str,
    unit: &'static str,
    value: f64,
    scale: f64,
    low: f64,
    high: f64,
    decimals: usize,
    tip: &'static str,
) -> Box {
    Box {
        label,
        unit,
        value,
        scale,
        low,
        high,
        decimals,
        tip,
    }
}

/// The picked element's two boxes: a disk's J and damping; a shaft's k and damping; a mesh's stiffness and error.
pub fn element_boxes(train: &DriveTrain, element: usize) -> (Box, Box) {
    let i = element / 2;
    if element.is_multiple_of(2) {
        let d = &train.discs[i];
        return (
            field("Inertia J:", " kg·m²", d.inertia, 1.0, 1e-4, 1e4, 4, "inertia"),
            field(
                "Damping to ground:",
                " N·m·s/rad",
                d.damping,
                1.0,
                0.0,
                1e6,
                2,
                "disc_damping",
            ),
        );
    }
    match &train.links[i] {
        Link::Mesh(m) => (
            field(
                "Mesh stiffness:",
                " N/µm",
                m.stiffness / 1e6,
                1e6,
                1.0,
                1e5,
                1,
                "mesh_stiffness",
            ),
            field("Transmission error:", " µm", m.error * 1e6, 1e-6, 0.0, 1e3, 2, "error"),
        ),
        Link::Shaft(s) => (
            field(
                "Stiffness k:",
                " kN·m/rad",
                s.stiffness / 1e3,
                1e3,
                0.01,
                1e7,
                2,
                "stiffness",
            ),
            field("Damping c:", " N·m·s/rad", s.damping, 1.0, 0.0, 1e6, 2, "shaft_damping"),
        ),
    }
}

/// `train` with the picked element's box `which` (0 or 1) set to `shown` (in the box's units).
pub fn edited(train: &DriveTrain, element: usize, which: usize, shown: f64) -> crate::Result<DriveTrain> {
    let boxes = element_boxes(train, element);
    let value = shown * if which == 0 { boxes.0.scale } else { boxes.1.scale };
    let i = element / 2;
    if element.is_multiple_of(2) {
        let mut d = train.discs[i].clone();
        if which == 0 {
            d.inertia = value;
        } else {
            d.damping = value;
        }
        return train.with_disc(i, d);
    }
    let link = match train.links[i].clone() {
        Link::Mesh(mut m) => {
            if which == 0 {
                m.stiffness = value;
            } else {
                m.error = value;
            }
            Link::Mesh(m)
        }
        Link::Shaft(mut s) => {
            if which == 0 {
                s.stiffness = value;
            } else {
                s.damping = value;
            }
            Link::Shaft(s)
        }
    };
    train.with_link(i, link)
}

/// The shaft the strip and the Criticals show: the picked one, or the picked disk's (its far one, the last disk's
/// near one) (the page's `_picked_link`).
pub fn picked_link(train: &DriveTrain, element: usize) -> usize {
    if element.is_multiple_of(2) {
        (element / 2).min(train.n() - 2)
    } else {
        element / 2
    }
}

/// The disk the free-body diagram cuts free: the picked one, or the picked shaft's near one (`_picked_disc`).
pub fn picked_disc(element: usize) -> usize {
    element / 2
}

pub fn sig_order(order: f64) -> String {
    number(order, 3)
}

/// The excitation's orders, for its picker.
pub fn order_names(train: &DriveTrain) -> Vec<String> {
    let Some(exc) = &train.excitation else {
        return vec![];
    };
    let disc = train.discs[exc.disc].name.to_lowercase();
    exc.harmonics
        .iter()
        .map(|(o, _)| format!("{}× on the {disc}", sig_order(*o)))
        .collect()
}

/// `train` with its excitation's `harmonic` at `amplitude` N·m.
pub fn with_amplitude(train: &DriveTrain, harmonic: usize, amplitude: f64) -> DriveTrain {
    let mut t = train.clone();
    let exc = t.excitation.as_mut().expect("a train with orders to set");
    exc.harmonics[harmonic].1 = amplitude;
    t
}

pub fn can_add(train: &DriveTrain) -> bool {
    train.n() < MOST_DISCS
}

/// A disk can go if two stay and it isn't a gear (a mesh needs both).
pub fn can_remove(train: &DriveTrain, disc: usize) -> bool {
    if train.n() <= 2 {
        return false;
    }
    let near = if disc > 0 { train.links.get(disc - 1) } else { None };
    let far = train.links.get(disc);
    !matches!(near, Some(Link::Mesh(_))) && !matches!(far, Some(Link::Mesh(_)))
}

// ----------------------------------------------------------------- the train drawn
#[derive(Clone, Debug, PartialEq)]
pub struct DiskShape {
    pub x: f64,
    pub y: f64, // its shaft's height
    pub radius: f64,
    pub mark: f64, // rad: the mark's angle on its face (0 up), the twist magnified
    pub name: String,
    pub role: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LinkShape {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub torque: f64, // N·m, at its near disk
    pub share: f64,  // |torque| over the largest link's now: its color's strength
    pub mesh: bool,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Drawing {
    pub disks: Vec<DiskShape>,
    pub links: Vec<LinkShape>,
    pub angle: f64, // rad: the motor's turn, for the dial
    pub rpm: f64,
    pub gain: f64, // the twist's magnification
}

/// The twist's magnification: the largest twist of the last seconds shows TWIST_ROOM (an `ArrowScale` on radians).
pub fn twist_scale() -> ArrowScale {
    ArrowScale::new(TWIST_ROOM)
}

/// Each disk's radius in the drawing: as its inertia's fourth root, the heaviest LARGEST_DISK, none under a quarter.
fn radii(train: &DriveTrain) -> Vec<f64> {
    let top = train.discs.iter().map(|d| d.inertia).fold(f64::NEG_INFINITY, f64::max);
    train
        .discs
        .iter()
        .map(|d| LARGEST_DISK * (d.inertia / top).powf(0.25).clamp(0.25, 1.0))
        .collect()
}

/// Where each disk sits (x, its shaft's y) and its radius: a mesh's far shaft lowered by the two gears' radii.
pub fn layout(train: &DriveTrain) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let r = radii(train);
    let n = train.n();
    let mut x: Vec<f64> = (0..n).map(|i| i as f64 * SPACING).collect();
    let mut y = vec![0.0; n];
    for (i, link) in train.links.iter().enumerate() {
        y[i + 1] = y[i];
        if matches!(link, Link::Mesh(_)) {
            x[i + 1] = x[i]; // the pinion under the bull gear
            for v in &mut x[i + 2..] {
                *v -= SPACING;
            }
            y[i + 1] = y[i] - (r[i] + r[i + 1]);
        }
    }
    (x, y, r)
}

/// The train side on at the latest row (or `row`, scrubbed).
pub fn drawing(live: &LiveTrain, scale: Option<&mut ArrowScale>, row: Option<&[f64]>) -> Drawing {
    let train = live.train();
    let row = row.unwrap_or_else(|| live.last());
    let n = train.n();
    let twist: Vec<f64> = (0..n).map(|i| row[live.col(&format!("twist{i}"))]).collect();
    let largest = twist.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let gain = match scale {
        Some(s) => s.update(live.t(), largest),
        None if largest > 0.0 => TWIST_ROOM / largest,
        None => 0.0,
    };
    let (x, y, r) = layout(train);
    let disks = train
        .discs
        .iter()
        .enumerate()
        .map(|(i, d)| DiskShape {
            x: x[i],
            y: y[i],
            radius: r[i],
            mark: gain * twist[i],
            name: d.name.clone(),
            role: format!("mass.{}", i % 8),
        })
        .collect();
    let torques: Vec<f64> = (0..n - 1).map(|i| row[live.col(&format!("link{i}"))]).collect();
    let top = torques.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let links = train
        .links
        .iter()
        .enumerate()
        .map(|(i, link)| {
            let share = if top > 0.0 { torques[i].abs() / top } else { 0.0 };
            let mesh = matches!(link, Link::Mesh(_));
            let (x0, y0, x1, y1) = if mesh {
                // the line of action: where the two gears touch
                (x[i] - 0.15, y[i] - r[i], x[i] + 0.15, y[i] - r[i])
            } else {
                (x[i], y[i], x[i + 1], y[i + 1])
            };
            LinkShape {
                x0,
                y0,
                x1,
                y1,
                torque: torques[i],
                share,
                mesh,
                name: link.name().into(),
            }
        })
        .collect();
    Drawing {
        disks,
        links,
        angle: row[live.col("angle")],
        rpm: row[live.col("rpm")],
        gain,
    }
}

// ----------------------------------------------------------------- the free-body diagram
/// A link's number as a subscript, counted from 1.
fn sub(i: usize) -> String {
    i.to_string()
        .chars()
        .map(|c| char::from_u32(0x2080 + c.to_digit(10).unwrap()).unwrap())
        .collect()
}

/// Link i's torque on its far disk, per N·m on its near one (a mesh's r_out/r_in, a shaft's 1).
fn far(train: &DriveTrain, i: usize) -> f64 {
    match &train.links[i] {
        Link::Mesh(m) => m.radius_out() / m.base_radius,
        Link::Shaft(_) => 1.0,
    }
}

/// Disk `disc` cut free, seen end on: + with the turning.
pub fn free_body(live: &LiveTrain, disc: usize, scale: Option<&mut ArrowScale>, row: Option<&[f64]>) -> FreeBody {
    let train = live.train();
    let row = row.unwrap_or_else(|| live.last());
    let v = |name: &str| row[live.col(name)];
    let n = train.n();
    let mut rows: Vec<Arrow> = Vec::new();
    if disc > 0 {
        let t = v(&format!("link{}", disc - 1)) * far(train, disc - 1);
        rows.push(arrow_in("near", &format!("T{}", sub(disc)), t, "structure", "N·m"));
    }
    if disc < n - 1 {
        rows.push(arrow_in(
            "far",
            &format!("T{}", sub(disc + 1)),
            -v(&format!("link{disc}")),
            "structure",
            "N·m",
        ));
    }
    if disc == 0 {
        rows.push(arrow_in("motor", "motor", v("motor"), "energy.added", "N·m"));
    }
    if disc == n - 1 {
        rows.push(arrow_in("load", "load", -v("load"), "energy.dissipated", "N·m")); // kept + against
    }
    rows.push(arrow_in("pulse", "pulsing", v(&format!("pulse{disc}")), "force", "N·m"));
    let damping = train.discs[disc].damping;
    if damping > 0.0 {
        rows.push(arrow_in(
            "damper",
            "cθ̇",
            -damping * v(&format!("speed{disc}")),
            "energy.friction",
            "N·m",
        ));
    }
    if v("hand") != 0.0 && v("hand_disc") as usize == disc {
        rows.push(arrow_in("hand", "hand", v("hand"), "muted", "N·m"));
    }
    let total = fsum(rows.iter().map(|a| a.value));
    rows.push(arrow_in("net", "Jθ̈", total, "strong", "N·m"));
    let arcs: Vec<Arrow> = rows
        .into_iter()
        .enumerate()
        .map(|(i, a)| Arrow {
            at: Some((0.0, 0.0)),
            direction: Some((0.0, 1.0)),
            radius: 0.2 + 0.07 * i as f64,
            ..a
        })
        .collect();
    let largest = arcs.iter().fold(0.0f64, |m, a| m.max(a.value.abs()));
    let turn = turn_scale(scale.map(|s| (s, live.t())), largest);
    let mark = v(&format!("twist{disc}"));
    let outline = Outline {
        lines: vec![[0.0, 0.0, 0.6 * mark.sin(), 0.6 * mark.cos()]],
        circles: vec![[0.0, 0.0, 0.6]],
        pins: vec![(0.0, 0.0)],
        ..Outline::default()
    };
    let mut arrows = arcs;
    let net = arrows.pop().expect("the net");
    FreeBody {
        arrows,
        net,
        scale: 0.0,
        outline: Some(outline),
        turn,
        ..FreeBody::default()
    }
}

// ----------------------------------------------------------------- the interference diagram, built by hand
#[derive(Clone, Debug, PartialEq)]
pub struct OrderTrace {
    pub label: String,
    pub order: f64,      // of the motor's speed
    pub rpm: Vec<f64>,   // where it was measured
    pub hz: Vec<f64>,    // the order's frequency there
    pub swing: Vec<f64>, // N·m in the picked link
}

#[derive(Clone, Debug, PartialEq)]
pub struct Theory {
    pub modes_hz: Vec<f64>,
    pub lines: Vec<(String, f64)>,          // (label, order)
    pub crossings: Vec<(f64, f64, String)>, // (rpm, Hz, label)
}

#[derive(Clone, Debug, PartialEq)]
pub struct CriticalsView {
    pub traces: Vec<OrderTrace>,
    pub theory: Option<Theory>,
    pub top_rpm: f64,
    pub top_hz: f64,
}

/// Each source's measured swing in `link`, point by point.
pub fn traces(live: &LiveTrain, link: usize) -> Vec<OrderTrace> {
    let tracker = &live.tracker;
    let srcs = crate::torsional::sources(&tracker.train);
    srcs.iter()
        .enumerate()
        .map(|(a, src)| {
            let (mut rpm, mut hz, mut swing) = (vec![], vec![], vec![]);
            for p in &tracker.points {
                let s = p.swing[a][link];
                if s.is_finite() {
                    rpm.push(p.rpm);
                    hz.push(src.order * p.rpm / 60.0);
                    swing.push(s);
                }
            }
            OrderTrace {
                label: src.label.clone(),
                order: src.order,
                rpm,
                hz,
                swing,
            }
        })
        .collect()
}

pub fn theory(train: &DriveTrain, top_rpm: f64) -> Theory {
    let lines = order_lines(train);
    let modes_hz = modes(train).iter().map(|m| m.freq_hz).collect();
    let crossings = crossings(train, top_rpm, Some(&lines))
        .into_iter()
        .map(|c| (c.rpm, c.freq_hz, c.label))
        .collect();
    Theory {
        modes_hz,
        lines,
        crossings,
    }
}

/// The interference diagram: up to `top_rpm`, frequencies up to the fastest order there (or the modes, if the
/// theory's shown).
pub fn criticals(live: &LiveTrain, link: usize, top_rpm: f64, show_theory: bool) -> CriticalsView {
    let traces = traces(live, link);
    let theory = show_theory.then(|| theory(live.train(), top_rpm));
    let most = if traces.is_empty() {
        1.0
    } else {
        traces.iter().map(|t| t.order).fold(f64::NEG_INFINITY, f64::max)
    };
    let mut top_hz = most * top_rpm / 60.0;
    if let Some(th) = &theory
        && let Some(last) = th.modes_hz.last()
    {
        top_hz = top_hz.max(last.min(4.0 * top_hz));
    }
    CriticalsView {
        traces,
        theory,
        top_rpm,
        top_hz,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResponseView {
    pub traces: Vec<OrderTrace>,
    pub rpm: Vec<f64>,         // the theory's speeds (empty if not shown)
    pub theory: Vec<Vec<f64>>, // [source][speed]: N·m in the picked link
}

/// [source][link][speed]: N·m, as `steady_response` gives it.
pub type Steady = Vec<Vec<Vec<f64>>>;

/// [source][link][speed]: each source's steady swing, the motor and the load as dampers at each speed.
pub fn steady_response(sim: &TrainSimulator, rpm: &[f64]) -> Steady {
    let srcs = crate::torsional::sources(&sim.train).len();
    let links = sim.n() - 1;
    let mut out = vec![vec![Vec::with_capacity(rpm.len()); links]; srcs];
    for &r in rpm {
        let fr = forced_response(&sim.damped(Some(r)), &[r]);
        for (a, src) in fr.torque.iter().enumerate() {
            for (l, v) in src.iter().enumerate() {
                out[a][l].push(v[0]);
            }
        }
    }
    out
}

/// The picked link's swing against speed: measured, and the steady response if given.
pub fn response(live: &LiveTrain, link: usize, steady: Option<(&[f64], &Steady)>) -> ResponseView {
    let traces = traces(live, link);
    match steady {
        None => ResponseView {
            theory: vec![vec![]; traces.len()],
            traces,
            rpm: vec![],
        },
        Some((rpm, s)) => ResponseView {
            traces,
            rpm: rpm.to_vec(),
            theory: s.iter().map(|src| src[link].clone()).collect(),
        },
    }
}

// ----------------------------------------------------------------- the modes, and Holzer's walk by hand
#[derive(Clone, Debug, PartialEq)]
pub struct ModeShape {
    pub hz: f64,
    pub zeta: f64,
    pub shape: Vec<f64>,
    pub twist: Vec<f64>,
    pub rigid_hz: Option<f64>, // the same mode with the gears rigid (None: the mesh's own, gone; or no mesh)
}

/// Each mode, with its frequency when the gears are made rigid beside it.
pub fn mode_shapes(train: &DriveTrain) -> Vec<ModeShape> {
    let ms = modes(train);
    let meshes = !train.meshes().is_empty();
    let rigid: Vec<f64> = if meshes {
        train
            .rigid_gears()
            .map(|r| modes(&r).iter().map(|m| m.freq_hz).collect())
            .unwrap_or_default()
    } else {
        vec![]
    };
    let mut k = 0;
    ms.into_iter()
        .map(|md| {
            let mut r = None;
            if meshes && !matches!(train.links[md.link()], Link::Mesh(_)) {
                r = rigid.get(k).copied();
                k += 1;
            }
            ModeShape {
                hz: md.freq_hz,
                zeta: md.zeta,
                rigid_hz: r,
                shape: md.shape,
                twist: md.twist,
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HolzerPoint {
    pub hz: f64,
    pub share: f64, // the residual over Σ J ω²
}

/// The frequencies the reader has walked the train at (Holzer by hand).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HolzerLog {
    pub points: Vec<HolzerPoint>,
}

impl HolzerLog {
    pub fn walk(&mut self, train: &DriveTrain, hz: f64) -> HolzerPoint {
        let point = HolzerPoint {
            hz,
            share: holzer(train, hz * TWO_PI).share(),
        };
        self.points.push(point);
        point
    }

    pub fn clear(&mut self) {
        self.points.clear();
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HolzerView {
    pub points: Vec<HolzerPoint>,
    pub hz: Vec<f64>, // the curve's (empty if not shown)
    pub share: Vec<f64>,
    pub modes_hz: Vec<f64>, // the zeros, if shown
}

/// The reader's walks and, asked for, the whole curve up to `top_hz`.
pub fn holzer_view(train: &DriveTrain, log: &HolzerLog, top_hz: f64, show_theory: bool) -> HolzerView {
    if !show_theory {
        return HolzerView {
            points: log.points.clone(),
            hz: vec![],
            share: vec![],
            modes_hz: vec![],
        };
    }
    let hz = linspace(top_hz / 600.0, top_hz, 600);
    let share = hz.iter().map(|f| holzer(train, f * TWO_PI).share()).collect();
    let modes_hz = modes(train)
        .iter()
        .map(|m| m.freq_hz)
        .filter(|f| *f <= top_hz)
        .collect();
    HolzerView {
        points: log.points.clone(),
        hz,
        share,
        modes_hz,
    }
}

// ----------------------------------------------------------------- the strip chart, and the readout
#[derive(Clone, Debug, PartialEq)]
pub struct StripView {
    pub t: Vec<f64>,
    pub torque: Vec<f64>, // the picked link's, N·m
    pub high: Vec<f64>,
    pub low: Vec<f64>,
    pub rpm: Vec<f64>,
    pub marks: Vec<f64>,
}

pub fn strip(live: &LiveTrain, link: usize, seconds: f64) -> StripView {
    let from = live.record.window_start(seconds);
    let t: Vec<f64> = live.record.t[from..].to_vec();
    let col = |name: &str| live.record.column(live.col(name), from);
    StripView {
        torque: col(&format!("link{link}")),
        high: col(&format!("high{link}")),
        low: col(&format!("low{link}")),
        rpm: col("rpm"),
        marks: live
            .edits
            .iter()
            .copied()
            .filter(|e| t.first().is_some_and(|t0| e >= t0))
            .collect(),
        t,
    }
}

/// The motor's speed (and where the drive is heading), and what the picked link carries over the last quarter
/// second: its torque on average and its swing.
pub fn readout(live: &LiveTrain, link: usize) -> String {
    let sim = &live.sim;
    let mut first = format!("The motor turns at {} rpm", number(sim.rpm(), 4));
    if sim.motor.kind == MotorKind::Drive {
        first += &format!(", the drive set to {} rpm", number(sim.set_rpm(), 4));
    }
    first += ".";
    let mut parts = vec![first];
    let from = live.record.window_start(0.25);
    if from < live.record.len() {
        let name = live.train().links[link].name().to_lowercase();
        let torque = live.record.column(live.col(&format!("link{link}")), from);
        let mean = torque.iter().sum::<f64>() / torque.len() as f64;
        let hi = live
            .record
            .column(live.col(&format!("high{link}")), from)
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max);
        let lo = live
            .record
            .column(live.col(&format!("low{link}")), from)
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        parts.push(format!(
            "The {name} carries {}, swinging ±{}.",
            fmt_torque(mean),
            fmt_torque(0.5 * (hi - lo))
        ));
    }
    parts.join(" ")
}

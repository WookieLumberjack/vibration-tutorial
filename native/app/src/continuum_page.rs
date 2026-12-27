//! Continuous systems, ported from `gui/continuum.py` and `gui/continuum_view.py`: a string, a bar, a beam or a plate,
//! live, beside the mesh of masses that copies it.
//!
//! The medium runs live (`vib_models::live_continuum::LiveContinuum`), each body exact at any instant: the continuum
//! above, its mesh below, plucked, tapped and shaken alike (a plate alone, from above). Left: the medium (its kind,
//! size, material and ends, and Timoshenko's theory for a thick beam), the mesh (elements, how the mass is shared out,
//! two masses a cell, a joint to a heavier stretch), the drive and the damping, then the Things to try. Center: the
//! bodies: drag either to pluck it, click to tap it, drag the ring at the right end to change the length and the joint
//! along it; the run's speed and clock under them, and the readout. Right: the Dispersion plot, built by driving (a
//! point lands for each body once its swing settles; drag the frequency line to try another; the theory's curves come
//! on with *Show the theory*), the Mesh error tab (click a mode to choose it), Modes per hertz, and the Theory.
//!
//! What the page shows is `vib_models::continuum_views`'s; its trials, tips and problems' names are the export's
//! (`native/data/continuum_page.json`).
//!
//! Working on it: `tests/continuum_page.rs` (every control named, the trials and tabs, a pluck and a tap, a drive
//! landing points, the frequency dragged, the length grip, the plate, Defaults, a practice design).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Align2, Color32, Pos2, Stroke};
use egui_plot::{HLine, LineStyle, MarkerShape, PlotBounds, PlotPoint, PlotPoints, PlotTransform, Text, VLine};
use serde_json::Value;
use vib_models::continuum::{End, Kind, ends};
use vib_models::continuum_views::{
    self as view, BodyView, ContinuumState, Curve as ViewCurve, LEFT_ENDS, MASSES, MEDIA, Masses, Medium, PlateView,
    SECTIONS, Start, TAB_DENSITY, TAB_DISPERSION, TAB_ERRORS,
};
use vib_models::live_continuum::{At, LiveContinuum, Which, pace};
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number, tint};

use crate::data::ThemeData;
use crate::look::color;
use crate::page::Page;
use crate::plots::{self, still};
use crate::present;
use crate::rich;
use crate::sdof_page::{SPEEDS, speed_text};
use crate::trials::{Ask, Run, TrialBox};

pub const DATA: &str = include_str!("../../data/continuum_page.json");
pub const TABS: [&str; 4] = ["Dispersion", "Mesh error", "Modes per hertz", "Theory"];
const STEP: f64 = 1.0 / 60.0; // s of the page's run: a test's step's slice (the Python's ContinuumPage.STEP)
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const SPEED: usize = 3; // 1×
const FREQ_BOUNDS: (f64, f64) = (1.0, 1e5);
const ROW: f64 = 1.0; // the continuum's row at +ROW, the mesh's at −ROW
const REACH: f64 = 0.75; // of a row the largest displacement reaches
const GRIP: f64 = 0.045; // of the length: how near a grip a press takes it
const DECAY: f64 = 0.98; // each frame the scale may shrink by this, toward the motion's size
const LINE_REACH_PX: f32 = 8.0; // how near the frequency line a press takes it
const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the notes. Once you've handled \
the run, some ask you to predict what you'll see first.</p>";
const BODY_NAME: &str = "The continuum and its mesh";
const PLATE_NAME: &str = "The plate, its deflection in color";

/// A number box of the Medium form: its field, label, range, decimals, suffix, display scale, and whether shown.
type Field = (&'static str, &'static str, (f64, f64), usize, &'static str, f64, bool);

/// The size the drawing is magnified to: grows at once with the motion, shrinks slowly (`_Scale`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Scale {
    pub size: f64,
}

impl Scale {
    fn fit(&mut self, peak: f64, floor: f64) -> f64 {
        self.size = peak.max(self.size * DECAY).max(floor);
        self.size
    }

    /// Before a pull: big enough that the hand's reach is a pluck's.
    fn at_least(&mut self, size: f64) {
        self.size = self.size.max(size);
    }
}

/// What a press took: a point on a body, or a grip.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Took {
    Point(At),
    Grip(&'static str),
}

/// A press on a body, from where it started.
#[derive(Clone, Copy, Debug)]
struct Press {
    took: Took,
    at: PlotPoint, // where it was pressed, in the plot's coordinates
    pulling: bool,
}

/// A trial from the exported JSON (`core/plain.py`'s form of `ContinuumState`): its state, name and note.
pub fn trial(v: &Value) -> (ContinuumState, String, String) {
    let d = ContinuumState::default();
    let f = |k: &str, dv: f64| v[k].as_f64().unwrap_or(dv);
    let b = |k: &str, dv: bool| v[k].as_bool().unwrap_or(dv);
    let end = |k: &str, dv: End| match v[k].as_str() {
        Some("FIXED") => End::Fixed,
        Some("CLAMPED") => End::Clamped,
        Some("PINNED") => End::Pinned,
        Some("FREE") => End::Free,
        _ => dv,
    };
    let t = ContinuumState {
        medium: match v["medium"].as_str() {
            Some("BAR") => Medium::Bar,
            Some("BEAM") => Medium::Beam,
            Some("RECT") => Medium::Rect,
            Some("CIRCLE") => Medium::Circle,
            _ => Medium::String,
        },
        length: f("length", d.length),
        left: end("left", d.left),
        right: end("right", d.right),
        matched: b("matched", d.matched),
        tension: f("tension", d.tension),
        line_density: f("line_density", d.line_density),
        modulus: f("modulus", d.modulus),
        density: f("density", d.density),
        width: f("width", d.width),
        depth: f("depth", d.depth),
        side: f("side", d.side),
        thickness: f("thickness", d.thickness),
        thick: b("thick", d.thick),
        elements: v["elements"].as_u64().map_or(d.elements, |n| n as usize),
        masses: match v["masses"].as_str() {
            Some("CONSISTENT") => Masses::Consistent,
            Some("MIXED") => Masses::Mixed,
            Some("TWO") => Masses::Two,
            _ => Masses::Lumped,
        },
        cell_ratio: f("cell_ratio", d.cell_ratio),
        joint: b("joint", d.joint),
        joint_at: f("joint_at", d.joint_at),
        joint_ratio: f("joint_ratio", d.joint_ratio),
        damping: f("damping", d.damping),
        start: match v["start"].as_str() {
            Some("PLUCK") => Start::Pluck,
            Some("TAP") => Start::Tap,
            _ => Start::Rest,
        },
        start_at: f("start_at", d.start_at),
        shake: b("shake", d.shake),
        amplitude: f("amplitude", d.amplitude),
        freq_hz: f("freq_hz", d.freq_hz),
        drive_x: f("drive_x", d.drive_x),
        drive_y: f("drive_y", d.drive_y),
        mode: v["mode"].as_u64().map_or(d.mode, |n| n as usize),
        tab: v["tab"].as_u64().map_or(d.tab, |n| n as usize),
        theory: b("theory", d.theory),
    };
    let s = |k: &str| v[k].as_str().unwrap_or_default().to_string();
    (t, s("name"), s("note"))
}

pub struct ContinuumPage {
    pub live: LiveContinuum,
    pub state: ContinuumState, // the controls' values: what Defaults and a practice spec read
    pub trials: Vec<ContinuumState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    /// The drawings of the last seconds, for the scrub.
    pub history: view::History,
    /// Paused, the medium's instant the bodies are drawn at, pressed on the time strip (`Scrub`); None: now.
    pub scrub: Option<f64>,
    pub speed: usize,
    pub run_time: f64, // s of the page's run (each `pace` s of the medium's)
    handled_at: Option<f64>,
    pub scale: Scale,       // the 1D bodies'
    pub plate_scale: Scale, // the plate's
    press: Option<Press>,
    grip_start: f64,
    grip_length: f64,
    dragging_freq: bool,
    budget: Budget,
}

impl ContinuumPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/continuum_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let parsed: Vec<(ContinuumState, String, String)> = list.iter().map(trial).collect();
        let asks = list.iter().map(|t| Ask::from_json(&t["predict"])).collect();
        let trial_box = TrialBox::new(
            parsed.iter().map(|t| t.1.clone()).collect(),
            parsed.iter().map(|t| t.2.clone()).collect(),
            asks,
        );
        let tips = data["tips"]
            .as_object()
            .map(|o| {
                o.iter()
                    .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let state = ContinuumState::default();
        let mut page = Self {
            live: view::live(&state),
            state,
            trials: parsed.into_iter().map(|t| t.0).collect(),
            trial_box,
            tips,
            running: false,
            history: view::History::default(),
            scrub: None,
            speed: SPEED,
            run_time: 0.0,
            handled_at: None,
            scale: Scale::default(),
            plate_scale: Scale::default(),
            press: None,
            grip_start: 0.0,
            grip_length: 1.0,
            dragging_freq: false,
            budget: Budget::default(),
        };
        page.refit();
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    /// A setup: the medium and its mesh as it says, set off from t = 0 (`apply_trial`).
    pub fn apply_trial(&mut self, t: &ContinuumState) {
        self.state = view::coerced(t);
        self.live = view::live(&self.state);
        self.handled_at = None;
        self.run_time = 0.0;
        self.press = None;
        self.budget.forget();
        self.running = true;
        self.refit();
    }

    fn touched(&mut self) {
        self.scrub = None; // a hand on it: back to now
        if self.handled_at.is_none() {
            self.handled_at = Some(self.run_time);
        }
    }

    /// What a control's change does to the run (`_on_field`): `new` is the controls' state after it.
    pub fn changed(&mut self, field: &str, new: ContinuumState) {
        let old = self.state.clone();
        let state = view::coerced(&new);
        self.state = state.clone();
        if field == "tab" || field == "theory" || field == "mode" {
            return;
        }
        self.touched();
        if field == "shake" || field == "freq_hz" {
            self.live.set_drive(view::drive(&state));
        } else {
            if state.medium != old.medium {
                self.scale.size = 0.0;
                self.plate_scale.size = 0.0;
            }
            self.live.set_setup(view::setup(&state));
            self.live.set_drive(view::drive(&state));
        }
        if !self.running {
            self.refit();
        }
    }

    /// Back to t = 0 at rest, waiting; the measured points kept (`reset`).
    fn reset_run(&mut self) {
        self.scrub = None;
        self.history.clear();
        self.live.reset();
        self.running = false;
        self.budget.forget();
        self.refit();
    }

    pub fn clear_points(&mut self) {
        self.live.recorder.clear();
    }

    /// The drawing's scale fitted to the motion now (the Python's `fit` as it draws); held while the hand pulls.
    fn refit(&mut self) {
        if self.press.is_some_and(|p| p.pulling) {
            return;
        }
        if self.state.plate() {
            let pv = view::plate_view(&self.live);
            self.plate_scale.fit(pv.peak, 1e-7 * pv.a);
        } else {
            let bv = view::body_view(&self.live);
            self.scale
                .fit(bv.peak, (if bv.axial { 1e-6 } else { 1e-5 }) * bv.length);
        }
    }

    fn after_step(&mut self) {
        if let Some(at) = self.handled_at
            && self.run_time - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    /// Run on by `duration` s of the page's run at once (tests and the parity check), in the Python's slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.run_time + duration;
        while self.run_time < end - 1e-9 && self.live.held.is_none() {
            let wall = (end - self.run_time).min(STEP) + 1e-12;
            self.live.advance(wall * pace(&self.live.setup));
            self.run_time += wall;
            self.keep();
        }
        self.after_step();
        self.refit();
    }

    /// The frequency line dragged on the Dispersion plot, to `f` Hz.
    pub fn drag_freq(&mut self, f: f64) {
        let new = ContinuumState {
            freq_hz: f.clamp(FREQ_BOUNDS.0, FREQ_BOUNDS.1),
            ..self.state.clone()
        };
        self.changed("freq_hz", new);
    }

    /// The gain: metres of motion to the drawing's units.
    fn gain(&self, bv: &BodyView) -> f64 {
        let size = self.scale.size.max(1e-300);
        if bv.axial {
            0.4 * bv.length / (SECTIONS - 1) as f64 / size
        } else {
            REACH * ROW / size
        }
    }

    // ------------------------------------------------------------- the hand

    /// A press taken, a pull, a release: what the hand does (`_on_grabbed`, `_on_pulled`, `_on_released`).
    pub fn grab(&mut self, at: At) {
        self.touched();
        let size = view::start_size(&self.state);
        if self.state.plate() {
            self.plate_scale.at_least(size);
        } else {
            self.scale.at_least(size);
        }
        self.press = Some(Press {
            took: Took::Point(at),
            at: PlotPoint::new(0.0, 0.0),
            pulling: true,
        });
    }

    pub fn pull(&mut self, value: f64) {
        if let Some(Press {
            took: Took::Point(at), ..
        }) = self.press
        {
            self.live.hold(at, value);
        }
    }

    pub fn let_go(&mut self) {
        self.press = None;
        self.live.let_go();
        self.running = true; // a pluck sets it going
    }

    /// A tap at `at` (`_on_tapped`).
    pub fn tap(&mut self, at: At) {
        self.touched();
        let size = view::start_size(&self.state);
        if self.state.plate() {
            self.plate_scale.at_least(size);
        } else {
            self.scale.at_least(size);
        }
        self.live.tap(at, view::tap_speed(&self.state));
        self.running = true;
    }

    /// A pluck: held at `at` by `value`, then let go (tests).
    pub fn pluck(&mut self, at: At, value: f64) {
        self.grab(at);
        self.pull(value);
        self.let_go();
    }

    /// A grip dragged: the length to `ratio` times what it was when taken, or the joint to s (`_on_grip_moved`).
    pub fn grip(&mut self, name: &str, value: f64) {
        let new = if name == "length" {
            ContinuumState {
                length: self.grip_start * value,
                ..self.state.clone()
            }
        } else {
            ContinuumState {
                joint_at: value,
                ..self.state.clone()
            }
        };
        self.changed(if name == "length" { "length" } else { "joint_at" }, new);
    }

    /// Whether the reader has handled the run (a pluck, a tap, a change).
    pub fn handled(&self) -> bool {
        self.handled_at.is_some()
    }

    /// A grip taken (tests: before `grip`).
    pub fn take_grip(&mut self, name: &str) {
        self.grip_taken(name);
    }

    fn grip_taken(&mut self, name: &str) {
        self.grip_start = if name == "length" {
            self.state.length
        } else {
            self.state.joint_at
        };
    }

    /// A grip at a point of the 1D drawing, if any (`grip_at`).
    fn grip_at(bv: &BodyView, p: PlotPoint) -> Option<&'static str> {
        let near = GRIP * bv.length;
        if (p.x - bv.length).abs() <= near && p.y.abs() <= 0.4 * ROW {
            return Some("length");
        }
        if let Some(j) = bv.joint
            && (p.x - j).abs() <= near
            && p.y.abs() <= 0.4 * ROW
        {
            return Some("joint");
        }
        None
    }

    /// What a press at a point of the 1D drawing takes (`grab_at`).
    fn grab_at(bv: &BodyView, p: PlotPoint) -> Option<Took> {
        if let Some(g) = Self::grip_at(bv, p) {
            return Some(Took::Grip(g));
        }
        if !(0.0 < p.x && p.x < bv.length) || (p.y.abs() - ROW).abs() > 0.95 * ROW {
            return None;
        }
        Some(Took::Point(At::Along(p.x / bv.length)))
    }

    /// The pulled point's displacement (m) at `p` (`_row_value`).
    fn row_value(&self, bv: &BodyView, from: PlotPoint, p: PlotPoint) -> f64 {
        let g = self.gain(bv);
        if bv.axial {
            return (p.x - from.x) / g;
        }
        let row = if from.y >= 0.0 { ROW } else { -ROW };
        (p.y - row) / g
    }

    fn paint(theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let roles: HashMap<String, Color32> = [
            "mode.0",
            "mode.1",
            "mode.3",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "force",
            "background",
        ]
        .iter()
        .filter_map(|r| Some((r.to_string(), color(theme.role(r)?)?)))
        .collect();
        move |name: &str| {
            roles
                .get(name)
                .copied()
                .unwrap_or(if dark { Color32::LIGHT_GRAY } else { Color32::DARK_GRAY })
        }
    }

    // ------------------------------------------------------------- the left: the controls

    #[allow(clippy::too_many_arguments)]
    fn number(
        ui: &mut egui::Ui,
        label: &str,
        value: &mut f64,
        range: (f64, f64),
        digits: usize,
        suffix: &str,
        scale: f64,
        tip: &str,
    ) -> bool {
        let l = ui.label(label);
        let mut shown = *value / scale;
        let speed = shown.abs().max(range.0.abs().max(1e-3)) * 0.005;
        let r = ui
            .add(
                egui::DragValue::new(&mut shown)
                    .range(range.0..=range.1)
                    .speed(speed)
                    .max_decimals(digits)
                    .custom_formatter(move |v, _| box_text(v, digits))
                    .custom_parser(box_number)
                    .suffix(suffix),
            )
            .labelled_by(l.id);
        let name = label.trim_end_matches(':').to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        if changed {
            *value = shown * scale;
        }
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    fn combo<T: Copy + PartialEq>(
        ui: &mut egui::Ui,
        id: &str,
        name: &str,
        value: &mut T,
        items: &[(T, &str)],
        width: f32,
        tip: &str,
    ) -> bool {
        let before = *value;
        let shown = items.iter().find(|(v, _)| *v == before).map_or("", |(_, n)| n);
        let r = egui::ComboBox::from_id_salt(id)
            .selected_text(shown)
            .width(width)
            .show_ui(ui, |ui| {
                for (v, n) in items {
                    ui.selectable_value(value, *v, *n);
                }
            })
            .response;
        let name = name.to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &name));
        rich::tip(r, tip);
        *value != before
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tip = |k: &str| self.tip(k);
        let tips: HashMap<&str, String> = [
            "medium",
            "length",
            "side",
            "tension",
            "line_density",
            "modulus",
            "density",
            "depth",
            "ends",
            "thick",
            "elements",
            "masses",
            "cell_ratio",
            "joint",
            "joint_ratio",
            "damping",
            "shake",
            "freq",
        ]
        .into_iter()
        .map(|k| (k, tip(k)))
        .collect();
        let mut changes: Vec<(&str, ContinuumState)> = Vec::new();
        let mut s = self.state.clone();
        let kind = s.kind();
        let string = s.medium == Medium::String;
        let solid = matches!(s.medium, Medium::Bar | Medium::Beam);
        let plate = s.plate();
        let string_like = kind.is_some_and(|k| k != Kind::Beam);
        let two = s.masses == Masses::Two;

        ui.strong("Medium");
        egui::Grid::new("medium").num_columns(2).show(ui, |ui| {
            ui.label("Medium:");
            let items: Vec<(Medium, &str)> = MEDIA.iter().map(|m| (*m, m.name())).collect();
            if Self::combo(ui, "medium", "Medium", &mut s.medium, &items, 150.0, &tips["medium"]) {
                changes.push(("medium", s.clone()));
            }
            ui.end_row();
            let length_label = match s.medium {
                Medium::Rect => "Side a:",
                Medium::Circle => "Radius a:",
                _ => "Length L:",
            };
            let fields: [Field; 8] = [
                ("length", length_label, (0.01, 100.0), 3, " m", 1.0, true),
                ("side", "Side b:", (0.01, 100.0), 3, " m", 1.0, s.medium == Medium::Rect),
                ("tension", "Tension T:", (0.01, 1e6), 2, " N", 1.0, string),
                (
                    "line_density",
                    "Mass per length μ:",
                    (0.001, 1e5),
                    3,
                    " g/m",
                    1e-3,
                    string,
                ),
                ("modulus", "Modulus E:", (0.001, 1000.0), 3, " GPa", 1e9, !string),
                ("density", "Density ρ:", (1.0, 30000.0), 0, " kg/m³", 1.0, !string),
                ("depth", "Depth h:", (0.01, 1000.0), 2, " mm", 1e-3, solid),
                ("thickness", "Thickness h:", (0.01, 1000.0), 2, " mm", 1e-3, plate),
            ];
            for (field, label, range, digits, suffix, scale, on) in fields {
                if !on {
                    continue;
                }
                let tip_key = if field == "thickness" { "depth" } else { field };
                let value = match field {
                    "length" => &mut s.length,
                    "side" => &mut s.side,
                    "tension" => &mut s.tension,
                    "line_density" => &mut s.line_density,
                    "modulus" => &mut s.modulus,
                    "density" => &mut s.density,
                    "depth" => &mut s.depth,
                    _ => &mut s.thickness,
                };
                if Self::number(ui, label, value, range, digits, suffix, scale, &tips[tip_key]) {
                    changes.push((field, s.clone()));
                }
            }
        });
        if !plate {
            let k = kind.expect("a 1D medium");
            ui.horizontal(|ui| {
                ui.label("Ends:");
                let lefts: Vec<(End, &str)> = LEFT_ENDS
                    .iter()
                    .filter(|e| ends(k).contains(e))
                    .map(|e| (*e, e.name()))
                    .collect();
                if Self::combo(ui, "left end", "Left end", &mut s.left, &lefts, 80.0, &tips["ends"]) {
                    changes.push(("left", s.clone()));
                }
                ui.label("–");
                // the right end's box: the kind's ends, then a matched dashpot (a field of its own)
                let mut right: Option<End> = (!s.matched).then_some(s.right);
                let mut rights: Vec<(Option<End>, &str)> = LEFT_ENDS
                    .iter()
                    .filter(|e| ends(k).contains(e))
                    .map(|e| (Some(*e), e.name()))
                    .collect();
                if string_like && !two {
                    rights.push((None, "Matched"));
                }
                if Self::combo(ui, "right end", "Right end", &mut right, &rights, 80.0, &tips["ends"]) {
                    match right {
                        Some(e) => {
                            s.right = e;
                            s.matched = false;
                        }
                        None => {
                            s.right = End::Free;
                            s.matched = true;
                        }
                    }
                    changes.push(("right", s.clone()));
                }
            });
        }
        if s.medium == Medium::Beam {
            let r = ui.checkbox(&mut s.thick, "Thick (Timoshenko)");
            if rich::tip(r, &tips["thick"]).changed() {
                changes.push(("thick", s.clone()));
            }
        }
        rich::label(ui, &view::info(&self.state), true);

        ui.add_space(6.0);
        ui.strong("Mesh");
        egui::Grid::new("mesh").num_columns(2).show(ui, |ui| {
            let l = ui.label("Elements N:");
            let r = ui
                .add_enabled(!plate, egui::DragValue::new(&mut s.elements).range(2..=200).speed(0.2))
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Elements N"));
            if rich::tip(r, &tips["elements"]).changed() {
                changes.push(("elements", s.clone()));
            }
            ui.end_row();
            ui.label("Masses:");
            let items: Vec<(Masses, &str)> = MASSES
                .iter()
                .filter(|m| **m != Masses::Two || (string_like && !s.joint && !s.matched))
                .map(|m| (*m, m.name()))
                .collect();
            let r = ui.add_enabled_ui(!plate, |ui| {
                Self::combo(ui, "masses", "Masses", &mut s.masses, &items, 120.0, &tips["masses"])
            });
            if r.inner {
                changes.push(("masses", s.clone()));
            }
            ui.end_row();
            if two
                && Self::number(
                    ui,
                    "Heavy / light:",
                    &mut s.cell_ratio,
                    (1.1, 20.0),
                    2,
                    "",
                    1.0,
                    &tips["cell_ratio"],
                )
            {
                changes.push(("cell_ratio", s.clone()));
            }
        });
        if string_like && !two {
            let r = ui.checkbox(&mut s.joint, "A joint to a heavier stretch");
            if rich::tip(r, &tips["joint"]).changed() {
                changes.push(("joint", s.clone()));
            }
            if s.joint {
                egui::Grid::new("joint").num_columns(2).show(ui, |ui| {
                    if Self::number(
                        ui,
                        "Impedance ratio:",
                        &mut s.joint_ratio,
                        (0.1, 10.0),
                        2,
                        "",
                        1.0,
                        &tips["joint_ratio"],
                    ) {
                        changes.push(("joint_ratio", s.clone()));
                    }
                });
            }
        }
        rich::label(ui, &view::mesh_text(&self.state), true);

        ui.add_space(6.0);
        ui.strong("Drive");
        let free = s.left == End::Free && !plate;
        let shake = if plate {
            "Push the plate"
        } else if free {
            "Push the left end"
        } else {
            "Shake the left end"
        };
        let r = ui.checkbox(&mut s.shake, shake);
        if rich::tip(r, &tips["shake"]).changed() {
            changes.push(("shake", s.clone()));
        }
        egui::Grid::new("drive").num_columns(2).show(ui, |ui| {
            if Self::number(
                ui,
                "Frequency f:",
                &mut s.freq_hz,
                FREQ_BOUNDS,
                1,
                " Hz",
                1.0,
                &tips["freq"],
            ) {
                changes.push(("freq_hz", s.clone()));
            }
            if Self::number(
                ui,
                "Damping ζ:",
                &mut s.damping,
                (0.0, 50.0),
                2,
                " %",
                0.01,
                &tips["damping"],
            ) {
                changes.push(("damping", s.clone()));
            }
        });
        for (field, new) in changes {
            self.changed(field, new);
        }
        ui.separator();
        let runs = self.trial_box.ui(ui, TRIALS_TIP);
        for run in runs {
            if let Run::Trial(i) = run {
                let t = self.trials[i].clone();
                self.apply_trial(&t);
            }
        }
    }

    // ------------------------------------------------------------- the center

    pub fn clock(&self) -> String {
        match self.scrubbed() {
            Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(self.live.t, 4)),
            None => format!("t = {} s", number(self.live.t, 4)),
        }
    }

    /// Keep what's drawn now for the scrub.
    fn keep(&mut self) {
        self.history
            .keep(self.run_time, &self.live, view::pluck_at(&self.state));
    }

    /// The medium's instant scrubbed to, if it's before now and kept.
    pub fn scrubbed(&self) -> Option<f64> {
        let first = self.history.first()?;
        self.scrub.filter(|s| *s < self.live.t - 1e-9 && *s >= first - 1e-12)
    }

    /// The 1D bodies as drawn: now, or paused and scrubbed, as they were then.
    pub fn body_view(&self) -> BodyView {
        if let Some(s) = self.scrubbed()
            && let Some(view::Kept {
                drawn: view::Drawn::Body(bv),
                ..
            }) = self.history.at(s)
        {
            return bv.clone();
        }
        view::body_view(&self.live)
    }

    /// The plate as drawn: now, or paused and scrubbed, as it was then.
    pub fn plate_view(&self) -> view::PlateView {
        if let Some(s) = self.scrubbed()
            && let Some(view::Kept {
                drawn: view::Drawn::Plate(pv),
                ..
            }) = self.history.at(s)
        {
            return pv.clone();
        }
        view::plate_view(&self.live)
    }

    /// The probe's displacement against time, the scrub on it: paused, a press or a drag draws the bodies as they
    /// were then.
    fn strip(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32) {
        let sv = view::strip_view(&self.history, &self.live);
        let (x0, x1) = sv.span;
        let pts = |y: &[f64]| -> PlotPoints<'static> {
            PlotPoints::from(sv.t.iter().zip(y).map(|(a, b)| [*a, *b]).collect::<Vec<_>>())
        };
        let top = sv
            .continuum
            .iter()
            .chain(sv.mesh.iter().flatten())
            .fold(0.0f64, |m, x| m.max(x.abs()));
        let top = if top > 0.0 { 1.1 * top } else { 1e-3 };
        let continuum = pts(&sv.continuum);
        let mesh = sv.mesh.as_deref().map(pts);
        let (strong, faint, mode0) = (paint("strong"), paint("faint"), paint("mode.0"));
        let edits = sv.edits.clone();
        let scrub_at = self.scrub;
        let r = still(ui, "continuum strip", h, "Time (s)", &sv.label).show(ui, move |p| {
            p.set_plot_bounds(PlotBounds::from_min_max([x0, -top], [x1, top]));
            p.line(egui_plot::Line::new("", continuum).color(strong).width(1.5));
            if let Some(m) = mesh {
                p.line(egui_plot::Line::new("", m).color(mode0).width(1.5));
            }
            for e in &edits {
                p.vline(
                    egui_plot::VLine::new("change", *e)
                        .color(faint)
                        .style(LineStyle::Dashed { length: 5.0 }),
                );
            }
            if let Some(s) = scrub_at {
                p.vline(egui_plot::VLine::new("", s).color(strong).width(1.5));
            }
            (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
        });
        if let Some(s) = scrub_at {
            plots::scrub_diamond(ui, &r.transform, s, strong);
        }
        plots::named(&r.response, "The probe's displacement against time");
        rich::tip(
            r.response.clone(),
            "<p>The displacement at the dotted line (on a plate, the dot) over the last two seconds of the run: the \
             continuum's dark, the mesh's colored, a change dashed. Paused, press or drag across it to see the bodies \
             then.</p>",
        );
        let (pointer, pressed) = r.inner;
        if pressed
            && !self.running
            && let Some(at) = pointer
            && let Some(first) = self.history.first()
        {
            self.scrub = Some(at.x.clamp(first.max(x0), self.live.t));
        }
    }

    /// The readout under the bodies (`_readout`).
    pub fn readout(&self) -> String {
        let s = &self.state;
        if !s.shake {
            return "Drag a body to pluck it, or click to tap it; shake the left end to build the Dispersion plot."
                .into();
        }
        if s.plate() {
            return format!("Pushed at {} Hz.", number(s.freq_hz, 4));
        }
        let landed: Vec<String> = [Which::Continuum, Which::Mesh]
            .into_iter()
            .map(|w| {
                let (role, name) = if w == Which::Continuum {
                    ("strong", "Continuum")
                } else {
                    ("mode.0", "Mesh")
                };
                let state = if self.live.window(w).landed {
                    ": landed"
                } else {
                    ": settling"
                };
                format!("{}{state}", tint(role, name, true))
            })
            .collect();
        format!("Shaken at {} Hz. {}.", number(s.freq_hz, 4), landed.join(", "))
    }

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let strip_h = (ui.available_height() * 0.22).clamp(110.0, 170.0);
        let height = (ui.available_height() - 90.0 - strip_h).clamp(200.0, 560.0);
        if self.state.plate() {
            self.plate_ui(ui, height, paint);
        } else {
            self.body_ui(ui, height, paint);
        }
        self.strip(ui, strip_h, paint);
        ui.horizontal_wrapped(|ui| {
            ui.label("Speed:");
            let speed = egui::ComboBox::from_id_salt("speed")
                .selected_text(speed_text(SPEEDS[self.speed]))
                .show_ui(ui, |ui| {
                    for (i, s) in SPEEDS.iter().enumerate() {
                        ui.selectable_value(&mut self.speed, i, speed_text(*s));
                    }
                })
                .response
                .on_hover_text("The page's seconds per second.");
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Speed"));
            ui.label(self.clock());
        });
        rich::painted(ui, &self.readout(), false, paint);
    }

    /// Each end as it's held, at both rows, as segments (`_show_ends`).
    fn ends(bv: &BodyView, g: f64) -> Vec<[[f64; 2]; 2]> {
        let l = bv.length;
        let tick = 0.02 * l;
        let mut segs = Vec::new();
        let mut path = |pts: &[[f64; 2]]| {
            for w in pts.chunks(2) {
                if w.len() == 2 {
                    segs.push([w[0], w[1]]);
                }
            }
        };
        for (x, end, side) in [(0.0, bv.left, -1.0), (l, bv.right, 1.0)] {
            for (row, field) in [(ROW, &bv.u), (-ROW, &bv.w)] {
                let value = if side < 0.0 { field.first() } else { field.last() };
                let shift = value.map_or(0.0, |v| g * v);
                let (x0, y0) = if bv.axial { (x + shift, row) } else { (x, row + shift) };
                if side > 0.0 && bv.matched {
                    let t = tick;
                    path(&[
                        [x0, y0],
                        [x0 + 2.0 * t, y0],
                        [x0 + 2.0 * t, y0 - 0.15],
                        [x0 + 2.0 * t, y0 + 0.15],
                        [x0 + 1.5 * t, y0 - 0.2],
                        [x0 + 3.0 * t, y0 - 0.2],
                        [x0 + 1.5 * t, y0 + 0.2],
                        [x0 + 3.0 * t, y0 + 0.2],
                        [x0 + 3.0 * t, y0 - 0.2],
                        [x0 + 4.0 * t, y0 - 0.2],
                        [x0 + 3.0 * t, y0 + 0.2],
                        [x0 + 3.0 * t, y0 + 0.2],
                        [x0 + 4.0 * t, y0 - 0.3],
                        [x0 + 4.0 * t, y0 + 0.3],
                    ]);
                    continue;
                }
                match end {
                    End::Fixed | End::Clamped => {
                        path(&[[x0, y0 - 0.35], [x0, y0 + 0.35]]);
                        for k in 0..4 {
                            let yk = y0 - 0.35 + 0.233 * k as f64;
                            path(&[[x0, yk + 0.15], [x0 + side * tick, yk]]);
                        }
                    }
                    End::Pinned => path(&[
                        [x0, y0],
                        [x0 - tick, y0 - 0.25],
                        [x0 - tick, y0 - 0.25],
                        [x0 + tick, y0 - 0.25],
                        [x0 + tick, y0 - 0.25],
                        [x0, y0],
                    ]),
                    End::Free if !bv.axial => path(&[[x, row - 0.9], [x, row + 0.9]]),
                    End::Free => {}
                }
            }
        }
        segs
    }

    fn body_ui(&mut self, ui: &mut egui::Ui, height: f32, paint: &dyn Fn(&str) -> Color32) {
        let bv = self.body_view();
        let g = self.gain(&bv);
        let l = bv.length;
        let pad = 0.06 * l;
        let probe_x = 0.4 * l;
        let (strong, faint, muted, mode0, mode1, structure, force) = (
            paint("strong"),
            paint("faint"),
            paint("muted"),
            paint("mode.0"),
            paint("mode.1"),
            paint("structure"),
            paint("force"),
        );
        let pts = |x: &[f64], y: &[f64]| -> PlotPoints<'static> {
            PlotPoints::from(x.iter().zip(y).map(|(a, b)| [*a, *b]).collect::<Vec<_>>())
        };
        let ends = Self::ends(&bv, g);
        let pressed = ui.input(|i| i.pointer.press_origin());
        crate::shown::record("label", "Continuum");
        crate::shown::record("label", "Mesh");
        let bv2 = bv.clone();
        let response = still(ui, "continuum body", height, "Position x (m)", "")
            .with(|p| p.show_axes([true, false]).show_grid(false))
            .show(ui, move |pu| {
                let bv = bv2;
                pu.set_plot_bounds(PlotBounds::from_min_max([-pad, -2.1 * ROW], [l + pad, 2.1 * ROW]));
                // where the time strip follows
                pu.line(
                    egui_plot::Line::new("", PlotPoints::from(vec![[probe_x, -2.0 * ROW], [probe_x, 2.0 * ROW]]))
                        .color(faint)
                        .width(1.0)
                        .style(LineStyle::Dotted { spacing: 3.0 }),
                );
                for y in [ROW, -ROW] {
                    pu.line(
                        egui_plot::Line::new("", PlotPoints::from(vec![[0.0, y], [l, y]]))
                            .color(faint)
                            .width(1.0)
                            .style(LineStyle::Dashed { length: 5.0 }),
                    );
                }
                if let Some(j) = bv.joint {
                    pu.line(
                        egui_plot::Line::new("", PlotPoints::from(vec![[j, -2.0 * ROW], [j, 2.0 * ROW]]))
                            .color(muted)
                            .width(1.0)
                            .style(LineStyle::Dotted { spacing: 3.0 }),
                    );
                }
                let light: Vec<bool> = bv.heavy.iter().map(|h| !h).collect();
                let pick = |x: &[f64], keep: &[bool]| -> Vec<f64> {
                    x.iter().zip(keep).filter(|(_, k)| **k).map(|(v, _)| *v).collect()
                };
                if bv.axial {
                    let (_, now) = view::sections(&bv, g);
                    let half = 0.35 * ROW;
                    pu.line(
                        egui_plot::Line::new("", PlotPoints::from(vec![[0.0, ROW - half], [l, ROW - half]]))
                            .color(strong)
                            .width(2.5),
                    );
                    pu.line(
                        egui_plot::Line::new("", PlotPoints::from(vec![[0.0, ROW + half], [l, ROW + half]]))
                            .color(strong)
                            .width(1.5),
                    );
                    for x in now {
                        pu.line(
                            egui_plot::Line::new("", PlotPoints::from(vec![[x, ROW - half], [x, ROW + half]]))
                                .color(strong)
                                .width(1.5),
                        );
                    }
                    let mx: Vec<f64> = bv.nodes.iter().zip(&bv.w).map(|(n, w)| n + g * w).collect();
                    let row = vec![-ROW; mx.len()];
                    pu.line(egui_plot::Line::new("", pts(&mx, &row)).color(mode0).width(1.5));
                    for (keep, fill, r) in [(&light, mode0, 4.5), (&bv.heavy, mode1, 6.5)] {
                        let xs = pick(&mx, keep);
                        let ys = vec![-ROW; xs.len()];
                        pu.points(
                            egui_plot::Points::new("", pts(&xs, &ys))
                                .radius(r)
                                .filled(true)
                                .color(fill),
                        );
                        pu.points(
                            egui_plot::Points::new("", pts(&xs, &ys))
                                .radius(r)
                                .filled(false)
                                .color(structure),
                        );
                    }
                } else {
                    let y: Vec<f64> = bv.u.iter().map(|u| ROW + g * u).collect();
                    match bv.joint {
                        Some(j) => {
                            let near: Vec<bool> = bv.x.iter().map(|x| *x <= j + 1e-12).collect();
                            let far: Vec<bool> = near.iter().map(|n| !n).collect();
                            pu.line(
                                egui_plot::Line::new("", pts(&pick(&bv.x, &near), &pick(&y, &near)))
                                    .color(strong)
                                    .width(2.5),
                            );
                            pu.line(
                                egui_plot::Line::new("", pts(&pick(&bv.x, &far), &pick(&y, &far)))
                                    .color(strong)
                                    .width(5.0),
                            );
                        }
                        None => pu.line(egui_plot::Line::new("", pts(&bv.x, &y)).color(strong).width(2.5)),
                    }
                    let curve: Vec<f64> = bv.curve.iter().map(|c| -ROW + g * c).collect();
                    pu.line(
                        egui_plot::Line::new("", pts(&bv.curve_x, &curve))
                            .color(mode0)
                            .width(1.5),
                    );
                    let w: Vec<f64> = bv.w.iter().map(|w| -ROW + g * w).collect();
                    for (keep, fill, r) in [(&light, mode0, 3.5), (&bv.heavy, mode1, 5.5)] {
                        let xs = pick(&bv.nodes, keep);
                        let ys = pick(&w, keep);
                        pu.points(
                            egui_plot::Points::new("", pts(&xs, &ys))
                                .radius(r)
                                .filled(true)
                                .color(fill),
                        );
                        pu.points(
                            egui_plot::Points::new("", pts(&xs, &ys))
                                .radius(r)
                                .filled(false)
                                .color(structure),
                        );
                    }
                }
                for seg in &ends {
                    pu.line(
                        egui_plot::Line::new("", PlotPoints::from(vec![seg[0], seg[1]]))
                            .color(muted)
                            .width(1.5),
                    );
                }
                let mut grips = vec![[l, 0.0]];
                if let Some(j) = bv.joint {
                    grips.push([j, 0.0]);
                }
                pu.points(
                    egui_plot::Points::new("", PlotPoints::from(grips))
                        .radius(6.5)
                        .filled(false)
                        .color(force),
                );
                if let Some(h) = bv.held {
                    let y = if bv.axial {
                        ROW
                    } else {
                        ROW + g * vib_models::periodic::interp(h, &bv.x, &bv.u)
                    };
                    pu.points(
                        egui_plot::Points::new("", PlotPoints::from(vec![[h, y]]))
                            .radius(6.0)
                            .shape(MarkerShape::Down)
                            .filled(true)
                            .color(force),
                    );
                }
                pu.text(
                    Text::new("", PlotPoint::new(0.0, 2.0 * ROW), "Continuum")
                        .color(muted)
                        .anchor(Align2::LEFT_TOP),
                );
                pu.text(
                    Text::new("", PlotPoint::new(0.0, -0.05 * ROW), "Mesh")
                        .color(muted)
                        .anchor(Align2::LEFT_TOP),
                );
                let r = pu.response();
                let origin = r
                    .drag_started()
                    .then(|| pressed.map(|p| pu.plot_from_screen(p)))
                    .flatten();
                let now = pu.pointer_coordinate();
                let clicked = r.clicked().then(|| pressed.map(|p| pu.plot_from_screen(p))).flatten();
                (origin, now, r.dragged(), r.drag_stopped(), clicked)
            });
        rich::tip(response.response.clone(), &self.tip("body"));
        plots::named(&response.response, BODY_NAME);
        let (origin, now, dragged, stopped, clicked) = response.inner;
        if let Some(o) = origin {
            match Self::grab_at(&bv, o) {
                Some(Took::Grip(name)) => {
                    self.grip_length = bv.length;
                    self.grip_taken(name);
                    self.press = Some(Press {
                        took: Took::Grip(name),
                        at: o,
                        pulling: false,
                    });
                }
                Some(Took::Point(at)) => {
                    self.grab(at);
                    if let Some(p) = self.press.as_mut() {
                        p.at = o;
                    }
                }
                None => {}
            }
        }
        if let (Some(press), Some(p)) = (self.press, now)
            && (dragged || origin.is_some())
        {
            match press.took {
                Took::Grip("length") => {
                    let ratio = p.x.max(0.05 * self.grip_length) / self.grip_length;
                    self.grip("length", ratio);
                }
                Took::Grip(_) => self.grip("joint", (p.x / bv.length).clamp(0.05, 0.95)),
                Took::Point(_) => {
                    let value = self.row_value(&bv, press.at, p);
                    self.pull(value);
                }
            }
        }
        if stopped && let Some(press) = self.press {
            match press.took {
                Took::Point(_) => self.let_go(),
                Took::Grip(_) => self.press = None,
            }
        }
        if let Some(c) = clicked
            && let Some(Took::Point(at)) = Self::grab_at(&bv, c)
        {
            self.tap(at);
        }
    }

    fn plate_ui(&mut self, ui: &mut egui::Ui, height: f32, paint: &dyn Fn(&str) -> Color32) {
        let pv = self.plate_view();
        let size = if self.press.is_some_and(|p| p.pulling) {
            self.plate_scale.size
        } else {
            self.plate_scale.size.max(1e-300)
        };
        let pad = 0.05 * pv.a.max(pv.b);
        let (lo_x, hi_x) = if pv.circular { (-pv.a, pv.a) } else { (0.0, pv.a) };
        let (lo_y, hi_y) = if pv.circular { (-pv.a, pv.a) } else { (0.0, pv.b) };
        let pressed = ui.input(|i| i.pointer.press_origin());
        let response = still(ui, "plate", height, "x (m)", "y (m)")
            .with(|p| p.data_aspect(1.0).show_grid(false))
            .show(ui, move |pu| {
                pu.set_plot_bounds(PlotBounds::from_min_max(
                    [lo_x - pad, lo_y - pad],
                    [hi_x + pad, hi_y + pad],
                ));
                let r = pu.response();
                let origin = r
                    .drag_started()
                    .then(|| pressed.map(|p| pu.plot_from_screen(p)))
                    .flatten();
                let now = pu.pointer_coordinate();
                let clicked = r.clicked().then(|| pressed.map(|p| pu.plot_from_screen(p))).flatten();
                (origin, now, r.dragged(), r.drag_stopped(), clicked)
            });
        let painter = ui.painter_at(*response.transform.frame());
        Self::paint_plate(&painter, &response.transform, &pv, size, paint);
        if let At::Point(x, y) = view::pluck_at(&self.state) {
            // where the time strip follows
            let at = response.transform.position_from_point(&PlotPoint::new(x, y));
            painter.circle_stroke(at, 4.0, egui::Stroke::new(1.5, paint("strong")));
        }
        rich::tip(response.response.clone(), &self.tip("plate"));
        plots::named(&response.response, PLATE_NAME);
        let inside = |p: PlotPoint| -> bool {
            if pv.circular {
                p.x.hypot(p.y) < pv.a
            } else {
                0.0 < p.x && p.x < pv.a && 0.0 < p.y && p.y < pv.b
            }
        };
        let (origin, now, dragged, stopped, clicked) = response.inner;
        if let Some(o) = origin
            && inside(o)
        {
            self.grab(At::Point(o.x, o.y));
            if let Some(p) = self.press.as_mut() {
                p.at = o;
            }
        }
        if let (Some(press), Some(p)) = (self.press, now)
            && (dragged || origin.is_some())
        {
            let span = pv.a.max(pv.b);
            self.pull((p.y - press.at.y) / span * 4.0 * self.plate_scale.size);
        }
        if stopped && self.press.is_some() {
            self.let_go();
        }
        if let Some(c) = clicked
            && inside(c)
        {
            self.tap(At::Point(c.x, c.y));
        }
    }

    /// The plate's deflection in color, its nodal lines, its outline, the drive's point and the hand.
    fn paint_plate(
        painter: &egui::Painter,
        transform: &PlotTransform,
        pv: &PlateView,
        size: f64,
        paint: &dyn Fn(&str) -> Color32,
    ) {
        let (nx, ny) = (pv.x.len(), pv.y.len());
        let (dx, dy) = (pv.x[1] - pv.x[0], pv.y[1] - pv.y[0]);
        let at = |x: f64, y: f64| -> Pos2 { transform.position_from_point(&PlotPoint::new(x, y)) };
        let (neg, mid, pos) = (paint("mode.1"), paint("background"), paint("mode.0"));
        let lerp = |a: Color32, b: Color32, t: f32| -> Color32 {
            let m = |p: u8, q: u8| (p as f32 + (q as f32 - p as f32) * t).round() as u8;
            Color32::from_rgb(m(a.r(), b.r()), m(a.g(), b.g()), m(a.b(), b.b()))
        };
        let u = |i: usize, j: usize| -> f64 {
            let v = pv.u[i * nx + j];
            if v.is_nan() { 0.0 } else { v }
        };
        for i in 0..ny {
            for j in 0..nx {
                let t = ((u(i, j) / size).clamp(-1.0, 1.0) * 0.5 + 0.5) as f32;
                let c = if t < 0.5 {
                    lerp(neg, mid, t * 2.0)
                } else {
                    lerp(mid, pos, t * 2.0 - 1.0)
                };
                let (x, y) = (pv.x[j], pv.y[i]);
                let rect = egui::Rect::from_two_pos(at(x - dx / 2.0, y - dy / 2.0), at(x + dx / 2.0, y + dy / 2.0));
                painter.rect_filled(rect.expand(0.5), 0.0, c);
            }
        }
        // the nodal lines: u = 0 by marching squares over the grid's cells
        let stroke = Stroke::new(2.0, paint("strong"));
        let cross = |a: (f64, f64, f64), b: (f64, f64, f64)| -> (f64, f64) {
            let t = a.2 / (a.2 - b.2);
            (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
        };
        for i in 0..ny - 1 {
            for j in 0..nx - 1 {
                let c = [
                    (pv.x[j], pv.y[i], u(i, j)),
                    (pv.x[j + 1], pv.y[i], u(i, j + 1)),
                    (pv.x[j + 1], pv.y[i + 1], u(i + 1, j + 1)),
                    (pv.x[j], pv.y[i + 1], u(i + 1, j)),
                ];
                let mut hits = Vec::new();
                for k in 0..4 {
                    let (a, b) = (c[k], c[(k + 1) % 4]);
                    if (a.2 > 0.0) != (b.2 > 0.0) {
                        hits.push(cross(a, b));
                    }
                }
                for pair in hits.chunks(2) {
                    if pair.len() == 2 {
                        painter.line_segment([at(pair[0].0, pair[0].1), at(pair[1].0, pair[1].1)], stroke);
                    }
                }
            }
        }
        let outline: Vec<Pos2> = if pv.circular {
            (0..=120)
                .map(|k| {
                    let t = std::f64::consts::TAU * k as f64 / 120.0;
                    at(pv.a * t.cos(), pv.a * t.sin())
                })
                .collect()
        } else {
            vec![at(0.0, 0.0), at(pv.a, 0.0), at(pv.a, pv.b), at(0.0, pv.b), at(0.0, 0.0)]
        };
        painter.add(egui::Shape::line(outline, Stroke::new(1.5, paint("muted"))));
        let force = paint("force");
        if let Some((x, y)) = pv.drive {
            let p = at(x, y);
            let s = Stroke::new(2.5, force);
            painter.line_segment([p - egui::vec2(8.0, 0.0), p + egui::vec2(8.0, 0.0)], s);
            painter.line_segment([p - egui::vec2(0.0, 8.0), p + egui::vec2(0.0, 8.0)], s);
        }
        if let Some((x, y)) = pv.held {
            painter.circle_filled(at(x, y), 5.0, force);
        }
    }

    // ------------------------------------------------------------- the right: the tabs

    fn tabs(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.horizontal_wrapped(|ui| {
            for (i, name) in TABS.iter().enumerate() {
                ui.selectable_value(&mut self.state.tab, i, *name);
            }
        });
        ui.separator();
        match self.state.tab {
            TAB_DISPERSION => self.dispersion(ui, paint),
            TAB_ERRORS => self.errors(ui, paint),
            TAB_DENSITY => self.density(ui, paint),
            _ => {
                rich::label(
                    ui,
                    "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run bar, or F1.</p>",
                    false,
                );
            }
        }
    }

    fn view_line(c: &ViewCurve, color: Color32, width: f32, logs: (bool, bool)) -> egui_plot::Line<'static> {
        let pts: Vec<[f64; 2]> =
            c.x.iter()
                .zip(&c.y)
                .filter(|(x, y)| (!logs.0 || **x > 0.0) && (!logs.1 || **y > 0.0))
                .map(|(x, y)| [if logs.0 { x.log10() } else { *x }, if logs.1 { y.log10() } else { *y }])
                .collect();
        let name = if c.dashed { String::new() } else { c.name.clone() };
        // no band: egui_plot draws a line whose x never falls as a band, which fills a staircase's steps
        let line = egui_plot::Line::new(name, PlotPoints::from(pts))
            .color(color)
            .width(width)
            .allow_band(false);
        if c.dashed {
            line.style(LineStyle::Dashed { length: 6.0 })
        } else {
            line
        }
    }

    fn dispersion(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.horizontal_wrapped(|ui| {
            let clear = ui.button("Clear points");
            if rich::tip(clear, &self.tip("clear")).clicked() {
                self.clear_points();
            }
            let theory = ui.checkbox(&mut self.state.theory, "Show the theory");
            rich::tip(theory, &self.tip("theory"));
        });
        let v = view::dispersion_view(&self.state, &self.live, self.state.theory);
        let curves: Vec<(egui_plot::Line<'static>, bool)> = v
            .curves
            .iter()
            .map(|c| (Self::view_line(c, paint(c.role), 2.0, (false, false)), c.dashed))
            .collect();
        let marks: Vec<(Vec<[f64; 2]>, Color32, bool)> = v
            .points
            .iter()
            .map(|m| {
                (
                    m.x.iter().zip(&m.y).map(|(x, y)| [*x, *y]).collect(),
                    paint(m.role),
                    !m.hollow,
                )
            })
            .collect();
        let (faint, force) = (paint("faint"), paint("force"));
        let (x_range, y_range, cut, freq) = (v.x_range, v.y_range, v.cut_off, v.freq_hz);
        let h = (ui.available_height() - 60.0).max(220.0);
        let response = still(ui, "dispersion", h, "Wavenumber κ (rad/m)", "Frequency (Hz)")
            .legend_top_left()
            .show(ui, move |p| {
                p.set_plot_bounds_x(x_range.0..=x_range.1);
                p.set_plot_bounds_y(y_range.0..=y_range.1);
                if let Some(c) = cut {
                    p.vline(
                        VLine::new("", c)
                            .color(faint)
                            .width(1.0)
                            .style(LineStyle::Dotted { spacing: 3.0 }),
                    );
                }
                for (line, _) in curves {
                    p.line(line);
                }
                for (pts, c, filled) in marks {
                    p.points(
                        egui_plot::Points::new("", PlotPoints::from(pts.clone()))
                            .radius(4.5)
                            .filled(filled)
                            .color(c)
                            .shape(MarkerShape::Circle),
                    );
                    if !filled {
                        p.points(
                            egui_plot::Points::new("", PlotPoints::from(pts))
                                .radius(4.5)
                                .filled(false)
                                .color(c),
                        );
                    }
                }
                p.hline(HLine::new("", freq).color(force).width(2.0));
                let r = p.response();
                let line_y = p.screen_from_plot(PlotPoint::new(x_range.0, freq)).y;
                let near = r
                    .interact_pointer_pos()
                    .is_some_and(|at| (at.y - line_y).abs() <= LINE_REACH_PX);
                let end = p.screen_from_plot(PlotPoint::new(x_range.0 + 0.985 * (x_range.1 - x_range.0), freq));
                (
                    p.pointer_coordinate(),
                    r.drag_started(),
                    r.dragged(),
                    r.drag_stopped(),
                    near,
                    end,
                )
            });
        let (pointer, started, dragged, stopped, near, end) = response.inner;
        if (y_range.0..=y_range.1).contains(&freq) {
            ui.painter().text(
                end,
                Align2::CENTER_CENTER,
                "▲▼",
                egui::FontId::proportional(10.0),
                force,
            );
        }
        let tip = if near || self.dragging_freq {
            self.tip("freq_line")
        } else {
            self.tip("dispersion")
        };
        rich::tip(response.response.clone(), &tip);
        plots::named(&response.response, "Dispersion: frequency against wavenumber");
        if started && near {
            self.dragging_freq = true;
        }
        if self.dragging_freq
            && dragged
            && let Some(at) = pointer
        {
            self.drag_freq(at.y);
        }
        if stopped {
            self.dragging_freq = false;
        }
        rich::label(ui, &v.note, true);
    }

    fn errors(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let v = view::error_view(&self.state);
        let h = ((ui.available_height() - 70.0) / 2.0).max(150.0);
        let muted = paint("muted");
        let lines: Vec<(egui_plot::Line<'static>, Vec<[f64; 2]>, Color32)> = v
            .curves
            .iter()
            .map(|c| {
                let col = paint(c.role);
                (
                    Self::view_line(c, col, 1.5, (false, false)),
                    c.x.iter().zip(&c.y).map(|(x, y)| [*x, *y]).collect(),
                    col,
                )
            })
            .collect();
        let has_curves = !v.curves.is_empty();
        let (chosen, modes) = (v.chosen as f64, v.modes as f64);
        let response = still(ui, "mesh error", h, "Mode", "Frequency error (%)")
            .legend_top_left()
            .show(ui, move |p| {
                if has_curves {
                    p.set_plot_bounds_x(0.5..=modes + 0.5);
                    p.vline(
                        VLine::new("", chosen)
                            .color(muted)
                            .width(1.0)
                            .style(LineStyle::Dotted { spacing: 3.0 }),
                    );
                }
                for (line, pts, col) in lines {
                    p.line(line);
                    p.points(
                        egui_plot::Points::new("", PlotPoints::from(pts))
                            .radius(2.5)
                            .filled(true)
                            .color(col),
                    );
                }
                let r = p.response();
                r.clicked().then(|| p.pointer_coordinate()).flatten()
            });
        rich::tip(response.response.clone(), &self.tip("errors"));
        plots::named(&response.response, "Each mode's frequency error, each mass scheme's");
        if let Some(at) = response.inner {
            let mode = at.x.round();
            if mode >= 1.0 {
                self.state.mode = mode as usize;
            }
        }
        let conv: Vec<(egui_plot::Line<'static>, Vec<[f64; 2]>, Color32)> = v
            .convergence
            .iter()
            .map(|c| {
                let col = paint(c.role);
                (
                    Self::view_line(c, col, 1.5, (true, true)),
                    c.x.iter()
                        .zip(&c.y)
                        .filter(|(x, y)| **x > 0.0 && **y > 0.0)
                        .map(|(x, y)| [x.log10(), y.log10()])
                        .collect(),
                    col,
                )
            })
            .collect();
        let has_conv = !v.convergence.is_empty();
        let elements = (v.elements.max(1) as f64).log10();
        let response = still(ui, "convergence", h, "Elements N", "|Frequency error|")
            .logs(true, true)
            .show(ui, move |p| {
                if has_conv {
                    p.vline(
                        VLine::new("", elements)
                            .color(muted)
                            .width(1.0)
                            .style(LineStyle::Dotted { spacing: 3.0 }),
                    );
                }
                for (line, pts, col) in conv {
                    p.line(line);
                    p.points(
                        egui_plot::Points::new("", PlotPoints::from(pts))
                            .radius(2.5)
                            .filled(true)
                            .color(col),
                    );
                }
            });
        rich::tip(response.response.clone(), &self.tip("errors"));
        plots::named(
            &response.response,
            "The chosen mode's error against the number of elements",
        );
        rich::label(ui, &v.note, true);
    }

    fn density(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let v = view::density_view(&self.state);
        let h = (ui.available_height() - 60.0).max(220.0);
        let cont = Self::view_line(&v.continuum, paint(v.continuum.role), 2.0, (false, false));
        let mesh = v
            .mesh
            .as_ref()
            .map(|m| Self::view_line(m, paint(m.role), 2.0, (false, false)));
        let mut asym_curve = v.asymptote.clone();
        asym_curve.dashed = false; // named in the legend, drawn dashed below
        let asym = Self::view_line(&asym_curve, paint(v.asymptote.role), 1.5, (false, false))
            .style(LineStyle::Dashed { length: 6.0 });
        let top_y = v
            .continuum
            .y
            .iter()
            .chain(&v.asymptote.y)
            .fold(if v.continuum.y.is_empty() { 1.0f64 } else { 0.0 }, |a, b| a.max(*b));
        let top = v.top;
        let response = still(ui, "density", h, "Frequency f (Hz)", "Modes below f")
            .legend_top_left()
            .show(ui, move |p| {
                p.set_plot_bounds_x(0.0..=top);
                p.set_plot_bounds_y(0.0..=1.05 * top_y);
                // in the legend's order, as the Python's lists them
                p.line(cont);
                if let Some(m) = mesh {
                    p.line(m);
                }
                p.line(asym);
            });
        rich::tip(response.response.clone(), &self.tip("modes"));
        plots::named(&response.response, "The modes below each frequency");
        rich::label(ui, &v.note, true);
    }
}

impl Default for ContinuumPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for ContinuumPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
        self.scrub = (!on && self.history.kept.len() > 1).then_some(self.live.t);
    }

    fn reset(&mut self) {
        self.reset_run();
    }

    fn started(&self) -> bool {
        self.live.t > 0.0
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn defaults(&mut self) {
        let tab = self.state.tab;
        self.apply_trial(&ContinuumState {
            tab,
            ..ContinuumState::default()
        });
        self.running = false;
        self.trial_box.unpick();
    }

    fn can_pluck(&self) -> bool {
        true
    }

    /// Held at 0.4 of the length (of each side, on a plate), off the middle so more than one mode rings, by the pluck the drawing starts at.
    fn pluck_hold(&mut self) {
        let at = view::pluck_at(&self.state);
        let size = view::start_size(&self.state);
        self.grab(at);
        self.pull(size);
    }

    fn pluck_release(&mut self) {
        self.let_go();
    }

    fn scrub(&self) -> Option<f64> {
        self.scrub
    }

    fn trial_box(&mut self) -> Option<&mut crate::trials::TrialBox> {
        Some(&mut self.trial_box)
    }

    fn trial_names(&self) -> Vec<String> {
        self.trial_box.names.clone()
    }

    fn load_trial(&mut self, i: usize) {
        let t = self.trials[i].clone();
        self.apply_trial(&t);
        self.trial_box.show_note(i);
    }

    fn step_trial(&mut self, by: i32) {
        if let Some(Run::Trial(i)) = self.trial_box.step(by) {
            let t = self.trials[i].clone();
            self.apply_trial(&t);
        }
    }

    fn tab_names(&self) -> Vec<String> {
        TABS.iter().map(|t| t.to_string()).collect()
    }

    fn set_tab(&mut self, i: usize) {
        self.state.tab = i.min(TABS.len() - 1);
    }

    fn practice_state(&self) -> Option<&dyn std::any::Any> {
        Some(&self.state)
    }

    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<ContinuumState>()
            .expect("Continuous systems' setup is its state");
        self.apply_trial(t);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.run_time, SPEEDS[self.speed]))
    }

    fn set_speed(&mut self, speed: f64) -> bool {
        let Some(i) = crate::timing::speed_index(&SPEEDS, speed) else {
            return false;
        };
        self.speed = i;
        true
    }

    fn frame(&mut self, dt: f64) {
        if !self.running {
            return;
        }
        let pace = pace(&self.live.setup);
        let wanted = dt * SPEEDS[self.speed] * pace;
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.live.t);
        crate::timing::stepping(|| self.live.advance(duration));
        let ran = self.live.t - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
            self.run_time += ran / pace;
            self.keep();
        }
        self.after_step();
        self.refit();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = Self::paint(theme);
        present::left("continuum controls")
            .resizable(true)
            .default_size(300.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("continuum tabs")
            .resizable(true)
            .default_size(440.0)
            .size_range(320.0..=640.0)
            .show(ui, |ui| {
                // scrolled, so a long caption under a plot can be read (#950 A11)
                egui::ScrollArea::vertical()
                    .id_salt("tabs scroll")
                    .auto_shrink(false)
                    .show(ui, |ui| self.tabs(ui, &paint));
            });
        egui::CentralPanel::default().show(ui, |ui| self.center(ui, &paint));
    }
}

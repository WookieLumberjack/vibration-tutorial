//! Fluid–structure, ported (#689 item 14, port step 3) from `gui/fluid_structure.py`: Duffing's mass on a spring, put
//! in water. A cylinder rings on its spring in water or air, open or in a pipe, carrying the fluid's added mass; or a
//! tank's water sloshes, held still or on a structure it damps. All of it runs live and is changed as it runs.
//!
//! The body is stepped as it runs (`vib_models::live_fluid::LiveFluid`, golden-checked against the Python), not
//! worked out in advance. Left: what runs (the switch), then its boxes: the cylinder's density, spring, damper, fluid
//! and pipe; the tank's length, depth and screens; the structure's mass and frequency, and its drive; then the Things
//! to try (`native/data/fluid_page.json`, the Python's). Center: the body (`fluid_drawn::FluidView`: pluck the
//! cylinder or the structure, tap the water, drag the grips to change it as it runs, the momentum kept), the forces
//! on it beside it, the run's speed and clock, its displacement (or the surface's at the far wall; the change
//! marked; paused, scrubbed) and the readout. Right: the points the reader lands, by tab: Added mass (each pluck's
//! C_a and its frequency's fall), Sloshing (each tap's slosh frequency against the depth), Damper (the structure's
//! swing at each held frequency), with the theory on request; and Theory, which points to the notes.
//!
//! What each panel shows is `vib_models::fluid_views`'; what lands, and when, is `fluid_trials::Lander`'s (the
//! Python's `_measure`); this binds the controls to the state (`FluidState`) and draws.
//!
//! Working on it: `tests/fluid_page.rs` (every control named, a pluck landing its added mass, a tap its slosh, a
//! dwell its swing, the grips, the predictions after play, Defaults, a practice setup).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{LineStyle, PlotBounds, VLine};
use serde_json::Value;
use vib_models::added_mass::{AIR, WATER};
use vib_models::fluid_trials::{
    BODIES, BODY_NAMES, CA_SPAN, DAMPER_Y, FLUID_NAMES, FluidState, Lander, MODE_NAMES, MODES, RATIO_SPAN, TAB_ADDED,
    TAB_DAMPER, TAB_SLOSH, TONNE, body_tab,
};
use vib_models::fluid_views::{self as view, LEGEND};
use vib_models::free_body::ArrowScale;
use vib_models::live_fluid::{self as lf, CAPACITY, Hold, Kind, LiveFluid, Mode};
use vib_models::plot::Curve;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, fmt, number};

use crate::data::ThemeData;
use crate::drawn::free_body;
use crate::fluid_drawn::{FluidDid, FluidPaint, FluidView};
use crate::look::color;
use crate::page::Page;
use crate::plots::{self, dashed, dots, line, still};
use crate::present;
use crate::rich;
use crate::trials::{Ask, Run, TrialBox};

pub const TABS: [&str; 4] = ["Added mass", "Sloshing", "Damper", "Theory"];
pub const DATA: &str = include_str!("../../data/fluid_page.json");
pub const SPEEDS: [f64; 8] = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0];
pub const STRIP_SECONDS: f64 = 20.0; // the strip's window
const PEAK_SECONDS: f64 = 4.0; // the drawing's magnification follows the swing this recent
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const STEP: f64 = 0.05; // s: a test's step's slice (the Python's LivePage.STEP)
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const READOUT_PX: f32 = 40.0; // the readout under the plot: room for two lines
const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the notes. Once you've handled \
the body, some ask you to predict what you'll see first.</p>";
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
bar, or F1.</p>";
const CLEAR_TIP: &str = "<p>Forget the landed points, on every tab.</p>";
pub const FLUIDS: [f64; 2] = [WATER, AIR];

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

/// A trial from the exported JSON (`core/plain.py`'s form of `FluidTrial`): a field it leaves out, the default's.
pub fn trial(v: &Value) -> FluidState {
    let d = FluidState::default();
    let f = |k: &str, dv: f64| v[k].as_f64().unwrap_or(dv);
    FluidState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        body: v["body"].as_str().and_then(Kind::from_text).unwrap_or(d.body),
        density: f("density", d.density),
        stiffness: f("stiffness", d.stiffness),
        damping: f("damping", d.damping),
        fluid: f("fluid", d.fluid),
        walled: v["walled"].as_bool().unwrap_or(d.walled),
        ratio: f("ratio", d.ratio),
        length: f("length", d.length),
        depth: f("depth", d.depth),
        screens: f("screens", d.screens),
        structure_mass: f("structure_mass", d.structure_mass),
        structure_hz: f("structure_hz", d.structure_hz),
        mode: v["mode"].as_str().and_then(Mode::from_text).unwrap_or(d.mode),
        freq_hz: f("freq_hz", d.freq_hz),
        pluck_mm: f("pluck_mm", d.pluck_mm),
        tap_mm: f("tap_mm", d.tap_mm),
        theory: v["theory"].as_bool().unwrap_or(d.theory),
        tab: v["tab"].as_u64().map_or(d.tab, |x| x as usize),
    }
}

/// What a control changed this frame (`_on_field`'s groups).
#[derive(Clone, Copy, PartialEq)]
enum Changed {
    Body,
    Params,
    Excitation,
}

pub struct FluidPage {
    pub live: LiveFluid,
    pub state: FluidState, // the controls' values: what Defaults and a practice spec read
    pub trials: Vec<FluidState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub body: FluidView,
    pub speed: usize,
    pub lander: Lander,
    arrows: ArrowScale,
    labels: Vec<String>, // the free-body diagram's sizes as last written
    labels_at: f64,
    handled_at: Option<f64>,
    grip_start: f64,
    budget: Budget,
    pub scrub: Option<f64>,
}

impl FluidPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/fluid_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<FluidState> = list.iter().map(trial).collect();
        let asks = list.iter().map(|t| Ask::from_json(&t["predict"])).collect();
        let trial_box = TrialBox::new(
            trials.iter().map(|t| t.name.clone()).collect(),
            trials.iter().map(|t| t.note.clone()).collect(),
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
        let state = FluidState::default();
        let mut page = Self {
            live: LiveFluid::new(state.params(), state.excitation(), CAPACITY),
            state,
            trials,
            trial_box,
            tips,
            running: false,
            body: FluidView::default(),
            speed: 2,
            lander: Lander::default(),
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            handled_at: None,
            grip_start: 0.0,
            budget: Budget::default(),
            scrub: None,
        };
        page.push_params();
        page.push_excitation();
        page.body.fit(0.0, 0.0, false); // the Python's first draw, as it builds the page: a pluck's scale then from it
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    // ------------------------------------------------------------- the state

    /// A setup: the body as it says, from rest, then started its way: a pluck, a tap, or the drive (`apply_trial`).
    pub fn apply_trial(&mut self, t: &FluidState) {
        self.state = FluidState {
            name: String::new(),
            note: String::new(),
            pluck_mm: 0.0, // how it starts is the trial's, not a control's
            tap_mm: 0.0,
            ..t.clone()
        };
        self.push_params();
        self.push_excitation();
        self.reset_run();
        self.handled_at = None;
        if t.pluck_mm != 0.0 {
            let x = 1e-3 * t.pluck_mm;
            self.body.start_pull(Hold::Body, x);
            self.live.hold(Hold::Body, x);
            self.live.let_go();
        } else if t.tap_mm != 0.0 {
            let eta = 1e-3 * t.tap_mm;
            self.body.start_pull(Hold::Surface, eta);
            self.live.hold(Hold::Surface, eta);
            self.live.let_go();
        }
        if t.pluck_mm != 0.0 || t.tap_mm != 0.0 || (t.body == Kind::TankOn && t.mode == Mode::Drive) {
            self.running = true;
        }
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t);
        }
    }

    /// The live body to the boxes: a live change (the motion kept); another body starts at rest (`_push_params`).
    fn push_params(&mut self) {
        let p = self.state.params();
        self.live.set_params(p);
        self.body.set_body(p);
    }

    fn push_excitation(&mut self) {
        self.live.set_excitation(self.state.excitation());
    }

    /// What a control's change does (`_on_field`).
    fn changed(&mut self, what: Changed) {
        self.handled();
        match what {
            Changed::Body => {
                self.state.tab = body_tab(self.state.body);
                self.push_params();
                self.push_excitation();
                self.reset_run();
            }
            Changed::Params => self.push_params(),
            Changed::Excitation => self.push_excitation(),
        }
    }

    /// A box's change, as the reader's: `field` set to `value` (tests and the parity check).
    pub fn set_field(&mut self, field: &str, value: f64) {
        let s = &mut self.state;
        let what = match field {
            "density" => {
                s.density = value;
                Changed::Params
            }
            "stiffness" => {
                s.stiffness = value;
                Changed::Params
            }
            "damping" => {
                s.damping = value;
                Changed::Params
            }
            "ratio" => {
                s.ratio = value;
                Changed::Params
            }
            "length" => {
                s.length = value;
                Changed::Params
            }
            "depth" => {
                s.depth = value;
                Changed::Params
            }
            "screens" => {
                s.screens = value;
                Changed::Params
            }
            "structure_mass" => {
                s.structure_mass = value;
                Changed::Params
            }
            "structure_hz" => {
                s.structure_hz = value;
                Changed::Params
            }
            "freq_hz" => {
                s.freq_hz = value;
                Changed::Excitation
            }
            _ => panic!("no field {field}"),
        };
        self.changed(what);
    }

    /// The body picked, as the reader's.
    pub fn set_body(&mut self, body: Kind) {
        self.state.body = body;
        self.changed(Changed::Body);
    }

    pub fn set_fluid(&mut self, fluid: f64) {
        self.state.fluid = fluid;
        self.changed(Changed::Params);
    }

    pub fn set_walled(&mut self, walled: bool) {
        self.state.walled = walled;
        self.changed(Changed::Params);
    }

    pub fn set_mode(&mut self, mode: Mode) {
        self.state.mode = mode;
        self.changed(Changed::Excitation);
    }

    /// The grip's box and its units per the box's: the structure's mass is in kg on the grip, t in the box.
    fn grip_field(&mut self, name: &str) -> (&mut f64, f64) {
        match name {
            "density" => (&mut self.state.density, 1.0),
            "stiffness" => (&mut self.state.stiffness, 1.0),
            "damping" => (&mut self.state.damping, 1.0),
            _ => (&mut self.state.structure_mass, TONNE),
        }
    }

    // ------------------------------------------------------------- the run

    fn held(&self) -> bool {
        self.live.held.is_some()
    }

    /// Back to rest at t = 0, waiting for Start; the landed points kept (`reset`).
    fn reset_run(&mut self) {
        self.live.reset();
        self.arrows.reset();
        self.lander.restart();
        self.scrub = None;
        self.running = false;
        self.labels_at = f64::NEG_INFINITY;
        self.budget.forget();
    }

    /// Forget the landed points, on every tab (`clear_points`).
    pub fn clear_points(&mut self) {
        self.lander.clear();
    }

    fn after_step(&mut self) {
        if let Some(at) = self.handled_at
            && self.live.t - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in the Python's slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.live.t + duration;
        while self.live.t < end - 1e-9 && !self.held() {
            let left = end - self.live.t;
            self.live.advance(left.min(STEP) + 1e-12);
            self.lander.measure(&self.live);
        }
        self.after_step();
    }

    /// The readout under the strip.
    pub fn readout(&self) -> String {
        let (k, p) = self.live.stored();
        view::readout(
            &self.state,
            self.live.t,
            self.held(),
            k + p > 1e-12,
            self.lander.fresh(&self.live),
        )
    }

    fn set_tab_to(&mut self, tab: usize) {
        self.state.tab = tab.min(TABS.len() - 1);
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let roles: HashMap<String, Color32> = [
            "force",
            "fit",
            "energy.potential",
            "energy.dissipated",
            "energy.added",
            "energy.kinetic",
            "mass.0",
            "mass.1",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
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
        tip: &str,
        enabled: bool,
    ) -> bool {
        let v = ui.visuals(); // the Python's rich text, ρ<sub>s</sub>, on one line
        let job = rich::job(label, v.text_color(), v.strong_text_color(), f32::INFINITY);
        let l = ui.add(egui::Label::new(job).extend());
        let speed = (*value).abs().max(range.0.abs().max(1e-3)) * 0.005;
        let r = ui.add_enabled(
            enabled,
            egui::DragValue::new(value)
                .range(range.0..=range.1)
                .speed(speed)
                .max_decimals(digits)
                .custom_formatter(move |v, _| box_text(v, digits))
                .custom_parser(box_number)
                .suffix(suffix),
        );
        let name = rich::plain(label.trim_end_matches(':'));
        let r = r.labelled_by(l.id);
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, enabled, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    fn combo(ui: &mut egui::Ui, label: &str, at: &mut usize, names: &[&str], tip: &str) -> bool {
        let l = ui.label(label);
        let before = *at;
        let r = egui::ComboBox::from_id_salt(label)
            .selected_text(names[before])
            .width(170.0)
            .show_ui(ui, |ui| {
                for (i, n) in names.iter().enumerate() {
                    ui.selectable_value(at, i, *n);
                }
            })
            .response
            .labelled_by(l.id);
        let name = label.trim_end_matches(':').to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &name));
        rich::tip(r, tip);
        ui.end_row();
        *at != before
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tips: HashMap<&str, String> = [
            "body",
            "density",
            "stiffness",
            "damping",
            "fluid",
            "walled",
            "ratio",
            "length",
            "depth",
            "screens",
            "structure_mass",
            "structure_hz",
            "mode",
            "freq",
        ]
        .into_iter()
        .map(|k| (k, self.tip(k)))
        .collect();
        let mut what = None;
        ui.strong("What runs");
        egui::Grid::new("what runs").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            let mut body = BODIES.iter().position(|b| *b == s.body).unwrap_or(0);
            if Self::combo(ui, "Body:", &mut body, &BODY_NAMES, &tips["body"]) {
                s.body = BODIES[body];
                what = Some(Changed::Body);
            }
        });
        rich::label(ui, &view::info(&self.state), true);
        ui.separator();
        let body = self.state.body;
        if body == Kind::Cylinder {
            ui.strong("The cylinder");
            egui::Grid::new("the cylinder").num_columns(2).show(ui, |ui| {
                let s = &mut self.state;
                let mut p = Self::number(
                    ui,
                    "Density ρ<sub>s</sub>:",
                    &mut s.density,
                    (100.0, 20000.0),
                    0,
                    " kg/m³",
                    &tips["density"],
                    true,
                );
                p |= Self::number(
                    ui,
                    "Stiffness k:",
                    &mut s.stiffness,
                    (100.0, 1e6),
                    0,
                    " N/m",
                    &tips["stiffness"],
                    true,
                );
                p |= Self::number(
                    ui,
                    "Damping c:",
                    &mut s.damping,
                    (0.0, 1000.0),
                    2,
                    " N·s/m",
                    &tips["damping"],
                    true,
                );
                let mut fluid = FLUIDS.iter().position(|f| *f == s.fluid).unwrap_or(0);
                if Self::combo(ui, "Fluid:", &mut fluid, &FLUID_NAMES, &tips["fluid"]) {
                    s.fluid = FLUIDS[fluid];
                    p = true;
                }
                ui.label("");
                let r = ui.checkbox(&mut s.walled, "In a pipe");
                p |= r.changed();
                rich::tip(r, &tips["walled"]);
                ui.end_row();
                p |= Self::number(
                    ui,
                    "Pipe R<sub>o</sub>/R:",
                    &mut s.ratio,
                    (1.02, 20.0),
                    3,
                    "",
                    &tips["ratio"],
                    s.walled,
                );
                if p {
                    what = what.or(Some(Changed::Params));
                }
            });
        } else {
            ui.strong("The tank");
            egui::Grid::new("the tank").num_columns(2).show(ui, |ui| {
                let s = &mut self.state;
                let mut p = Self::number(
                    ui,
                    "Length L:",
                    &mut s.length,
                    (0.5, 5.0),
                    2,
                    " m",
                    &tips["length"],
                    true,
                );
                p |= Self::number(ui, "Depth d:", &mut s.depth, (0.0, 3.0), 3, " m", &tips["depth"], true);
                p |= Self::number(
                    ui,
                    "Screens ζ<sub>d</sub>:",
                    &mut s.screens,
                    (0.1, 30.0),
                    1,
                    " %",
                    &tips["screens"],
                    true,
                );
                if p {
                    what = what.or(Some(Changed::Params));
                }
            });
        }
        if body == Kind::TankOn {
            ui.separator();
            ui.strong("The structure");
            egui::Grid::new("the structure").num_columns(2).show(ui, |ui| {
                let s = &mut self.state;
                let mut p = Self::number(
                    ui,
                    "Mass M:",
                    &mut s.structure_mass,
                    (1.0, 100.0),
                    2,
                    " t",
                    &tips["structure_mass"],
                    true,
                );
                p |= Self::number(
                    ui,
                    "Frequency f<sub>s</sub>:",
                    &mut s.structure_hz,
                    (0.1, 2.0),
                    3,
                    " Hz",
                    &tips["structure_hz"],
                    true,
                );
                if p {
                    what = what.or(Some(Changed::Params));
                }
                let mut mode = MODES.iter().position(|m| *m == s.mode).unwrap_or(0);
                let mut e = Self::combo(ui, "Drive:", &mut mode, &MODE_NAMES, &tips["mode"]);
                s.mode = MODES[mode];
                let driven = s.mode == Mode::Drive;
                e |= Self::number(
                    ui,
                    "Frequency f:",
                    &mut s.freq_hz,
                    (0.05, 5.0),
                    3,
                    " Hz",
                    &tips["freq"],
                    driven,
                );
                if e {
                    what = what.or(Some(Changed::Excitation));
                }
            });
        }
        if let Some(w) = what {
            self.changed(w);
        }
        ui.separator();
        let runs = self.trial_box.ui(ui, TRIALS_TIP);
        self.act(runs);
    }

    /// What picking a trial asks of the page.
    fn act(&mut self, runs: Vec<Run>) {
        for run in runs {
            match run {
                Run::Trial(i) => {
                    let t = self.trials[i].clone();
                    self.apply_trial(&t);
                }
                Run::StartPlacing(..) | Run::StopPlacing => {} // its trials ask for a choice, not a line
            }
        }
    }

    // ------------------------------------------------------------- the center

    /// The body's displacement and the modes' heights at the scrubbed instant, or now.
    fn shown_at(&self, scrubbed: Option<f64>) -> (f64, [f64; lf::MODES]) {
        let r = &self.live.record;
        match scrubbed {
            Some(t) => {
                let at = |c: &str| r.interp(lf::col(c), t).unwrap_or(0.0);
                (at("x"), [at("a1"), at("a3"), at("a5")])
            }
            None => (self.live.x(), self.live.heights()),
        }
    }

    /// The body's and the surface's largest swings, and the fastest speed, in the PEAK_SECONDS up to `until`.
    fn peaks(&self, until: f64) -> (f64, f64, f64) {
        let r = &self.live.record;
        let (x, wall, v) = (lf::col("x"), lf::col("wall"), lf::col("v"));
        r.t.iter()
            .zip(&r.rows)
            .filter(|(t, _)| **t >= until - PEAK_SECONDS && **t <= until)
            .fold((0.0f64, 0.0f64, 0.0f64), |(a, b, c), (_, row)| {
                (a.max(row[x].abs()), b.max(row[wall].abs()), c.max(row[v].abs()))
            })
    }

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let t = self.live.t;
        let scrubbed = self.scrub.filter(|s| *s < t - 1e-9);
        let (x, heights) = self.shown_at(scrubbed);
        let forces_tip = self.tip("forces_plot");
        let held_tank = self.live.params.body == Kind::TankHeld;
        let at = scrubbed.unwrap_or(t);
        let (mut peak, mut surface, fastest) = self.peaks(at);
        if held_tank {
            peak = 0.0;
        }
        if scrubbed.is_none()
            && let Some((what, value)) = self.live.held
        {
            match what {
                Hold::Body => peak = peak.max(value.abs()),
                Hold::Surface => surface = surface.max(value.abs()),
            }
        }
        self.body.fit(peak, surface, scrubbed.is_some()); // at once on a scrub, as the Python's `_on_scrubbed`
        let flowing = if scrubbed.is_some() {
            0.0
        } else if fastest > 0.0 {
            self.live.v().abs() / fastest
        } else {
            0.0
        };
        let fb = lf::free_body(&self.live, Some(&mut self.arrows));
        if !self.running
            || t - self.labels_at >= TEXT_EVERY
            || self.labels.len() != fb.arrows.len() + 1
            || t < self.labels_at
        {
            self.labels = fb
                .arrows
                .iter()
                .chain([&fb.net])
                .map(|a| fmt(a.value.abs(), "N"))
                .collect();
            self.labels_at = t;
        }
        let height = (ui.available_height() * 0.45).clamp(200.0, 360.0); // the forces' five rows
        let body_paint = FluidPaint {
            structure: paint("structure"),
            water: paint("mass.0"),
            fill: paint("mass.1"),
            grey: paint("grey"),
            muted: paint("muted"),
            strong: paint("strong"),
            background: paint("background"),
            on_fill: crate::controls::text_on(paint("mass.1")),
        };
        let shown_x = if held_tank { 0.0 } else { x };
        let width = ui.available_width();
        let did = ui
            .horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let did = ui
                    .allocate_ui(egui::vec2(0.6 * width, height), |ui| {
                        self.body.ui(ui, height, shown_x, &heights, flowing, &body_paint)
                    })
                    .inner;
                ui.add(egui::Separator::default().vertical().spacing(0.0));
                let forces = ui
                    .allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                        free_body(ui, height, &fb, &self.labels, paint)
                    })
                    .response;
                rich::tip(forces, &forces_tip);
                did
            })
            .inner;
        self.hand(did);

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
                .on_hover_text("Simulated seconds per second.");
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Speed"));
            ui.label(self.clock(scrubbed));
        });
        let rest = ui.available_height() - ui.spacing().item_spacing.y - READOUT_PX;
        self.strip(ui, rest.max(120.0), paint, scrubbed);
        rich::label(ui, &self.readout(), false);
    }

    /// The run's clock (paused and scrubbed, the instant shown and where it's paused).
    pub fn clock(&self, scrubbed: Option<f64>) -> String {
        let t = self.live.t;
        match scrubbed {
            Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(t, 4)),
            None => format!("t = {} s", number(t, 4)),
        }
    }

    fn hand(&mut self, did: Vec<FluidDid>) {
        for d in did {
            match d {
                FluidDid::Grabbed(what) => {
                    self.scrub = None;
                    self.handled();
                    let value = match what {
                        Hold::Body => self.live.x(),
                        Hold::Surface => self.live.wall(),
                    };
                    self.body.start_pull(what, value);
                    self.live.hold(what, value);
                }
                FluidDid::Pulled(value) => {
                    if let Some((what, _)) = self.live.held {
                        self.live.hold(what, value);
                    }
                }
                FluidDid::LetGo => {
                    self.live.let_go();
                    self.running = true; // a pluck sets it going
                }
                FluidDid::GripTaken(name) => {
                    let (field, per) = self.grip_field(name);
                    self.grip_start = *field * per;
                }
                FluidDid::GripMoved(name, distance) => {
                    let grip = lf::grips()
                        .into_iter()
                        .find(|g| g.name == name)
                        .expect("a grip on the cylinder, the spring, the damper or the structure");
                    let start = self.grip_start;
                    let (field, per) = self.grip_field(name);
                    *field = grip.dragged(start, distance) / per;
                    self.changed(Changed::Params);
                }
                FluidDid::GripReleased(_) => {}
            }
        }
    }

    fn strip(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let live = &self.live;
        let end = live.t;
        let r = &live.record;
        let from = r.window_start(STRIP_SECONDS);
        let t: Vec<f64> = r.t.range(from..).copied().collect();
        let x = Curve::new(t, r.column(lf::col("x"), from));
        let (x0, x1) = ((end - STRIP_SECONDS).max(0.0), end.max(STRIP_SECONDS));
        let marks: Vec<f64> = live
            .edits
            .iter()
            .copied()
            .filter(|m| *m > end - STRIP_SECONDS)
            .collect();
        let scrub_at = scrubbed.or(self.scrub);
        let lin = (false, false);
        let label = format!("{} (m)", view::strip_label(&self.state));
        let response = still(ui, "strip", h, "Time (s)", &label).show(ui, |p| {
            p.set_plot_bounds_x(x0..=x1);
            p.line(line("x", &x, paint("mass.0"), 1.0, lin));
            for m in &marks {
                p.vline(
                    VLine::new("change", *m)
                        .color(paint("faint"))
                        .style(LineStyle::Dashed { length: 5.0 }),
                );
            }
            if let Some(s) = scrub_at {
                p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
            }
            (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
        });
        if let Some(s) = scrub_at {
            plots::scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        rich::tip(response.response.clone(), &self.tip("strip_plot"));
        let (pointer, pressed) = response.inner;
        if pressed
            && !self.running
            && let Some(at) = pointer
            && let Some(first) = self.live.record.t.front()
        {
            self.scrub = Some(at.x.clamp(first.max(end - STRIP_SECONDS), end));
        }
    }

    // ------------------------------------------------------------- the right: the tabs

    fn tabs(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let theory_tip = self.tip("theory");
        let mut clear = false;
        ui.horizontal_wrapped(|ui| {
            let r = ui.checkbox(&mut self.state.theory, "Show the theory");
            rich::tip(r, &theory_tip);
            let r = ui.button("Clear points");
            clear = r.clicked();
            rich::tip(r, CLEAR_TIP);
        });
        if clear {
            self.clear_points();
        }
        let before = self.state.tab;
        ui.horizontal_wrapped(|ui| {
            for (i, name) in TABS.iter().enumerate() {
                ui.selectable_value(&mut self.state.tab, i, *name);
            }
        });
        if self.state.tab != before {
            self.set_tab_to(self.state.tab);
        }
        ui.separator();
        match self.state.tab {
            TAB_ADDED => self.added_tab(ui, paint),
            TAB_SLOSH => self.slosh_tab(ui, paint),
            TAB_DAMPER => self.damper_tab(ui, paint),
            _ => {
                rich::label(ui, THEORY, false);
            }
        }
    }

    fn added_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let v = view::added_view(&self.state, &self.lander.landed.added);
        let h = ((ui.available_height() - 70.0) / 2.0).max(170.0);
        let logy = (false, true);
        let response = still(
            ui,
            "added mass",
            h,
            "Cylinder over pipe R/Rₒ",
            "Added-mass coefficient Cₐ",
        )
        .logs(false, true)
        .show(ui, |p| {
            p.set_plot_bounds(PlotBounds::from_min_max(
                [-0.02, CA_SPAN.0.log10()],
                [1.02, CA_SPAN.1.log10()],
            ));
            if let Some(c) = &v.open_line {
                p.line(line("", c, paint("grey"), 1.5, logy).style(LineStyle::Dotted { spacing: 4.0 }));
            }
            if let Some(c) = &v.fritz {
                p.line(line("", c, paint("strong"), 1.5, logy));
            }
            let now = Curve::new(vec![v.gap_now, v.gap_now], vec![CA_SPAN.0, CA_SPAN.1]);
            p.line(line("", &now, paint("mass.0"), 1.5, logy));
            p.points(dots("", &v.coefficient, paint("force"), 4.5, true, logy));
        });
        plots::named(
            &response.response,
            "Added-mass coefficient Ca against Cylinder over pipe R/Ro",
        );
        rich::tip(response.response, &self.tip("added_plot"));
        let logx = (true, false);
        let ratios = view::density_ratios();
        let (r0, r1) = (ratios[0].log10(), ratios[ratios.len() - 1].log10());
        let response = still(ui, "wet over dry", h, "Density ratio ρs/ρf", "Wet over dry frequency")
            .logs(true, false)
            .show(ui, |p| {
                p.set_plot_bounds(PlotBounds::from_min_max([r0, RATIO_SPAN.0], [r1, RATIO_SPAN.1]));
                if let Some(c) = &v.ratio_curve {
                    p.line(line("", c, paint("strong"), 1.5, logx));
                }
                let now = Curve::new(vec![v.density_now, v.density_now], vec![RATIO_SPAN.0, RATIO_SPAN.1]);
                p.line(line("", &now, paint("mass.0"), 1.5, logx));
                p.points(dots("", &v.ratio_other, paint("grey"), 4.5, false, logx));
                p.points(dots("", &v.ratio, paint("force"), 4.5, true, logx));
            });
        plots::named(&response.response, "Wet over dry frequency against Density ratio ρs/ρf");
        rich::tip(response.response, &self.tip("ratio_plot"));
        rich::label(ui, &v.note, true);
    }

    fn slosh_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let v = view::slosh_view(&self.state, &self.lander.landed.slosh);
        let depths = view::depths();
        let (d0, d1) = (depths[0], depths[depths.len() - 1]);
        let ymax = |c: &Curve| c.y.iter().copied().fold(0.0f64, f64::max);
        let top = 1.1
            * view::slosh_hz(self.state.length, d1)
                .max(ymax(&v.points))
                .max(ymax(&v.other));
        let logx = (true, false);
        let h = (ui.available_height() - 60.0).max(220.0);
        let response = still(ui, "sloshing", h, "Depth d (m)", "Slosh frequency (Hz)")
            .logs(true, false)
            .y_unprefixed()
            .show(ui, |p| {
                p.set_plot_bounds(PlotBounds::from_min_max([d0.log10(), 0.0], [d1.log10(), top]));
                if let Some(c) = &v.shallow {
                    p.line(dashed("", c, paint("grey"), 1.5, logx));
                }
                if let Some(c) = &v.deep {
                    p.line(line("", c, paint("grey"), 1.5, logx).style(LineStyle::Dotted { spacing: 4.0 }));
                }
                if let Some(c) = &v.exact {
                    p.line(line("", c, paint("strong"), 1.5, logx));
                }
                let depth = v.depth_now.max(d0);
                p.line(line(
                    "",
                    &Curve::new(vec![depth, depth], vec![0.0, top]),
                    paint("mass.0"),
                    1.5,
                    logx,
                ));
                p.points(dots("", &v.other, paint("grey"), 4.5, false, logx));
                p.points(dots("", &v.points, paint("force"), 4.5, true, logx));
            });
        plots::named(&response.response, "Slosh frequency (Hz) against Depth d (m)");
        rich::tip(response.response, &self.tip("slosh_plot"));
        rich::label(ui, &v.note, true);
    }

    fn damper_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let v = view::damper_view(&self.state, &self.lander.landed.dwell, &lf::key(&self.live));
        let logy = (false, true);
        let shown = |key: &str| if v.legend.contains(&key) { legend_name(key) } else { "" };
        let h = (ui.available_height() - 60.0).max(220.0);
        let (x0, x1) = v.x_span;
        let driven = self.state.mode == Mode::Drive;
        let response = still(ui, "damper", h, "Frequency (Hz)", "Swing over F/kₛ")
            .logs(false, true)
            .x_unprefixed()
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds(PlotBounds::from_min_max(
                    [x0, DAMPER_Y.0.log10()],
                    [x1, DAMPER_Y.1.log10()],
                ));
                if let Some(c) = &v.bare {
                    p.line(dashed(shown("bare"), c, paint("grey"), 1.5, logy));
                }
                if let Some(c) = &v.hartog {
                    p.line(line(shown("hartog"), c, paint("fit"), 1.5, logy).style(LineStyle::Dotted { spacing: 4.0 }));
                }
                if let Some(c) = &v.with_tank {
                    p.line(line(shown("with"), c, paint("strong"), 1.5, logy));
                }
                if driven {
                    let now = Curve::new(vec![v.freq_now, v.freq_now], vec![DAMPER_Y.0, DAMPER_Y.1]);
                    p.line(line("", &now, paint("mass.0"), 1.5, logy));
                }
                p.points(dots(shown("earlier"), &v.earlier, paint("grey"), 3.5, false, logy));
                p.points(dots(shown("points"), &v.points, paint("force"), 4.5, true, logy));
            });
        plots::named(&response.response, "Swing over F/ks against Frequency (Hz)");
        rich::tip(response.response, &self.tip("damper_plot"));
        rich::label(ui, &v.note, true);
    }
}

/// A Damper series' name in the legend.
fn legend_name(key: &str) -> &'static str {
    LEGEND.iter().find(|(k, _)| *k == key).map_or("", |(_, name)| name)
}

impl Default for FluidPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for FluidPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
        let t = self.live.t;
        self.scrub = (!on && self.live.record.len() > 1).then_some(t);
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
        self.apply_trial(&FluidState {
            tab,
            ..FluidState::default()
        });
        self.trial_box.unpick();
    }

    fn can_pluck(&self) -> bool {
        true
    }

    /// The body pulled 20 mm (the cylinder, or the structure under the tank).
    fn pluck_hold(&mut self) {
        self.hand(vec![FluidDid::Grabbed(Hold::Body), FluidDid::Pulled(0.02)]);
    }

    fn pluck_release(&mut self) {
        self.hand(vec![FluidDid::LetGo]);
    }

    fn scrub(&self) -> Option<f64> {
        self.scrub
    }

    fn trial_box(&mut self) -> Option<&mut crate::trials::TrialBox> {
        Some(&mut self.trial_box)
    }

    fn trial_names(&self) -> Vec<String> {
        self.trials.iter().map(|t| t.name.clone()).collect()
    }

    fn load_trial(&mut self, i: usize) {
        let t = self.trials[i].clone();
        self.apply_trial(&t);
        self.trial_box.show_note(i);
    }

    fn step_trial(&mut self, by: i32) {
        let run = self.trial_box.step(by);
        self.act(run.into_iter().collect());
    }

    fn tab_names(&self) -> Vec<String> {
        TABS.iter().map(|t| t.to_string()).collect()
    }

    fn set_tab(&mut self, i: usize) {
        self.set_tab_to(i);
    }

    fn practice_state(&self) -> Option<&dyn std::any::Any> {
        Some(&self.state)
    }

    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<FluidState>()
            .expect("Fluid–structure's setup is its state");
        self.apply_trial(t);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.live.t, SPEEDS[self.speed]))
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
        let wanted = dt * SPEEDS[self.speed];
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.live.t);
        crate::timing::stepping(|| self.live.advance(duration));
        let ran = self.live.t - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.lander.measure(&self.live);
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("fluid controls")
            .resizable(true)
            .default_size(250.0)
            .size_range(220.0..=380.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("fluid tabs")
            .resizable(true)
            .default_size(420.0)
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

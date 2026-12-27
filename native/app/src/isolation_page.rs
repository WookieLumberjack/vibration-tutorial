//! Vibration isolation, ported (#689 item 14, port step 3): a machine with a rotating unbalance on its mounts, live,
//! as `gui/isolation.py` is. The machine and its run are `vib_models::live_isolation`'s; what each panel shows is
//! `vib_models::isolation_views`' (golden-checked against the Python); this binds the controls to the state
//! (`IsolationTrial`) and draws.
//!
//! Left: the machine (its mass, speed, unbalance and an inertia block, Run up / Run down through resonance), what
//! shakes, the mounts (their kind, sag and damping), then the Things to try (`native/data/isolation_page.json`, the
//! Python's) and a Challenge (`challenge::ChallengeBox`, the page's three specs). Center: the machine on its mounts
//! (`isolation_drawn`: pull it and let go, or drag the grips on the machine, the spring and the damper as it runs)
//! beside the forces on it (`drawn::free_body_columns`, the force on the floor aside), the run's speed and clock, the
//! displacement and the forces against time with each change marked, and what it's doing now. Right: the
//! Transmissibility the reader measures (a point a steady speed: dwell, or Sweep; drag the speed's line), the Floor
//! force built as the speed runs up and down, the Design chart, and Theory, which points to the notes.
//!
//! Working on it: `tests/isolation_page.rs` runs it headless (a dwell landing T both ways, a run up building the
//! floor force, a pull, the grips, a change mid-run, a challenge met, every control named).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{HLine, MarkerShape, PlotPoint, VLine};
use serde_json::Value;
use vib_models::free_body::ArrowScale;
use vib_models::isolation::{Mount, deflection_for};
use vib_models::isolation_problems::PROBLEMS;
use vib_models::isolation_trials::{IsolationTrial, Start, TAB_CHART, TAB_FORCE, TAB_T};
use vib_models::isolation_views::{
    CHART_LEVELS, FAMILY, Key, RATIOS, T_RANGE, chart, design_note, force_view, mount_info, steady_note, sweep_speeds,
    t_view,
};
use vib_models::live_isolation::{self as li, FLOOR_AMPLITUDE, LiveIsolation, Shaking, col, grips};
use vib_models::plot::Curve;
use vib_models::recorder::{Recorder, Sweep};
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, fmt, number};

use crate::challenge::ChallengeBox;
use crate::controls::action_toggle;
use crate::data::ThemeData;
use crate::drawn::{Did, free_body_columns};
use crate::isolation_drawn::{IsolationView, Paint, State};
use crate::look::color;
use crate::page::Page;
use crate::plane_body;
use crate::plots::{self, dashed, dots, line, still};
use crate::present;
use crate::rich;
use crate::sdof_page::speed_text;
use crate::trials::{Ask, Run, TrialBox};

/// How far P lifts the machine on its mounts (m).
const PLUCK_M: f64 = 0.005;

pub(crate) const DATA: &str = include_str!("../../data/isolation_page.json");
pub const TABS: [&str; 4] = ["Transmissibility", "Floor force", "Design chart", "Theory"];
pub use crate::sdof_page::SPEEDS;
pub const STRIP_SECONDS: f64 = 8.0; // the time plots' window
const PEAK_SECONDS: f64 = 3.0; // the drawing's scale fits the largest swing this recent
const MEASURE_EVERY: f64 = 0.2; // s of run between the dwell's looks
const STEP: f64 = 0.1; // s: a test's step's slice
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const TWO_PI_RPM: f64 = 2.0 * std::f64::consts::PI / 60.0; // rad/s a rpm
/// The readout under the plots: room for its longest texts, three lines.
const READOUT_PX: f32 = 50.0;
const LINE_REACH_PX: f32 = 8.0; // the speed's line is taken within this

const STRIP_TIP: &str = "<p>The machine's displacement (the floor shaking, the floor's too, gray), the last 8 s. A \
dashed line marks a change of the machine or its mounts. Paused, drag the line at the end back to see the machine \
then.</p>";
const FORCES_TIP: &str = "<p>The force the mounts put on the floor, and the unbalance's own force along them \
(dashed): what a rigid mount would pass.</p>";
const TR_TIP: &str = "<p>The transmissibility you've measured: at each steady speed, the force on the floor over the \
unbalance's (●), or the machine's motion over the floor's (◆), against the speed over f<sub>n</sub>. A point lands \
once the mounts' own ring has died away; faded points are from before a change. <i>Show the theory</i> draws this \
isolator's curve and plain mounts' at ζ = 0, 0.1, 0.3 and 0.7. It crosses 1 at √2 f<sub>n</sub>. Drag the speed's \
line (◀▶) to run the machine faster or slower.</p>";
const SPEED_LINE_TIP: &str = "<p>The running speed over f<sub>n</sub>. Drag it to run the machine faster or slower: \
the Speed box follows, and once the swing settles a point lands. Below √2 the mounts pass on more than the unbalance \
makes; well above, less.</p>";
const FORCE_TIP: &str = "<p>Each whole turn's largest force on the floor against the speed, built as the machine runs \
up or down (the floor shaking: the machine's largest motion), beside the unbalance's own force, what a rigid mount \
would pass (dashed). <i>Show the theory</i> adds the steady force at each speed.</p>";
const CHART_TIP: &str = "<p>The static deflection undamped mounts need, against the running speed, for each \
isolation. The circle is this machine.</p>";
const FORCES_FBD_TIP: &str = "<p>The forces on the machine as it is now, up or down: the mounts' spring and damper, \
the unbalance's pull, your hand's while you hold it, and (dashed) their sum, its mass times its acceleration. Aside, \
on a scale of its own, the force the mounts put on the floor.</p>";
const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the notes. Once you've handled \
the machine, some ask you to predict what you'll see first.</p>";
const SWEEP_TIP: &str = "Step the speed across the mounts' resonance, from 0.4 to 5 fₙ, dwelling at each until its \
point lands. Press again to stop.";

/// A trial from the exported JSON (`core/plain.py`'s form of `IsolationTrial`).
pub fn trial(v: &Value) -> IsolationTrial {
    let d = IsolationTrial::default();
    let f = |k: &str, dv: f64| v[k].as_f64().unwrap_or(dv);
    IsolationTrial {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        deflection_mm: f("deflection_mm", d.deflection_mm),
        zeta: f("zeta", d.zeta),
        mount: v["mount"].as_str().and_then(Mount::from_name).unwrap_or(d.mount),
        stiffness_ratio: f("stiffness_ratio", d.stiffness_ratio),
        stage_mass: f("stage_mass", d.stage_mass),
        block: f("block", d.block),
        rpm: f("rpm", d.rpm),
        ramp: f("ramp", d.ramp),
        tab: v["tab"].as_u64().map_or(d.tab, |t| t as usize),
        mass: f("mass", d.mass),
        unbalance: f("unbalance", d.unbalance),
        shaking: if v["shaking"].as_u64() == Some(1) {
            Shaking::Floor
        } else {
            Shaking::Machine
        },
        target: f("target", d.target),
        theory: v["theory"].as_bool().unwrap_or(false),
        start: match v["start"].as_u64() {
            Some(0) => Some(Start::Run),
            Some(1) => Some(Start::RunUp),
            _ => None,
        },
    }
}

/// A field a grip or a box sets.
#[derive(Clone, Copy, PartialEq)]
enum Field {
    Mass,
    Deflection,
    Zeta,
}

impl Field {
    fn named(name: &str) -> Self {
        match name {
            "mass" => Field::Mass,
            "deflection_mm" => Field::Deflection,
            _ => Field::Zeta,
        }
    }

    fn get(self, t: &mut IsolationTrial) -> &mut f64 {
        match self {
            Field::Mass => &mut t.mass,
            Field::Deflection => &mut t.deflection_mm,
            Field::Zeta => &mut t.zeta,
        }
    }
}

/// What a control changed this frame.
#[derive(Clone, Copy, PartialEq)]
enum Changed {
    System,
    Rpm,
    Shaking,
}

pub struct IsolationPage {
    pub live: LiveIsolation,
    pub recorder: Recorder<Key>,
    pub sweep: Option<Sweep>,
    pub state: IsolationTrial, // the controls' values: what Defaults and a practice spec read
    pub trials: Vec<IsolationTrial>,
    pub trial_box: TrialBox,
    pub challenge: ChallengeBox<IsolationTrial>,
    tips: HashMap<String, String>,
    pub running: bool,
    pub view: IsolationView,
    pub speed: usize,
    pub run_up: bool, // lit while the speed climbs
    pub run_down: bool,
    arrows: ArrowScale,
    floor_arrows: ArrowScale,
    sizes: Vec<String>, // the free-body diagram's sizes as last written
    sizes_at: f64,
    handled_at: Option<f64>,
    grip_start: f64,
    measured_at: f64,
    force_since: f64, // the Floor force tab's turns start here: the last change of the system or what shakes
    dragging_speed: bool,
    budget: Budget,
    pub scrub: Option<f64>,
}

impl IsolationPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/isolation_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<IsolationTrial> = list.iter().map(trial).collect();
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
        let state = IsolationTrial::default();
        let mut page = Self {
            live: LiveIsolation::new(state.isolator(), Shaking::Machine, li::CAPACITY),
            recorder: Recorder::default(),
            sweep: None,
            state,
            trials,
            trial_box,
            challenge: ChallengeBox::new(&PROBLEMS, DATA),
            tips,
            running: false,
            view: IsolationView::default(),
            speed: 3,
            run_up: false,
            run_down: false,
            arrows: ArrowScale::new(1.0),
            floor_arrows: ArrowScale::new(1.0),
            sizes: Vec::new(),
            sizes_at: f64::NEG_INFINITY,
            handled_at: None,
            grip_start: 0.0,
            measured_at: -1.0,
            force_since: 0.0,
            dragging_speed: false,
            budget: Budget::default(),
            scrub: None,
        };
        page.push_system();
        page.reset_run();
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    /// A setup: the machine and its mounts as it says, the run from rest, then set going as `start` says
    /// (`apply_trial`).
    pub fn apply_trial(&mut self, t: &IsolationTrial) {
        self.state = IsolationTrial {
            name: String::new(),
            note: String::new(),
            start: None, // what the controls hold: how it starts is the trial's
            ..t.clone()
        };
        self.recorder.clear();
        self.sweep = None;
        self.live.set_shaking(t.shaking);
        self.push_system();
        self.reset_run();
        self.handled_at = None;
        match t.start {
            Some(Start::Run) => self.live.set_speed(t.rpm, 0.0), // at its speed from rest
            Some(Start::RunUp) => {
                self.live.set_speed(t.rpm, t.ramp);
                self.run_up = true;
            }
            None => {}
        }
        self.live.edits.clear();
        self.live.changed_at = if t.start == Some(Start::RunUp) { t.ramp } else { 0.0 };
        if t.start.is_some() {
            self.running = true;
        }
    }

    /// Back to rest at t = 0, the machine stopped, waiting for Start or Run up; the measured points kept (`reset`).
    fn reset_run(&mut self) {
        self.live.reset();
        self.live.set_speed(0.0, 0.0);
        self.run_up = false;
        self.run_down = false;
        self.live.edits.clear();
        self.live.changed_at = 0.0;
        self.arrows.reset();
        self.floor_arrows.reset();
        self.measured_at = -1.0;
        self.force_since = 0.0;
        self.scrub = None;
        self.sizes_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.running = false;
        if let Some(s) = &self.sweep {
            self.sweep = Some(Sweep::new(s.freqs.clone()));
            self.set_sweep_speed();
        }
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t);
        }
    }

    /// The live machine to the controls: a live change by `isolation::carry`'s rules (`_push_system`).
    fn push_system(&mut self) {
        let iso = self.state.isolator();
        self.view.set_layout(iso.mount, iso.block > 0.0);
        self.live.set_isolator(iso);
        self.force_since = self.live.t;
        self.view
            .set_values(iso.total(), self.state.deflection_mm, self.state.zeta);
    }

    /// What a control's change does (`_on_field`).
    fn changed(&mut self, what: Changed) {
        self.handled();
        match what {
            Changed::System => self.push_system(),
            Changed::Rpm => self.rpm_changed(false),
            Changed::Shaking => {
                self.live.set_shaking(self.state.shaking);
                self.force_since = self.live.t;
            }
        }
    }

    /// The Speed box changed: by the reader (a sweep under way stops), or by the sweep.
    fn rpm_changed(&mut self, sweeping: bool) {
        if self.sweep.is_some() && !sweeping {
            self.sweep = None; // the reader took the speed over
        }
        let rpm = self.state.rpm;
        let live = &mut self.live;
        if sweeping || (live.target > 0.0 && !self.run_down) {
            if self.run_up && live.rate > 0.0 {
                // climbing: on to the new speed at the same rate
                let seconds = (TWO_PI_RPM * rpm - live.omega).abs() / live.rate;
                live.set_speed(rpm, seconds);
            } else {
                live.set_speed(rpm, 0.0); // running: at once, the angle running on
            }
        }
        // stopped (or running down), the box is the speed Run up goes to
    }

    /// Run up (`up`) or down over the ramp's time from the speed now (`on`), or hold the speed it's at (`_ramp`).
    pub fn ramp(&mut self, up: bool, on: bool) {
        if !up {
            self.sweep = None;
        }
        self.handled();
        let now = 60.0 * self.live.speed_hz();
        if up {
            self.run_up = on;
        } else {
            self.run_down = on;
        }
        if !on {
            self.live.set_speed(now, 0.0); // pressed again: hold the speed it's reached
            return;
        }
        if up {
            self.run_down = false;
        } else {
            self.run_up = false;
        }
        let rpm = if up { self.state.rpm } else { 0.0 };
        let full = self.state.rpm.max(now).max(1e-9); // the whole ramp's span, in its time
        let seconds = self.state.ramp * (rpm - now).abs() / full;
        self.live.set_speed(rpm, seconds);
        if !self.live.ramping() {
            self.run_up = false;
            self.run_down = false;
        }
        self.running = true;
    }

    /// Sweep on or off (`_on_sweep`).
    pub fn set_sweep(&mut self, on: bool) {
        if !on {
            self.sweep = None;
            return;
        }
        self.handled();
        self.sweep = Some(Sweep::new(sweep_speeds(&self.state)));
        self.set_sweep_speed();
        self.running = true;
    }

    fn set_sweep_speed(&mut self) {
        let Some(rpm) = self.sweep.as_ref().and_then(Sweep::frequency) else {
            return;
        }; // the sweep's steps are speeds (rpm) here
        self.run_up = false;
        self.run_down = false;
        self.state.rpm = (rpm * 10.0).round() / 10.0;
        self.rpm_changed(true);
        self.live.set_speed(self.state.rpm, 0.0); // stopped or not, the sweep runs it at this speed
    }

    fn point_key(&self) -> Key {
        (self.state.key(), self.live.shaking)
    }

    /// Land a point if the speed is steady and the swing settled (every MEASURE_EVERY s), and step a sweep on.
    fn measure(&mut self) {
        if self.live.t - self.measured_at < MEASURE_EVERY {
            return;
        }
        self.measured_at = self.live.t;
        let key = self.point_key();
        let Some(m) = li::dwell(&self.live) else { return };
        if self.recorder.land(&m, &key).is_none() {
            return;
        }
        if let Some(s) = &mut self.sweep {
            if s.landed().is_none() {
                self.sweep = None;
            } else {
                self.set_sweep_speed();
            }
        }
    }

    fn after_step(&mut self) {
        if !self.live.ramping() {
            self.run_up = false; // the ramp has ended: its button goes out
            self.run_down = false;
        }
        if let Some(at) = self.handled_at
            && self.live.t - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in the Python's slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.live.t + duration;
        while self.live.t < end - 1e-9 && self.live.held_at.is_none() {
            self.live.advance((end - self.live.t).min(STEP) + 1e-12);
            self.measure();
            self.after_step();
        }
    }

    /// Set the mounts' sag to what the design target needs (`_on_apply_design`).
    pub fn use_design(&mut self) {
        if let Some(d) = deflection_for(self.state.isolator().speed_hz(), self.state.target / 100.0) {
            self.state.deflection_mm = (1e5 * d).round() / 100.0;
            self.changed(Changed::System);
        }
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let roles: HashMap<String, Color32> = [
            "force",
            "mass.0",
            "mass.1",
            "mass.2",
            "mass.3",
            "mass.4",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "background",
            "energy.potential",
            "energy.dissipated",
            "energy.added",
            "energy.stored",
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
    ) -> bool {
        let l = ui.label(label);
        let speed = (*value).abs().max(range.0.max(1e-3)) * 0.005;
        let r = ui.add(
            egui::DragValue::new(value)
                .range(range.0..=range.1)
                .speed(speed)
                .max_decimals(digits)
                .custom_formatter(move |v, _| box_text(v, digits))
                .custom_parser(box_number)
                .suffix(suffix),
        );
        let name = label.trim_end_matches(':').to_string();
        let r = r.labelled_by(l.id);
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    /// An action that stays on until pressed again (`ActionToggle`), greyed while it has nothing to do: whether it
    /// was clicked.
    fn toggle(ui: &mut egui::Ui, on: bool, texts: (&str, &str), enabled: bool, tip: &str, force: Color32) -> bool {
        let mut now = on;
        let r = ui
            .add_enabled_ui(enabled, |ui| action_toggle(ui, &mut now, texts.0, texts.1, force))
            .inner;
        rich::tip(r, tip);
        now != on
    }

    fn controls(&mut self, ui: &mut egui::Ui, force: Color32) {
        let tip = |k: &str| self.tip(k);
        let tips: HashMap<&str, String> = [
            "mass",
            "rpm",
            "unbalance",
            "block",
            "ramp",
            "run_up",
            "run_down",
            "shaking",
            "mount",
            "deflection",
            "zeta",
            "ratio",
            "stage",
        ]
        .into_iter()
        .map(|k| (k, tip(k)))
        .collect();
        let mut what = None;
        ui.strong("Machine");
        egui::Grid::new("machine").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            if Self::number(ui, "Mass M:", &mut s.mass, (0.1, 1e6), 1, " kg", &tips["mass"]) {
                what = Some(Changed::System);
            }
            if Self::number(ui, "Speed:", &mut s.rpm, (0.0, 1e5), 0, " rpm", &tips["rpm"]) {
                what = Some(Changed::Rpm);
            }
            if Self::number(
                ui,
                "Unbalance mₑe:",
                &mut s.unbalance,
                (0.0, 100.0),
                5,
                " kg·m",
                &tips["unbalance"],
            ) {
                what = Some(Changed::System);
            }
            if Self::number(ui, "Inertia block:", &mut s.block, (0.0, 1e6), 1, " kg", &tips["block"]) {
                what = Some(Changed::System);
            }
            Self::number(ui, "Run up/down in:", &mut s.ramp, (0.1, 600.0), 1, " s", &tips["ramp"]);
        });
        let live = &self.live;
        let up_enabled = self.run_up || live.target < TWO_PI_RPM * self.state.rpm * (1.0 - 1e-9);
        let down_enabled = self.run_down || live.target > 0.0;
        let (mut up, mut down) = (None, None);
        ui.horizontal_wrapped(|ui| {
            let texts = ("Run up", "Running up: click to hold");
            if Self::toggle(ui, self.run_up, texts, up_enabled, &tips["run_up"], force) {
                up = Some(!self.run_up);
            }
            let texts = ("Run down", "Running down: click to hold");
            if Self::toggle(ui, self.run_down, texts, down_enabled, &tips["run_down"], force) {
                down = Some(!self.run_down);
            }
        });
        egui::Grid::new("shaking").num_columns(2).show(ui, |ui| {
            let l = ui.label("What shakes:");
            let before = self.state.shaking;
            let r = egui::ComboBox::from_id_salt("shaking")
                .selected_text(li::SHAKING[before as usize])
                .show_ui(ui, |ui| {
                    for (i, which) in [Shaking::Machine, Shaking::Floor].into_iter().enumerate() {
                        ui.selectable_value(&mut self.state.shaking, which, li::SHAKING[i]);
                    }
                })
                .response
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "What shakes"));
            rich::tip(r, &tips["shaking"]);
            if self.state.shaking != before {
                what = Some(Changed::Shaking);
            }
            ui.end_row();
        });
        ui.separator();
        ui.strong("Mounts");
        let mount = self.state.mount;
        egui::Grid::new("mounts").num_columns(2).show(ui, |ui| {
            let l = ui.label("Kind:");
            let r = egui::ComboBox::from_id_salt("mount")
                .selected_text(mount.label())
                .show_ui(ui, |ui| {
                    for m in Mount::ALL {
                        ui.selectable_value(&mut self.state.mount, m, m.label());
                    }
                })
                .response
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Kind"));
            rich::tip(r, &tips["mount"]);
            if self.state.mount != mount {
                what = Some(Changed::System);
            }
            ui.end_row();
            let s = &mut self.state;
            let mut system = Self::number(
                ui,
                "Static sag δ:",
                &mut s.deflection_mm,
                (0.01, 1000.0),
                2,
                " mm",
                &tips["deflection"],
            );
            system |= Self::number(ui, "Damping ζ:", &mut s.zeta, (0.0, 2.0), 3, "", &tips["zeta"]);
            if mount == Mount::Relaxation {
                system |= Self::number(
                    ui,
                    "Damper's spring N:",
                    &mut s.stiffness_ratio,
                    (0.01, 1000.0),
                    2,
                    " × k",
                    &tips["ratio"],
                );
            }
            if mount == Mount::TwoStage {
                system |= Self::number(
                    ui,
                    "Intermediate mass:",
                    &mut s.stage_mass,
                    (0.01, 100.0),
                    2,
                    " × M",
                    &tips["stage"],
                );
            }
            if system {
                what = Some(Changed::System);
            }
        });
        rich::label(ui, &mount_info(&self.state.isolator()), true);
        if let Some(w) = what {
            self.changed(w);
        }
        if let Some(on) = up {
            self.ramp(true, on);
        }
        if let Some(on) = down {
            self.ramp(false, on);
        }
        ui.separator();
        let runs = self.trial_box.ui(ui, TRIALS_TIP);
        self.act(runs);
        ui.separator();
        let state = self.state.clone();
        if let Some(setup) = self.challenge.ui(ui, &state) {
            self.apply_trial(&setup);
        }
    }

    /// What picking a trial asks of the page.
    fn act(&mut self, runs: Vec<Run>) {
        for run in runs {
            match run {
                Run::Trial(i) => {
                    let t = self.trials[i].clone();
                    self.apply_trial(&t);
                }
                Run::StartPlacing(..) => {
                    self.running = false;
                    self.state.tab = TAB_T; // the plot the line is placed on
                }
                Run::StopPlacing => {}
            }
        }
    }

    // ------------------------------------------------------------- the center

    /// The largest swing and force of the last PEAK_SECONDS: what the drawing's scales fit.
    fn peaks(&self) -> (f64, f64) {
        let live = &self.live;
        let from = live.record.window_start(PEAK_SECONDS);
        let (cx, cf, cu) = (col("x"), col("floor"), col("unbalance"));
        let (mut swing, mut forces) = (0.0f64, 0.0f64);
        for r in live.record.rows.range(from..) {
            swing = swing.max(r[cx].abs());
            forces = forces.max(r[cf].abs()).max(r[cu].abs());
        }
        if live.shaking == Shaking::Floor {
            swing = swing.max(FLOOR_AMPLITUDE);
        }
        if let Some(h) = live.held_at {
            swing = swing.max(h.abs());
        }
        (swing.max(1e-6), forces.max(1e-6))
    }

    /// What the drawing shows: now, or at the scrubbed instant.
    fn drawn_state(&self, scrubbed: Option<f64>) -> State {
        let live = &self.live;
        let floor = live.shaking == Shaking::Floor; // the floor shaking, the unbalance is stopped
        match scrubbed {
            Some(s) => {
                let at = |c: &str| live.record.interp(col(c), s).unwrap_or(0.0);
                State {
                    x: at("x"),
                    stage: at("stage"),
                    phase: if floor { 0.0 } else { at("phase") },
                    floor: at("floor"),
                    force: at("unbalance"),
                    g: at("g"),
                }
            }
            None => {
                let [f, g, _] = live.inputs();
                State {
                    x: live.x(),
                    stage: if live.iso.mount == Mount::TwoStage {
                        live.z[1]
                    } else {
                        0.0
                    },
                    phase: if floor { 0.0 } else { live.phase },
                    floor: live.floor_force(),
                    force: f,
                    g,
                }
            }
        }
    }

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let scrubbed = self.scrub.filter(|t| *t < self.live.t - 1e-9);
        let (swing, forces) = self.peaks();
        self.view.set_scale(swing, forces);
        self.view.state = self.drawn_state(scrubbed);
        let fb = li::free_body(&self.live, Some(&mut self.arrows), Some(&mut self.floor_arrows));
        let t = self.live.t;
        if !self.running
            || t - self.sizes_at >= TEXT_EVERY
            || self.sizes.len() != plane_body::rows(&fb).len()
            || t < self.sizes_at
        {
            self.sizes = plane_body::sizes(&fb);
            self.sizes_at = t;
        }
        // the Python's center column: the body 3 parts, each time plot 2, the readout below
        let height = (ui.available_height() * 0.36).clamp(200.0, 400.0);
        let body_paint = Paint {
            structure: paint("structure"),
            mass: paint("mass.0"),
            stage: paint("mass.1"),
            grey: paint("grey"),
            muted: paint("muted"),
            strong: paint("strong"),
            force: paint("force"),
            background: paint("background"),
        };
        let width = ui.available_width();
        let did = ui
            .horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let did = ui
                    .allocate_ui(egui::vec2(0.5 * width, height), |ui| {
                        self.view.ui(ui, height, &body_paint)
                    })
                    .inner;
                ui.add(egui::Separator::default().vertical().spacing(0.0));
                ui.allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                    free_body_columns(
                        ui,
                        height,
                        &fb,
                        &self.sizes,
                        "The forces on the machine",
                        FORCES_FBD_TIP,
                        paint,
                    )
                });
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
            // the Python's name for it: "Speed" is the machine's here
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Playback speed"));
            ui.label(self.clock(scrubbed));
        });
        let rest = ui.available_height() - 2.0 * ui.spacing().item_spacing.y - READOUT_PX;
        let h = (rest / 2.0).max(90.0);
        self.strips(ui, h, paint, scrubbed);
        rich::label(ui, &self.readout(), false);
    }

    /// The run's clock: its time and speed, ▲ or ▼ while it ramps.
    pub fn clock(&self, scrubbed: Option<f64>) -> String {
        let live = &self.live;
        if let Some(s) = scrubbed {
            return format!("t = {} s (paused at {} s)", number(s, 4), number(live.t, 4));
        }
        let way = if !live.ramping() {
            ""
        } else if live.target > live.omega {
            " ▲"
        } else {
            " ▼"
        };
        format!("t = {} s, {:.0} rpm{way}", number(live.t, 4), 60.0 * live.speed_hz())
    }

    fn hand(&mut self, did: Vec<Did>) {
        for d in did {
            match d {
                Did::Grabbed => {
                    self.scrub = None;
                    self.handled();
                    let x = self.live.x();
                    self.live.hold(x);
                }
                Did::Pulled(x) => self.live.hold(x),
                Did::LetGo => {
                    self.live.let_go();
                    self.running = true; // a pluck sets it going
                }
                Did::GripTaken(name) => self.grip_start = *Field::named(name).get(&mut self.state),
                Did::GripMoved(name, distance) => {
                    let grip = grips()
                        .into_iter()
                        .find(|g| g.name == name)
                        .expect("a grip of the page's");
                    *Field::named(name).get(&mut self.state) = grip.dragged(self.grip_start, distance);
                    self.changed(Changed::System);
                }
            }
        }
    }

    fn strips(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let live = &self.live;
        let end = live.t;
        let from = live.record.window_start(STRIP_SECONDS);
        let t: Vec<f64> = live.record.t.range(from..).copied().collect();
        let floor_shakes = live.shaking == Shaking::Floor;
        let column = |c: &str| Curve::new(t.clone(), live.record.column(col(c), from));
        let (x, g, floor) = (column("x"), column("g"), column("floor"));
        let unbalance = if floor_shakes {
            Curve::empty()
        } else {
            column("unbalance")
        };
        let (x0, x1) = ((end - STRIP_SECONDS).max(0.0), end.max(STRIP_SECONDS));
        let marks: Vec<f64> = live
            .edits
            .iter()
            .copied()
            .filter(|m| *m > end - STRIP_SECONDS)
            .collect();
        let lin = (false, false);
        let scrub_at = scrubbed.or(self.scrub);
        let mark = |p: &mut egui_plot::PlotUi| {
            for m in &marks {
                p.vline(
                    VLine::new("change", *m)
                        .color(paint("faint"))
                        .style(egui_plot::LineStyle::Dashed { length: 5.0 }),
                );
            }
            if let Some(s) = scrub_at {
                p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
            }
        };
        // 1 px, as the Python's: the 25 Hz bands are dense
        let response = still(ui, "strip", h, "Time (s)", "Displacement (m)").show(ui, |p| {
            p.set_plot_bounds_x(x0..=x1);
            if floor_shakes {
                p.line(line("the floor", &g, paint("grey"), 1.0, lin));
            }
            p.line(line("the machine", &x, paint("mass.0"), 1.0, lin));
            mark(p);
            (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
        });
        if let Some(s) = scrub_at {
            plots::scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        rich::tip(response.response.clone(), STRIP_TIP);
        let first = response.inner;
        let response = still(ui, "force strip", h, "Time (s)", "Force (N)")
            .legend_top_left()
            .show(ui, |p| {
                p.set_plot_bounds_x(x0..=x1);
                p.line(line("unbalance (rigid mount)", &unbalance, paint("grey"), 1.0, lin));
                p.line(line("on the floor", &floor, paint("force"), 1.0, lin));
                mark(p);
                (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
            });
        rich::tip(response.response.clone(), FORCES_TIP);
        for (pointer, pressed) in [first, response.inner] {
            if pressed
                && !self.running
                && let Some(at) = pointer
                && let Some(first) = live.record.t.front()
            {
                self.scrub = Some(at.x.clamp(first.max(end - STRIP_SECONDS), end));
            }
        }
    }

    /// What shakes it now, at the speed now: the unbalance's force, or the floor's motion (`_input_text`).
    fn input_text(&self) -> String {
        let live = &self.live;
        if live.shaking == Shaking::Floor {
            return format!(
                "the floor moves ±{} at {} Hz",
                fmt(FLOOR_AMPLITUDE, "m"),
                number(live.speed_hz(), 3)
            );
        }
        format!(
            "the unbalance pulls ±{} (mₑeΩ²)",
            fmt(live.iso.force_at(live.speed_hz()), "N")
        )
    }

    /// The readout under the plots (`_show_readout`).
    pub fn readout(&self) -> String {
        let live = &self.live;
        if let Some(h) = live.held_at {
            return format!(
                "Held at x = {}: let go and it rings on its mounts.",
                vib_models::text::fmt_with(h, "m", 3, "", "n", false)
            );
        }
        let rpm = 60.0 * live.speed_hz();
        if live.ramping() {
            let way = if live.target > live.omega { "up" } else { "down" };
            return format!("Running {way}: {rpm:.0} rpm; {}.", self.input_text());
        }
        if rpm <= 0.0 {
            return "Stopped. Pull the machine and let go, or Run up.".into();
        }
        let f = live.speed_hz();
        let points = self.recorder.current(&self.point_key());
        match points.iter().rev().find(|p| (p.freq_hz - f).abs() <= 1e-6 * f) {
            Some(p) => {
                let iso = vib_models::isolation::Isolator {
                    rpm,
                    ..self.state.isolator()
                };
                steady_note(&iso, p.response.norm(), live.shaking)
            }
            None => format!(
                "At {rpm:.0} rpm, {}: waiting for the mounts' own ring to die away…",
                self.input_text()
            ),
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
            TAB_T => self.t_tab(ui, paint),
            TAB_FORCE => self.force_tab(ui, paint),
            TAB_CHART => self.chart_tab(ui, paint),
            _ => {
                rich::label(
                    ui,
                    "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run bar, or F1.</p>",
                    false,
                );
            }
        }
    }

    fn placement_span(&self) -> Option<(f64, f64)> {
        let i = self.trial_box.asking?;
        match &self.trial_box.asks[i] {
            Some(Ask::Placement { span, .. }) => Some(*span),
            _ => None,
        }
    }

    fn t_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let theory_tip = self.tip("theory");
        ui.horizontal_wrapped(|ui| {
            let sweeping = self.sweep.is_some();
            let texts = ("Sweep", "Sweeping: click to stop");
            if Self::toggle(ui, sweeping, texts, true, SWEEP_TIP, paint("force")) {
                self.set_sweep(!sweeping);
            }
            if ui
                .button("Clear points")
                .on_hover_text("Forget the measured points.")
                .clicked()
            {
                self.recorder.clear();
            }
            let r = ui.checkbox(&mut self.state.theory, "Show the theory");
            rich::tip(r, &theory_tip);
        });
        let v = t_view(&self.state, &self.recorder.points, self.state.theory);
        let fn_hz = self.state.isolator().natural_hz();
        let placing = self.trial_box.placing.and_then(|_| self.placement_span());
        let guessed = self.trial_box.guessed;
        let ll = (true, true);
        let (lx, ly) = ((RATIOS.0.log10(), RATIOS.1.log10()), T_RANGE);
        let speed = v.speed.clamp(RATIOS.0, RATIOS.1).log10();
        let h = (ui.available_height() - 70.0).max(200.0);
        let response = still(ui, "transmissibility", h, "Frequency / fₙ", "Transmissibility T")
            .logs(true, true)
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(lx.0..=lx.1);
                if let Some((lo, hi)) = placing {
                    // the curves and points hidden while the reader guesses
                    p.set_plot_bounds_y(lo.log10()..=hi.log10());
                } else {
                    p.set_plot_bounds_y(ly.0..=ly.1);
                    p.hline(HLine::new("", 0.0).color(paint("faint")).width(1.0));
                    p.vline(
                        VLine::new("", 2f64.sqrt().log10())
                            .color(paint("faint"))
                            .width(1.0)
                            .style(egui_plot::LineStyle::Dotted { spacing: 3.0 }),
                    );
                    for (curve, z) in v.family.iter().zip(FAMILY) {
                        let role = if z > 0.0 { "grey" } else { "faint" };
                        p.line(line("", curve, paint(role), 1.0, ll));
                    }
                    p.line(line("", &v.isolator, paint("mass.0"), 2.5, ll));
                    p.points(dots("", &v.earlier, paint("faint"), 3.0, true, ll));
                    p.points(dots("the machine shaking", &v.machine, paint("mass.0"), 4.5, true, ll));
                    p.points(
                        dots("the floor shaking", &v.floor, paint("mass.1"), 5.5, true, ll).shape(MarkerShape::Diamond),
                    );
                    p.vline(VLine::new("", speed).color(paint("force")).width(2.0));
                }
                if let Some(g) = self.trial_box.placing.or(guessed) {
                    p.hline(
                        HLine::new("your guess", g.log10())
                            .color(paint("strong"))
                            .width(2.0)
                            .style(egui_plot::LineStyle::Dashed { length: 6.0 }),
                    );
                }
                let r = p.response();
                let line_x = p.screen_from_plot(PlotPoint::new(speed, ly.1)).x;
                let near = r
                    .interact_pointer_pos()
                    .is_some_and(|at| (at.x - line_x).abs() <= LINE_REACH_PX);
                let top = p.screen_from_plot(PlotPoint::new(speed, ly.0 + 0.92 * (ly.1 - ly.0)));
                (
                    p.pointer_coordinate(),
                    r.drag_started(),
                    r.dragged() || r.clicked(),
                    r.drag_stopped(),
                    near,
                    top,
                )
            });
        let (pointer, started, pressed, stopped, near, top) = response.inner;
        if placing.is_none() {
            // the ◀▶ grip near the line's top, as the Python's DragLine marks it
            ui.painter().text(
                top,
                egui::Align2::CENTER_CENTER,
                "◀▶",
                egui::FontId::proportional(10.0),
                paint("force"),
            );
        }
        let tip = if near || self.dragging_speed {
            SPEED_LINE_TIP
        } else {
            TR_TIP
        };
        rich::tip(response.response.clone(), tip);
        if let Some((lo, hi)) = placing {
            if pressed && let Some(at) = pointer {
                self.trial_box.placing = Some(10f64.powf(at.y).clamp(lo, hi));
            }
        } else {
            if started && near {
                self.dragging_speed = true;
            }
            if self.dragging_speed
                && pressed
                && let Some(at) = pointer
            {
                let ratio = 10f64.powf(at.x).clamp(RATIOS.0, RATIOS.1);
                self.state.rpm = (60.0 * ratio * fn_hz).round();
                self.changed(Changed::Rpm);
            }
        }
        if stopped {
            self.dragging_speed = false;
        }
        rich::label(ui, &v.note, true);
    }

    /// Each whole turn's largest force on the floor (or motion of the machine) since the last change, by speed.
    fn force_turns(&self) -> (Vec<f64>, Vec<f64>) {
        let r = &self.live.record;
        let i = r.t.partition_point(|t| *t < self.force_since);
        let out = if self.live.shaking == Shaking::Floor {
            "x"
        } else {
            "floor"
        };
        li::by_speed(
            &r.column(col("speed"), i),
            &r.column(col("phase"), i),
            &r.column(col(out), i),
        )
    }

    fn force_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let theory_tip = self.tip("theory");
        ui.horizontal_wrapped(|ui| {
            let r = ui.checkbox(&mut self.state.theory, "Show the theory");
            rich::tip(r, &theory_tip);
        });
        let state = IsolationTrial {
            shaking: self.live.shaking,
            ..self.state.clone()
        };
        let (rpm, peaks) = self.force_turns();
        let v = force_view(&state, &rpm, &peaks, state.theory);
        let fn_rpm = 60.0 * self.state.isolator().natural_hz();
        let ly = (false, true);
        let h = (ui.available_height() - 70.0).max(200.0);
        let y = format!("{} ({})", v.title, v.unit);
        let response = still(ui, "floor force", h, "Speed (rpm)", &y)
            .logs(false, true)
            .legend_top_left()
            .show(ui, |p| {
                p.set_plot_bounds_x(v.rpm_range.0..=v.rpm_range.1);
                p.line(dashed("rigid mount (mₑeΩ²)", &v.rigid, paint("grey"), 1.5, ly));
                p.line(line("", &v.theory, paint("mass.0"), 1.5, ly));
                p.line(line("on these mounts", &v.built, paint("force"), 2.5, ly));
                p.vline(
                    VLine::new("", fn_rpm)
                        .color(paint("faint"))
                        .width(1.0)
                        .style(egui_plot::LineStyle::Dotted { spacing: 3.0 }),
                );
            });
        rich::tip(response.response, FORCE_TIP);
        rich::label(ui, &v.note, true);
    }

    fn chart_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let iso = self.state.isolator();
        ui.strong("Design");
        let target_tip = self.tip("target");
        egui::Grid::new("design").num_columns(2).show(ui, |ui| {
            Self::number(
                ui,
                "Isolation wanted:",
                &mut self.state.target,
                (1.0, 99.99),
                2,
                " %",
                &target_tip,
            );
        });
        rich::label(ui, &design_note(&iso, self.state.target / 100.0), true);
        if ui
            .button("Use that sag")
            .on_hover_text(
                "Set the mounts' static deflection to the one the target needs (for undamped single-stage mounts).",
            )
            .clicked()
        {
            self.use_design();
        }
        let ch = chart(&self.state.isolator());
        let ll = (true, true);
        let h = (ui.available_height() - 50.0).max(200.0);
        let response = still(ui, "design chart", h, "Speed (rpm)", "Static deflection (mm)")
            .logs(true, true)
            .legend()
            .x_unprefixed()
            .show(ui, |p| {
                for (i, (curve, level)) in ch.levels.iter().zip(CHART_LEVELS).enumerate() {
                    let name = format!("{} %", number(100.0 * level, 4));
                    p.line(line(&name, curve, paint(&format!("mass.{i}")), 2.0, ll));
                }
                p.points(dots("", &ch.now, paint("strong"), 6.0, true, ll));
            });
        rich::tip(response.response, CHART_TIP);
        rich::label(ui, &ch.note, true);
    }
}

impl Default for IsolationPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for IsolationPage {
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
        self.apply_trial(&IsolationTrial::default());
        self.state.tab = tab;
        self.trial_box.unpick();
        self.challenge.clear();
    }

    fn can_pluck(&self) -> bool {
        true
    }

    fn pluck_hold(&mut self) {
        self.hand(vec![Did::Grabbed, Did::Pulled(PLUCK_M)]);
    }

    fn pluck_release(&mut self) {
        self.hand(vec![Did::LetGo]);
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
        self.state.tab = i.min(TABS.len() - 1);
    }

    fn practice_state(&self) -> Option<&dyn std::any::Any> {
        Some(&self.state)
    }

    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<IsolationTrial>()
            .expect("Vibration isolation's setup is its state");
        self.apply_trial(t);
    }

    fn take_solved(&mut self) -> Option<String> {
        self.challenge.take_solved()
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
        self.measure();
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("isolation controls")
            .resizable(true)
            .default_size(270.0)
            .size_range(220.0..=380.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui, paint("force")));
            });
        present::right("isolation tabs")
            .resizable(true)
            .default_size(430.0)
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

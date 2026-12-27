//! Rigid body on mounts, ported (#689 item 14, port step 3): a box on four mounts carrying a spinning disc, live in
//! all six of its degrees of freedom, as `gui/rigid_mounts.py` is. The box and its run are
//! `vib_models::live_mounts`'; what each panel shows is `vib_models::mounts_views`' (golden-checked against the
//! Python); this binds the controls to the state (`MountsTrial`) and draws.
//!
//! Left: the box (its mass, size and where its center of mass sits), the mounts (their spacing, depth, tilt,
//! stiffness and damping, and whether they're focused), the disc (its load, speed, axis and inertia, Run up / Run
//! down), then the Things to try (`native/data/mounts_page.json`, the Python's). Center: the box in 3D
//! (`mounts_drawn::MountView`: turn it, pull it and let go, or drag its grips as it runs) beside the forces on it,
//! the run's clock, the six modes at the speed now (click a row to let the box go in that mode), the box's
//! translations and turns against time with each change marked, and what it's doing now. Right: the Frequencies the
//! reader lands by changing the box, the Elastic center from the front and the side, the Floor force built as the
//! speed runs up and down, and Theory, which points to the notes.
//!
//! Working on it: `tests/mounts_page.rs` runs it headless (a mode let go from the table, a pull, the grips, a run up
//! building the floor force, points landing, every control named).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32, FontId, Sense, Stroke, vec2};
use egui_plot::{MarkerShape, VLine};
use serde_json::Value;
use vib_models::free_body::ArrowScale;
use vib_models::grips::Grip;
use vib_models::live_mounts::{self as lm, LiveMounts, by_speed, col};
use vib_models::mounts_trials::{Against, MountsTrial, Start, TAB_CENTRE, TAB_FORCE, TAB_FREQUENCIES};
use vib_models::mounts_views::{
    ModesView, Point, centre_view, focus_note, force_view, free_body, frequencies_view, magnification, modes_view,
    point, readout,
};
use vib_models::plot::Curve;
use vib_models::rigid_mounts::{DOF, Excitation, TWO_PI, elastic_centre};
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number};

use crate::controls::action_toggle;
use crate::data::ThemeData;
use crate::look::color;
use crate::mounts_drawn::{MountDid, MountView, MountsPaint, SPRING, Shown, forces_ui};
use crate::page::Page;
use crate::plots::{self, dashed, dots, line, pieces, still};
use crate::present;
use crate::rich;
use crate::sdof_page::speed_text;
use crate::trials::{Ask, Run, TrialBox};

pub(crate) const DATA: &str = include_str!("../../data/mounts_page.json");
pub const TABS: [&str; 4] = ["Frequencies", "Elastic center", "Floor force", "Theory"];
pub use crate::sdof_page::SPEEDS;
pub const STRIP_SECONDS: f64 = 6.0; // the time plots' window
pub const RELEASE: f64 = 0.005; // m: a mode let go with its farthest corner this far from rest
const FORCE_EVERY: f64 = 0.1; // s of run between the Floor force tab's note's rewrites
const TABLE_EVERY: f64 = 0.2; // s of run between the modes table's updates while the speed changes
const SPEED_POINT: f64 = 0.01; // against the speed: a point lands each time it has moved this fraction
const STEP: f64 = 0.05; // s: a test's step's slice (LivePage's)
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const TWO_PI_RPM: f64 = TWO_PI / 60.0;
const READOUT_PX: f32 = 34.0; // the readout under the plots: two lines

const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the notes. Once you've handled \
the box, some ask you to predict what you'll see first.</p>";
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
bar, or F1.</p>";

/// A trial from the exported JSON (`core/plain.py`'s form of `MountsTrial`).
pub fn trial(v: &Value) -> MountsTrial {
    let d = MountsTrial::default();
    let f = |k: &str, dv: f64| v[k].as_f64().unwrap_or(dv);
    MountsTrial {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        mass: f("mass", d.mass),
        length: f("length", d.length),
        width: f("width", d.width),
        height: f("height", d.height),
        offset: f("offset", d.offset),
        span: f("span", d.span),
        track: f("track", d.track),
        drop: f("drop", d.drop),
        tilt: f("tilt", d.tilt),
        stiffness: f("stiffness", d.stiffness),
        shear_ratio: f("shear_ratio", d.shear_ratio),
        zeta: f("zeta", d.zeta),
        excitation: if v["excitation"].as_str() == Some("TORQUE") {
            Excitation::Torque
        } else {
            Excitation::Unbalance
        },
        rpm: f("rpm", d.rpm),
        unbalance: f("unbalance", d.unbalance),
        torque: f("torque", d.torque),
        at_x: f("at_x", d.at_x),
        at_z: f("at_z", d.at_z),
        crank: f("crank", d.crank),
        spin_inertia: f("spin_inertia", d.spin_inertia),
        ramp: f("ramp", d.ramp),
        against: v["against"].as_str().and_then(Against::from_name).unwrap_or(d.against),
        curves: v["curves"].as_bool().unwrap_or(false),
        theory: v["theory"].as_bool().unwrap_or(false),
        tab: v["tab"].as_u64().map_or(d.tab, |t| t as usize),
        start: match v["start"].as_u64() {
            Some(0) => Some(Start::Run),
            Some(1) => Some(Start::RunUp),
            _ => None,
        },
        release: v["release"].as_u64().map(|r| r as usize),
    }
}

/// A value rounded to `digits` decimals, as a spin box holding it shows it (`set_quietly`).
fn boxed(value: f64, digits: i32) -> f64 {
    let k = 10f64.powi(digits);
    (value * k).round() / k
}

/// The grip that sets the mass (`GRIPS`).
fn mass_grip() -> Grip {
    Grip::new("mass", 0.5, 1000.0, 0.15, 0.0)
}

/// A number box's row: its label, the value it sets, box units a state unit, its range, decimals, suffix and tip's key.
type Row<'a> = (&'a str, &'a mut f64, f64, (f64, f64), usize, &'a str, &'a str);

/// What a control changed this frame.
#[derive(Clone, Copy, PartialEq)]
enum Changed {
    System,
    Rpm,
    Points,
}

pub struct MountsPage {
    pub live: LiveMounts,
    pub points: Vec<Point>,
    pub state: MountsTrial, // the controls' values: what Defaults and a practice spec read
    pub trials: Vec<MountsTrial>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub view: MountView,
    pub speed: usize,
    pub run_up: bool, // lit while the speed climbs
    pub run_down: bool,
    pub magnification: f64,
    arrows: ArrowScale,
    handled_at: Option<f64>,
    grip_start: Option<MountsTrial>,
    pull_from: Option<Vec<f64>>,
    table: Option<ModesView>,
    tabled_at: f64,
    tabled_rpm: f64,
    pointed_rpm: f64,
    force_note: String,
    forced_at: f64,
    force_since: f64, // the Floor force tab's turns start here: the last run up or down
    budget: Budget,
    pub scrub: Option<f64>,
}

impl MountsPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/mounts_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<MountsTrial> = list.iter().map(trial).collect();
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
        let state = MountsTrial::default();
        let mut page = Self {
            live: LiveMounts::new(state.layout(), state.drive(), lm::CAPACITY),
            points: Vec::new(),
            state,
            trials,
            trial_box,
            tips,
            running: false,
            view: MountView::default(),
            speed: 3,
            run_up: false,
            run_down: false,
            magnification: 1.0,
            arrows: ArrowScale::new(1.0),
            handled_at: None,
            grip_start: None,
            pull_from: None,
            table: None,
            tabled_at: -1.0,
            tabled_rpm: -1.0,
            pointed_rpm: -1.0,
            force_note: String::new(),
            forced_at: -1.0,
            force_since: 0.0,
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

    /// A setup: the box, mounts and disc as it says, the run from rest, then set going as it says (`apply_trial`).
    pub fn apply_trial(&mut self, t: &MountsTrial) {
        self.state = MountsTrial {
            name: String::new(),
            note: String::new(),
            start: None, // what the controls hold: how it starts is the trial's
            release: None,
            ..t.clone()
        };
        self.points.clear();
        self.push_system();
        self.reset_run();
        self.handled_at = None;
        if let Some(mode) = t.release {
            self.live.set_speed(t.rpm, 0.0);
            let _ = self.live.release(mode, RELEASE);
            self.live.edits.clear();
            self.running = true;
        } else if t.start == Some(Start::Run) {
            self.live.set_speed(t.rpm, 0.0);
            self.live.edits.clear();
            self.running = true;
        } else if t.start == Some(Start::RunUp) {
            self.live.set_speed(t.rpm, t.ramp);
            self.run_up = true;
            self.live.edits.clear();
            self.running = true;
        }
        self.draw_table();
    }

    /// Back to rest at t = 0, the disc stopped, waiting for Start or Run up; the landed points kept (`reset`).
    fn reset_run(&mut self) {
        self.live.reset();
        self.live.set_speed(0.0, 0.0);
        self.run_up = false;
        self.run_down = false;
        self.live.edits.clear();
        self.arrows.reset();
        self.magnification = 1.0;
        self.forced_at = -1.0;
        self.force_since = 0.0;
        self.scrub = None;
        self.budget.forget();
        self.running = false;
        self.draw_table();
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t);
        }
    }

    /// The live box to the controls: a live change by `rigid_mounts::carry`'s rules (`_push_system`).
    fn push_system(&mut self) {
        self.live.set_layout(self.state.layout());
        self.live.set_drive(self.state.drive());
        self.land(None);
        self.draw_table();
    }

    /// A point on the Frequencies tab for the system now, unless one's there (`_land`).
    fn land(&mut self, rpm: Option<f64>) {
        let state = match rpm {
            Some(r) if self.state.against == Against::Speed => self.state.with_value(r),
            _ => self.state.clone(),
        };
        let Ok(p) = point(&state) else { return };
        let there = self
            .points
            .iter()
            .any(|q| q.key == p.key && (q.x - p.x).abs() <= 1e-9 * p.x.abs().max(1.0));
        if !there {
            self.points.push(p);
        }
    }

    pub fn clear_points(&mut self) {
        self.points.clear();
        self.land(None);
    }

    /// The modes table at the speed now (`_draw_table`).
    fn draw_table(&mut self) {
        self.tabled_at = self.live.t;
        self.tabled_rpm = self.live.rpm();
        self.table = modes_view(&self.state, self.live.rpm()).ok();
    }

    /// What a control's change does (`_on_field`).
    fn changed(&mut self, what: Changed) {
        match what {
            Changed::System => {
                self.handled();
                self.push_system();
            }
            Changed::Rpm => {
                self.handled();
                let rpm = self.state.rpm;
                let live = &mut self.live;
                if live.target > 0.0 && !self.run_down {
                    if self.run_up && live.rate > 0.0 {
                        // climbing: on to the new speed at the same rate
                        let seconds = (TWO_PI_RPM * rpm - live.omega).abs() / live.rate;
                        live.set_speed(rpm, seconds);
                    } else {
                        live.set_speed(rpm, 0.0); // running: at once, the angle running on
                    }
                }
                self.land(None);
                self.draw_table();
            }
            Changed::Points => self.land(None),
        }
    }

    /// Run up (`up`) or down over the ramp's time from the speed now (`on`), or hold the speed it's at (`_ramp`).
    pub fn ramp(&mut self, up: bool, on: bool) {
        self.handled();
        if up {
            self.run_up = on;
        } else {
            self.run_down = on;
        }
        let now = self.live.rpm();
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
        self.live.set_speed(rpm, self.state.ramp * (rpm - now).abs() / full);
        self.force_since = self.live.t;
        if !self.live.ramping() {
            self.run_up = false;
            self.run_down = false;
        }
        self.running = true;
    }

    /// Let the box go in mode `row`, its farthest corner RELEASE from rest (`_on_row`).
    pub fn release(&mut self, row: usize) {
        self.handled();
        self.scrub = None;
        let _ = self.live.release(row, RELEASE);
        self.magnification = magnification(&self.live);
        self.running = true;
    }

    /// The table, and the point against the speed, as the disc runs up or down (`_measure`).
    fn measure(&mut self) {
        let rpm = self.live.rpm();
        let moved = (rpm - self.tabled_rpm).abs() > (SPEED_POINT * self.tabled_rpm).max(1.0);
        if moved && self.live.t - self.tabled_at >= TABLE_EVERY {
            self.draw_table();
        }
        if self.state.against == Against::Speed
            && self.state.spin_inertia > 0.0
            && (rpm - self.pointed_rpm).abs() > (SPEED_POINT * self.pointed_rpm).max(10.0)
        {
            self.pointed_rpm = rpm;
            self.land(Some(rpm));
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
        while self.live.t < end - 1e-9 && !self.live.held {
            self.live.advance((end - self.live.t).min(STEP) + 1e-12);
            self.measure();
        }
        self.after_step();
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
            "mass.5",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "fit",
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

    /// A number box, in the box's unit (`k` box units a state unit): whether it changed.
    #[allow(clippy::too_many_arguments)]
    fn number(
        ui: &mut egui::Ui,
        label: &str,
        value: &mut f64,
        k: f64,
        range: (f64, f64),
        digits: usize,
        suffix: &str,
        tip: &str,
    ) -> bool {
        let v = ui.visuals();
        let job = rich::job(label, v.text_color(), v.strong_text_color(), f32::INFINITY);
        let l = ui.add(egui::Label::new(job).extend());
        let mut shown = *value * k;
        let speed = shown.abs().max(range.0.abs().max(1e-3)) * 0.005;
        let r = ui.add(
            egui::DragValue::new(&mut shown)
                .range(range.0..=range.1)
                .speed(speed)
                .max_decimals(digits)
                .custom_formatter(move |v, _| box_text(v, digits))
                .custom_parser(box_number)
                .suffix(suffix),
        );
        let name = rich::plain(label).trim_end_matches(':').to_string();
        let r = r.labelled_by(l.id);
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        if changed {
            *value = shown / k;
        }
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
        let tips: HashMap<String, String> = self.tips.clone();
        let tip = |k: &str| tips.get(k).cloned().unwrap_or_default();
        let mut what = None;
        let mut set = |w: Changed| what = Some(w);
        ui.strong("Box");
        egui::Grid::new("box").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            let rows: [Row; 5] = [
                ("Mass m:", &mut s.mass, 1.0, (0.5, 1000.0), 1, " kg", "mass"),
                ("Length l:", &mut s.length, 1e3, (50.0, 3000.0), 0, " mm", "length"),
                ("Width w:", &mut s.width, 1e3, (50.0, 3000.0), 0, " mm", "width"),
                ("Height h:", &mut s.height, 1e3, (50.0, 3000.0), 0, " mm", "height"),
                (
                    "Center of mass ahead:",
                    &mut s.offset,
                    1e3,
                    (-1000.0, 1000.0),
                    1,
                    " mm",
                    "offset",
                ),
            ];
            for (label, value, k, range, digits, suffix, key) in rows {
                if Self::number(ui, label, value, k, range, digits, suffix, &tip(key)) {
                    set(Changed::System);
                }
            }
        });
        ui.separator();
        ui.strong("Mounts");
        egui::Grid::new("mounts").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            let rows: [Row; 7] = [
                (
                    "Fore and aft, half s<sub>x</sub>:",
                    &mut s.span,
                    1e3,
                    (10.0, 3000.0),
                    0,
                    " mm",
                    "span",
                ),
                (
                    "Either side, half s<sub>y</sub>:",
                    &mut s.track,
                    1e3,
                    (10.0, 3000.0),
                    0,
                    " mm",
                    "track",
                ),
                (
                    "Below the center of mass d:",
                    &mut s.drop,
                    1e3,
                    (-500.0, 500.0),
                    1,
                    " mm",
                    "drop",
                ),
                (
                    "Tilt toward the middle β:",
                    &mut s.tilt,
                    1.0,
                    (0.0, 80.0),
                    2,
                    "°",
                    "tilt",
                ),
                (
                    "Stiffness along, k<sub>a</sub>:",
                    &mut s.stiffness,
                    1e-3,
                    (0.1, 1e5),
                    1,
                    " kN/m",
                    "stiffness",
                ),
                (
                    "Across over along, ρ<sub>s</sub>:",
                    &mut s.shear_ratio,
                    1.0,
                    (0.01, 1.0),
                    2,
                    "",
                    "shear",
                ),
                ("Damping ζ:", &mut s.zeta, 1.0, (0.0, 1.0), 3, "", "zeta"),
            ];
            for (label, value, k, range, digits, suffix, key) in rows {
                if Self::number(ui, label, value, k, range, digits, suffix, &tip(key)) {
                    set(Changed::System);
                }
            }
        });
        rich::label(ui, &focus_note(&self.state), true);
        ui.separator();
        ui.strong("Disc");
        egui::Grid::new("disc").num_columns(2).show(ui, |ui| {
            let l = ui.label("Load:");
            let before = self.state.excitation;
            let r = egui::ComboBox::from_id_salt("load")
                .selected_text(before.label())
                .show_ui(ui, |ui| {
                    for e in Excitation::ALL {
                        ui.selectable_value(&mut self.state.excitation, e, e.label());
                    }
                })
                .response
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Load"));
            rich::tip(r, &tip("excitation"));
            if self.state.excitation != before {
                set(Changed::System);
            }
            ui.end_row();
            let s = &mut self.state;
            if Self::number(ui, "Speed:", &mut s.rpm, 1.0, (0.0, 20000.0), 0, " rpm", &tip("rpm")) {
                set(Changed::Rpm);
            }
            let load = if s.excitation == Excitation::Unbalance {
                (
                    "Unbalance mₑe:",
                    &mut s.unbalance,
                    1e3,
                    (0.0, 1000.0),
                    2,
                    " kg·mm",
                    "unbalance",
                )
            } else {
                ("Torque τ:", &mut s.torque, 1.0, (0.0, 1e5), 1, " N·m", "torque")
            };
            let rows: [Row; 3] = [
                load,
                ("Axis tilt γ:", &mut s.crank, 1.0, (-80.0, 80.0), 1, "°", "crank"),
                (
                    "Its inertia J<sub>p</sub>:",
                    &mut s.spin_inertia,
                    1.0,
                    (0.0, 10.0),
                    3,
                    " kg·m²",
                    "spin",
                ),
            ];
            for (label, value, k, range, digits, suffix, key) in rows {
                if Self::number(ui, label, value, k, range, digits, suffix, &tip(key)) {
                    set(Changed::System);
                }
            }
            Self::number(
                ui,
                "Run up/down in:",
                &mut s.ramp,
                1.0,
                (0.1, 600.0),
                1,
                " s",
                &tip("ramp"),
            );
        });
        let live = &self.live;
        let up_enabled = self.run_up || live.target < TWO_PI_RPM * self.state.rpm * (1.0 - 1e-9);
        let down_enabled = self.run_down || live.target > 0.0;
        let (mut up, mut down) = (None, None);
        ui.horizontal_wrapped(|ui| {
            let texts = ("Run up", "Running up: click to hold");
            if Self::toggle(ui, self.run_up, texts, up_enabled, &tip("run_up"), force) {
                up = Some(!self.run_up);
            }
            let texts = ("Run down", "Running down: click to hold");
            if Self::toggle(ui, self.run_down, texts, down_enabled, &tip("run_down"), force) {
                down = Some(!self.run_down);
            }
        });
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
    }

    /// What picking a trial asks of the page.
    fn act(&mut self, runs: Vec<Run>) {
        for run in runs {
            if let Run::Trial(i) = run {
                let t = self.trials[i].clone();
                self.apply_trial(&t);
            }
        }
    }

    // ------------------------------------------------------------- the center

    /// The box's motion and the disc's angle: now, or at the scrubbed instant.
    fn motion(&self, scrubbed: Option<f64>) -> ([f64; 6], f64) {
        let live = &self.live;
        match scrubbed {
            Some(s) => {
                let at = |c: &str| live.record.interp(col(c), s).unwrap_or(0.0);
                (DOF.map(at), at("phase"))
            }
            None => {
                let q = live.q();
                ([q[0], q[1], q[2], q[3], q[4], q[5]], live.phase)
            }
        }
    }

    /// Where the box's view (in `rect`) draws a grip, or the box itself ("box"): what a test presses.
    pub fn press_point(&self, rect: egui::Rect, name: &str) -> egui::Pos2 {
        let (q, phase) = self.motion(None);
        let layout = self.live.layout;
        let (centre, _) = elastic_centre(&layout.mounts());
        let shown = Shown {
            layout: &layout,
            drive: &self.live.drive,
            centre,
            q,
            magnification: self.magnification,
            phase,
        };
        self.view.press_point(rect, &shown, name)
    }

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let scrubbed = self.scrub.filter(|t| *t < self.live.t - 1e-9);
        if !self.live.held {
            self.magnification = magnification(&self.live);
        }
        let fb = free_body(&self.live, Some(&mut self.arrows));
        let (q, phase) = self.motion(scrubbed);
        let layout = self.live.layout;
        let drive = self.live.drive;
        let (centre, _) = elastic_centre(&layout.mounts());
        let shown = Shown {
            layout: &layout,
            drive: &drive,
            centre,
            q,
            magnification: self.magnification,
            phase,
        };
        let body_paint = MountsPaint {
            body: paint("mass.0"),
            strong: paint("strong"),
            grey: paint("grey"),
            fit: paint("fit"),
            force: paint("force"),
            roll_axis: paint("mass.2"),
            muted: paint("muted"),
        };
        let height = (ui.available_height() * 0.3).clamp(170.0, 320.0);
        let width = ui.available_width();
        let (view_tip, forces_tip) = (self.tip("view"), self.tip("forces"));
        let did = ui
            .horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let did = ui
                    .allocate_ui(vec2(0.5 * width, height), |ui| {
                        self.view.ui(ui, height, &body_paint, &shown, &view_tip)
                    })
                    .inner;
                ui.add(egui::Separator::default().vertical().spacing(0.0));
                let orbit = self.view.orbit;
                ui.allocate_ui(vec2(ui.available_width(), height), |ui| {
                    forces_ui(ui, height, &fb, &layout, orbit, &forces_tip, paint)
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
            // the Python's name for it: "Speed" is the disc's here
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Playback speed"));
            ui.label(self.clock(scrubbed));
        });
        self.table_ui(ui, paint);
        let rest = ui.available_height() - 2.0 * ui.spacing().item_spacing.y - READOUT_PX;
        let h = (rest / 2.0).max(80.0);
        self.strips(ui, h, paint, scrubbed);
        rich::label(ui, &readout(&self.live), false);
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
        format!("t = {} s, {:.0} rpm{way}", number(live.t, 4), live.rpm())
    }

    /// The six modes (`_draw_table`): a row a mode, its cells shaded by its energy's share and how hard the load
    /// drives it; a click lets the box go in it.
    fn table_ui(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let Some(m) = self.table.clone() else { return };
        let heads = ["Mode", "f (Hz)", "x", "y", "z", "roll", "pitch", "yaw", "driven"];
        let font = FontId::proportional(crate::look::TEXT_PX);
        let text = ui.visuals().text_color();
        let row_h = crate::look::TEXT_PX + 9.0;
        let width = ui.available_width();
        let col_w = width / heads.len() as f32;
        let (rect, response) = ui.allocate_exact_size(vec2(width, 7.0 * row_h), Sense::hover());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Table, true, "The six modes"));
        let response = rich::tip(response, &self.tip("table"));
        let _ = response;
        let painter = ui.painter_at(rect);
        let border = Stroke::new(1.0, paint("faint"));
        let cell = |r: usize, c: usize| {
            egui::Rect::from_min_size(rect.min + vec2(c as f32 * col_w, r as f32 * row_h), vec2(col_w, row_h))
        };
        for (c, h) in heads.iter().enumerate() {
            let r = cell(0, c);
            painter.rect_filled(r, 0.0, ui.visuals().faint_bg_color);
            painter.text(r.center(), egui::Align2::CENTER_CENTER, *h, font.clone(), text);
        }
        let (mass, force) = (paint("mass.0"), paint("force"));
        let mut clicked = None;
        for i in 0..6 {
            let mut cells = vec![(i + 1).to_string(), number(m.frequencies[i], 3)];
            cells.extend((0..6).map(|j| format!("{:.0}", 100.0 * m.energy.at(j, i))));
            cells.push(format!("{:.2}", m.driven[i]));
            for (c, s) in cells.iter().enumerate() {
                let r = cell(i + 1, c);
                let share = match c {
                    2..=7 => Some((mass, m.energy.at(c - 2, i))),
                    8 => Some((force, m.driven[i])),
                    _ => None,
                };
                if let Some((fill, v)) = share {
                    let alpha = (150.0 * v.clamp(0.0, 1.0)) as u8;
                    painter.rect_filled(
                        r,
                        0.0,
                        Color32::from_rgba_unmultiplied(fill.r(), fill.g(), fill.b(), alpha),
                    );
                }
                painter.text(r.center(), egui::Align2::CENTER_CENTER, s, font.clone(), text);
            }
            let row = egui::Rect::from_min_max(cell(i + 1, 0).min, cell(i + 1, heads.len() - 1).max);
            let r = ui.interact(row, ui.scope_id().with(("mode row", i)), Sense::click());
            let name = format!("Let the box go in mode {}", i + 1);
            r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, &name));
            if r.hovered() {
                painter.rect_stroke(row, 0.0, Stroke::new(1.5, paint("strong")), egui::StrokeKind::Inside);
            }
            if r.clicked() {
                clicked = Some(i);
            }
        }
        for r in 0..=7 {
            let y = rect.top() + r as f32 * row_h;
            painter.hline(rect.x_range(), y, border);
        }
        for c in 0..=heads.len() {
            let x = rect.left() + c as f32 * col_w;
            painter.vline(x, rect.y_range(), border);
        }
        rich::label(ui, &m.note, true);
        if let Some(i) = clicked {
            self.release(i);
        }
    }

    fn hand(&mut self, did: Vec<MountDid>) {
        for d in did {
            match d {
                MountDid::Grabbed => {
                    self.scrub = None;
                    self.handled();
                    let q = self.live.q().to_vec();
                    self.live.hold(&q);
                    self.pull_from = Some(q);
                }
                MountDid::Pulled(d) => {
                    if let Some(from) = &self.pull_from {
                        let mut q = from.clone();
                        for k in 0..3 {
                            q[k] += d[k] / self.magnification;
                        }
                        self.live.hold(&q);
                    }
                }
                MountDid::LetGo => {
                    self.pull_from = None;
                    self.live.let_go();
                    self.running = true; // a pluck sets it going
                }
                MountDid::GripTaken(_) => self.grip_start = Some(self.state.clone()),
                MountDid::GripMoved(name, d) => self.grip_moved(name, d),
            }
        }
    }

    /// A grip dragged by `d` m in space from where it was taken (`_on_grip_moved`).
    pub fn grip_moved(&mut self, name: &str, d: [f64; 3]) {
        let Some(s) = self.grip_start.clone() else { return };
        let front = self.live.layout.mounts()[self.view.front(&self.live.layout)];
        let side = 1f64.copysign(front.position[1]); // the front mount's side
        let t = &mut self.state;
        match name {
            "com" => t.offset = boxed(1e3 * (s.offset + d[0]), 1) / 1e3,
            "mount" => {
                // down is deeper; out from the middle is a wider track
                t.drop = boxed(1e3 * (s.drop - d[2]), 1) / 1e3;
                t.track = boxed(1e3 * (s.track + side * d[1]).max(0.01), 0) / 1e3;
            }
            "tilt" => {
                // the mount's top pulled toward the middle tilts it more
                t.tilt = boxed((s.tilt - (side * d[1] / SPRING).to_degrees()).clamp(0.0, 80.0), 2);
            }
            "disc" => {
                t.at_x = s.at_x + d[0];
                t.at_z = s.at_z + d[2];
            }
            "axis" => {
                let g = s.crank.to_radians();
                let end = (g.cos() * 0.18 + d[0], g.sin() * 0.18 + d[2]);
                t.crank = boxed(end.1.atan2(end.0).to_degrees().clamp(-80.0, 80.0), 1);
            }
            "mass" => t.mass = boxed(mass_grip().dragged(s.mass, d[2]), 1),
            _ => {}
        }
        self.handled();
        self.push_system();
    }

    fn strips(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let live = &self.live;
        let end = live.t;
        let from = live.record.window_start(STRIP_SECONDS);
        let t: Vec<f64> = live.record.t.range(from..).copied().collect();
        let column = |c: &str| Curve::new(t.clone(), live.record.column(col(c), from));
        let (x0, x1) = ((end - STRIP_SECONDS).max(0.0), end.max(STRIP_SECONDS));
        let marks: Vec<f64> = live
            .edits
            .iter()
            .copied()
            .filter(|m| *m > end - STRIP_SECONDS)
            .collect();
        let lin = (false, false);
        let scrub_at = scrubbed.or(self.scrub);
        let tip = self.tip("strip");
        let mut presses = Vec::new();
        for (id, unit, dofs) in [("moves", "(m)", 0..3), ("turns", "(rad)", 3..6)] {
            let response = still(ui, id, h, "Time (s)", unit).legend_top_left().show(ui, |p| {
                p.set_plot_bounds_x(x0..=x1);
                for i in dofs.clone() {
                    p.line(line(DOF[i], &column(DOF[i]), paint(&format!("mass.{i}")), 1.0, lin));
                }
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
                (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
            });
            if let Some(s) = scrub_at {
                plots::scrub_diamond(ui, &response.transform, s, paint("strong"));
            }
            rich::tip(response.response.clone(), &tip);
            presses.push(response.inner);
        }
        for (pointer, pressed) in presses {
            if pressed
                && !self.running
                && let Some(at) = pointer
                && let Some(first) = live.record.t.front()
            {
                self.scrub = Some(at.x.clamp(first.max(end - STRIP_SECONDS), end));
            }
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
            TAB_FREQUENCIES => self.frequencies_tab(ui, paint),
            TAB_CENTRE => self.centre_tab(ui, paint),
            TAB_FORCE => self.force_tab(ui, paint),
            _ => {
                rich::label(ui, THEORY, false);
            }
        }
    }

    fn frequencies_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let (against_tip, curves_tip) = (self.tip("against"), self.tip("curves"));
        let mut what = None;
        egui::Grid::new("against").num_columns(2).show(ui, |ui| {
            let l = ui.label("Against:");
            let before = self.state.against;
            let r = egui::ComboBox::from_id_salt("against")
                .selected_text(before.label())
                .width(ui.available_width())
                .show_ui(ui, |ui| {
                    for a in Against::ALL {
                        ui.selectable_value(&mut self.state.against, a, a.label());
                    }
                })
                .response
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Against"));
            rich::tip(r, &against_tip);
            if self.state.against != before {
                what = Some(Changed::Points);
            }
            ui.end_row();
        });
        ui.horizontal_wrapped(|ui| {
            let r = ui.checkbox(&mut self.state.curves, "Show the curves");
            if r.changed() {
                what = Some(Changed::Points);
            }
            rich::tip(r, &curves_tip);
            if ui
                .button("Clear points")
                .on_hover_text("Forget the landed points.")
                .clicked()
            {
                self.clear_points();
            }
        });
        if let Some(w) = what {
            self.changed(w);
        }
        let Ok(v) = frequencies_view(&self.state, &self.points, self.state.curves) else {
            return;
        };
        let lin = (false, false);
        let h = (ui.available_height() - 90.0).max(200.0);
        let response = still(ui, "frequencies", h, &v.label, "Frequency (Hz)")
            .legend()
            .x_unprefixed()
            .y_unprefixed()
            .show(ui, |p| {
                p.set_plot_bounds_x(v.x_range.0..=v.x_range.1);
                p.set_plot_bounds_y(0.0..=v.y_top);
                for piece in pieces(&v.curves) {
                    p.line(line("", &piece, paint("grey"), 1.0, lin));
                }
                p.line(dashed("", &v.load_line, paint("force"), 1.5, lin));
                p.points(dots("", &v.earlier, paint("faint"), 2.5, true, lin));
                for (i, c) in v.by_coordinate.iter().enumerate() {
                    p.points(dots(DOF[i], c, paint(&format!("mass.{i}")), 3.5, true, lin));
                }
                p.vline(VLine::new("", v.now).color(paint("strong")).width(1.5));
                if v.focus.is_finite() {
                    p.vline(
                        VLine::new("", v.focus)
                            .color(paint("fit"))
                            .width(1.5)
                            .style(egui_plot::LineStyle::Dashed { length: 6.0 }),
                    );
                }
            });
        rich::tip(response.response, &self.tip("frequencies"));
        rich::label(ui, &v.note, true);
    }

    fn centre_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let v = centre_view(&self.state);
        let lin = (false, false);
        let tip = self.tip("centre");
        let h = ((ui.available_height() - 90.0) / 2.0).max(160.0);
        for (id, across, plane) in [
            ("roll plane", "y (sideways) (mm)", &v.front),
            ("pitch plane", "x (fore and aft) (mm)", &v.side),
        ] {
            let r = plane.reach;
            let response = still(ui, id, h, across, "z (mm)")
                .x_unprefixed()
                .y_unprefixed()
                .with(|p| p.data_aspect(1.0))
                .show(ui, |p| {
                    p.set_plot_bounds_x(-r..=r);
                    p.set_plot_bounds_y(-r..=r);
                    p.line(line("", &plane.box_, paint("mass.0"), 2.0, lin));
                    for piece in pieces(&plane.lines) {
                        p.line(
                            line("", &piece, paint("grey"), 1.0, lin)
                                .style(egui_plot::LineStyle::Dotted { spacing: 3.0 }),
                        );
                    }
                    p.points(dots("", &plane.mounts, paint("strong"), 5.0, true, lin).shape(MarkerShape::Square));
                    p.points(dots(
                        "",
                        &Curve::new(vec![0.0], vec![0.0]),
                        paint("strong"),
                        5.0,
                        true,
                        lin,
                    ));
                    p.points(dots("", &plane.centre, paint("fit"), 7.0, true, lin).shape(MarkerShape::Cross));
                });
            rich::tip(response.response, &tip);
        }
        rich::label(ui, &v.note, true);
    }

    /// Each turn's largest force since the last run up or down: the speeds (rpm) and a row a turn of the four mounts'
    /// and the floor's (`_force_turns`).
    pub fn force_turns(&self) -> (Vec<f64>, Vec<[f64; 5]>) {
        let r = &self.live.record;
        let i = r.t.partition_point(|t| *t < self.force_since);
        let (speed, phase) = (r.column(col("speed"), i), r.column(col("phase"), i));
        let mut rpm = Vec::new();
        let mut columns = Vec::new();
        for name in ["mount1", "mount2", "mount3", "mount4", "floor"] {
            let (speeds, peak) = by_speed(&speed, &phase, &r.column(col(name), i));
            rpm = speeds;
            columns.push(peak);
        }
        let peaks = (0..rpm.len())
            .map(|k| {
                [
                    columns[0][k],
                    columns[1][k],
                    columns[2][k],
                    columns[3][k],
                    columns[4][k],
                ]
            })
            .collect();
        (rpm, peaks)
    }

    fn force_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let theory_tip = self.tip("theory");
        ui.horizontal_wrapped(|ui| {
            let r = ui.checkbox(&mut self.state.theory, "Show the theory");
            rich::tip(r, &theory_tip);
        });
        let (rpm, peaks) = self.force_turns();
        let Ok(v) = force_view(&self.state, &rpm, &peaks, self.state.theory) else {
            return;
        };
        // its note rewritten at most every FORCE_EVERY s of run as it runs, as the Python's QLabel
        if !self.running || self.live.t - self.forced_at >= FORCE_EVERY || self.live.t < self.forced_at {
            self.forced_at = self.live.t;
            self.force_note = v.note.clone();
        }
        let ly = (false, true);
        let h = (ui.available_height() - 70.0).max(200.0);
        let response = still(ui, "floor force", h, "Speed (rpm)", "Force on the floor (N)")
            .logs(false, true)
            .legend_top_left()
            .show(ui, |p| {
                p.set_plot_bounds_x(v.rpm_range.0..=v.rpm_range.1);
                p.set_plot_bounds_y(v.y_range.0..=v.y_range.1);
                for piece in pieces(&v.modes) {
                    p.line(
                        line("", &piece, paint("faint"), 1.0, ly).style(egui_plot::LineStyle::Dotted { spacing: 3.0 }),
                    );
                }
                p.line(dashed("bolted down (mₑeΩ²)", &v.rigid, paint("grey"), 1.5, ly));
                for (i, c) in v.theory.iter().enumerate() {
                    let role = if i == 0 {
                        "strong".to_string()
                    } else {
                        format!("mass.{}", i - 1)
                    };
                    p.line(line("", c, paint(&role), 1.0, ly).style(egui_plot::LineStyle::Dotted { spacing: 3.0 }));
                }
                for (i, c) in v.mounts.iter().enumerate() {
                    p.line(line(
                        &format!("mount {}", i + 1),
                        c,
                        paint(&format!("mass.{i}")),
                        1.2,
                        ly,
                    ));
                }
                p.line(line("all four", &v.total, paint("strong"), 2.5, ly));
            });
        rich::tip(response.response, &self.tip("force_plot"));
        rich::label(ui, &self.force_note, true);
    }
}

impl Default for MountsPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for MountsPage {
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
        self.apply_trial(&MountsTrial::default());
        self.state.tab = tab;
        self.trial_box.unpick();
    }

    fn can_pluck(&self) -> bool {
        true
    }

    /// The box lifted, as a hand lifts it.
    fn pluck_hold(&mut self) {
        self.hand(vec![MountDid::Grabbed, MountDid::Pulled([0.0, 0.0, 0.1])]);
    }

    fn pluck_release(&mut self) {
        self.hand(vec![MountDid::LetGo]);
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
            .downcast_ref::<MountsTrial>()
            .expect("Rigid body on mounts' setup is its state");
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
        self.measure();
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("mounts controls")
            .resizable(true)
            .default_size(290.0)
            .size_range(220.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui, paint("force")));
            });
        present::right("mounts tabs")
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

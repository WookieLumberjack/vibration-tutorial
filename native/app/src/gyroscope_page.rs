//! Gyroscope, ported (#689 item 14, port step 3): a spinning top, pushed, spun up and changed as it runs, as
//! `gui/gyroscope.py` is. It is stepped as it runs (`vib_models::live_top`: the top in its cup, or sliding on a
//! table); what each panel shows is `vib_models::gyroscope_views`' (golden-checked against the Python), and this binds
//! the controls to the state (`GyroState`) and draws.
//!
//! Left: the top (in a cup, or on a table: a disk on a round tip, or a tippe top; its mass, size, height, gravity,
//! and on a table its tip and friction), how it's let go (its spin, tilt and precession), then the Things to try
//! (`native/data/gyroscope_page.json`, the Python's). Center: the top in 3D (`gyroscope_drawn::TopView`: drag the end
//! of its axis to push it, hold the ring on its rim to spin it up or down) beside it cut free (`plane_body`), the
//! run's speed and clock, its tilt against time with each change marked, and what it's doing now. Right: the path
//! from above, the precession built by dwelling, the potential with what it has now, and the Theory.
//!
//! Mass, size, height, gravity and friction change it as it runs (its angular momentum kept); the setting, shape,
//! tip and how it's let go let it go again.
//!
//! Working on it: `tests/gyroscope_page.rs` runs it headless (a push, a spin, a live change, a dwell's point, the
//! tabs, every control named).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{HLine, LineStyle, VLine};
use serde_json::Value;
use vib_models::free_body::ArrowScale;
use vib_models::gyroscope::{Launch, Shape};
use vib_models::gyroscope_views::{
    self as view, GyroState, PLAYBACK, PrecessionLog, SETTINGS, Setting, TAB_PATH, TAB_POTENTIAL, TAB_PRECESSION, TABS,
};
use vib_models::live_top::{AXIS, CENTRE, CONTACT, LiveTop, MARK, MOMENTUM, N_COLUMNS, col};
use vib_models::plot::Curve;
use vib_models::stepping::{Budget, Stepper};
use vib_models::text::{box_number, box_text, number};

use crate::data::ThemeData;
use crate::gyroscope_drawn::{TopDid, TopFrame, TopPaint, TopView};
use crate::look::color;
use crate::page::Page;
use crate::plane_body::{self, plane_free_body};
use crate::plots::{self, dots, line, still};
use crate::present;
use crate::rich;
use crate::sdof_page::speed_text;
use crate::trials::{Ask, Run, TrialBox};

pub const DATA: &str = include_str!("../../data/gyroscope_page.json");
const LAUNCHES: [Launch; 4] = [Launch::Rest, Launch::Slow, Launch::Fast, Launch::Set];
const SHAPES: [Shape; 2] = [Shape::Disc, Shape::Square]; // a symmetric top: the rectangle is 3D rigid body's
const STEP: f64 = 0.05; // s: a test's step's slice (the Python page's `STEP`)
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const TILT_SECONDS: f64 = 10.0; // s of the tilt shown, in the cup
const TABLE_SECONDS: f64 = 60.0; // and on a table
const TRAIL_SECONDS: f64 = 3.0; // s of the axis's trail in the 3D view, in the cup
const TABLE_TRAIL: f64 = 1.0; // and on a table
const TRAIL_POINTS: usize = 1500;
const PATH_POINTS: usize = 4000;
const MEASURE_EVERY: f64 = 0.25; // s of run between the dwell's looks
const TEXT_EVERY: usize = 6; // frames between the readout's rewrites
const SIZES_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const READOUT_PX: f32 = 70.0;
const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the notes. Once you've handled \
the top, some ask you to predict what you'll see first.</p>";
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
bar, or F1.</p>";
const PATH_NOTE: &str = "The end of the axis from above since the last change: a circle is steady precession; waves, \
cusps or loops, nodding as it goes.";
const TRACK_NOTE: &str = "The tip's track on the table (mm), since the last change.";
const TABLE_POTENTIAL_NOTE: &str = "Friction takes energy out but leaves Jellett's λ, so the energy sinks onto \
E<sub>λ</sub>, toward its lowest point.";
const POTENTIAL_NOTE: &str = "The well the tilt moves in, from what the top has now: it nods between where the curve \
meets its energy (dashed). Push it or spin it, and the well moves.";
const NO_POINTS: &str = "Let it run 3 s and its precession lands here as a point; change its spin (on the rim, or let \
it go again) and let it run for another.";
const CLEAR_TIP: &str = "<p>Forget your measured points.</p>";

/// A trial from the exported JSON (`core/plain.py`'s form of `GyroTrial`).
pub fn trial(v: &Value) -> GyroState {
    let d = GyroState::default();
    let f = |k: &str, dv: f64| v[k].as_f64().unwrap_or(dv);
    let u = |k: &str, dv: usize| v[k].as_u64().map_or(dv, |n| n as usize);
    GyroState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        mass: f("mass", d.mass),
        radius: f("radius", d.radius),
        height: f("height", d.height),
        gravity: f("gravity", d.gravity),
        spin_rpm: f("spin_rpm", d.spin_rpm),
        tilt: f("tilt", d.tilt),
        launch: match v["launch"].as_str() {
            Some("SLOW") => Launch::Slow,
            Some("FAST") => Launch::Fast,
            Some("SET") => Launch::Set,
            _ => Launch::Rest,
        },
        precession: f("precession", d.precession),
        playback: u("playback", d.playback),
        tab: u("tab", d.tab),
        setting: match v["setting"].as_str() {
            Some("TABLE") => Setting::Table,
            Some("TIPPE") => Setting::Tippe,
            _ => Setting::Cup,
        },
        tip_radius: f("tip_radius", d.tip_radius),
        friction: f("friction", d.friction),
        low: f("low", d.low),
        ratio: f("ratio", d.ratio),
        shape: match v["shape"].as_str() {
            Some("SQUARE") => Shape::Square,
            Some("RECTANGLE") => Shape::Rectangle,
            _ => Shape::Disc,
        },
        breadth: f("breadth", d.breadth),
    }
}

/// A control's field: what its change does (`_on_field`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    Live, // mass, size, height, gravity, friction: changed as it runs, L kept (or let go again if it can't be)
    LetGo,
}

/// Every k-th of n points, at most about `most` of them (`plots.thin`): the step.
fn every(n: usize, most: usize) -> usize {
    n.div_ceil(most).max(1)
}

/// A dense curve as each pixel column's least and largest values, in turn (pyqtgraph's "peak" downsampling, which the
/// Python's `decimate` asks for): many nods a pixel draw as a solid band, not a zigzag whose joins overshoot.
fn peaks(t: &[f64], y: &[f64], x0: f64, x1: f64, columns: usize) -> Curve {
    if t.len() <= 2 * columns || x1 <= x0 {
        return Curve::new(t.to_vec(), y.to_vec());
    }
    let per = columns as f64 / (x1 - x0);
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < t.len() {
        let bin = ((t[i] - x0) * per).floor();
        let (mut lo, mut hi, mut j) = (y[i], y[i], i);
        while j < t.len() && ((t[j] - x0) * per).floor() == bin {
            lo = lo.min(y[j]);
            hi = hi.max(y[j]);
            j += 1;
        }
        let x = x0 + (bin + 0.5) / per;
        xs.extend([x, x]);
        ys.extend([lo, hi]);
        i = j;
    }
    Curve::new(xs, ys)
}

fn row3(row: &[f64; N_COLUMNS], at: usize) -> [f64; 3] {
    [row[at], row[at + 1], row[at + 2]]
}

fn tilt_of(row: &[f64; N_COLUMNS]) -> f64 {
    row[AXIS + 2].clamp(-1.0, 1.0).acos().to_degrees()
}

pub struct GyroscopePage {
    pub live: LiveTop,
    pub log: PrecessionLog,
    pub state: GyroState, // the controls' values: what Defaults and a practice spec read
    pub trials: Vec<GyroState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub view: TopView,
    pub show_theory: bool,
    pub scrub: Option<f64>,
    arrows: ArrowScale,
    asides: ArrowScale,
    sizes: Vec<String>,
    sizes_at: f64,
    readout: String,
    frames: usize,
    handled_at: Option<f64>,
    measured_at: f64,
    budget: Budget,
}

impl GyroscopePage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/gyroscope_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<GyroState> = list.iter().map(trial).collect();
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
        let first = trials[0].clone();
        let mut page = Self {
            live: LiveTop::new(Some(first.motion()), first.round_top(), vib_models::live_top::CAPACITY),
            log: PrecessionLog::default(),
            state: GyroState {
                name: String::new(),
                note: String::new(),
                ..first
            },
            trials,
            trial_box,
            tips,
            running: false,
            view: TopView::default(),
            show_theory: false,
            scrub: None,
            arrows: ArrowScale::new(1.0),
            asides: ArrowScale::new(1.0),
            sizes: Vec::new(),
            sizes_at: f64::NEG_INFINITY,
            readout: String::new(),
            frames: 0,
            handled_at: None,
            measured_at: -1.0,
            budget: Budget::default(),
        };
        page.let_go();
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    /// The top let go as the controls say, running if it was, held there if not (`_let_go`).
    pub fn let_go(&mut self) {
        let s = &self.state;
        self.live.start(s.motion(), s.round_top());
        self.view.set_top(s.top(), s.round_top());
        self.arrows.reset();
        self.asides.reset();
        self.sizes_at = f64::NEG_INFINITY;
        self.measured_at = -1.0;
        self.budget.forget();
        if s.setting != Setting::Cup && s.tab == TAB_PRECESSION {
            self.state.tab = TAB_PATH;
        }
        self.scrub = None;
        self.readout = view::readout(&self.live);
    }

    /// A setup: the top as it says, let go and running (`apply_trial`).
    pub fn apply_trial(&mut self, t: &GyroState) {
        self.state = GyroState {
            name: String::new(),
            note: String::new(),
            ..t.clone()
        };
        self.handled_at = None;
        self.let_go();
        self.running = true;
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t());
        }
    }

    /// Whether the reader has handled the top (a change, a push, a spin).
    pub fn handled_yet(&self) -> bool {
        self.handled_at.is_some()
    }

    /// What a control's change does (`_on_field`): a live field changes the top as it runs, its angular momentum
    /// kept, if the motion can carry it; anything else lets it go again.
    pub fn changed(&mut self, what: Field) {
        self.handled();
        let s = &self.state;
        if what == Field::Live && self.live.set_top(s.top(), s.round_top()) {
            self.readout = view::readout(&self.live);
            return;
        }
        self.let_go();
    }

    /// The hand's push from the 3D view: the drag in space and where it was taken (`_on_pushed`).
    pub fn push(&mut self, drag: [f64; 3], at: [f64; 3]) {
        let about = self.live.on_table().then(|| [0.0, 0.0, self.live.last()[CENTRE + 2]]); // G, over the middle
        let torque = view::push_torque(view::live_mass(&self.live), self.view.reach, at, drag, about);
        self.live.push(torque);
        self.scrub = None;
        self.handled();
    }

    /// The hand on the rim: +1 with the spin, −1 against it, 0 let go (`_on_spin_held`, `_on_spin_released`).
    pub fn spin(&mut self, way: i32) {
        if way == 0 {
            self.live.spin(0.0);
            return;
        }
        let row = *self.live.last();
        let polar = match (self.live.on_table(), self.live.table) {
            (true, Some(t)) => t.polar,
            _ => self.live.motion.top.polar(),
        };
        let spin = row3(&row, MOMENTUM)
            .iter()
            .zip(row3(&row, AXIS))
            .map(|(l, e)| l * e)
            .sum::<f64>();
        self.live.spin(view::rim_torque(polar, spin, way));
        self.scrub = None;
        self.handled();
    }

    pub fn clear_points(&mut self) {
        self.log.clear();
    }

    /// The dwell's look, every MEASURE_EVERY s of run (`_measure`).
    fn measure(&mut self) {
        let t = self.live.t();
        if self.live.on_table() || t - self.measured_at < MEASURE_EVERY {
            return;
        }
        self.measured_at = t;
        let polar = self.live.motion.top.polar();
        self.log.offer(&self.live, polar);
    }

    fn after_step(&mut self) {
        if let Some(at) = self.handled_at
            && self.live.t() - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in the Python's slices, the
    /// dwell measured each, stopping where the top stops on a table.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.live.t() + duration;
        while self.live.t() < end - 1e-9 && self.live.stopped().is_empty() {
            self.live.advance_most((end - self.live.t()).min(STEP) + 1e-12);
            self.measure();
        }
        self.after_step();
        self.readout = view::readout(&self.live);
        self.sizes_at = f64::NEG_INFINITY;
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let roles: HashMap<String, Color32> = [
            "force",
            "fit",
            "mass.0",
            "mass.1",
            "mass.2",
            "mass.3",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "background",
            "energy.potential",
            "energy.dissipated",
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

    /// A number box named `label` in a form's grid, showing `value` × `k` (mm for m): whether it changed.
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
        let l = ui.label(label);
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
        let name = label.trim_end_matches(':').to_string();
        let r = r.labelled_by(l.id);
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        if changed {
            *value = shown / k;
        }
        changed
    }

    /// A combo box of `items` (their names), named `label`, in a form's grid: whether it changed.
    fn combo<T: Copy + PartialEq>(
        ui: &mut egui::Ui,
        label: &str,
        value: &mut T,
        items: &[T],
        name: impl Fn(T) -> String,
        tip: &str,
    ) -> bool {
        let l = ui.label(label);
        let before = *value;
        let r = egui::ComboBox::from_id_salt(label)
            .selected_text(name(before))
            .show_ui(ui, |ui| {
                for it in items {
                    ui.selectable_value(value, *it, name(*it));
                }
            })
            .response
            .labelled_by(l.id);
        let title = label.trim_end_matches(':').to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &title));
        rich::tip(r, tip);
        ui.end_row();
        *value != before
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tips: HashMap<&str, String> = [
            "setting",
            "shape",
            "mass",
            "radius",
            "side",
            "ball",
            "height",
            "gravity",
            "tip_radius",
            "friction",
            "low",
            "ratio",
            "spin",
            "tilt",
            "launch",
            "precession",
        ]
        .into_iter()
        .map(|k| (k, self.tip(k)))
        .collect();
        let mut what = None;
        let s = &mut self.state;
        let (cup, ball) = (s.setting == Setting::Cup, s.setting == Setting::Tippe);
        ui.strong("Top");
        egui::Grid::new("gyroscope top").num_columns(2).show(ui, |ui| {
            if Self::combo(
                ui,
                "Setting:",
                &mut s.setting,
                &SETTINGS,
                |v| v.name().into(),
                &tips["setting"],
            ) {
                what = Some(Field::LetGo);
            }
            if !ball && Self::combo(ui, "Shape:", &mut s.shape, &SHAPES, |v| v.name().into(), &tips["shape"]) {
                what = Some(Field::LetGo);
            }
            if Self::number(ui, "Mass m:", &mut s.mass, 1.0, (0.001, 100.0), 3, " kg", &tips["mass"]) {
                what = what.or(Some(Field::Live));
            }
            let square = s.shape == Shape::Square && !ball;
            let (label, tip) = if ball {
                ("Ball radius R:", &tips["ball"])
            } else if square {
                ("Side s:", &tips["side"])
            } else {
                ("Disk radius r:", &tips["radius"])
            };
            if Self::number(ui, label, &mut s.radius, 1e3, (1.0, 500.0), 2, " mm", tip) {
                what = what.or(Some(Field::Live));
            }
            if !ball
                && Self::number(
                    ui,
                    "Height l:",
                    &mut s.height,
                    1e3,
                    (1.0, 500.0),
                    1,
                    " mm",
                    &tips["height"],
                )
            {
                what = what.or(Some(Field::Live));
            }
            if s.setting == Setting::Table
                && Self::number(
                    ui,
                    "Tip radius R:",
                    &mut s.tip_radius,
                    1e3,
                    (0.5, 100.0),
                    1,
                    " mm",
                    &tips["tip_radius"],
                )
            {
                what = Some(Field::LetGo);
            }
            if ball {
                if Self::number(
                    ui,
                    "Weight below center:",
                    &mut s.low,
                    1e3,
                    (0.0, 100.0),
                    2,
                    " mm",
                    &tips["low"],
                ) {
                    what = Some(Field::LetGo);
                }
                if Self::number(ui, "I₁/I₃:", &mut s.ratio, 1.0, (0.1, 3.0), 2, "", &tips["ratio"]) {
                    what = Some(Field::LetGo);
                }
            }
            if !cup
                && Self::number(
                    ui,
                    "Friction μ:",
                    &mut s.friction,
                    1.0,
                    (0.0, 2.0),
                    3,
                    "",
                    &tips["friction"],
                )
            {
                what = what.or(Some(Field::Live));
            }
            if Self::number(
                ui,
                "Gravity g:",
                &mut s.gravity,
                1.0,
                (0.0, 100.0),
                2,
                " m/s²",
                &tips["gravity"],
            ) {
                what = what.or(Some(Field::Live));
            }
        });
        let info = match s.round_top() {
            None => view::info(&s.top()),
            Some(t) => view::table_info(&t),
        };
        rich::label(ui, &info, true);
        ui.separator();

        ui.strong("Let go");
        egui::Grid::new("gyroscope let go").num_columns(2).show(ui, |ui| {
            if Self::number(
                ui,
                "Spin ω₃:",
                &mut s.spin_rpm,
                1.0,
                (-20000.0, 20000.0),
                0,
                " rpm",
                &tips["spin"],
            ) {
                what = Some(Field::LetGo);
            }
            if Self::number(ui, "Tilt θ₀:", &mut s.tilt, 1.0, (0.1, 179.0), 1, "°", &tips["tilt"]) {
                what = Some(Field::LetGo);
            }
            if cup {
                if Self::combo(
                    ui,
                    "Precession:",
                    &mut s.launch,
                    &LAUNCHES,
                    |v| v.name().into(),
                    &tips["launch"],
                ) {
                    what = Some(Field::LetGo);
                }
                if s.launch == Launch::Set
                    && Self::number(
                        ui,
                        "φ̇₀:",
                        &mut s.precession,
                        1.0,
                        (-500.0, 500.0),
                        2,
                        " rad/s",
                        &tips["precession"],
                    )
                {
                    what = Some(Field::LetGo);
                }
            }
        });
        if cup {
            rich::label(ui, &view::launch_info(&s.motion(), s.launch), true);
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
                Run::StartPlacing(..) | Run::StopPlacing => {}
            }
        }
    }

    // ------------------------------------------------------------- the center

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let parts = (ui.available_height() - READOUT_PX - 60.0).max(300.0) / 5.0;
        let body_h = (3.0 * parts).clamp(220.0, 420.0);
        let did = ui.columns(2, |cols| {
            let did = self.top_view(&mut cols[0], body_h, paint);
            self.forces(&mut cols[1], body_h, paint);
            did
        });
        for d in did {
            match d {
                TopDid::Pushed(drag, at) => self.push(drag, at),
                TopDid::SpinHeld(way) => self.spin(way),
                TopDid::SpinReleased => self.spin(0),
            }
        }
        let scrubbed = self.scrub.filter(|t| *t < self.live.t() - 1e-9);
        ui.horizontal_wrapped(|ui| {
            ui.label("Speed:");
            let before = self.state.playback;
            let speed = egui::ComboBox::from_id_salt("speed")
                .selected_text(speed_text(PLAYBACK[before]))
                .show_ui(ui, |ui| {
                    for (i, s) in PLAYBACK.iter().enumerate() {
                        ui.selectable_value(&mut self.state.playback, i, speed_text(*s));
                    }
                })
                .response
                .on_hover_text("Simulated seconds per second.");
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Speed"));
            let clock = match scrubbed {
                Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(self.live.t(), 4)),
                None => format!("t = {} s", number(self.live.t(), 4)),
            };
            ui.label(clock);
            let r = ui.checkbox(&mut self.view.show_vectors, "Vectors");
            rich::tip(r, &self.tip("vectors"));
        });
        let tilt_h = (ui.available_height() - READOUT_PX).max(100.0);
        self.tilt_plot(ui, tilt_h, paint);
        if self.frames.is_multiple_of(TEXT_EVERY) || !self.running {
            self.readout = view::readout(&self.live);
        }
        rich::label(ui, &self.readout, false);
    }

    fn top_view(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32) -> Vec<TopDid> {
        let live = &self.live;
        let tp = TopPaint {
            grey: paint("grey"),
            strong: paint("strong"),
            force: paint("force"),
            mass: [paint("mass.0"), paint("mass.1"), paint("mass.2"), paint("mass.3")],
        };
        let scrubbed = self.scrub.filter(|t| *t < live.t() - 1e-9);
        let r = &live.record;
        if let Some(t) = scrubbed {
            let i = r.t.partition_point(|v| *v < t).min(r.len() - 1);
            let row = r.rows[i];
            let f = TopFrame {
                axis: row3(&row, AXIS),
                mark: row3(&row, MARK),
                momentum: row3(&row, MOMENTUM),
                trail: &[],
                centre: None,
                trail_centres: &[],
                track: &[],
                force: None,
            };
            return self.view.ui(ui, h, &f, &tp, &self.tip("view"));
        }
        let from = r.window_start(if live.on_table() { TABLE_TRAIL } else { TRAIL_SECONDS });
        let k = every(r.len() - from, TRAIL_POINTS);
        let rows: Vec<&[f64; N_COLUMNS]> = r.rows.range(from..).step_by(k).collect();
        let trail: Vec<[f64; 3]> = rows.iter().map(|row| row3(row, AXIS)).collect();
        let row = *live.last();
        let f = if live.on_table() {
            let centres: Vec<[f64; 3]> = rows.iter().map(|row| row3(row, CENTRE)).collect();
            let track: Vec<[f64; 2]> = r
                .rows
                .range(from..)
                .map(|row| [row[CONTACT], row[CONTACT + 1]])
                .collect();
            let frame = TopFrame {
                axis: row3(&row, AXIS),
                mark: row3(&row, MARK),
                momentum: row3(&row, MOMENTUM),
                trail: &trail,
                centre: Some(row3(&row, CENTRE)),
                trail_centres: &centres,
                track: &track,
                force: Some([row[col("fx")], row[col("fy")]]),
            };
            return self.view.ui(ui, h, &frame, &tp, &self.tip("view"));
        } else {
            TopFrame {
                axis: row3(&row, AXIS),
                mark: row3(&row, MARK),
                momentum: row3(&row, MOMENTUM),
                trail: &trail,
                centre: None,
                trail_centres: &[],
                track: &[],
                force: None,
            }
        };
        self.view.ui(ui, h, &f, &tp, &self.tip("view"))
    }

    fn forces(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32) {
        let fb = view::free_body(&self.live, Some(&mut self.arrows), Some(&mut self.asides));
        let t = self.live.t();
        if t - self.sizes_at >= SIZES_EVERY || self.sizes.len() != plane_body::rows(&fb).len() || t < self.sizes_at {
            self.sizes = plane_body::sizes(&fb);
            self.sizes_at = t;
        }
        let tip = self.tip("forces");
        plane_free_body(ui, h, &fb, &self.sizes, "The forces on the top", &tip, paint);
    }

    /// The tilt as it runs, each change marked, the turning points it has now dashed (`_draw_tilt`).
    fn tilt_plot(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32) {
        let live = &self.live;
        let span = if live.on_table() { TABLE_SECONDS } else { TILT_SECONDS };
        let r = &live.record;
        let from = r.window_start(span);
        let t: Vec<f64> = r.t.range(from..).copied().collect();
        let theta: Vec<f64> = r.rows.range(from..).map(tilt_of).collect();
        let end = t.last().copied().unwrap_or(0.0).max(span);
        let turns = self.turns();
        let mut seen = if theta.is_empty() {
            vec![0.0, 90.0]
        } else {
            vec![
                theta.iter().copied().fold(f64::INFINITY, f64::min),
                theta.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            ]
        };
        seen.extend([turns.0, turns.1].into_iter().filter(|v| v.is_finite()));
        let lo = seen.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = seen.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let pad = (0.15 * (hi - lo)).max(0.5);
        let (y0, y1) = ((lo - pad).max(0.0), (hi + pad).min(180.0));
        let marks: Vec<f64> = live.edits.iter().copied().filter(|m| *m > end - span).collect();
        let scrub_at = self.scrub.filter(|s| *s < live.t() - 1e-9).or(self.scrub);
        let curve = peaks(&t, &theta, end - span, end, ui.available_width().max(1.0) as usize);
        let tip = if live.on_table() {
            self.tip("table_tilt_plot")
        } else {
            self.tip("tilt_plot")
        };
        let lin = (false, false);
        let response = still(ui, "tilt", h, "Time (s)", "Tilt θ (°)").show(ui, |p| {
            p.set_plot_bounds_x((end - span)..=end);
            p.set_plot_bounds_y(y0..=y1);
            for th in [turns.0, turns.1] {
                if th.is_finite() {
                    p.hline(
                        HLine::new("", th)
                            .color(paint("fit"))
                            .style(LineStyle::Dashed { length: 6.0 }),
                    );
                }
            }
            for m in &marks {
                p.vline(
                    VLine::new("", *m)
                        .color(paint("faint"))
                        .style(LineStyle::Dashed { length: 5.0 }),
                );
            }
            p.line(line("", &curve, paint("mass.0"), 2.0, lin).allow_band(false));
            if let Some(s) = scrub_at {
                p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
            }
            (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
        });
        if let Some(s) = scrub_at {
            plots::scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        rich::tip(response.response.clone(), &tip);
        let (pointer, pressed) = response.inner;
        if pressed
            && !self.running
            && let Some(at) = pointer
            && let Some(first) = self.live.record.t.front()
        {
            self.scrub = Some(at.x.clamp(first.max(end - span), self.live.t()));
        }
    }

    /// The turning points it has now (degrees; NaN on a table).
    fn turns(&self) -> (f64, f64) {
        let live = &self.live;
        if live.on_table() {
            return (f64::NAN, f64::NAN);
        }
        let row = live.last();
        view::potential_view(
            &live.motion.top,
            row3(row, MOMENTUM),
            row3(row, AXIS),
            row[col("energy")],
        )
        .turns
    }

    /// Back where it was let go, held there until started; the points kept (`reset`).
    fn reset_run(&mut self) {
        self.running = false;
        self.let_go();
    }

    // ------------------------------------------------------------- the right: the tabs

    fn tabs(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let cup = !self.live.on_table();
        ui.horizontal_wrapped(|ui| {
            for (i, name) in TABS.iter().enumerate() {
                ui.add_enabled_ui(cup || i != TAB_PRECESSION, |ui| {
                    ui.selectable_value(&mut self.state.tab, i, *name);
                });
            }
        });
        ui.separator();
        match self.state.tab {
            TAB_PATH => self.path_tab(ui, paint),
            TAB_PRECESSION => self.precession_tab(ui, paint),
            TAB_POTENTIAL => self.potential_tab(ui, paint),
            _ => {
                rich::label(ui, THEORY, false);
            }
        }
    }

    fn path_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let pv = view::path_view(&self.live);
        let k = every(pv.x.len(), PATH_POINTS);
        let lin = (false, false);
        let h = (ui.available_height() - 50.0).max(200.0);
        let (k_mm, tip, note) = if pv.track {
            (1000.0, self.tip("track_plot"), TRACK_NOTE)
        } else {
            (1.0, self.tip("path_plot"), PATH_NOTE)
        };
        let path = Curve::new(
            pv.x.iter().step_by(k).map(|v| v * k_mm).collect(),
            pv.y.iter().step_by(k).map(|v| v * k_mm).collect(),
        );
        let now = Curve::point(pv.now.0 * k_mm, pv.now.1 * k_mm);
        let mut circles = Vec::new();
        if !pv.track {
            for th in [self.turns().0, self.turns().1] {
                if th.is_finite() {
                    let r = th.to_radians().sin();
                    let ring = (0..121).map(|i| 2.0 * std::f64::consts::PI * i as f64 / 120.0);
                    circles.push(Curve::new(
                        ring.clone().map(|a| r * a.cos()).collect(),
                        ring.map(|a| r * a.sin()).collect(),
                    ));
                }
            }
        }
        let response = still(ui, "path", h, "", "")
            .with(|p| p.data_aspect(1.0).show_axes([true, true]))
            .show(ui, |p| {
                for c in &circles {
                    p.line(line("", c, paint("fit"), 1.0, lin).style(LineStyle::Dotted { spacing: 4.0 }));
                }
                p.line(line("", &path, paint("mass.1"), 1.5, lin).allow_band(false));
                p.points(dots("", &now, paint("strong"), 4.0, true, lin));
            });
        plots::named(&response.response, "The end of the axis, seen from above");
        rich::tip(response.response, &tip);
        rich::label(ui, note, true);
    }

    fn precession_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.horizontal_wrapped(|ui| {
            let r = ui.checkbox(&mut self.show_theory, "Show the theory");
            rich::tip(r, &self.tip("theory"));
            let r = ui.button("Clear points");
            rich::tip(r.clone(), CLEAR_TIP);
            if r.clicked() {
                self.clear_points();
            }
        });
        let live = &self.live;
        let points = &self.log.points;
        let most = points
            .iter()
            .map(|p| p.spin.abs())
            .chain([self.state.spin_rpm.abs(), 100.0])
            .fold(f64::NEG_INFINITY, f64::max);
        let theory = (self.show_theory && !live.on_table()).then(|| {
            let tilt = tilt_of(live.last());
            view::precession_view(&live.motion.top, tilt, points, 2.0 * most)
        });
        let mine = Curve::new(
            points.iter().map(|p| p.spin).collect(),
            points.iter().map(|p| p.rate.abs()).collect(),
        );
        let logs = (false, true);
        // with the points alone, a range about them, as pyqtgraph's (about half a decade either way of one point)
        let only_points = (theory.is_none() && !mine.y.is_empty()).then(|| {
            let lo = mine.y.iter().copied().fold(f64::INFINITY, f64::min).log10();
            let hi = mine.y.iter().copied().fold(f64::NEG_INFINITY, f64::max).log10();
            let pad = (0.47 - 0.5 * (hi - lo)).max(0.1 * (hi - lo));
            (lo - pad, hi + pad)
        });
        let h = (ui.available_height() - 60.0).max(200.0);
        let response = still(ui, "precession", h, "Spin (rpm)", "Precession rate (rad/s)")
            .logs(false, true)
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(0.0..=1.2 * most);
                if let Some((lo, hi)) = only_points {
                    p.set_plot_bounds_y(lo..=hi);
                }
                let keep = |x: &[f64], y: &[f64]| -> Curve {
                    let (x, y): (Vec<f64>, Vec<f64>) = x
                        .iter()
                        .zip(y)
                        .filter(|(_, v)| v.is_finite() && **v > 0.0)
                        .map(|(a, b)| (*a, *b))
                        .unzip();
                    Curve::new(x, y)
                };
                // both laws in the legend even when the theory isn't drawn, as the Python's always are
                let (slow, fast) = match &theory {
                    Some(pv) => (keep(&pv.spin, &pv.slow), keep(&pv.spin, &pv.fast)),
                    None => (Curve::new(vec![], vec![]), Curve::new(vec![], vec![])),
                };
                p.line(line("slow steady", &slow, paint("mass.0"), 2.0, logs));
                p.line(line("fast steady", &fast, paint("mass.1"), 2.0, logs));
                if !mine.x.is_empty() {
                    p.points(dots("", &mine, paint("strong"), 5.0, true, logs));
                }
            });
        rich::tip(response.response, &self.tip("precession_plot"));
        let note = match points.last() {
            Some(p) => format!(
                "Your latest point: {} rpm, {} rad/s at about {}° ({} point{}). Let it run 3 s after each change for \
                 another.",
                number(p.spin, 4),
                number(p.rate.abs(), 4),
                number(p.tilt, 3),
                points.len(),
                if points.len() != 1 { "s" } else { "" }
            ),
            None => NO_POINTS.to_string(),
        };
        rich::label(ui, &note, true);
    }

    fn potential_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let live = &self.live;
        let row = *live.last();
        let lin = (false, false);
        let h = (ui.available_height() - 50.0).max(200.0);
        if live.on_table() {
            let table = live.table.expect("on a table");
            let pv = view::table_potential_view(&table, row[col("jellett")], row3(&row, AXIS), row[col("energy")]);
            let from = live.since_change();
            let n = live.record.len() - from;
            let k = every(n, 2000);
            let trace = Curve::new(
                live.record.rows.range(from..).step_by(k).map(tilt_of).collect(),
                live.record
                    .rows
                    .range(from..)
                    .step_by(k)
                    .map(|r| r[col("energy")])
                    .collect(),
            );
            let curve = Curve::new(pv.theta.clone(), pv.u.clone());
            let now = Curve::point(pv.now, pv.level);
            // a plot of its own: the cup's kept its bounds, which the table's energies fell outside (#950 A11)
            let response = still(ui, "table potential", h, "Tilt θ (°)", "E (J)").show(ui, |p| {
                p.line(line("", &trace, paint("mass.1"), 1.0, lin).allow_band(false));
                p.line(line("", &curve, paint("mass.0"), 2.0, lin));
                p.points(dots("", &now, paint("strong"), 5.0, true, lin));
            });
            rich::tip(response.response, &self.tip("energy_plot"));
            rich::label(ui, TABLE_POTENTIAL_NOTE, true);
            return;
        }
        let pv = view::potential_view(
            &live.motion.top,
            row3(&row, MOMENTUM),
            row3(&row, AXIS),
            row[col("energy")],
        );
        let lo: Vec<f64> = [pv.turns.0, pv.turns.1].into_iter().filter(|v| v.is_finite()).collect();
        let a = lo.iter().copied().chain([pv.now]).fold(f64::INFINITY, f64::min) - 15.0;
        let b = lo.iter().copied().chain([pv.now]).fold(f64::NEG_INFINITY, f64::max) + 15.0;
        let (x0, x1) = (a.max(0.0), b.min(180.0));
        let (x, u): (Vec<f64>, Vec<f64>) = pv
            .theta
            .iter()
            .zip(&pv.u)
            .filter(|(t, _)| **t >= x0 && **t <= x1)
            .map(|(t, v)| (*t, *v))
            .unzip();
        let low = u.iter().copied().fold(f64::INFINITY, f64::min);
        let span = (pv.level - low).max(1e-6 * low.abs() + 1e-9);
        let shown = !u.is_empty();
        let curve = Curve::new(x, u);
        let now = Curve::point(pv.now, pv.level);
        let response = still(ui, "potential", h, "Tilt θ (°)", "U (J)").show(ui, |p| {
            if shown {
                p.set_plot_bounds_x(x0..=x1);
                p.set_plot_bounds_y((low - 0.2 * span)..=(pv.level + 1.5 * span));
            }
            for th in [pv.turns.0, pv.turns.1] {
                if th.is_finite() {
                    p.vline(
                        VLine::new("", th)
                            .color(paint("fit"))
                            .style(LineStyle::Dashed { length: 6.0 }),
                    );
                }
            }
            p.hline(
                HLine::new("", pv.level)
                    .color(paint("force"))
                    .width(1.5)
                    .style(LineStyle::Dashed { length: 6.0 }),
            );
            p.line(line("", &curve, paint("mass.0"), 2.0, lin));
            p.points(dots("", &now, paint("strong"), 5.0, true, lin));
        });
        rich::tip(response.response, &self.tip("potential_plot"));
        rich::label(ui, POTENTIAL_NOTE, true);
    }
}

impl Default for GyroscopePage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for GyroscopePage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
        let t = self.live.t();
        self.scrub = (!on && self.live.record.len() > 1).then_some(t);
    }

    fn reset(&mut self) {
        self.reset_run();
    }

    fn started(&self) -> bool {
        self.live.t() > 0.0
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn defaults(&mut self) {
        let tab = self.state.tab;
        let first = self.trials[0].clone();
        self.state = GyroState {
            name: String::new(),
            note: String::new(),
            ..first
        };
        self.state.tab = tab;
        self.running = false;
        self.handled_at = None;
        self.let_go();
        self.trial_box.unpick();
    }

    fn no_pluck(&self) -> String {
        "Nothing to pluck: drag the top to push it. Space starts it.".into()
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
        let i = i.min(TABS.len() - 1);
        if i != TAB_PRECESSION || !self.live.on_table() {
            self.state.tab = i;
        }
    }

    fn practice_state(&self) -> Option<&dyn std::any::Any> {
        Some(&self.state)
    }

    /// A practice problem's setup (or Defaults'): the top as it says, let go and running (`load_setup`).
    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<GyroState>()
            .expect("the Gyroscope's setup is its state")
            .clone();
        self.trial_box.unpick();
        self.apply_trial(&t);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.live.t(), PLAYBACK[self.state.playback]))
    }

    fn set_speed(&mut self, speed: f64) -> bool {
        let Some(i) = crate::timing::speed_index(&PLAYBACK, speed) else {
            return false;
        };
        self.state.playback = i;
        true
    }

    fn frame(&mut self, dt: f64) {
        if !self.running {
            return;
        }
        self.frames += 1;
        let wanted = dt * PLAYBACK[self.state.playback];
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.live.t());
        crate::timing::stepping(|| self.live.advance_most(duration));
        let ran = self.live.t() - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.measure();
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("gyroscope controls")
            .resizable(true)
            .default_size(300.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("gyroscope tabs")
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_trial_parses_from_the_export() {
        let page = GyroscopePage::new();
        assert_eq!(page.trials.len(), 8);
        assert_eq!(page.trials[6].setting, Setting::Table);
        assert_eq!(page.trials[7].setting, Setting::Tippe);
        assert_eq!(page.trials[5].shape, Shape::Square);
    }
}

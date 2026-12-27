//! The Quarter-car, ported (#689 item 14, port step 3) from `gui/quarter_car.py` and `gui/car_view.py`: a car driven
//! over a rough road, live, and the conflict between comfort, grip and travel.
//!
//! The car drives over a road laid as it goes, to an ISO 8608 class, stepped exactly (`vib_models::live_car::LiveCar`):
//! the quarter car or, switched as it drives, half a car (the body bouncing and pitching over two wheels, the rear on
//! the front's road a moment later). Left: the road (its class, the speed, a bump), the car (body, wheel, spring,
//! damper, tire, Half car), then the Things to try (`native/data/quarter_car_page.json`, the Python's). Center: the
//! car drawn driving (`car_drawn.rs`, grips on the body, the wheel, the spring and the damper) beside the body's free
//! body (a column a force; the half car's beam cut free, in the plane); the run's controls; the trace of the road,
//! the wheel and the body (scrubbed when paused); the readout. Right:
//! the PSDs tab (an output's PSD built by driving, the exact one on request), the Trade-off (comfort against grip
//! over dampers, worked out, with the drive's point), the Half car (the wheelbase's filter, the body's modes) and
//! Theory, which points to the notes.
//!
//! What the page shows is `vib_models::quarter_car_views`' (golden-checked against the Python); this binds the
//! controls to the state (`CarState`) and draws. The tabs are worked out again only when what they're drawn from
//! changes (the PSD's blocks, whether the drive's point is in, the car, the road, the tab: the Python's `_news`); the
//! Trade-off's sweep once for each car and road.
//!
//! Working on it: `tests/quarter_car_page.rs` (every control named, it drives and counts, the grips, the bump, the
//! switch to the half car, the tabs, the trials and predictions after play, Reset and Defaults, a practice setup).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{LineStyle, VLine};
use serde_json::Value;
use vib_models::free_body::ArrowScale;
use vib_models::grips::Grip;
use vib_models::live_car::{CHANNELS, LiveCar, MAX_STEPS};
use vib_models::quarter_car::CLASS_NAMES;
use vib_models::quarter_car_trials::{self as trials, CarState, SPEEDS, TAB_HALF, TAB_PSD, TAB_TRADE, car, road};
use vib_models::quarter_car_views::{
    self as view, HalfView, PSD_BAND, PsdView, SPRING_FACTORS, SWING, Swept, TradeView,
};
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number};

use crate::car_drawn::{CarDid, CarPaint, CarView};
use crate::data::ThemeData;
use crate::drawn::free_body_columns;
use crate::look::color;
use crate::page::Page;
use crate::plane_body::plane_free_body;
use crate::plots::{self, SteadyRange, dashed, dots, line, named, scrub_diamond, still};
use crate::present;
use crate::rich;
use crate::trials::{Ask, Run, TrialBox};

pub const TABS: [&str; 4] = ["PSDs", "Trade-off", "Half car", "Theory"];
pub const FORCES_NAME: &str = "The forces on the body";
pub const DATA: &str = include_str!("../../data/quarter_car_page.json");
const PLAYED_AFTER: f64 = 3.0; // s of driving after a touch before a prediction is asked
const STEP: f64 = 0.05; // s: a test's step's slice
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const BUMP: (f64, f64) = (0.05, 0.5); // m: the button's bump, high and long
const TRIALS_TIP: &str = "<p>Drives to come back to, started at once. Once you've handled the car, some ask you to \
predict what you'll see first.</p>";
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
bar, or F1.</p>";

/// What each grip sets: e times every `per` display units dragged, within its box's range (`GRIPS`).
pub fn grip(name: &str) -> Option<Grip> {
    Some(match name {
        "sprung" => Grip::new("sprung", 50.0, 2000.0, 0.5, 0.0),
        "unsprung" => Grip::new("unsprung", 10.0, 200.0, 0.5, 0.0),
        "spring" => Grip::new("spring", 2.0, 200.0, 0.4, 0.0),
        "damper" => Grip::new("damper", 50.0, 20000.0, 0.4, 0.0),
        _ => return None,
    })
}

/// A trial from the exported JSON (`core/plain.py`'s form of `CarState`), its prediction left to the trial box: a
/// field it leaves out, the default's.
pub fn trial(v: &Value) -> CarState {
    let d = CarState::default();
    let f = |k: &str, d: f64| v[k].as_f64().unwrap_or(d);
    let b = |k: &str, d: bool| v[k].as_bool().unwrap_or(d);
    let u = |k: &str, d: usize| v[k].as_u64().map_or(d, |x| x as usize);
    CarState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        grade: v["grade"].as_str().map_or(d.grade.clone(), Into::into),
        kmh: f("kmh", d.kmh),
        sprung: f("sprung", d.sprung),
        unsprung: f("unsprung", d.unsprung),
        spring: f("spring", d.spring),
        damper: f("damper", d.damper),
        tyre: f("tyre", d.tyre),
        half: b("half", d.half),
        index: f("index", d.index),
        rear: f("rear", d.rear),
        channel: u("channel", d.channel),
        theory: b("theory", d.theory),
        tab: u("tab", d.tab),
        speed: f("speed", d.speed),
        bump: f("bump", d.bump),
    }
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

/// What the Trade-off's sweep is worked out from: the car's five values and the road (speed, class).
type SweepKey = (u64, u64, u64, u64, u64, u64, String);

/// A box in the car's form: its label, its name, its field, its range, its digits and its unit.
type CarField = (
    &'static str,
    &'static str,
    &'static str,
    (f64, f64),
    usize,
    &'static str,
);

/// What the tabs are drawn from (`_news`).
#[derive(Clone, Debug, PartialEq)]
struct News {
    blocks: usize,
    counted: i64,
    car: String,
    speed: u64,
    grade: String,
    tab: usize,
    channel: usize,
    theory: bool,
    index: u64,
    rear: u64,
}

pub struct QuarterCarPage {
    pub live: LiveCar,
    pub state: CarState, // the controls' values
    pub trials: Vec<CarState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub car_view: CarView,
    handled_at: Option<f64>,
    grip_start: f64,
    gain_scale: ArrowScale,
    arrows: ArrowScale,
    labels: Vec<String>, // the free-body diagram's sizes as last written
    labels_at: f64,
    /// Paused: the time the car is drawn at, scrubbed back on the trace.
    pub scrub: Option<f64>,
    trace_y: SteadyRange,
    budget: Budget,
    psd: Option<(News, PsdView)>,
    trade: Option<(News, TradeView)>,
    swept: Option<(SweepKey, Swept)>,
    half: Option<(News, HalfView)>,
}

impl QuarterCarPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/quarter_car_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<CarState> = list.iter().map(trial).collect();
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
        let opening = CarState::default();
        let mut page = Self {
            live: trials::live(&opening).expect("the opening car"),
            state: opening.clone(),
            trials,
            trial_box,
            tips,
            running: false,
            car_view: CarView::default(),
            handled_at: None,
            grip_start: 0.0,
            gain_scale: ArrowScale::new(SWING / 0.8),
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            scrub: None,
            trace_y: SteadyRange::default(),
            budget: Budget::default(),
            psd: None,
            trade: None,
            swept: None,
            half: None,
        };
        page.setup(&opening, false);
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    /// Set up as `t` says: a new drive from the start of the road, at rest, or going (a bump laid, if any)
    /// (`_setup`).
    pub fn setup(&mut self, t: &CarState, start: bool) {
        let Ok(live) = trials::live(t) else {
            return;
        };
        self.live = live;
        self.state = CarState {
            name: String::new(),
            note: String::new(),
            bump: 0.0,
            ..t.clone()
        };
        self.gain_scale = ArrowScale::new(SWING / 0.8);
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.handled_at = None;
        self.budget.forget();
        self.trace_y.reset();
        self.stop();
        if start {
            if t.bump > 0.0 {
                self.live.bump(t.bump, BUMP.1);
            }
            self.running = true;
        }
    }

    fn stop(&mut self) {
        self.running = false;
        self.scrub = None;
    }

    /// A Thing to try: set up as it says, and driving (`apply_trial`).
    pub fn apply_trial(&mut self, t: &CarState) {
        self.setup(t, true);
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t);
        }
    }

    /// Whether the reader has handled the car (a change, a bump, a grip).
    pub fn handled_yet(&self) -> bool {
        self.handled_at.is_some()
    }

    /// A field changed in its box (`_on_field`): the view's own fields redraw the tab; the car's and the road's
    /// change the drive as it goes.
    pub fn field(&mut self, name: &str, next: CarState) {
        self.state = CarState { bump: 0.0, ..next };
        if matches!(name, "speed" | "tab" | "channel" | "theory") {
            return;
        }
        self.handled();
        let _ = trials::configure(&mut self.live, &self.state);
    }

    /// A bump laid ahead, and the car driving (`_on_bump`).
    pub fn bump(&mut self) {
        self.handled();
        self.live.bump(BUMP.0, BUMP.1);
        if !self.running {
            self.running = true;
            self.scrub = None;
        }
    }

    fn grip_value(&self, name: &str) -> f64 {
        match name {
            "sprung" => self.state.sprung,
            "unsprung" => self.state.unsprung,
            "spring" => self.state.spring,
            _ => self.state.damper,
        }
    }

    fn hand(&mut self, did: Vec<CarDid>) {
        for d in did {
            match d {
                CarDid::GripTaken(name) => self.grip_start = self.grip_value(&name),
                CarDid::GripMoved(name, distance) => {
                    let Some(g) = grip(&name) else {
                        continue;
                    };
                    let value = g.dragged(self.grip_start, distance);
                    let mut s = self.state.clone();
                    match name.as_str() {
                        "sprung" => s.sprung = value,
                        "unsprung" => s.unsprung = value,
                        "spring" => s.spring = value,
                        _ => s.damper = value,
                    }
                    self.field(&name, s);
                }
                CarDid::GripReleased(_) => {}
            }
        }
    }

    /// Back to the start of the same road, at rest, the car as it is, waiting (`reset`).
    fn reset_run(&mut self) {
        let _ = self.live.reset();
        self.gain_scale = ArrowScale::new(SWING / 0.8);
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.trace_y.reset();
        self.stop();
    }

    fn after_step(&mut self) {
        if let Some(at) = self.handled_at
            && self.live.t - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    /// Drive on by `duration` s of simulated time at once (tests and the parity check), in slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.live.t + duration;
        while self.live.t < end - 1e-9 {
            let before = self.live.t;
            self.live.advance((end - self.live.t).min(STEP) + 1e-12, MAX_STEPS);
            if self.live.t <= before {
                break;
            }
        }
        self.after_step();
    }

    fn gain(&mut self, at: Option<f64>) -> f64 {
        let t = at.unwrap_or(self.live.t);
        self.gain_scale.update(t, view::peak(&self.live, at))
    }

    fn news(&self) -> News {
        let l = &self.live;
        News {
            blocks: l.blocks(),
            counted: (l.counted() / 2.0).floor() as i64,
            car: format!("{:?} {:?}", l.car, l.half),
            speed: l.speed.to_bits(),
            grade: l.grade.clone(),
            tab: self.state.tab,
            channel: self.state.channel,
            theory: self.state.theory,
            index: self.state.index.to_bits(),
            rear: self.state.rear.to_bits(),
        }
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let names = [
            "force",
            "structure",
            "grey",
            "strong",
            "muted",
            "background",
            "mass.0",
            "mass.1",
            "mass.2",
            "mass.3",
            "energy.potential",
            "energy.dissipated",
        ];
        let roles: HashMap<String, Color32> = names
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

    /// A number box in a form's grid, labelled `label` and named `name`: whether it changed.
    #[allow(clippy::too_many_arguments)]
    fn number(
        ui: &mut egui::Ui,
        label: &str,
        name: &str,
        value: &mut f64,
        range: (f64, f64),
        digits: usize,
        suffix: &str,
        tip: &str,
    ) -> bool {
        let l = ui.label(label);
        let speed = (*value).abs().max(range.0.abs().max(0.1)) * 0.005;
        let r = ui
            .add(
                egui::DragValue::new(value)
                    .range(range.0..=range.1)
                    .speed(speed)
                    .max_decimals(digits)
                    .custom_formatter(move |v, _| box_text(v, digits))
                    .custom_parser(box_number)
                    .suffix(suffix),
            )
            .labelled_by(l.id);
        let name = name.to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    /// A combo box in a form's grid, labelled `label` and named `name`, over `items`: whether it changed.
    fn combo(ui: &mut egui::Ui, label: &str, name: &str, at: &mut usize, items: &[String], tip: &str) -> bool {
        let l = ui.label(label);
        let before = *at;
        let shown = items.get(*at).cloned().unwrap_or_default();
        let r = egui::ComboBox::from_id_salt(name)
            .selected_text(shown)
            .show_ui(ui, |ui| {
                for (i, item) in items.iter().enumerate() {
                    ui.selectable_value(at, i, item);
                }
            })
            .response
            .labelled_by(l.id);
        let name = name.to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &name));
        rich::tip(r, tip);
        ui.end_row();
        *at != before
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tip = |k: &str| self.tip(k);
        let tips: HashMap<&str, String> = [
            "grade", "kmh", "bump", "sprung", "unsprung", "spring", "damper", "tyre", "half",
        ]
        .into_iter()
        .map(|k| (k, tip(k)))
        .collect();
        let mut s = self.state.clone();
        let mut changed: Option<&str> = None;
        let mut bump = false;

        ui.strong("The road");
        egui::Grid::new("car road").num_columns(2).show(ui, |ui| {
            let items: Vec<String> = CLASS_NAMES.iter().map(|g| format!("Class {g}")).collect();
            let mut at = CLASS_NAMES.iter().position(|g| *g == s.grade).unwrap_or(2);
            if Self::combo(ui, "Class:", "Class", &mut at, &items, &tips["grade"]) {
                s.grade = CLASS_NAMES[at].into();
                changed = Some("grade");
            }
            if Self::number(
                ui,
                "Speed:",
                "Speed",
                &mut s.kmh,
                (5.0, 200.0),
                0,
                " km/h",
                &tips["kmh"],
            ) {
                changed = Some("kmh");
            }
        });
        let r = ui.button("Lay a bump");
        bump |= r.clicked();
        rich::tip(r, &tips["bump"]);
        ui.separator();

        ui.strong("The car");
        egui::Grid::new("car car").num_columns(2).show(ui, |ui| {
            let fields: [CarField; 5] = [
                ("Body:", "Body", "sprung", (50.0, 2000.0), 0, " kg"),
                ("Wheel:", "Wheel", "unsprung", (10.0, 200.0), 0, " kg"),
                ("Spring:", "Spring", "spring", (2.0, 200.0), 1, " kN/m"),
                ("Damper:", "Damper", "damper", (0.0, 20000.0), 0, " N·s/m"),
                ("Tire:", "Tire", "tyre", (50.0, 1000.0), 0, " kN/m"),
            ];
            for (label, name, key, range, digits, unit) in fields {
                let value = match key {
                    "sprung" => &mut s.sprung,
                    "unsprung" => &mut s.unsprung,
                    "spring" => &mut s.spring,
                    "damper" => &mut s.damper,
                    _ => &mut s.tyre,
                };
                if Self::number(ui, label, name, value, range, digits, unit, &tips[key]) {
                    changed = Some(key);
                }
            }
        });
        let r = ui.checkbox(&mut s.half, "Half car");
        if r.changed() {
            changed = Some("half");
        }
        rich::tip(r, &tips["half"]);
        if let Some(name) = changed {
            self.field(name, s);
        }
        if bump {
            self.bump();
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
        let scrubbed = self.scrub.filter(|t| *t < self.live.t - 1e-9);
        let gain = self.gain(scrubbed);
        let picture = view::car_picture(&self.live, gain, scrubbed);
        let car_paint = CarPaint {
            structure: paint("structure"),
            body: paint("mass.0"),
            wheel: paint("mass.1"),
            grey: paint("grey"),
            strong: paint("strong"),
            muted: paint("muted"),
            background: paint("background"),
        };
        // the Python's center column: the car and the free body 4 parts, the trace 3
        let parts = (ui.available_height() - 110.0).max(380.0) / 7.0;
        let height = (4.0 * parts).clamp(230.0, 420.0);
        let fb = view::free_body(&self.live, Some(&mut self.arrows));
        let t = self.live.t;
        if t - self.labels_at >= TEXT_EVERY || self.labels.len() != fb.arrows.len() + 1 || t < self.labels_at {
            self.labels = crate::plane_body::sizes(&fb);
            self.labels_at = t;
        }
        let (car_tip, forces_tip) = (self.tip("car"), self.tip("forces_plot"));
        let width = ui.available_width();
        let mut did = Vec::new();
        // the Python's 3:2, the car to the body's free body, a column a force
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.allocate_ui(egui::vec2(0.6 * width, height), |ui| {
                did = self.car_view.ui(ui, height, picture, &car_paint, &car_tip);
            });
            ui.add(egui::Separator::default().vertical().spacing(0.0));
            ui.allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                // the half car's body is a beam cut free (its outline): drawn in the plane, as the Python's
                if fb.outline.is_some() {
                    plane_free_body(ui, height, &fb, &self.labels, FORCES_NAME, &forces_tip, paint)
                } else {
                    free_body_columns(ui, height, &fb, &self.labels, FORCES_NAME, &forces_tip, paint)
                }
            });
        });
        self.hand(did);

        let speed_tip = "<p>Simulated seconds per second.</p>";
        ui.horizontal_wrapped(|ui| {
            ui.label("Speed:");
            let speed = egui::ComboBox::from_id_salt("speed")
                .selected_text(speed_text(self.state.speed))
                .show_ui(ui, |ui| {
                    for s in SPEEDS {
                        ui.selectable_value(&mut self.state.speed, s, speed_text(s));
                    }
                })
                .response;
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Playback speed"));
            rich::tip(speed, speed_tip);
            let clock = match scrubbed {
                Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(self.live.t, 4)),
                None => format!("t = {} s", number(self.live.t, 4)),
            };
            ui.label(clock);
        });
        self.trace(ui, (3.0 * parts).clamp(130.0, 300.0), paint, scrubbed);
        rich::label(ui, &view::readout(&self.live), false);
    }

    /// The road under the front wheel, the wheel and the body (the half car's rear wheel too), the changes marked;
    /// paused, pressed to scrub.
    fn trace(&mut self, ui: &mut egui::Ui, height: f32, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let tv = view::trace(&self.live);
        let lin = (false, false);
        let scrub_at = scrubbed.or(self.scrub);
        let tip = self.tip("trace_plot");
        let y = if tv.top > 0.0 {
            self.trace_y.fit(-tv.top, tv.top)
        } else {
            self.trace_y.shown
        };
        let first = self.live.record.t.first().copied();
        let response = still(ui, "car trace", height, "Time (s)", "Height (mm)")
            .x_unprefixed()
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(tv.span.0..=tv.span.1);
                plots::y_range(p, y);
                for m in &tv.marks {
                    p.vline(
                        VLine::new("", *m)
                            .color(paint("grey"))
                            .style(LineStyle::Dashed { length: 6.0 }),
                    );
                }
                p.line(line("road", &tv.road, paint("structure"), 1.5, lin));
                p.line(line("wheel", &tv.wheel, paint("mass.1"), 1.5, lin));
                p.line(line("rear wheel", &tv.rear, paint("mass.2"), 1.5, lin)); // in the legend always, as in the Python
                p.line(line("body", &tv.body, paint("mass.0"), 2.5, lin));
                if let Some(s) = scrub_at {
                    p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
                }
                (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
            });
        if let Some(s) = scrub_at {
            scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        named(&response.response, "Height against Time");
        rich::tip(response.response.clone(), &tip);
        let (pointer, pressed) = response.inner;
        if pressed
            && let Some(at) = pointer
            && !self.running
            && let Some(first) = first
        {
            self.scrub = Some(at.x.clamp(first, self.live.t));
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
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| match self.state.tab {
                TAB_PSD => self.psd_tab(ui, paint),
                TAB_TRADE => self.trade_tab(ui, paint),
                TAB_HALF => self.half_tab(ui, paint),
                _ => {
                    rich::label(ui, THEORY, false);
                }
            });
    }

    fn psd_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let (t_channel, t_theory) = (self.tip("channel"), self.tip("theory"));
        let mut s = self.state.clone();
        ui.strong("The PSD");
        egui::Grid::new("car psd").num_columns(2).show(ui, |ui| {
            let items: Vec<String> = CHANNELS.iter().map(|c| c.to_string()).collect();
            Self::combo(ui, "Output:", "Output", &mut s.channel, &items, &t_channel);
        });
        let r = ui.checkbox(&mut s.theory, "Exact PSD");
        rich::tip(r, &t_theory);
        if s != self.state {
            self.field("channel", s);
        }
        let news = self.news();
        if self.psd.as_ref().is_none_or(|(k, _)| *k != news)
            && let Ok(v) = view::psd_view(&self.live, self.state.channel, self.state.theory)
        {
            self.psd = Some((news, v));
        }
        let Some((_, pv)) = &self.psd else {
            return;
        };
        let logs = (true, true);
        let tops: Vec<f64> = pv
            .built
            .y
            .iter()
            .chain(&pv.theory.y)
            .copied()
            .filter(|y| *y > 0.0)
            .collect();
        let top = tops.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let y_name = format!("{}'s PSD ({})", pv.title, pv.unit);
        let response = still(ui, "car psd", 360.0, "Frequency (Hz)", &y_name)
            .logs(true, true)
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(PSD_BAND.0.log10()..=PSD_BAND.1.log10());
                plots::y_range(p, top.is_finite().then(|| (top.log10() - 6.0, top.log10() + 0.5)));
                for m in &pv.modes {
                    p.vline(
                        VLine::new("", m.log10())
                            .color(paint("grey"))
                            .width(1.0)
                            .style(LineStyle::Dotted { spacing: 4.0 }),
                    );
                }
                if !pv.theory.is_empty() {
                    p.line(dashed("exact", &pv.theory, paint("strong"), 1.5, logs));
                }
                if !pv.built.is_empty() {
                    p.line(line("the drive's", &pv.built, paint("mass.0"), 2.0, logs));
                }
            });
        named(&response.response, &format!("{}'s PSD against Frequency", pv.title));
        rich::tip(response.response, &self.tip("psd_plot"));
        rich::label(ui, &pv.note, true);
    }

    fn trade_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let (c, r) = (car(&self.state), road(&self.state));
        let key: SweepKey = (
            c.sprung.to_bits(),
            c.unsprung.to_bits(),
            c.spring.to_bits(),
            c.damper.to_bits(),
            c.tyre.to_bits(),
            r.speed.to_bits(),
            r.grade.clone(),
        );
        if self.swept.as_ref().is_none_or(|(k, _)| *k != key)
            && let Ok(sw) = view::sweep(&c, &r)
        {
            self.swept = Some((key, sw));
        }
        let news = self.news();
        if self.trade.as_ref().is_none_or(|(k, _)| *k != news)
            && let Some((_, sw)) = &self.swept
            && let Ok(v) = view::trade_view(&self.state, &self.live, sw)
        {
            self.trade = Some((news, v));
        }
        let Some((_, tv)) = &self.trade else {
            return;
        };
        let lin = (false, false);
        let most_x = tv
            .curves
            .iter()
            .flat_map(|c| c.x.iter())
            .copied()
            .fold(0.0f64, f64::max);
        let most_y = tv
            .curves
            .iter()
            .flat_map(|c| c.y.iter())
            .copied()
            .fold(0.0f64, f64::max);
        let now_y = tv.now.y.first().copied().unwrap_or(most_y);
        let masses = ["mass.0", "mass.1", "mass.2", "mass.3"];
        let response = still(
            ui,
            "car trade",
            300.0,
            "Tire load's RMS (% of static)",
            "Body's RMS acceleration (m/s²)",
        )
        .x_unprefixed()
        .legend()
        .show(ui, |p| {
            p.set_plot_bounds_x(0.0..=(80.0f64).min(1.2 * most_x));
            p.set_plot_bounds_y(0.0..=(5.0 * now_y).min(most_y));
            for (k, (c, factor)) in tv.curves.iter().zip(SPRING_FACTORS).enumerate() {
                let name = if factor == 0.5 {
                    "½ × the spring".to_string()
                } else {
                    format!("{} × the spring", number(factor, 3))
                };
                p.line(line(&name, c, paint(masses[k % masses.len()]), 2.0, lin));
            }
            p.points(dots("this car", &tv.now, paint("strong"), 6.0, true, lin));
            if !tv.drive.is_empty() {
                p.points(dots("the drive's", &tv.drive, paint("force"), 7.0, false, lin));
            }
        });
        named(&response.response, "Body's RMS acceleration against Tire load's RMS");
        rich::tip(response.response, &self.tip("trade_plot"));
        rich::label(ui, &tv.note, true);
    }

    fn half_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let (t_index, t_rear) = (self.tip("index"), self.tip("rear"));
        let mut s = self.state.clone();
        let mut changed = None;
        ui.strong("The half car");
        egui::Grid::new("car half").num_columns(2).show(ui, |ui| {
            if Self::number(
                ui,
                "Dynamic index:",
                "Dynamic index",
                &mut s.index,
                (0.5, 2.0),
                2,
                "",
                &t_index,
            ) {
                changed = Some("index");
            }
            if Self::number(
                ui,
                "Rear spring:",
                "Rear spring",
                &mut s.rear,
                (0.5, 2.0),
                2,
                " × front",
                &t_rear,
            ) {
                changed = Some("rear");
            }
        });
        if let Some(name) = changed {
            self.field(name, s);
        }
        let news = self.news();
        if self.half.as_ref().is_none_or(|(k, _)| *k != news)
            && let Ok(v) = view::half_view(&self.state, &self.live)
        {
            self.half = Some((news, v));
        }
        let Some((_, hv)) = &self.half else {
            return;
        };
        let lin = (false, false);
        let right = hv.bounce.x.last().copied().unwrap_or(10.0);
        let response = still(ui, "car half", 240.0, "Frequency (Hz)", "Share of the road")
            .x_unprefixed()
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(0.0..=right);
                p.set_plot_bounds_y(0.0..=1.05);
                for f in &hv.modes {
                    p.vline(
                        VLine::new("", *f)
                            .color(paint("grey"))
                            .width(1.0)
                            .style(LineStyle::Dotted { spacing: 4.0 }),
                    );
                }
                p.line(line("to bounce", &hv.bounce, paint("mass.0"), 2.0, lin));
                p.line(line("to pitch", &hv.pitch, paint("mass.2"), 2.0, lin));
            });
        named(&response.response, "Share of the road against Frequency");
        rich::tip(response.response, &self.tip("half_plot"));
        rich::label(ui, &hv.note, true);
    }
}

impl Default for QuarterCarPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for QuarterCarPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
        let t = self.live.t;
        self.scrub = (!on && t > 0.0).then_some(t);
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
        self.trial_box.unpick();
        self.setup(&CarState::default(), false);
        self.state.tab = tab;
    }

    fn no_pluck(&self) -> String {
        "Nothing to pluck: Space starts the road.".into()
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

    /// A practice problem's setup (or Defaults'): set up as it says, at rest (`load_setup`).
    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<CarState>()
            .expect("the Quarter-car's setup is its state")
            .clone();
        self.trial_box.unpick();
        self.setup(&t, false);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.live.t, self.state.speed))
    }

    fn set_speed(&mut self, speed: f64) -> bool {
        let Some(i) = crate::timing::speed_index(&SPEEDS, speed) else {
            return false;
        };
        self.state.speed = SPEEDS[i];
        true
    }

    fn frame(&mut self, dt: f64) {
        if !self.running {
            return;
        }
        let wanted = dt * self.state.speed;
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.live.t);
        crate::timing::stepping(|| self.live.advance(duration, MAX_STEPS));
        let ran = self.live.t - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("car controls")
            .resizable(true)
            .default_size(280.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("car tabs")
            .resizable(true)
            .default_size(560.0)
            .size_range(340.0..=700.0)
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

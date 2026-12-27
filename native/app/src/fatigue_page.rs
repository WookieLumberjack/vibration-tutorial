//! Fatigue, ported (#689 item 14, port step 3) from `gui/fatigue.py`: a bracket on a randomly shaken base, live, its
//! root's stress counted by rainflow as it runs and its damage added up by Miner's rule, against the spectral
//! estimates.
//!
//! The bracket (a mass on its root's spring, its payload on a mount) is shaken at its base by band-limited random
//! acceleration and stepped exactly (`vib_models::live_fatigue::LiveFatigue`, on Random vibration's run). Left: the
//! shaking's level, the bracket (its mass, the payload, the root's and the mount's stiffness, the damping), then the
//! Things to try (`native/data/fatigue_page.json`, the Python's). Center: the bracket drawn shaking
//! (`chain_drawn::ChainView`, grips on every mass, spring and damper; the root's spring watched) beside its free body;
//! the run's controls; the root's stress (scrubbed when paused); the readout. Right: the Rainflow tab (the count as
//! it goes), Ranges (the counted ranges against Rayleigh's and Dirlik's, and where the damage comes from), Damage
//! (the S–N curve and its boxes, the counted cycles against it, Miner's sum against the estimates) and Theory, which
//! points to the notes.
//!
//! What the page shows is `vib_models::fatigue_views`' (golden-checked against the Python); this binds the controls
//! to the state (`FatigueState`) and draws. As the Python's, the Rainflow tab is worked out again when a reversal is
//! read, the Ranges and Damage tabs every `TAB_EVERY` frames while it runs.
//!
//! Working on it: `tests/fatigue_page.rs` (every control named, it runs and counts, the grips, the tabs, the trials
//! and predictions after play, the scrub, Reset and Defaults, a practice setup).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{HLine, LineStyle, VLine};
use serde_json::Value;
use vib_models::fatigue_trials::{self as trials, FatigueState, SPEEDS, TAB_DAMAGE, TAB_RAINFLOW, TAB_RANGES};
use vib_models::fatigue_views::{self as view, DamageView, RainflowView, RangesView};
use vib_models::free_body::ArrowScale;
use vib_models::grips::Grip;
use vib_models::live_fatigue::LiveFatigue;
use vib_models::live_random::MAX_STEPS;
use vib_models::plot::Curve;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number};

use crate::chain_drawn::{ChainDid, ChainPaint, ChainState, ChainView, Grips, Watched};
use crate::data::ThemeData;
use crate::drawn::free_body_named;
use crate::look::color;
use crate::page::Page;
use crate::plots::{self, SteadyRange, dashed, dots, line, named, scrub_diamond, still};
use crate::present;
use crate::rich;
use crate::trials::{Ask, Run, TrialBox};

pub const TABS: [&str; 4] = ["Rainflow", "Ranges", "Damage", "Theory"];
pub const CHAIN_NAME: &str = "The bracket and its payload, shaken as it runs";
pub const FORCES_NAME: &str = "The forces on the bracket";
pub const DATA: &str = include_str!("../../data/fatigue_page.json");
const PLAYED_AFTER: f64 = 3.0; // s of run after a touch before a prediction is asked
const STEP: f64 = 0.05; // s: a test's step's slice
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const TAB_EVERY: usize = 10; // frames between redraws of the Ranges and Damage tabs while it runs
const SPEED_TIP: &str = "<p>Simulated seconds per second.</p>";
const TRIALS_TIP: &str = "<p>Setups to come back to, started at once. Once you've handled the bracket, some ask you \
to predict what you'll see first.</p>";
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
bar, or F1.</p>";

/// What each grip sets (the boxes' fields): e times every `per` display units dragged, within the box's range.
pub fn grip(field: &str) -> Option<Grip> {
    Some(match field {
        "arm" => Grip::new("arm", 0.2, 20.0, 0.4, 0.0),
        "payload" => Grip::new("payload", 0.1, 20.0, 0.4, 0.0),
        "k_arm" => Grip::new("k_arm", 20.0, 5000.0, 0.3, 0.0),
        "k_mount" => Grip::new("k_mount", 2.0, 5000.0, 0.3, 0.0),
        "zeta" => Grip::new("zeta", 0.5, 20.0, 0.3, 0.0),
        _ => return None,
    })
}

/// The state's field a chain grip sets (both dampers set the one damping ratio).
pub fn field_of(name: &str, i: usize) -> &'static str {
    match (name, i) {
        ("damping", _) => "zeta",
        ("mass", 0) => "arm",
        ("mass", _) => "payload",
        ("stiffness", 0) => "k_arm",
        _ => "k_mount",
    }
}

/// A trial from the exported JSON (`core/plain.py`'s form of `FatigueState`), its prediction left to the trial box:
/// a field it leaves out, the default's.
pub fn trial(v: &Value) -> FatigueState {
    let d = FatigueState::default();
    let f = |k: &str, d: f64| v[k].as_f64().unwrap_or(d);
    FatigueState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        level: f("level", d.level),
        arm: f("arm", d.arm),
        payload: f("payload", d.payload),
        k_arm: f("k_arm", d.k_arm),
        k_mount: f("k_mount", d.k_mount),
        zeta: f("zeta", d.zeta),
        b: f("b", d.b),
        s_ref: f("s_ref", d.s_ref),
        tab: v["tab"].as_u64().map_or(d.tab, |x| x as usize),
        speed: f("speed", d.speed),
    }
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

/// A density on its bins' edges (its last 0) as pyqtgraph's `stepMode="center"` draws it: a level across each bin.
fn steps(c: &Curve) -> Curve {
    let n = c.x.len().saturating_sub(1);
    let mut x = Vec::with_capacity(2 * n);
    let mut y = Vec::with_capacity(2 * n);
    for i in 0..n {
        x.extend([c.x[i], c.x[i + 1]]);
        y.extend([c.y[i], c.y[i]]);
    }
    Curve::new(x, y)
}

/// Pairs of points as separate segments (pyqtgraph's `connect="pairs"`), the gaps NaN.
fn pairs(segments: &[(f64, f64, f64, f64)]) -> Curve {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for (a, b, c, d) in segments {
        x.extend([*a, *c, f64::NAN]);
        y.extend([*b, *d, f64::NAN]);
    }
    Curve::new(x, y)
}

/// A box in a form: its label, its name, its field, its range, its digits and its unit.
type Field = (
    &'static str,
    &'static str,
    &'static str,
    (f64, f64),
    usize,
    &'static str,
);

const BRACKET: [Field; 5] = [
    ("Bracket:", "Bracket", "arm", (0.2, 20.0), 2, " kg"),
    ("Payload:", "Payload", "payload", (0.1, 20.0), 2, " kg"),
    ("Root:", "Root", "k_arm", (20.0, 5000.0), 0, " kN/m"),
    ("Mount:", "Mount", "k_mount", (2.0, 5000.0), 1, " kN/m"),
    ("Damping:", "Damping", "zeta", (0.5, 20.0), 1, " %"),
];

fn value_of<'a>(s: &'a mut FatigueState, field: &str) -> &'a mut f64 {
    match field {
        "level" => &mut s.level,
        "arm" => &mut s.arm,
        "payload" => &mut s.payload,
        "k_arm" => &mut s.k_arm,
        "k_mount" => &mut s.k_mount,
        "zeta" => &mut s.zeta,
        "b" => &mut s.b,
        _ => &mut s.s_ref,
    }
}

pub struct FatiguePage {
    pub live: LiveFatigue,
    pub state: FatigueState, // the controls' values
    pub trials: Vec<FatigueState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub chain_view: ChainView,
    handled_at: Option<f64>,
    grip_start: f64,
    arrows: ArrowScale,
    labels: Vec<String>, // the free-body diagram's sizes as last written
    labels_at: f64,
    /// Paused: the time the bracket is drawn at, scrubbed back on the trace.
    pub scrub: Option<f64>,
    trace_y: SteadyRange,
    budget: Budget,
    frames: usize, // since the Ranges or Damage tab was last worked out
    rainflow: Option<(usize, RainflowView)>,
    ranges: Option<RangesView>,
    damage: Option<DamageView>,
}

impl FatiguePage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/fatigue_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<FatigueState> = list.iter().map(trial).collect();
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
        let opening = FatigueState::default();
        let mut chain_view = ChainView::default();
        chain_view.name = CHAIN_NAME;
        chain_view.grips = Some(Grips {
            fill: Color32::WHITE,
            edge: Color32::BLACK,
        });
        chain_view.watched = Some(Watched::Spring(0));
        let mut page = Self {
            live: trials::live(&opening).expect("the opening bracket"),
            state: opening.clone(),
            trials,
            trial_box,
            tips,
            running: false,
            chain_view,
            handled_at: None,
            grip_start: 0.0,
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            scrub: None,
            trace_y: SteadyRange::default(),
            budget: Budget::default(),
            frames: 0,
            rainflow: None,
            ranges: None,
            damage: None,
        };
        page.setup(&opening, false);
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    fn forget_tabs(&mut self) {
        self.rainflow = None;
        self.ranges = None;
        self.damage = None;
    }

    /// Set up as `t` says: a new run from rest, waiting or going (`_setup`).
    pub fn setup(&mut self, t: &FatigueState, start: bool) {
        let Ok(live) = trials::live(t) else {
            return;
        };
        self.live = live;
        self.chain_view.set_masses(self.live.random.system.masses());
        self.state = FatigueState {
            name: String::new(),
            note: String::new(),
            ..t.clone()
        };
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.handled_at = None;
        self.budget.forget();
        self.trace_y.reset();
        self.forget_tabs();
        self.stop();
        self.running = start;
    }

    fn stop(&mut self) {
        self.running = false;
        self.scrub = None;
    }

    /// A Thing to try: set up as it says, and running (`apply_trial`).
    pub fn apply_trial(&mut self, t: &FatigueState) {
        self.setup(t, true);
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t());
        }
    }

    /// Whether the reader has handled the bracket (a change in a box or by a grip).
    pub fn handled_yet(&self) -> bool {
        self.handled_at.is_some()
    }

    /// A field changed in its box (`_on_field`): the speed and the tab only redraw; the rest change the run as it
    /// goes.
    pub fn field(&mut self, name: &str, next: FatigueState) {
        self.state = next;
        self.forget_tabs();
        if matches!(name, "speed" | "tab") {
            return;
        }
        self.handled();
        let _ = trials::configure(&mut self.live, &self.state);
        self.chain_view.set_masses(self.live.random.system.masses());
    }

    fn hand(&mut self, did: Vec<ChainDid>) {
        for d in did {
            match d {
                ChainDid::GripTaken(name, i) => {
                    let mut s = self.state.clone();
                    self.grip_start = *value_of(&mut s, field_of(name, i));
                }
                ChainDid::GripMoved(name, i, distance) => {
                    let field = field_of(name, i);
                    let Some(g) = grip(field) else {
                        continue;
                    };
                    let mut s = self.state.clone();
                    *value_of(&mut s, field) = g.dragged(self.grip_start, distance);
                    self.field(field, s);
                }
                _ => {}
            }
        }
    }

    /// Back to rest at t = 0, the count emptied, the bracket as it is, waiting (`reset`).
    fn reset_run(&mut self) {
        self.live.reset();
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.trace_y.reset();
        self.forget_tabs();
        self.stop();
    }

    fn after_step(&mut self) {
        if let Some(at) = self.handled_at
            && self.live.t() - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.live.t() + duration;
        while self.live.t() < end - 1e-9 {
            let before = self.live.t();
            self.live.advance((end - self.live.t()).min(STEP) + 1e-12, MAX_STEPS);
            if self.live.t() <= before {
                break;
            }
        }
        self.forget_tabs();
        self.after_step();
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
            "fit",
            "faint",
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
        let speed = (*value).abs().max(range.0.abs().max(1e-3)) * 0.005;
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

    /// The boxes in `fields`, in a grid: the field changed, if one did.
    fn boxes(&self, ui: &mut egui::Ui, id: &str, s: &mut FatigueState, fields: &[Field]) -> Option<&'static str> {
        let mut changed = None;
        egui::Grid::new(id).num_columns(2).show(ui, |ui| {
            for (label, name, key, range, digits, unit) in fields {
                let tip = self.tip(key);
                if Self::number(ui, label, name, value_of(s, key), *range, *digits, unit, &tip) {
                    changed = Some(*key);
                }
            }
        });
        changed
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let mut s = self.state.clone();
        ui.strong("The shaking");
        let mut changed = self.boxes(
            ui,
            "fatigue shaking",
            &mut s,
            &[("Level:", "Level", "level", (0.001, 1.0), 3, " g²/Hz")],
        );
        rich::label(ui, "Flat from 10 to 250 Hz, at the bracket's base.", true);
        ui.separator();
        ui.strong("The bracket");
        changed = changed.or(self.boxes(ui, "fatigue bracket", &mut s, &BRACKET));
        if let Some(name) = changed {
            self.field(name, s);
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
        let scrubbed = self.scrub.filter(|t| *t < self.live.t() - 1e-9);
        let d = match scrubbed {
            Some(t) => view::picture_at(&self.live, t),
            None => view::chain_drawing(&self.live),
        };
        self.chain_view.fit(d.peak);
        self.chain_view.grips = Some(Grips {
            fill: paint("background"),
            edge: paint("strong"),
        });
        let chain_paint = ChainPaint {
            structure: paint("structure"),
            masses: ["mass.0", "mass.1", "mass.2", "mass.3"]
                .iter()
                .map(|r| paint(r))
                .collect(),
            force: paint("force"),
            grey: paint("grey"),
            muted: paint("muted"),
        };
        let state = ChainState {
            x: &d.x,
            force: d.force,
            target: d.target.unwrap_or(self.live.random.n()),
            force_scale: d.force_scale,
            ground: d.ground,
        };
        // the Python's center column: the bracket and its free body 4 parts, the trace 3
        let parts = (ui.available_height() - 110.0).max(380.0) / 7.0;
        let height = (4.0 * parts).clamp(150.0, 380.0);
        let fb = view::free_body(&self.live, Some(&mut self.arrows));
        let t = self.live.t();
        if t - self.labels_at >= TEXT_EVERY || self.labels.len() != fb.arrows.len() + 1 || t < self.labels_at {
            self.labels = crate::plane_body::sizes(&fb);
            self.labels_at = t;
        }
        let (chain_tip, forces_tip) = (self.tip("chain"), self.tip("forces_plot"));
        let width = ui.available_width();
        let mut did = Vec::new();
        // the Python's 3:2, the bracket to its free body
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.allocate_ui(egui::vec2(0.6 * width, height), |ui| {
                did = self.chain_view.ui(ui, height, &state, &chain_paint, &chain_tip);
            });
            ui.add(egui::Separator::default().vertical().spacing(0.0));
            let r = ui
                .allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                    free_body_named(ui, height, &fb, &self.labels, FORCES_NAME, paint)
                })
                .response;
            rich::tip(r, &forces_tip);
        });
        self.hand(did);

        ui.horizontal_wrapped(|ui| {
            ui.label("Speed:");
            let before = self.state.speed;
            let speed = egui::ComboBox::from_id_salt("speed")
                .selected_text(speed_text(before))
                .show_ui(ui, |ui| {
                    for s in SPEEDS {
                        ui.selectable_value(&mut self.state.speed, s, speed_text(s));
                    }
                })
                .response;
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Playback speed"));
            rich::tip(speed, SPEED_TIP);
            let clock = match scrubbed {
                Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(self.live.t(), 4)),
                None => format!("t = {} s", number(self.live.t(), 4)),
            };
            ui.label(clock);
        });
        self.trace(ui, (3.0 * parts).clamp(110.0, 280.0), paint, scrubbed);
        rich::label(ui, &view::readout(&self.live), false);
    }

    /// The root's stress over the last few periods, ±σ dashed, the changes marked; paused, pressed to scrub.
    fn trace(&mut self, ui: &mut egui::Ui, height: f32, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let tv = view::trace(&self.live);
        let lin = (false, false);
        let scrub_at = scrubbed.or(self.scrub);
        let tip = self.tip("trace_plot");
        let y = self.trace_y.fit(-3.5 * tv.sigma, 3.5 * tv.sigma);
        let first = self.live.random.trace.t.first().copied();
        let response = still(ui, "fatigue trace", height, "Time (s)", "Root stress (MPa)").show(ui, |p| {
            p.set_plot_bounds_x(tv.span.0..=tv.span.1);
            plots::y_range(p, y);
            for m in &tv.marks {
                p.vline(
                    VLine::new("", *m)
                        .color(paint("grey"))
                        .style(LineStyle::Dashed { length: 6.0 }),
                );
            }
            p.line(line("", &tv.stress, paint("mass.0"), 1.5, lin));
            for k in [1.0, -1.0] {
                p.hline(
                    HLine::new("", k * tv.sigma)
                        .color(paint("fit"))
                        .width(1.2)
                        .style(LineStyle::Dashed { length: 6.0 }),
                );
            }
            if let Some(s) = scrub_at {
                p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
            }
            (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
        });
        if let Some(s) = scrub_at {
            scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        named(&response.response, "Root stress against Time");
        rich::tip(response.response.clone(), &tip);
        let (pointer, pressed) = response.inner;
        if pressed
            && let Some(at) = pointer
            && !self.running
            && let Some(first) = first
        {
            self.scrub = Some(at.x.clamp(first, self.live.t()));
        }
    }

    // ------------------------------------------------------------- the right: the tabs

    fn tabs(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let before = self.state.tab;
        ui.horizontal_wrapped(|ui| {
            for (i, name) in TABS.iter().enumerate() {
                ui.selectable_value(&mut self.state.tab, i, *name);
            }
        });
        if self.state.tab != before {
            self.forget_tabs();
        }
        ui.separator();
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| match self.state.tab {
                TAB_RAINFLOW => self.rainflow_tab(ui, paint),
                TAB_RANGES => self.ranges_tab(ui, paint),
                TAB_DAMAGE => self.damage_tab(ui, paint),
                _ => {
                    rich::label(ui, THEORY, false);
                }
            });
    }

    fn rainflow_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let read = self.live.rainflow.read;
        if self.rainflow.as_ref().is_none_or(|(r, _)| *r != read) {
            self.rainflow = Some((read, view::rainflow_view(&self.live)));
        }
        let Some((_, rv)) = &self.rainflow else {
            return;
        };
        let lin = (false, false);
        let sigma = self.live.prediction().rates.sigma;
        let most = rv.reversals.y.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let top = (3.5 * sigma).max(most) * 1.05;
        let pad = 0.02 * (rv.span.1 - rv.span.0);
        let response = still(ui, "fatigue rainflow", 300.0, "Reversal", "Stress (MPa)")
            .x_unprefixed()
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(rv.span.0 - pad..=rv.span.1 + pad);
                p.set_plot_bounds_y(-top..=top);
                p.line(line("reversals read", &rv.reversals, paint("mass.0"), 1.5, lin));
                p.points(dots("", &rv.reversals, paint("mass.0"), 2.5, true, lin));
                p.line(line("a full cycle counted", &pairs(&rv.full), paint("force"), 2.5, lin));
                p.line(dashed("half a cycle", &pairs(&rv.half), paint("force"), 1.5, lin));
                p.points(dots("still on the stack", &rv.open, paint("strong"), 6.5, false, lin));
            });
        named(&response.response, "Stress against Reversal");
        rich::tip(response.response, &self.tip("rainflow_plot"));
        rich::label(ui, &rv.note, true);
    }

    fn ranges_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        if self.ranges.is_none() || (self.running && self.frames >= TAB_EVERY) {
            self.ranges = Some(view::ranges_view(&self.live));
            self.frames = 0;
        }
        let Some(gv) = &self.ranges else {
            return;
        };
        let lin = (false, false);
        let right = gv.dirlik.x.last().copied().unwrap_or(1.0);
        let tip = self.tip("ranges_plot");
        for (id, y_name, name, counted, ray, dir, legend) in [
            (
                "fatigue ranges",
                "Density (per MPa)",
                "Density (per MPa) against Stress range",
                &gv.counted,
                &gv.rayleigh,
                &gv.dirlik,
                true,
            ),
            (
                "fatigue weighted",
                "Share of the damage (per MPa)",
                "Share of the damage (per MPa) against Stress range",
                &gv.counted_damage,
                &gv.rayleigh_damage,
                &gv.dirlik_damage,
                false,
            ),
        ] {
            let top = counted
                .y
                .iter()
                .chain(&ray.y)
                .chain(&dir.y)
                .copied()
                .filter(|v| v.is_finite())
                .fold(0.0, f64::max);
            let mut plot = still(ui, id, 190.0, "Stress range (MPa)", y_name)
                .x_unprefixed()
                .y_unprefixed();
            if legend {
                plot = plot.legend();
            }
            let response = plot.show(ui, |p| {
                p.set_plot_bounds_x(0.0..=right);
                p.set_plot_bounds_y(0.0..=(1.05 * top).max(1e-9));
                let (c, r, d) = if legend {
                    ("counted", "Rayleigh (narrow band)", "Dirlik")
                } else {
                    ("", "", "")
                };
                p.line(line(c, &steps(counted), paint("mass.0"), 2.0, lin));
                p.line(line(r, ray, paint("mass.2"), 1.5, lin).style(LineStyle::Dotted { spacing: 4.0 }));
                p.line(dashed(d, dir, paint("strong"), 1.5, lin));
            });
            named(&response.response, name);
            rich::tip(response.response, &tip);
        }
        rich::label(ui, &gv.note, true);
    }

    fn damage_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let mut s = self.state.clone();
        ui.strong("The detail's S–N curve");
        let detail: [Field; 2] = [
            ("Slope b:", "Slope b", "b", (2.0, 12.0), 1, ""),
            (
                "Range at 2 million:",
                "Range at 2 million",
                "s_ref",
                (10.0, 500.0),
                0,
                " MPa",
            ),
        ];
        if let Some(name) = self.boxes(ui, "fatigue detail", &mut s, &detail) {
            self.field(name, s);
        }
        if self.damage.is_none() || (self.running && self.frames >= TAB_EVERY) {
            self.damage = Some(view::damage_view(&self.live));
            self.frames = 0;
        }
        let Some(dv) = &self.damage else {
            return;
        };
        let logs = (true, true);
        let mut xs = vec![
            dv.sn.x.iter().copied().fold(f64::INFINITY, f64::min),
            dv.sn.x.iter().copied().fold(0.0, f64::max),
        ];
        if let (Some(a), Some(b)) = (dv.spectrum.x.first(), dv.spectrum.x.last()) {
            xs.extend([*a, *b]);
        }
        let lo = xs.iter().copied().fold(f64::INFINITY, f64::min).max(0.5);
        let hi = xs.iter().copied().fold(0.0, f64::max);
        let ys: Vec<f64> = dv
            .sn
            .y
            .iter()
            .chain(&dv.spectrum.y)
            .copied()
            .filter(|v| *v > 0.0)
            .collect();
        let (y_lo, y_hi) = (
            ys.iter().copied().fold(f64::INFINITY, f64::min),
            ys.iter().copied().fold(0.0, f64::max),
        );
        let pad = 0.02 * (hi.log10() - lo.log10());
        let response = still(ui, "fatigue sn", 190.0, "Cycles", "Stress range (MPa)")
            .logs(true, true)
            .decades()
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x((lo.log10() - pad)..=(hi.log10() + pad));
                let y = (y_lo.is_finite() && y_hi > 0.0).then(|| (y_lo.log10() - 0.05, y_hi.log10() + 0.05));
                plots::y_range(p, y);
                p.line(line("S–N curve", &dv.sn, paint("strong"), 2.0, logs));
                p.line(line(
                    "counted, at least this range",
                    &dv.spectrum,
                    paint("mass.0"),
                    2.0,
                    logs,
                ));
                p.points(dots("", &dv.reference, paint("strong"), 4.5, true, logs));
            });
        named(&response.response, "Stress range against Cycles");
        rich::tip(response.response, &self.tip("sn_plot"));
        let lin = (false, false);
        let right = dv.narrow.x.last().copied().unwrap_or(1.0);
        let top = dv
            .narrow
            .y
            .last()
            .copied()
            .unwrap_or(0.0)
            .max(dv.counted.y.iter().copied().fold(0.0, f64::max));
        let top = if top > 0.0 { top } else { 1e-6 };
        let response = still(ui, "fatigue damage", 170.0, "Time counted (s)", "Miner's sum")
            .x_unprefixed()
            .y_unprefixed()
            .legend_top_left()
            .show(ui, |p| {
                p.set_plot_bounds_x(-0.02 * right..=1.02 * right);
                p.set_plot_bounds_y(-0.05 * top..=1.05 * top);
                p.line(
                    line("narrow band", &dv.narrow, paint("mass.2"), 1.5, lin)
                        .style(LineStyle::Dotted { spacing: 4.0 }),
                );
                p.line(dashed("Dirlik", &dv.dirlik, paint("strong"), 1.5, lin));
                p.line(line("counted", &dv.counted, paint("mass.0"), 2.0, lin));
            });
        named(&response.response, "Miner's sum against Time counted");
        rich::tip(response.response, &self.tip("damage_plot"));
        rich::label(ui, &dv.note, true);
    }
}

impl Default for FatiguePage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for FatiguePage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
        let t = self.live.t();
        self.scrub = (!on && t > 0.0).then_some(t);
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
        self.trial_box.unpick();
        self.setup(&FatigueState::default(), false);
        self.state.tab = tab;
    }

    fn no_pluck(&self) -> String {
        "Nothing to pluck: Space starts the shaking.".into()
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
        self.forget_tabs();
    }

    fn practice_state(&self) -> Option<&dyn std::any::Any> {
        Some(&self.state)
    }

    /// A practice problem's setup (or Defaults'): set up as it says, at rest (`load_setup`).
    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<FatigueState>()
            .expect("Fatigue's setup is its state")
            .clone();
        self.trial_box.unpick();
        self.setup(&t, false);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.live.t(), self.state.speed))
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
        let (began, before) = (Instant::now(), self.live.t());
        crate::timing::stepping(|| self.live.advance(duration, MAX_STEPS));
        let ran = self.live.t() - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.frames += 1;
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("fatigue controls")
            .resizable(true)
            .default_size(230.0)
            .size_range(210.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("fatigue tabs")
            .resizable(true)
            .default_size(490.0)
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

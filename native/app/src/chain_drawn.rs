//! The chain of N masses drawn (`gui/animation.py`'s `ChainView`): the wall (moving with the ground), a spring and
//! a dashpot to each mass, the masses sized by their mass and moving as they run, magnified, a scale bar, and the
//! force's arrow on the mass it pushes. It only draws and reports what the hand does (`ChainDid`); what a drag
//! means is the page's (`chain::drag_shape`: the rest of the chain in static balance).
//!
//! The magnification follows the motion while `auto_scale` is on (`fit`): it shrinks at once and grows slowly, so
//! the view stays calm as the motion decays, and never magnifies below `MIN_AUTO_PEAK`. Pressed, a mass is held at
//! the pointer (at most `MAX_SWING` from rest); the scale holds still under the hand.
//!
//! With `grips` (Random vibration's `RandomChainView`), a handle sits on each mass's corner, each spring and each
//! damper instead: a drag reports `GripTaken`, `GripMoved` (display units since it was taken, + to grow: up and right
//! for a mass, up for a spring or damper) and `GripReleased`, and a press on a mass that isn't a handle picks it
//! (`Picked`); no mass is held. The watched mass or spring is outlined (`watched`).
//!
//! With `fixed` (Model updating's structure, as tested), it's drawn moving and never handled.
//!
//! With `spots` (Test planning's `PlanningChainView`), a sensor spot sits above each mass: filled where there's a
//! sensor, a hollow square where there could be, the reference ringed; a click on one reports `SensorToggled` (it's
//! looked for before the handles).
//!
//! With `loop_spots` (Active control's `ControlChainView`, with `grips`), a sensor's diamond sits above each mass and
//! an actuator's triangle under each, filled at the loop's; a click on one reports `SensorMoved` or `ActuatorMoved`
//! (looked for before the handles), and a press on a mass that isn't a handle taps it (`Tapped`, with `Picked`).
//! The force's arrow is the actuator's push, drawn from its triangle under its mass, and an absorber, if one hangs,
//! is a box set on the actuator's mass.

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use vib_models::text::{fmt_with, number_with};

use crate::bases_drawn::{dashpot, spring};
use crate::controls::text_on;
use crate::look;
use crate::look::TEXT_PX;

type Point = (f64, f64); // display units

const SPACING: f64 = 1.0; // display units between mass centers at rest
const MASS_WIDTH: f64 = 0.4;
const BASE_HEIGHT: f64 = 0.5;
const SPRING_Y: f64 = 0.13;
const DAMPER_Y: f64 = -0.13;
pub const MAX_SWING: f64 = 0.3 * SPACING; // the auto-scale's target for the largest displacement
const MIN_AUTO_PEAK: f64 = 1e-6; // m: decaying motion is never magnified past this
const DRAG_GAIN: f64 = 10.0; // display units a meter when a mass is taken at rest: a full drag is 30 mm
const SPOT_Y: f64 = 0.08; // a sensor spot's height over its mass's top (display units)
const SPOT_R: f64 = 0.06; // and its reach
const GRIP_R: f64 = 0.055; // a handle's radius (display units), and how near a press must be (×1.6)
const LOOP_Y: f64 = 0.09; // a loop's spot's distance from its mass's top or bottom (display units)
const LOOP_R: f64 = 0.07; // and its reach (`SPOT_R`)
const ABSORBER: f64 = 0.16; // the absorber's side (display units)
/// The handles, in the order each element's are laid: its mass, its spring, its damper.
pub const GRIPS: [&str; 3] = ["mass", "stiffness", "damping"];

/// The colors it's drawn in, the theme's.
pub struct ChainPaint {
    pub structure: Color32,
    pub masses: Vec<Color32>,
    pub force: Color32,
    pub grey: Color32,
    pub muted: Color32,
}

/// What the chain shows this frame.
pub struct ChainState<'a> {
    pub x: &'a [f64],     // m
    pub force: f64,       // N on `target` (0: no arrow)
    pub target: usize,    // the mass the force pushes
    pub force_scale: f64, // N drawn as a full arrow
    pub ground: f64,      // m
}

/// What the hand did this frame.
#[derive(Clone, Debug, PartialEq)]
pub enum ChainDid {
    Grabbed(usize),
    Dragged(usize, f64), // the mass, its displacement from rest (m)
    LetGo(usize),
    GripTaken(&'static str, usize), // with `grips`: a handle (`GRIPS`) of element i taken
    GripMoved(&'static str, usize, f64), // display units since it was taken, + to grow
    GripReleased(&'static str, usize),
    Picked(usize),        // a press on a mass, not on a handle
    SensorToggled(usize), // with `spots`: a click on mass i's sensor spot
    SensorMoved(usize),   // with `loop_spots`: a click on mass i's diamond
    ActuatorMoved(usize), // and on its triangle
    Tapped(usize),        // with `loop_spots`: a press on a mass, not on a handle
}

/// The handles' colors, with `grips` on.
#[derive(Clone, Copy, Debug)]
pub struct Grips {
    pub fill: Color32,
    pub edge: Color32,
}

/// Accelerometers on masses: a square on each one's top, in `fill` edged in `edge` (the Python's `ModalChainView`).
#[derive(Clone, Debug, PartialEq)]
pub struct Sensors {
    pub on: Vec<usize>,
    pub fill: Color32,
    pub edge: Color32,
}

/// Sensor spots above the masses, with `spots`: `on` filled in `fill` edged in `edge`, the rest hollow in `off`, the
/// reference ringed in `ring`.
#[derive(Clone, Debug, PartialEq)]
pub struct SensorSpots {
    pub on: Vec<usize>,
    pub reference: usize,
    pub fill: Color32,
    pub edge: Color32,
    pub off: Color32,
    pub ring: Color32,
}

/// A feedback loop's spots, with `loop_spots`: the sensor's mass, the actuator's, the absorber's displacement (m;
/// None if none hangs) and whether the actuator is pushing its limit; the sensor's filled in `fill`, the actuator's in
/// the force's, each edged in `background`, the rest hollow in `off`, the absorber in `structure` on `background`.
#[derive(Clone, Debug, PartialEq)]
pub struct LoopSpots {
    pub sensor: usize,
    pub actuator: usize,
    pub absorber: Option<f64>,
    pub limited: bool,
    pub fill: Color32,
    pub off: Color32,
    pub background: Color32,
}

/// What's watched, outlined: a mass or a spring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Watched {
    Mass(usize),
    Spring(usize),
}

pub struct ChainView {
    pub gain: f64, // display units a meter
    pub auto_scale: bool,
    masses: Vec<f64>,
    centers: Vec<f64>,
    pub held: Option<usize>,
    pub recovered: Vec<usize>, // masses drawn hollow, a dashed outline: recovered afterwards, not solved for
    pub grips: Option<Grips>,  // handles on every element instead of holding a mass
    pub name: &'static str,    // for a screen reader
    pub watched: Option<Watched>,
    pub sensors: Option<Sensors>, // accelerometers marked on their masses (the Virtual modal test's)
    pub fixed: bool,              // drawn moving, never handled (Model updating's structure, as tested)
    pub sensor_spots: Option<SensorSpots>, // clickable sensor spots above the masses (Test planning's)
    pub loop_spots: Option<LoopSpots>, // a loop's sensor and actuator spots (Active control's)
    spots: Vec<(&'static str, usize, Point)>,
    grip: Option<(&'static str, usize, Point)>, // the handle taken, and where
    pick: Option<usize>,                        // a mass pressed, picked when let go
}

impl Default for ChainView {
    fn default() -> Self {
        Self {
            gain: 10.0,
            auto_scale: true,
            masses: vec![1.0; 4],
            centers: Vec::new(),
            held: None,
            recovered: Vec::new(),
            grips: None,
            name: "The chain of masses, moving",
            watched: None,
            sensors: None,
            fixed: false,
            sensor_spots: None,
            loop_spots: None,
            spots: Vec::new(),
            grip: None,
            pick: None,
        }
    }
}

/// A length in m, as the scale bar reads it (`_fmt_len`).
fn length(meters: f64) -> String {
    fmt_with(meters, "m", 3, "", "µ", false)
}

impl ChainView {
    pub fn set_masses(&mut self, masses: &[f64]) {
        self.masses = masses.to_vec();
    }

    fn n(&self) -> usize {
        self.masses.len()
    }

    /// The magnification for the largest recent |x| (m): shrink at once, grow slowly; held still under the hand.
    pub fn fit(&mut self, peak: f64) {
        if self.auto_scale && self.held.is_none() {
            let target = MAX_SWING / peak.max(MIN_AUTO_PEAK);
            self.gain = if target < self.gain {
                target
            } else {
                self.gain + 0.03 * (target - self.gain)
            };
        }
    }

    fn height(&self, i: usize) -> f64 {
        let mean = self.masses.iter().sum::<f64>() / self.n().max(1) as f64;
        BASE_HEIGHT * (self.masses[i] / mean).cbrt().clamp(0.6, 1.5)
    }

    fn range(&self) -> [f64; 4] {
        [-0.25, -0.7, self.n() as f64 * SPACING + 0.85, 1.45] // x0, y0, w, h
    }

    /// The display-units-to-screen map in `rect`, and back: fitted in, its aspect kept, centered.
    #[allow(clippy::type_complexity)]
    pub fn mapping(
        &self,
        rect: Rect,
    ) -> (
        impl Fn(Point) -> Pos2 + Copy + use<>,
        impl Fn(Pos2) -> Point + Copy + use<>,
    ) {
        let [x0, y0, w, h] = self.range();
        let scale = (rect.width() as f64 / w).min(rect.height() as f64 / h);
        let (cx, cy) = (x0 + w / 2.0, y0 + h / 2.0);
        let mid = rect.center();
        (
            move |(x, y): Point| pos2(mid.x + ((x - cx) * scale) as f32, mid.y - ((y - cy) * scale) as f32),
            move |p: Pos2| (cx + (p.x - mid.x) as f64 / scale, cy - (p.y - mid.y) as f64 / scale),
        )
    }

    /// The mass drawn under a point, if any.
    fn mass_at(&self, at: Point) -> Option<usize> {
        (0..self.centers.len())
            .find(|&i| (at.0 - self.centers[i]).abs() <= MASS_WIDTH / 2.0 && at.1.abs() <= self.height(i) / 2.0)
    }

    /// Where mass i's middle is, in display units (tests press there).
    pub fn mass_point(&self, i: usize) -> Point {
        (self.centers.get(i).copied().unwrap_or((i + 1) as f64 * SPACING), 0.0)
    }

    /// Where mass i's sensor spot is, in display units (tests click it).
    pub fn sensor_point(&self, i: usize) -> Point {
        (self.mass_point(i).0, self.height(i) / 2.0 + SPOT_Y)
    }

    /// The sensor spot under a point, with `spots`.
    fn sensor_at(&self, at: Point) -> Option<usize> {
        self.sensor_spots.as_ref()?;
        (0..self.centers.len()).find(|&i| {
            let (x, y) = self.sensor_point(i);
            (at.0 - x).powi(2) + (at.1 - y).powi(2) <= SPOT_R * SPOT_R
        })
    }

    /// Where a handle is, in display units (tests drag them): `name` one of `GRIPS`, or with `loop_spots` "sensor" or
    /// "actuator".
    pub fn spot(&self, name: &str, i: usize) -> Option<Point> {
        if self.loop_spots.is_some() && i < self.centers.len() {
            let (x, h) = (self.centers[i], self.height(i) / 2.0 + LOOP_Y);
            match name {
                "sensor" => return Some((x, h)),
                "actuator" => return Some((x, -h)),
                _ => {}
            }
        }
        self.spots.iter().find(|(n, j, _)| *n == name && *j == i).map(|s| s.2)
    }

    /// The loop's spot under a point, with `loop_spots`: a sensor's (true) or an actuator's, and its mass.
    fn loop_spot_at(&self, at: Point) -> Option<(bool, usize)> {
        self.loop_spots.as_ref()?;
        for i in 0..self.centers.len() {
            for (sensor, name) in [(true, "sensor"), (false, "actuator")] {
                let (x, y) = self.spot(name, i)?;
                if (at.0 - x).powi(2) + (at.1 - y).powi(2) <= LOOP_R * LOOP_R {
                    return Some((sensor, i));
                }
            }
        }
        None
    }

    /// The handles' places for the masses as drawn (`_place_handles`): each mass's top right corner, the middle of
    /// its spring and its damper.
    fn place_spots(&mut self, ground: f64) {
        self.spots.clear();
        let mut left_prev = self.gain * ground;
        for i in 0..self.centers.len() {
            let left = self.centers[i] - MASS_WIDTH / 2.0;
            let mid = 0.5 * (left_prev + left);
            let h = self.height(i);
            self.spots.push(("mass", i, (left + MASS_WIDTH, h / 2.0)));
            self.spots.push(("stiffness", i, (mid, SPRING_Y + 0.1)));
            self.spots.push(("damping", i, (mid, DAMPER_Y - 0.1)));
            left_prev = left + MASS_WIDTH;
        }
    }

    /// With `grips`: a handle taken, moved and let go, or a mass picked.
    fn grip_hand(&mut self, response: &egui::Response, pressed: Option<Point>, at: Option<Point>) -> Vec<ChainDid> {
        let mut did = Vec::new();
        if (response.drag_started() || response.clicked())
            && let Some((sensor, i)) = pressed.and_then(|p| self.loop_spot_at(p))
        {
            if response.clicked() {
                did.push(if sensor {
                    ChainDid::SensorMoved(i)
                } else {
                    ChainDid::ActuatorMoved(i)
                });
            }
            return did;
        }
        let taps = self.loop_spots.is_some();
        if (response.drag_started() || response.clicked())
            && let Some(i) = pressed.and_then(|p| self.sensor_at(p))
        {
            if response.clicked() {
                did.push(ChainDid::SensorToggled(i));
            }
            return did;
        }
        if (response.drag_started() || response.clicked())
            && let Some(p) = pressed
        {
            let reach = (1.6 * GRIP_R).powi(2);
            let handle = self
                .spots
                .iter()
                .find(|(_, _, (x, y))| (p.0 - x).powi(2) + (p.1 - y).powi(2) <= reach)
                .copied();
            if let Some((name, i, _)) = handle {
                if response.drag_started() {
                    self.grip = Some((name, i, p));
                    did.push(ChainDid::Picked(i));
                    did.push(ChainDid::GripTaken(name, i));
                }
            } else if let Some(i) = self.mass_at(p) {
                if response.clicked() {
                    if taps {
                        did.push(ChainDid::Tapped(i));
                    }
                    did.push(ChainDid::Picked(i));
                } else {
                    self.pick = Some(i);
                }
            }
        }
        if let Some((name, i, from)) = self.grip
            && (response.dragged() || response.drag_started())
            && let Some(p) = at
        {
            let (dx, dy) = (p.0 - from.0, p.1 - from.1);
            did.push(ChainDid::GripMoved(name, i, if name == "mass" { dx + dy } else { dy }));
        }
        if response.drag_stopped() {
            if let Some((name, i, _)) = self.grip.take() {
                did.push(ChainDid::GripReleased(name, i));
            }
            if let Some(i) = self.pick.take() {
                if taps {
                    did.push(ChainDid::Tapped(i));
                }
                did.push(ChainDid::Picked(i));
            }
        }
        did
    }

    /// The displacement (m) the pointer at `at` holds mass i at, within reach.
    fn dragged_to(&self, i: usize, at: Point) -> f64 {
        (at.0 - (i + 1) as f64 * SPACING).clamp(-MAX_SWING, MAX_SWING) / self.gain
    }

    /// Draw it in `height` px; what the hand did.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        height: f32,
        state: &ChainState,
        paint: &ChainPaint,
        tip: &str,
    ) -> Vec<ChainDid> {
        let sense = if self.fixed {
            Sense::hover()
        } else {
            Sense::click_and_drag()
        };
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), sense);
        let response = response.on_hover_ui(|ui| {
            ui.set_max_width(320.0);
            crate::rich::label(ui, tip, false);
        });
        let name = self.name;
        response.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Image, true, name));
        let n = self.n();
        // the state drawn never swings past MAX_SWING, whatever the page's peak said: Random vibration opens settled,
        // its masses already moving but its trace (the peak's source) empty, and a gain grown for rest drew them
        // far off the drawing (#1073)
        if self.auto_scale && self.held.is_none() {
            let now = state
                .x
                .iter()
                .take(n)
                .chain([&state.ground])
                .fold(0.0f64, |a, v| a.max(v.abs()));
            if self.gain * now > MAX_SWING {
                self.gain = MAX_SWING / now;
            }
        }
        self.centers = (0..n)
            .map(|i| (i + 1) as f64 * SPACING + self.gain * state.x.get(i).copied().unwrap_or(0.0))
            .collect();
        let (_, from) = self.mapping(rect);
        let mut did = Vec::new();
        let pressed = ui
            .input(|i| i.pointer.press_origin())
            .or(response.interact_pointer_pos());
        if self.grips.is_some() {
            self.place_spots(state.ground);
            let did = self.grip_hand(&response, pressed.map(from), response.interact_pointer_pos().map(from));
            self.paint(ui, rect, state, paint);
            return did;
        }
        if response.drag_started()
            && let Some(at) = pressed.map(from)
            && let Some(i) = self.mass_at(at)
        {
            if self.auto_scale {
                self.gain = self.gain.min(DRAG_GAIN);
            }
            self.held = Some(i);
            did.push(ChainDid::Grabbed(i));
        }
        if let Some(i) = self.held
            && (response.dragged() || response.drag_started())
            && let Some(at) = response.interact_pointer_pos().map(from)
        {
            did.push(ChainDid::Dragged(i, self.dragged_to(i, at)));
        }
        if response.drag_stopped()
            && let Some(i) = self.held.take()
        {
            did.push(ChainDid::LetGo(i));
        }
        self.paint(ui, rect, state, paint);
        did
    }

    /// The loop's spots, the actuator's push from its triangle and the absorber (`ControlChainView.update_state`).
    fn paint_loop(
        &self,
        painter: &egui::Painter,
        to: &impl Fn(Point) -> Pos2,
        spots: &LoopSpots,
        state: &ChainState,
        paint: &ChainPaint,
    ) {
        let n = self.centers.len();
        let px = f64::from(to((1.0, 0.0)).x - to((0.0, 0.0)).x); // px a display unit
        let (f, a) = (state.force, spots.actuator);
        if f.abs() > 1e-12 && state.force_scale > 0.0 && a < n {
            let xc = self.centers[a];
            let y = -self.height(a) / 2.0 - LOOP_Y;
            let len = 0.45 * SPACING * (f.abs() / state.force_scale).min(1.0);
            let tip = xc + f.signum() * len;
            let head = (18.0 / px).min(0.8 * len);
            let back = tip - f.signum() * head;
            let line = look::stroke(4.0, paint.force);
            painter.add(Shape::line(vec![to((xc, y)), to((back, y))], line));
            let half = head * (20f64).to_radians().tan();
            painter.add(Shape::convex_polygon(
                vec![to((tip, y)), to((back, y + half)), to((back, y - half))],
                paint.force,
                Stroke::NONE,
            ));
            let limit = if spots.limited { " (its limit)" } else { "" };
            let text = format!("u = {} N{limit}", number_with(f, 3, false, true));
            crate::shown::record("label", &text);
            painter.text(
                to((xc, y - 0.07)),
                Align2::CENTER_TOP,
                text,
                FontId::proportional(TEXT_PX),
                paint.force,
            );
        }
        for i in 0..n {
            for (sensor, name) in [(true, "sensor"), (false, "actuator")] {
                let Some(at) = self.spot(name, i) else { continue };
                let c = to(at);
                let on = if sensor { spots.sensor == i } else { spots.actuator == i };
                let r = if on { 6.5 } else { 5.5 };
                let points = if sensor {
                    vec![c + vec2(0.0, -r), c + vec2(r, 0.0), c + vec2(0.0, r), c + vec2(-r, 0.0)]
                } else {
                    // a triangle pointing up, at the mass it pushes
                    vec![c + vec2(0.0, -r), c + vec2(r, 0.8 * r), c + vec2(-r, 0.8 * r)]
                };
                if on {
                    let fill = if sensor { spots.fill } else { paint.force };
                    painter.add(Shape::convex_polygon(points, fill, look::stroke(1.0, spots.background)));
                } else {
                    painter.add(Shape::closed_line(points, look::stroke(1.0, spots.off)));
                }
            }
        }
        if let Some(x) = spots.absorber
            && a < n
        {
            let xc = (a + 1) as f64 * SPACING + self.gain * x;
            let base = self.height(a) / 2.0 + 0.18; // set on its mass, as a tuned mass damper on a roof
            let stroke = look::stroke(1.5, paint.structure);
            let mass_x = self.centers[a] + MASS_WIDTH / 4.0;
            painter.add(Shape::line(
                vec![to((mass_x, self.height(a) / 2.0)), to((xc, base))],
                stroke,
            ));
            let r = Rect::from_two_pos(
                to((xc - ABSORBER / 2.0, base)),
                to((xc + ABSORBER / 2.0, base + ABSORBER)),
            );
            painter.rect(r, 0.0, spots.background, stroke, egui::StrokeKind::Middle);
        }
    }

    fn paint(&self, ui: &egui::Ui, rect: Rect, state: &ChainState, paint: &ChainPaint) {
        let (to, _) = self.mapping(rect);
        let painter = ui.painter_at(rect);
        let structure = look::stroke(2.0, paint.structure);
        let line = |pts: &[Point], stroke: Stroke| {
            painter.add(Shape::line(pts.iter().map(|p| to(*p)).collect(), stroke));
        };
        let font = FontId::proportional(TEXT_PX);
        // the wall, hatched, moving with the ground
        let wall = self.gain * state.ground;
        line(&[(wall, -0.45), (wall, 0.45)], look::stroke(4.0, paint.structure));
        for k in 0..9 {
            let y = -0.4 + 0.85 * f64::from(k) / 8.0;
            line(&[(wall, y), (wall - 0.1, y - 0.1)], structure);
        }
        // the scale bar
        line(
            &[(0.05, -0.55), (0.05 + MAX_SWING, -0.55)],
            look::stroke(2.0, paint.grey),
        );
        let scale = format!("= {}", length(MAX_SWING / self.gain));
        crate::shown::record("label", &scale);
        painter.text(
            to((0.1 + MAX_SWING, -0.55)),
            Align2::LEFT_CENTER,
            scale,
            font.clone(),
            paint.muted,
        );
        let n = self.n();
        let rest_gap = SPACING - MASS_WIDTH;
        let mut right_prev = wall;
        let outline = paint.structure;
        let watched_color = self.grips.map_or(outline, |g| g.edge);
        for (i, center) in self.centers.iter().enumerate().take(n) {
            let xr = (i + 1) as f64 * SPACING;
            line(&[(xr, -0.5), (xr, -0.42)], look::stroke(1.0, paint.grey));
            let left = center - MASS_WIDTH / 2.0;
            let gap = if i > 0 { rest_gap } else { SPACING - MASS_WIDTH / 2.0 };
            let coil = if self.watched == Some(Watched::Spring(i)) {
                look::stroke(4.0, watched_color)
            } else {
                structure
            };
            line(&spring(right_prev, left, SPRING_Y, 6, 0.05), coil);
            for piece in dashpot(right_prev, left, DAMPER_Y, gap, 0.045) {
                line(&piece, structure);
            }
            right_prev = left + MASS_WIDTH;
        }
        for i in 0..n {
            let h = self.height(i);
            let left = self.centers[i] - MASS_WIDTH / 2.0;
            let fill = paint.masses[i % paint.masses.len()];
            let r = Rect::from_two_pos(to((left, -h / 2.0)), to((left + MASS_WIDTH, h / 2.0)));
            let hollow = self.recovered.contains(&i);
            if hollow {
                // hollow, a dashed outline in the mass's color: a derived result (`set_recovered`)
                painter.rect_filled(r, 0.0, fill.gamma_multiply(60.0 / 255.0));
                let corners = [
                    r.left_top(),
                    r.right_top(),
                    r.right_bottom(),
                    r.left_bottom(),
                    r.left_top(),
                ];
                painter.extend(Shape::dashed_line(&corners, look::stroke(2.5, fill), 6.0, 4.0));
            } else {
                let edge = if self.watched == Some(Watched::Mass(i)) {
                    look::stroke(4.0, watched_color)
                } else {
                    look::stroke(1.5, paint.structure)
                };
                painter.rect(r, 0.0, fill, edge, egui::StrokeKind::Middle);
            }
            let name = if n == 1 { "m".to_string() } else { format!("m{}", i + 1) };
            crate::shown::record("label", &name);
            painter.text(
                to((self.centers[i], 0.0)),
                Align2::CENTER_CENTER,
                name,
                font.clone(),
                if hollow { paint.structure } else { text_on(fill) },
            );
        }
        if let Some(g) = self.grips {
            let px = f64::from(to((1.0, 0.0)).x - to((0.0, 0.0)).x);
            for (_, _, at) in &self.spots {
                crate::grip::ring(&painter, to(*at), (GRIP_R * px) as f32, g.fill, g.edge);
            }
        }
        let (f, target) = (state.force, state.target);
        if let Some(spots) = &self.loop_spots {
            self.paint_loop(&painter, &to, spots, state, paint);
        } else if f.abs() > 1e-12 && state.force_scale > 0.0 && target < n {
            let xc = self.centers[target];
            let y = self.height(target) / 2.0 + 0.12;
            let len = 0.45 * SPACING * (f.abs() / state.force_scale).min(1.0);
            let tip = xc + f.signum() * len;
            let px = f64::from(to((1.0, 0.0)).x - to((0.0, 0.0)).x); // px a display unit
            let head = (18.0 / px).min(0.8 * len); // the head's length, 18 px
            let back = tip - f.signum() * head;
            line(&[(xc, y), (back, y)], look::stroke(4.0, paint.force));
            let half = head * (20f64).to_radians().tan();
            painter.add(Shape::convex_polygon(
                vec![to((tip, y)), to((back, y + half)), to((back, y - half))],
                paint.force,
                Stroke::NONE,
            ));
            let text = format!("F = {} N", number_with(f, 3, false, true));
            crate::shown::record("label", &text);
            // over its mass, but held inside the drawing: on the last mass it ran past the right edge (#1073 UX-1)
            let galley = painter.layout_no_wrap(text, font, paint.force);
            let w = galley.size().x;
            let at = to((xc, y + 0.14));
            let left = (at.x - w / 2.0).clamp(rect.left() + 2.0, (rect.right() - 2.0 - w).max(rect.left() + 2.0));
            painter.galley(pos2(left, at.y - galley.size().y), galley, paint.force);
        }
        if let Some(spots) = &self.sensor_spots {
            for i in 0..self.centers.len() {
                let at = to(self.sensor_point(i));
                let square = Rect::from_center_size(at, vec2(10.0, 10.0));
                if spots.on.contains(&i) {
                    painter.rect(
                        square,
                        0.0,
                        spots.fill,
                        look::stroke(1.0, spots.edge),
                        egui::StrokeKind::Middle,
                    );
                } else {
                    painter.rect(
                        square,
                        0.0,
                        Color32::TRANSPARENT,
                        look::stroke(1.0, spots.off),
                        egui::StrokeKind::Middle,
                    );
                }
                if i == spots.reference {
                    painter.circle_stroke(at, 9.0, look::stroke(2.0, spots.ring));
                }
            }
        }
        if let Some(sensors) = &self.sensors {
            for &i in sensors.on.iter().filter(|i| **i < self.centers.len()) {
                let at = to((self.centers[i], self.height(i) / 2.0 + 0.06));
                let square = Rect::from_center_size(at, vec2(9.0, 9.0));
                painter.rect(
                    square,
                    0.0,
                    sensors.fill,
                    look::stroke(1.0, sensors.edge),
                    egui::StrokeKind::Middle,
                );
            }
        }
    }
}

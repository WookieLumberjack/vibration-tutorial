//! Fluid–structure's body drawn live, as `gui/fluid_view.py` draws it: the cylinder on its spring in water, its flow
//! drawn round it, or the tank of water held still or on its structure, the surface sloshing.
//!
//! `FluidView` draws what `vib_models::live_fluid::LiveFluid` runs (`set_body` for what it is; `ui` each frame with
//! the body's displacement, the modes' heights and how fast the fluid flows):
//!
//! - **The cylinder** (a meter of it, seen end on) on a spring and a damper from the wall, in water or air, open or
//!   inside a pipe (a ring, fixed). Round it, the potential flow it makes as it moves: the fluid's speed in color and
//!   its streamlines (marching squares on the stream function, worked out once a body), moving with it and fading as
//!   it slows.
//! - **The tank** of water, its surface η(x) from the modes' heights (`live_fluid::surface`), held still on the
//!   ground, or on a structure (a block on its spring and damper).
//!
//! The axes are held to one aspect, as the Python's. The motion is drawn magnified, the body's and the surface's
//! apart; the scale bar under it reads the body's, the text beside it the surface's.
//!
//! It only draws and reports what the hand does (`FluidDid`): the cylinder or the structure pulled sideways, the
//! water near the far wall pulled up or down, and the grips: the cylinder's handle (its density), the spring and the
//! damper (drag up: more), the structure's (its mass). What a drag means is the page's.

use crate::look;
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use vib_models::added_mass::{Body, flow};
use vib_models::live_fluid::{Hold, Kind, MODES, Params, surface};
use vib_models::text::{fmt_with, number};

pub const NAME: &str = "The body, moving";
const VIEW: (f64, f64, f64, f64) = (-0.25, -0.95, 3.0, 1.7); // left, bottom, width, height
const REST_X: f64 = 1.45; // the cylinder's center at rest
const RC: f64 = 0.2; // its radius, drawn
const SPRING_Y: f64 = 0.09;
const DAMPER_Y: f64 = -0.09;
pub const SWING: f64 = 0.35; // display units the largest recent swing is drawn across
pub const SURFACE_ROOM: f64 = 0.16; // and the surface's
const MAX_DRAG: f64 = 0.45;
const GRIP_R: f64 = 0.06;
const DRAWN_GAP: f64 = 1.6; // a pipe's radius over the cylinder's, drawn at least
const GRID: usize = 121; // points across the flow, for its streamlines
const CELLS: usize = 61; // and for its speed in color
const STREAMLINES: usize = 12;
const GROUND: f64 = -0.6; // the held tank's floor
const BLOCK: (f64, f64, f64, f64) = (0.75, -0.72, 1.6, 0.3); // the structure: left, bottom, width, height
const TANK_ROOM: (f64, f64) = (2.25, 1.15); // the held tank's width and height, at most
const TANK_ON_ROOM: (f64, f64) = (1.5, 0.95);
const FREEBOARD: f64 = 0.22; // drawn above the water
const SHALLOWEST: f64 = 0.2; // the water drawn at least this deep
const SCALE_Y: f64 = -0.85;
const SURFACE_POINTS: usize = 41;

pub const TIP: &str = "<p>What runs, moving (magnified: the bar underneath is to scale).</p><p><b>The cylinder</b>, \
seen end on: drag it sideways and let go to pluck it. The fluid round it moves with it (its speed in color, its \
streamlines). Drag the handle on it (heavier up or right), on the spring or on the damper (up: more) to change it as \
it rings.</p><p><b>The tank</b>: drag the water at the far wall up or down and let go to tap it; on a structure, drag \
the structure sideways to pluck it, or its handle to change its mass.</p>";

/// The colors it's drawn in, the theme's.
pub struct FluidPaint {
    pub structure: Color32,
    pub water: Color32, // mass.0
    pub fill: Color32,  // mass.1
    pub grey: Color32,
    pub muted: Color32,
    pub strong: Color32,
    pub background: Color32,
    pub on_fill: Color32, // text on the structure's block
}

/// What the hand did this frame.
#[derive(Clone, Debug, PartialEq)]
pub enum FluidDid {
    Grabbed(Hold),
    Pulled(f64), // m: the body from rest, or the surface at the far wall
    LetGo,
    GripTaken(&'static str),
    GripMoved(&'static str, f64), // display units since taken, + to grow
    GripReleased(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Hand {
    Body { dx: f64 }, // where on the body it was taken, from its center (the structure: its offset)
    Surface,
    Grip { name: &'static str, from: (f64, f64) },
}

/// The pipe's radius over the cylinder's as drawn: at least DRAWN_GAP, so the cylinder has room to move.
pub fn drawn_gap(p: &Params) -> f64 {
    p.gap_ratio.max(DRAWN_GAP)
}

/// A zigzag spring from x0 to x1 at y (`animation.spring_path`).
fn spring(x0: f64, x1: f64, y: f64) -> Vec<(f64, f64)> {
    let (coils, amp) = (6, 0.05);
    let lead = 0.12 * (x1 - x0);
    let mut pts = vec![(x0, y), (x0 + lead, y)];
    let n = 2 * coils;
    for j in 1..n {
        let x = x0 + lead + (x1 - x0 - 2.0 * lead) * j as f64 / n as f64;
        pts.push((x, y + if j % 2 == 1 { amp } else { -amp }));
    }
    pts.extend([(x1 - lead, y), (x1, y)]);
    pts
}

/// A dashpot from x0 (its cylinder) to x1 (its rod) at y (`animation.damper_path`): its pieces.
fn damper(x0: f64, x1: f64, y: f64, rest_gap: f64) -> Vec<Vec<(f64, f64)>> {
    let h = 0.045;
    let (c0, c1) = (x0 + 0.15 * rest_gap, x0 + 0.7 * rest_gap);
    let mut piston = (x1 - 0.5 * rest_gap).clamp(c0 + 0.05 * rest_gap, c1 - 0.02 * rest_gap);
    if x1 < piston {
        piston = x1;
    }
    vec![
        vec![(x0, y), (c0, y)],
        vec![(c1, y + h), (c0, y + h), (c0, y - h), (c1, y - h)],
        vec![(piston, y + 0.8 * h), (piston, y - 0.8 * h)],
        vec![(piston, y), (x1, y)],
    ]
}

/// The segments where `field` (a row a y) crosses `level`, by marching squares, in the grid's units.
fn isocurve(field: &[Vec<f64>], x: &[f64], level: f64) -> Vec<[(f64, f64); 2]> {
    let mut out = Vec::new();
    for j in 0..x.len() - 1 {
        for i in 0..x.len() - 1 {
            let corners = [
                (x[i], x[j], field[j][i]),
                (x[i + 1], x[j], field[j][i + 1]),
                (x[i + 1], x[j + 1], field[j + 1][i + 1]),
                (x[i], x[j + 1], field[j + 1][i]),
            ];
            if corners.iter().any(|c| !c.2.is_finite()) {
                continue;
            }
            let mut hits = Vec::new();
            for k in 0..4 {
                let (a, b) = (corners[k], corners[(k + 1) % 4]);
                if (a.2 > level) != (b.2 > level) {
                    let t = (level - a.2) / (b.2 - a.2);
                    hits.push((a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1)));
                }
            }
            for pair in hits.chunks(2) {
                if pair.len() == 2 {
                    out.push([pair[0], pair[1]]);
                }
            }
        }
    }
    out
}

pub struct FluidView {
    pub params: Params,
    pub gain: f64,         // display units a meter: the body
    pub surface_gain: f64, // and the surface
    hand: Option<Hand>,
    offset: f64,                       // the body's drawn offset now
    tank: (f64, f64, f64, f64),        // left, floor, display units a meter, the water's drawn depth (at rest)
    flow_half: f64,                    // the flow's square's half width
    speed: Vec<Vec<f64>>,              // the flow's speed on CELLS², 0 to 1 of its strongest drawn (NaN: none)
    streamlines: Vec<[(f64, f64); 2]>, // from the cylinder's center
    labels: Labels,
    scale_px: f64, // px a display unit, as last drawn
}

#[derive(Default)]
struct Labels {
    body: String,
    k: String,
    c: String,
    water: String,
    water_shown: bool,
}

impl Default for FluidView {
    fn default() -> Self {
        let mut v = Self {
            params: Params::default(),
            gain: 1.0,
            surface_gain: 1.0,
            hand: None,
            offset: 0.0,
            tank: (0.0, GROUND, 1.0, 0.0),
            flow_half: 0.8,
            speed: Vec::new(),
            streamlines: Vec::new(),
            labels: Labels::default(),
            scale_px: 100.0,
        };
        v.set_body(Params::default());
        v
    }
}

fn length(m: f64) -> String {
    fmt_with(m, "m", 3, "", "µ", false)
}

impl FluidView {
    /// What runs: its fixed geometry, its flow and labels (`set_body`).
    pub fn set_body(&mut self, p: Params) {
        let flow_changed = p.body == Kind::Cylinder
            && (self.speed.is_empty() || p.gap_ratio != self.params.gap_ratio || self.params.body != Kind::Cylinder);
        self.params = p;
        if p.body == Kind::Cylinder {
            if flow_changed {
                self.set_flow(&p);
            }
            self.set_cylinder(&p);
        } else {
            self.set_tank(&p);
        }
    }

    fn set_flow(&mut self, p: &Params) {
        let walled = p.gap_ratio.is_finite();
        let ro = if walled { RC * drawn_gap(p) } else { f64::INFINITY };
        let half = if walled && ro < 0.75 { 1.05 * ro } else { 0.75 };
        self.flow_half = half;
        let body = Body {
            radius: RC,
            outer: ro,
            ..Body::default()
        };
        let x: Vec<f64> = (0..GRID)
            .map(|i| -half + 2.0 * half * i as f64 / (GRID - 1) as f64)
            .collect();
        let f = flow(&body, &x, &x);
        let reach = f.contours.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
        self.streamlines = (1..=STREAMLINES)
            .flat_map(|i| {
                let level = -reach + 2.0 * reach * i as f64 / (STREAMLINES + 1) as f64;
                isocurve(&f.contours, &x, level)
            })
            .collect();
        let xc: Vec<f64> = (0..CELLS)
            .map(|i| -half + 2.0 * half * i as f64 / (CELLS - 1) as f64)
            .collect();
        let g = flow(&body, &xc, &xc);
        let speeds: Vec<Vec<f64>> =
            g.u.iter()
                .zip(&g.v)
                .map(|(u, v)| u.iter().zip(v).map(|(a, b)| a.hypot(*b)).collect())
                .collect();
        let top = speeds
            .iter()
            .flatten()
            .filter(|s| s.is_finite())
            .fold(1e-9f64, |m, s| m.max(*s));
        // levels 0.1 top to top, as the Python's image: the far field clear
        self.speed = speeds
            .iter()
            .map(|row| {
                row.iter()
                    .map(|s| {
                        if s.is_finite() {
                            ((s - 0.1 * top) / (0.9 * top)).clamp(0.0, 1.0)
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
    }

    fn set_cylinder(&mut self, p: &Params) {
        let walled = p.gap_ratio.is_finite();
        self.labels.body = format!("m = {}/m", fmt_with(p.mass(), "kg", 3, "k", "n", false));
        let narrow = walled && p.gap_ratio < DRAWN_GAP;
        self.labels.water_shown = narrow;
        if narrow {
            self.labels.water = format!(
                "the gap, {}, drawn wider",
                fmt_with(p.radius * (p.gap_ratio - 1.0), "m", 3, "k", "m", false)
            );
        }
        self.labels.k = format!("k = {}", fmt_with(p.stiffness, "N/m", 3, "M", "n", false));
        self.labels.c = format!("c = {}", fmt_with(p.damping, "N·s/m", 3, "k", "m", false));
    }

    fn set_tank(&mut self, p: &Params) {
        let on = p.body == Kind::TankOn;
        let (width, height) = if on { TANK_ON_ROOM } else { TANK_ROOM };
        let depth = p.depth.max(0.0);
        let s = (width / p.length).min((height - FREEBOARD) / depth.max(0.01));
        let centre = if on { BLOCK.0 + BLOCK.2 / 2.0 } else { 1.3 };
        let floor = if on { BLOCK.1 + BLOCK.3 } else { GROUND };
        let drawn = if depth > 0.0 { (depth * s).max(SHALLOWEST) } else { 0.0 };
        self.tank = (centre - p.length * s / 2.0, floor, s, drawn);
        let deeper = depth * s < drawn;
        if on {
            self.labels.k = format!("k = {}", fmt_with(p.structure_stiffness(), "N/m", 3, "M", "n", false));
            self.labels.body = format!("M = {} t", number(p.structure_mass / 1000.0, 3));
        }
        let mass = p.tank().liquid_mass();
        self.labels.water = if depth > 0.0 {
            format!(
                "{} kg of water{}",
                number(mass, 3),
                if deeper { ", drawn deeper" } else { "" }
            )
        } else {
            "empty".into()
        };
        self.labels.water_shown = true;
    }

    /// Magnify: the largest recent swing `peak` (m) to fill `body_room`, the surface's to SURFACE_ROOM; at once if
    /// it grew, slowly as it dies; never under the hand (`fit`).
    pub fn fit(&mut self, peak: f64, surface_peak: f64, at_once: bool) {
        if self.hand.is_some() {
            return;
        }
        let room = self.body_room();
        for (gain, value, room) in [
            (&mut self.gain, peak, room),
            (&mut self.surface_gain, surface_peak, SURFACE_ROOM),
        ] {
            let target = room / value.max(1e-6);
            *gain = if at_once || target < *gain {
                target
            } else {
                *gain + 0.03 * (target - *gain)
            };
        }
    }

    /// How far the body may be drawn from rest: SWING, or inside a pipe 60 % of its gap.
    pub fn body_room(&self) -> f64 {
        let p = &self.params;
        if p.body == Kind::Cylinder && p.gap_ratio.is_finite() {
            SWING.min(0.6 * RC * (drawn_gap(p) - 1.0))
        } else {
            SWING
        }
    }

    /// Ready the scale for a pull from `value` (m): room to pull it, about 20 mm at rest (a surface 10 mm).
    pub fn start_pull(&mut self, what: Hold, value: f64) {
        match what {
            Hold::Body => {
                let room = self.body_room();
                self.gain = self.gain.min(room / 0.02).min(0.7 * room / value.abs().max(1e-9));
            }
            Hold::Surface => {
                self.surface_gain = self
                    .surface_gain
                    .min(SURFACE_ROOM / 0.01)
                    .min(0.7 * SURFACE_ROOM / value.abs().max(1e-9));
            }
        }
    }

    /// Whether the hand holds the body or the surface.
    pub fn pulling(&self) -> bool {
        matches!(self.hand, Some(Hand::Body { .. } | Hand::Surface))
    }

    fn grip_spots(&self) -> Vec<(&'static str, (f64, f64))> {
        match self.params.body {
            Kind::Cylinder => {
                let cx = REST_X + self.offset;
                let left = cx - RC;
                vec![
                    ("density", (cx + 0.7 * RC, 0.7 * RC)),
                    ("stiffness", (0.5 * left, SPRING_Y)),
                    ("damping", (0.3 * left, DAMPER_Y)),
                ]
            }
            Kind::TankOn => vec![("structure_mass", (BLOCK.0 + BLOCK.2 + self.offset, BLOCK.1))],
            Kind::TankHeld => vec![],
        }
    }

    /// Where a grip, the body or the surface at the far wall is, in display units (tests press there).
    pub fn press_point(&self, name: &str) -> (f64, f64) {
        let p = &self.params;
        match name {
            "body" if p.body == Kind::Cylinder => (REST_X + self.offset - 0.3 * RC, -0.3 * RC),
            "body" => (BLOCK.0 + self.offset + 0.25 * BLOCK.2, BLOCK.1 + 0.5 * BLOCK.3),
            "surface" => {
                let (x0, floor, s, d) = self.tank;
                let off = if p.body == Kind::TankOn { self.offset } else { 0.0 };
                (x0 + off + 0.92 * p.length * s, floor + d)
            }
            _ => {
                self.grip_spots()
                    .into_iter()
                    .find(|(n, _)| *n == name)
                    .expect("a grip")
                    .1
            }
        }
    }

    fn grab_at(&self, at: (f64, f64)) -> Option<Hand> {
        for (name, (gx, gy)) in self.grip_spots() {
            if (at.0 - gx).powi(2) + (at.1 - gy).powi(2) <= (1.5 * GRIP_R).powi(2) {
                return Some(Hand::Grip { name, from: at });
            }
        }
        let p = &self.params;
        if p.body == Kind::Cylinder {
            let cx = REST_X + self.offset;
            return ((at.0 - cx).powi(2) + at.1.powi(2) <= RC * RC).then_some(Hand::Body { dx: at.0 - cx });
        }
        let (x0, floor, s, d) = self.tank;
        let off = if p.body == Kind::TankOn { self.offset } else { 0.0 };
        let width = p.length * s;
        if d > 0.0 && x0 + off + width / 2.0 <= at.0 && at.0 <= x0 + off + width && (at.1 - (floor + d)).abs() <= 0.15 {
            return Some(Hand::Surface);
        }
        if p.body == Kind::TankOn {
            let (bx, by, bw, bh) = BLOCK;
            if bx + self.offset <= at.0 && at.0 <= bx + self.offset + bw && by <= at.1 && at.1 <= by + bh {
                return Some(Hand::Body { dx: at.0 - self.offset });
            }
        }
        None
    }

    /// Display units to the screen and back, for a view drawn in `rect` (held to one aspect, centered).
    fn mapping(rect: Rect) -> (f64, f64, f64) {
        let (l, b, w, h) = VIEW;
        let s = (rect.width() as f64 / w).min(rect.height() as f64 / h);
        let cx = rect.center().x as f64 - s * (l + w / 2.0);
        let cy = rect.center().y as f64 + s * (b + h / 2.0);
        (s, cx, cy)
    }

    /// The display-unit point `at` on the screen, for a view drawn in `rect` (tests).
    pub fn screen(rect: Rect, at: (f64, f64)) -> Pos2 {
        let (s, cx, cy) = Self::mapping(rect);
        pos2((cx + s * at.0) as f32, (cy - s * at.1) as f32)
    }

    /// Draw the body at `x` (m), the surface by its modes' heights, the flow at `flowing` (0 to 1); what the hand did.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        height: f32,
        x: f64,
        heights: &[f64; MODES],
        flowing: f64,
        paint: &FluidPaint,
    ) -> Vec<FluidDid> {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, NAME));
        let response = crate::rich::tip(response, TIP);
        let (s, cx, cy) = Self::mapping(rect);
        self.scale_px = s;
        let from = move |q: Pos2| ((q.x as f64 - cx) / s, (cy - q.y as f64) / s);
        self.offset = self.gain * x;
        let did = self.hand_did(ui, &response, &from);
        self.paint(ui, rect, heights, flowing, paint);
        did
    }

    fn hand_did(
        &mut self,
        ui: &egui::Ui,
        response: &egui::Response,
        from: &dyn Fn(Pos2) -> (f64, f64),
    ) -> Vec<FluidDid> {
        let mut did = Vec::new();
        let pressed_at = ui
            .input(|i| i.pointer.press_origin())
            .or(response.interact_pointer_pos());
        if response.drag_started()
            && self.hand.is_none()
            && let Some(q) = pressed_at
            && let Some(hand) = self.grab_at(from(q))
        {
            self.hand = Some(hand);
            did.push(match hand {
                Hand::Grip { name, .. } => FluidDid::GripTaken(name),
                Hand::Body { .. } => FluidDid::Grabbed(Hold::Body),
                Hand::Surface => FluidDid::Grabbed(Hold::Surface),
            });
        }
        if let (Some(hand), Some(q)) = (self.hand, response.interact_pointer_pos())
            && (response.dragged() || response.drag_started())
        {
            let at = from(q);
            did.push(match hand {
                Hand::Surface => {
                    let (_, floor, _, d) = self.tank;
                    let eta = (at.1 - floor - d).clamp(-SURFACE_ROOM, SURFACE_ROOM);
                    FluidDid::Pulled(eta / self.surface_gain)
                }
                Hand::Body { dx } => {
                    let rest = if self.params.body == Kind::Cylinder {
                        REST_X
                    } else {
                        0.0
                    };
                    let room = MAX_DRAG.min(1.3 * self.body_room());
                    let offset = (at.0 - dx - rest).clamp(-room, room);
                    FluidDid::Pulled(offset / self.gain)
                }
                Hand::Grip { name, from } => {
                    let (dx, dy) = (at.0 - from.0, at.1 - from.1);
                    let both = name == "density" || name == "structure_mass";
                    FluidDid::GripMoved(name, if both { dx + dy } else { dy })
                }
            });
        }
        if response.drag_stopped()
            && let Some(hand) = self.hand.take()
        {
            did.push(match hand {
                Hand::Grip { name, .. } => FluidDid::GripReleased(name),
                _ => FluidDid::LetGo,
            });
        }
        did
    }

    fn paint(&self, ui: &egui::Ui, rect: Rect, heights: &[f64; MODES], flowing: f64, paint: &FluidPaint) {
        let (s, cx, cy) = Self::mapping(rect);
        let to = |(x, y): (f64, f64)| pos2((cx + s * x) as f32, (cy - s * y) as f32);
        let painter = ui.painter_at(rect);
        let line = |pts: &[(f64, f64)], stroke: Stroke| {
            painter.add(Shape::line(pts.iter().map(|p| to(*p)).collect(), stroke));
        };
        let px = |d: f64| (s * d) as f32;
        let p = &self.params;
        // a gas tinted faintly, not as water (#950 A11: in air the cylinder still sat in blue)
        let dense = if p.fluid < 100.0 { 0.2 } else { 1.0 };
        let water = paint.water.gamma_multiply(dense * 45.0 / 255.0);
        let structure = look::stroke(2.0, paint.structure);
        let font = FontId::proportional(crate::look::TEXT_PX);
        let text = |at: (f64, f64), align: Align2, t: &str, c: Color32| {
            crate::shown::record("label", t);
            painter.text(to(at), align, t, font.clone(), c);
        };
        let wall = |bottom: f64, top: f64| {
            line(&[(0.0, bottom), (0.0, top)], look::stroke(4.0, paint.structure));
            for i in 0..7 {
                let yy = bottom + 0.05 + (top - bottom - 0.05) * i as f64 / 6.0;
                line(&[(0.0, yy), (-0.1, yy - 0.1)], structure);
            }
        };
        let springs = |left: f64, base: f64, rest_left: f64| {
            line(&spring(0.0, left, base + SPRING_Y), structure);
            for piece in damper(0.0, left, base + DAMPER_Y, rest_left) {
                line(&piece, structure);
            }
        };
        match p.body {
            Kind::Cylinder => {
                let walled = p.gap_ratio.is_finite();
                let ro = RC * drawn_gap(p);
                let x = REST_X + self.offset;
                if walled {
                    painter.circle_filled(to((REST_X, 0.0)), px(ro), water);
                } else {
                    painter.rect_filled(
                        Rect::from_two_pos(to((0.6, -0.8)), to((VIEW.0 + VIEW.2, 0.75))),
                        0.0,
                        water,
                    );
                }
                // the flow, moving with the cylinder, faded as it slows
                let fade = flowing.clamp(0.0, 1.0) as f32;
                if fade > 0.0 && !self.speed.is_empty() {
                    let h = self.flow_half;
                    let d = 2.0 * h / (CELLS - 1) as f64;
                    let mut mesh = egui::Mesh::default();
                    for (j, row) in self.speed.iter().enumerate() {
                        for (i, v) in row.iter().enumerate() {
                            if *v <= 0.0 {
                                continue;
                            }
                            let (gx, gy) = (x - h + d * i as f64, -h + d * j as f64);
                            let cell =
                                Rect::from_two_pos(to((gx - d / 2.0, gy - d / 2.0)), to((gx + d / 2.0, gy + d / 2.0)));
                            mesh.add_colored_rect(
                                cell.expand(0.3),
                                paint.water.gamma_multiply(*v as f32 * fade * dense),
                            );
                        }
                    }
                    painter.add(Shape::mesh(mesh));
                    let stroke = look::stroke(1.0, paint.strong.gamma_multiply(fade));
                    for [a, b] in &self.streamlines {
                        painter.line_segment([to((x + a.0, a.1)), to((x + b.0, b.1))], stroke);
                    }
                }
                wall(-0.45, 0.45);
                let left = x - RC;
                springs(left, 0.0, REST_X - RC);
                if walled {
                    painter.circle_stroke(to((REST_X, 0.0)), px(ro), look::stroke(4.0, paint.structure));
                }
                painter.circle(to((x, 0.0)), px(RC), paint.fill, look::stroke(1.5, paint.structure));
                text((x, -0.64), Align2::CENTER_TOP, &self.labels.body, paint.muted);
                text(
                    (0.45 * left, SPRING_Y + 0.15),
                    Align2::CENTER_BOTTOM,
                    &self.labels.k,
                    paint.muted,
                );
                text(
                    (0.45 * left, DAMPER_Y - 0.15),
                    Align2::CENTER_TOP,
                    &self.labels.c,
                    paint.muted,
                );
                if self.labels.water_shown {
                    text(
                        (REST_X, -RC * DRAWN_GAP - 0.07),
                        Align2::CENTER_CENTER,
                        &self.labels.water,
                        paint.muted,
                    );
                }
            }
            Kind::TankHeld | Kind::TankOn => {
                let on = p.body == Kind::TankOn;
                let off = if on { self.offset } else { 0.0 };
                let (x0, floor, sc, d) = self.tank;
                let x0 = x0 + off;
                let width = p.length * sc;
                if on {
                    wall(BLOCK.1 - 0.05, BLOCK.1 + BLOCK.3 + 0.05);
                    let (bx, by, _, bh) = BLOCK;
                    let mid = by + bh / 2.0;
                    springs(bx + off, mid, bx);
                } else {
                    let n = 12;
                    let g0 = self.tank.0 - 0.2;
                    let g1 = self.tank.0 + width + 0.2;
                    line(&[(g0, GROUND), (g1, GROUND)], structure);
                    for i in 1..n {
                        let xx = g0 + (g1 - g0) * i as f64 / (n - 1) as f64;
                        line(&[(xx, GROUND), (xx - 0.1, GROUND - 0.1)], structure);
                    }
                }
                let (xs, eta) = surface(p, heights, SURFACE_POINTS);
                let pts: Vec<(f64, f64)> = xs
                    .iter()
                    .zip(&eta)
                    .map(|(a, e)| {
                        let y = if d > 0.0 {
                            (floor + d + self.surface_gain * e).max(floor)
                        } else {
                            floor
                        };
                        (x0 + a * sc, y)
                    })
                    .collect();
                // the water: a strip a segment, each a convex quad down to the floor
                let mut mesh = egui::Mesh::default();
                for w in pts.windows(2) {
                    let idx = mesh.vertices.len() as u32;
                    for q in [w[0], w[1], (w[1].0, floor), (w[0].0, floor)] {
                        mesh.colored_vertex(to(q), water);
                    }
                    mesh.add_triangle(idx, idx + 1, idx + 2);
                    mesh.add_triangle(idx, idx + 2, idx + 3);
                }
                painter.add(Shape::mesh(mesh));
                painter.extend(Shape::dashed_line(
                    &[to((x0, floor + d)), to((x0 + width, floor + d))],
                    look::stroke(1.0, paint.grey),
                    5.0,
                    3.0,
                ));
                if on {
                    let (bx, by, bw, bh) = BLOCK;
                    painter.rect(
                        Rect::from_two_pos(to((bx + off, by)), to((bx + off + bw, by + bh))),
                        0.0,
                        paint.fill,
                        look::stroke(1.5, paint.structure),
                        egui::StrokeKind::Middle,
                    );
                }
                line(&pts, look::stroke(3.0, paint.water));
                let top = floor + d + FREEBOARD;
                line(
                    &[(x0, top), (x0, floor), (x0 + width, floor), (x0 + width, top)],
                    look::stroke(3.0, paint.structure),
                );
                if on {
                    let (bx, by, bw, bh) = BLOCK;
                    text(
                        (bx + off + bw / 2.0, by + bh - 0.02),
                        Align2::CENTER_TOP,
                        &self.labels.body,
                        paint.on_fill,
                    );
                    text(
                        (0.45 * (bx + off), by + bh / 2.0 + SPRING_Y + 0.13),
                        Align2::CENTER_BOTTOM,
                        &self.labels.k,
                        paint.muted,
                    );
                }
                let wy = if d > 0.0 {
                    floor + d / 2.0
                } else {
                    floor + FREEBOARD / 2.0
                };
                text(
                    (x0 + width / 2.0, wy),
                    Align2::CENTER_CENTER,
                    &self.labels.water,
                    paint.muted,
                );
            }
        }
        for (_, spot) in self.grip_spots() {
            crate::grip::ring(&painter, to(spot), px(GRIP_R), paint.background, paint.strong);
        }
        line(&[(0.0, SCALE_Y), (SWING, SCALE_Y)], look::stroke(2.0, paint.grey));
        let body = format!("= {}", length(SWING / self.gain));
        let surf = format!("= {} of the surface", length(SWING / self.surface_gain));
        let scale = match p.body {
            Kind::Cylinder => body,
            Kind::TankHeld => surf,
            Kind::TankOn => format!("{body}; {surf}"),
        };
        text((SWING + 0.05, SCALE_Y), Align2::LEFT_CENTER, &scale, paint.muted);
    }
}

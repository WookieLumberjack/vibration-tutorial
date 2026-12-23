//! The chain of N masses drawn (`gui/animation.py`'s `ChainView`): the wall (moving with the ground), a spring and
//! a dashpot to each mass, the masses sized by their mass and moving as they run, magnified, a scale bar, and the
//! force's arrow on the mass it pushes. It only draws and reports what the hand does (`ChainDid`); what a drag
//! means is the page's (`chain::drag_shape`: the rest of the chain in static balance).
//!
//! The magnification follows the motion while `auto_scale` is on (`fit`): it shrinks at once and grows slowly, so
//! the view stays calm as the motion decays, and never magnifies below `MIN_AUTO_PEAK`. Pressed, a mass is held at
//! the pointer (at most `MAX_SWING` from rest); the scale holds still under the hand.

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use vib_models::text::{fmt_with, number_with};

use crate::bases_drawn::{dashpot, spring};
use crate::controls::text_on;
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
}

pub struct ChainView {
    pub gain: f64, // display units a meter
    pub auto_scale: bool,
    masses: Vec<f64>,
    centers: Vec<f64>,
    pub held: Option<usize>,
    pub recovered: Vec<usize>, // masses drawn hollow, a dashed outline: recovered afterwards, not solved for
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
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        let response = response.on_hover_ui(|ui| {
            ui.set_max_width(320.0);
            crate::rich::label(ui, tip, false);
        });
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, "The chain of masses, moving"));
        let n = self.n();
        self.centers = (0..n)
            .map(|i| (i + 1) as f64 * SPACING + self.gain * state.x.get(i).copied().unwrap_or(0.0))
            .collect();
        let (_, from) = self.mapping(rect);
        let mut did = Vec::new();
        let pressed = ui
            .input(|i| i.pointer.press_origin())
            .or(response.interact_pointer_pos());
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

    fn paint(&self, ui: &egui::Ui, rect: Rect, state: &ChainState, paint: &ChainPaint) {
        let (to, _) = self.mapping(rect);
        let painter = ui.painter_at(rect);
        let structure = Stroke::new(2.0, paint.structure);
        let line = |pts: &[Point], stroke: Stroke| {
            painter.add(Shape::line(pts.iter().map(|p| to(*p)).collect(), stroke));
        };
        let font = FontId::proportional(TEXT_PX);
        // the wall, hatched, moving with the ground
        let wall = self.gain * state.ground;
        line(&[(wall, -0.45), (wall, 0.45)], Stroke::new(4.0, paint.structure));
        for k in 0..9 {
            let y = -0.4 + 0.85 * f64::from(k) / 8.0;
            line(&[(wall, y), (wall - 0.1, y - 0.1)], structure);
        }
        // the scale bar
        line(
            &[(0.05, -0.55), (0.05 + MAX_SWING, -0.55)],
            Stroke::new(2.0, paint.grey),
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
        for (i, center) in self.centers.iter().enumerate().take(n) {
            let xr = (i + 1) as f64 * SPACING;
            line(&[(xr, -0.5), (xr, -0.42)], Stroke::new(1.0, paint.grey));
            let left = center - MASS_WIDTH / 2.0;
            let gap = if i > 0 { rest_gap } else { SPACING - MASS_WIDTH / 2.0 };
            line(&spring(right_prev, left, SPRING_Y, 6, 0.05), structure);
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
                painter.extend(Shape::dashed_line(&corners, Stroke::new(2.5, fill), 6.0, 4.0));
            } else {
                painter.rect(
                    r,
                    0.0,
                    fill,
                    Stroke::new(1.5, paint.structure),
                    egui::StrokeKind::Middle,
                );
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
        let (f, target) = (state.force, state.target);
        if f.abs() > 1e-12 && state.force_scale > 0.0 && target < n {
            let xc = self.centers[target];
            let y = self.height(target) / 2.0 + 0.12;
            let len = 0.45 * SPACING * (f.abs() / state.force_scale).min(1.0);
            let tip = xc + f.signum() * len;
            let px = f64::from(to((1.0, 0.0)).x - to((0.0, 0.0)).x); // px a display unit
            let head = (18.0 / px).min(0.8 * len); // the head's length, 18 px
            let back = tip - f.signum() * head;
            line(&[(xc, y), (back, y)], Stroke::new(4.0, paint.force));
            let half = head * (20f64).to_radians().tan();
            painter.add(Shape::convex_polygon(
                vec![to((tip, y)), to((back, y + half)), to((back, y - half))],
                paint.force,
                Stroke::NONE,
            ));
            let text = format!("F = {} N", number_with(f, 3, false, true));
            crate::shown::record("label", &text);
            painter.text(to((xc, y + 0.14)), Align2::CENTER_BOTTOM, text, font, paint.force);
        }
    }
}

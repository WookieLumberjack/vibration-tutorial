//! Coordinates & bases' two masses drawn (`gui/bases_view.py`): between their walls, moving as they run, with
//! grips. It only draws and reports what the hand does (`Did`); what a drag means is the page's
//! (`bases_trials::grip`, `LiveBases`' `hold` and `let_go`):
//!
//! - **Pluck:** press on a mass and drag it sideways, the other held where it is (`Pulled(i, x)`, m).
//! - **Grips** (rings): on each mass's corner (up or right: heavier), each spring (up: stiffer) and the middle
//!   damper (up: more damping; the three share one c). `GripMoved(name, distance)`: display units since it was
//!   taken, + to grow.
//!
//! Each spring has its damper beneath it, the dashpot's piston following the two ends. The motion is drawn
//! magnified, `GAIN` display units a meter, the same always: the plane beside it is in mm and never rescales, so
//! neither does this.

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use vib_models::bases_trials::PLUCK;
use vib_models::grips::body_size;
use vib_models::text::{fmt_with, number};

use crate::look;
use crate::look::TEXT_PX;

type Point = (f64, f64); // display units

pub const CHAIN_TIP: &str = "<p>The two masses between their walls, moving as they run (magnified). The coupling \
spring k₂ is the one between them.</p><p><b>Pluck:</b> drag a mass sideways and let go (the other stays where it \
is), or drag the point on the plane below. <b>Change them as they run:</b> drag the ring on a mass's corner up for a \
heavier one, the ring on a spring up for a stiffer one, or the ring on the middle damper up for more damping (the \
three dampers share one c). The motion carries on from where it is.</p>";

const WALL_L: f64 = 0.0;
const WALL_R: f64 = 3.6;
const REST: [f64; 2] = [1.2, 2.4]; // the masses' centers at rest
const SIDE: f64 = 0.4; // the 1 kg mass's side
pub const GAIN: f64 = 6.0; // display units a meter: 50 mm is 0.3
const GRIP_R: f64 = 0.06;
const SPRING_Y: f64 = 0.07;
const DAMPER_Y: f64 = -0.07; // the lightest mass drawn is 0.16 tall: both meet it
const LABEL_GAP: f64 = 0.07;
const K_LABEL_Y: f64 = 0.25;
const RANGE: [f64; 4] = [-0.15, -0.45, WALL_R + 0.3, 0.9]; // x0, y0, w, h

/// The colors it's drawn in, the theme's.
pub struct ChainPaint {
    pub structure: Color32,
    pub mass: [Color32; 2],
    pub on_mass: [Color32; 2], // a mass's label, legible on it
    pub grey: Color32,
    pub muted: Color32,
    pub strong: Color32,
    pub background: Color32,
}

/// What the hand did this frame.
#[derive(Clone, Debug, PartialEq)]
pub enum Did {
    Grabbed(usize),
    Pulled(usize, f64), // the mass, its displacement (m)
    LetGo,
    GripTaken(&'static str),
    GripMoved(&'static str, f64),
    GripReleased,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Hand {
    Mass(usize, f64), // the mass, where on it the press was (from its center)
    Grip(&'static str, Point),
}

/// A spring from x0 to x1 at height y: straight leads, `coils` zigzags between (`animation.spring_path`).
pub(crate) fn spring(x0: f64, x1: f64, y: f64, coils: usize, amp: f64) -> Vec<Point> {
    let lead = 0.12 * (x1 - x0);
    let mut out = vec![(x0, y), (x0 + lead, y)];
    let n = 2 * coils;
    for j in 1..n {
        let x = x0 + lead + (x1 - x0 - 2.0 * lead) * j as f64 / n as f64;
        out.push((x, y + if j % 2 == 1 { amp } else { -amp }));
    }
    out.extend([(x1 - lead, y), (x1, y)]);
    out
}

/// A dashpot from x0 to x1 at y: its open cylinder on x0, the piston's rod from x1 (`animation.damper_path`).
pub(crate) fn dashpot(x0: f64, x1: f64, y: f64, gap: f64, h: f64) -> Vec<Vec<Point>> {
    let (c0, c1) = (x0 + 0.15 * gap, x0 + 0.7 * gap);
    let mut piston = (x1 - 0.5 * gap).clamp(c0 + 0.05 * gap, c1 - 0.02 * gap);
    if x1 < piston {
        piston = x1;
    }
    vec![
        vec![(x0, y), (c0, y)],
        vec![(c1, y + h), (c0, y + h), (c0, y - h), (c1, y - h)],
        vec![(piston, y + 0.75 * h), (piston, y - 0.75 * h)],
        vec![(piston, y), (x1, y)],
    ]
}

pub struct ChainView {
    pub x: [f64; 2], // m
    sides: [f64; 2],
    values: [f64; 6], // m₁, m₂, k₁, k₂, k₃, c
    hand: Option<Hand>,
}

impl Default for ChainView {
    fn default() -> Self {
        let mut v = Self {
            x: [0.0, 0.0],
            sides: [SIDE; 2],
            values: [1.0, 1.0, 400.0, 100.0, 400.0, 0.0],
            hand: None,
        };
        v.set_values(1.0, 1.0, 400.0, 100.0, 400.0, 0.0);
        v
    }
}

impl ChainView {
    pub fn set_values(&mut self, m1: f64, m2: f64, k1: f64, k2: f64, k3: f64, c: f64) {
        self.values = [m1, m2, k1, k2, k3, c];
        self.sides = [m1, m2].map(|m| SIDE * body_size(m, 1.0) * 0.8);
    }

    pub fn held(&self) -> bool {
        self.hand.is_some()
    }

    fn center(&self, i: usize) -> f64 {
        REST[i] + GAIN * self.x[i]
    }

    fn edges(&self, x: [f64; 2]) -> [(f64, f64); 2] {
        [0, 1].map(|i| {
            let c = REST[i] + GAIN * x[i];
            (c - self.sides[i] / 2.0, c + self.sides[i] / 2.0)
        })
    }

    /// The three gaps a spring and its damper bridge: wall to m₁, m₁ to m₂, m₂ to wall.
    fn spans(edges: [(f64, f64); 2]) -> [(f64, f64); 3] {
        [(WALL_L, edges[0].0), (edges[0].1, edges[1].0), (edges[1].1, WALL_R)]
    }

    /// The gaps at rest, which size each dashpot.
    fn rest_gaps(&self) -> [f64; 3] {
        Self::spans(self.edges([0.0, 0.0])).map(|(a, b)| b - a)
    }

    pub fn grip_spots(&self) -> Vec<(&'static str, Point)> {
        let edges = self.edges(self.x);
        let spans = Self::spans(edges);
        let s = self.sides;
        let mut spots = vec![("m1", (edges[0].1, s[0] / 2.0)), ("m2", (edges[1].1, s[1] / 2.0))];
        for (name, (a, b)) in ["k1", "k2", "k3"].into_iter().zip(spans) {
            spots.push((name, ((a + b) / 2.0, SPRING_Y)));
        }
        spots.push(("c", (spans[1].0 + 0.4 * self.rest_gaps()[1], DAMPER_Y))); // on the middle dashpot's cylinder
        spots
    }

    fn grab_at(&self, at: Point) -> Option<Hand> {
        for (name, (gx, gy)) in self.grip_spots() {
            if (at.0 - gx).hypot(at.1 - gy) <= 1.5 * GRIP_R {
                return Some(Hand::Grip(name, at));
            }
        }
        (0..2)
            .find(|&i| (at.0 - self.center(i)).abs() <= self.sides[i] / 2.0 && at.1.abs() <= self.sides[i] / 2.0)
            .map(|i| Hand::Mass(i, at.0 - self.center(i)))
    }

    /// Where a grip (by name) or a mass ("m1-body", "m2-body") is, in display units (tests press there).
    pub fn press_point(&self, name: &str) -> Point {
        match name {
            "m1-body" => (self.center(0), -0.25 * self.sides[0]),
            "m2-body" => (self.center(1), -0.25 * self.sides[1]),
            _ => self
                .grip_spots()
                .into_iter()
                .find(|(n, _)| *n == name)
                .map(|(_, p)| p)
                .unwrap_or_else(|| panic!("no grip {name}")),
        }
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
        let [x0, y0, w, h] = RANGE;
        let scale = (rect.width() as f64 / w).min(rect.height() as f64 / h);
        let (cx, cy) = (x0 + w / 2.0, y0 + h / 2.0);
        let mid = rect.center();
        (
            move |(x, y): Point| pos2(mid.x + ((x - cx) * scale) as f32, mid.y - ((y - cy) * scale) as f32),
            move |p: Pos2| (cx + (p.x - mid.x) as f64 / scale, cy - (p.y - mid.y) as f64 / scale),
        )
    }

    /// Draw it in `height` px; what the hand did.
    pub fn ui(&mut self, ui: &mut egui::Ui, height: f32, paint: &ChainPaint) -> Vec<Did> {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        let response = response.on_hover_ui(|ui| {
            ui.set_max_width(320.0);
            crate::rich::label(ui, CHAIN_TIP, false);
        });
        response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::Role::Image, true, "The two masses between their walls, moving")
        });
        let mut did = Vec::new();
        let (_, from) = self.mapping(rect);
        let pressed = ui
            .input(|i| i.pointer.press_origin())
            .or(response.interact_pointer_pos());
        if response.drag_started()
            && let Some(at) = pressed.map(from)
            && let Some(hand) = self.grab_at(at)
        {
            self.hand = Some(hand);
            did.push(match hand {
                Hand::Mass(i, _) => Did::Grabbed(i),
                Hand::Grip(name, _) => Did::GripTaken(name),
            });
        }
        let now = (response.dragged() || response.drag_started())
            .then(|| response.interact_pointer_pos().map(from))
            .flatten();
        if let (Some(hand), Some(at)) = (self.hand, now) {
            match hand {
                Hand::Mass(i, dx) => {
                    let x = ((at.0 - dx - REST[i]) / GAIN).clamp(-PLUCK, PLUCK);
                    self.x[i] = x;
                    did.push(Did::Pulled(i, x));
                }
                Hand::Grip(name, start) => {
                    let (dx, dy) = (at.0 - start.0, at.1 - start.1);
                    did.push(Did::GripMoved(name, if name.starts_with('m') { dx + dy } else { dy }));
                }
            }
        }
        if response.drag_stopped() {
            match self.hand.take() {
                Some(Hand::Mass(..)) => did.push(Did::LetGo),
                Some(Hand::Grip(..)) => did.push(Did::GripReleased),
                None => {}
            }
        }
        self.paint(ui, rect, paint);
        did
    }

    fn paint(&self, ui: &egui::Ui, rect: Rect, paint: &ChainPaint) {
        let (to, _) = self.mapping(rect);
        let painter = ui.painter_at(rect);
        let px = f64::from(to((1.0, 0.0)).x - to((0.0, 0.0)).x); // px a display unit
        let structure = look::stroke(2.0, paint.structure);
        let line = |pts: &[Point], stroke: Stroke| {
            painter.add(Shape::line(pts.iter().map(|p| to(*p)).collect(), stroke));
        };
        // the walls, hatched outward, and the rest marks under the masses
        for (wall, side) in [(WALL_L, -1.0), (WALL_R, 1.0)] {
            line(&[(wall, -0.35), (wall, 0.35)], structure);
            for k in 0..8 {
                let y = -0.32 + 0.09 * f64::from(k);
                line(&[(wall, y), (wall + side * 0.08, y + 0.08)], structure);
            }
        }
        for r in REST {
            line(&[(r, -0.42), (r, -0.34)], look::stroke(1.0, paint.grey));
        }
        let edges = self.edges(self.x);
        let gaps = self.rest_gaps();
        let font = FontId::proportional(TEXT_PX);
        let v = self.values;
        let subs = ["₁", "₂", "₃"];
        for (i, ((a, b), gap)) in Self::spans(edges).into_iter().zip(gaps).enumerate() {
            line(&spring(a, b, SPRING_Y, 5, 0.04), structure);
            for piece in dashpot(a, b, DAMPER_Y, gap, 0.035) {
                line(&piece, structure);
            }
            let k = format!("k{} = {}", subs[i], fmt_with(v[2 + i], "N/m", 3, "M", "m", false));
            crate::shown::record("label", &k);
            painter.text(
                to(((a + b) / 2.0, K_LABEL_Y)),
                Align2::CENTER_BOTTOM,
                k,
                font.clone(),
                paint.muted,
            );
            let c = format!("c = {}", fmt_with(v[5], "N·s/m", 3, "M", "m", false));
            crate::shown::record("label", &c);
            painter.text(
                to(((a + b) / 2.0, DAMPER_Y - LABEL_GAP)),
                Align2::CENTER_TOP,
                c,
                font.clone(),
                paint.muted,
            );
        }
        for i in 0..2 {
            let s = self.sides[i];
            let (left, right) = edges[i];
            painter.rect(
                Rect::from_two_pos(to((left, -s / 2.0)), to((right, s / 2.0))),
                0.0,
                paint.mass[i],
                look::stroke(1.5, paint.structure),
                egui::StrokeKind::Middle,
            );
            painter.text(
                to(((left + right) / 2.0, 0.0)),
                Align2::CENTER_CENTER,
                {
                    let m = format!("{} kg", number(v[i], 3));
                    crate::shown::record("label", &m);
                    m
                },
                font.clone(),
                paint.on_mass[i],
            );
        }
        let g = (GRIP_R * px) as f32;
        for (_, spot) in self.grip_spots() {
            painter.circle(to(spot), g, paint.background, look::stroke(2.0, paint.strong));
        }
    }
}

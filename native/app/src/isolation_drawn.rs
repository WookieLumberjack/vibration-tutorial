//! Vibration isolation's machine drawn on its mounts, live, as `gui/isolation_view.py` draws it: its unbalance
//! turning, the floor moving when it shakes, pulled, and grips that change the machine and its mounts as it runs.
//!
//! Bottom to top: the floor, with two arrows under it, the force the mounts put on it (solid, in the force color)
//! and what a rigid mount would put there at that instant, the unbalance's own force (dashed, gray), to the same
//! scale. Then the mounts (a spring and a damper; the relaxation mount's damper on a spring of its own), an
//! intermediate mass and a second set of mounts for two stages, an inertia block when there is one, and the machine,
//! its unbalance turning on a crank (up is φ = 0). The view is wide and short and not held to one aspect, as the
//! Python's: the disk and the grips are sized in pixels, to stay round.
//!
//! It only draws and reports what the hand does (`drawn::Did`): a pull of the machine, up or down, and the grips on
//! the machine's corner (up or right: heavier), the left mount's spring (down: it sags more) and its damper (up:
//! more damping). What a drag means is the page's (`vib_models::live_isolation::grips`).

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use vib_models::isolation::Mount;
use vib_models::text::number;

use crate::drawn::Did;
use crate::look;

const FLOOR_HALF: f64 = 1.6;
const MOUNT_X: f64 = 0.6; // the mounts' centers, either side
const LEG: f64 = 0.11; // a mount's spring and damper either side of its center
const MACHINE_HALF: f64 = 0.8;
const MACHINE_H: f64 = 0.65;
const BLOCK_HALF: f64 = 1.05;
const BLOCK_H: f64 = 0.25;
const PLATE_HALF: f64 = 0.95;
const PLATE_H: f64 = 0.14;
const ONE_STAGE: f64 = 1.0; // the mounts' height, one stage
const LOWER: f64 = 0.55; // two stages: below and above the intermediate mass
const UPPER: f64 = 0.55;
pub const SWING: f64 = 0.22; // the largest displacement, drawn
const MOST: f64 = 0.3; // the farthest the machine can be pulled
const ARROW_Y: f64 = -0.45; // the force arrows' center
const ARROW_LEN: f64 = 0.32; // and their largest half length
const DISC_PX: f32 = 17.0; // the unbalance's disk
const DOT_PX: f32 = 5.0; // and its mass
const Y_BOTTOM: f64 = -0.82; // under the force arrows; the top is fitted to the machine
const X_RANGE: (f64, f64) = (-2.3, 2.3);
const GRIP_PX: f32 = 6.0; // a grip's radius
const HEAD_PX: f32 = 10.0; // an arrowhead's length, its tip 40° across

pub const TIP: &str = "<p>The machine on its mounts, live, its unbalance turning. Under the floor: the force the \
mounts put on it (solid) and what a rigid mount would (dashed), to the same scale.</p><p><b>Pull</b> the machine up \
or down and let go: it rings on its mounts. <b>Drag the grips</b> as it runs: the machine's corner (up or right: \
heavier; the mounts keep their sag), the spring (down: it sags more, softer) and the damper (up: more damping).</p>";

/// The colors it's drawn in.
pub struct Paint {
    pub structure: Color32,
    pub mass: Color32,
    pub stage: Color32,
    pub grey: Color32,
    pub muted: Color32,
    pub strong: Color32,
    pub force: Color32,
    pub background: Color32,
}

/// What's drawn now: the machine's and the intermediate mass's displacements (m), the unbalance's angle (rad), the
/// force on the floor and the unbalance's (N), and the floor's displacement (m).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct State {
    pub x: f64,
    pub stage: f64,
    pub phase: f64,
    pub floor: f64,
    pub force: f64,
    pub g: f64,
}

/// A line through view-unit points.
type Path = Vec<(f64, f64)>;

/// View units to the screen and back.
#[derive(Clone, Copy)]
struct Mapping {
    origin: (f64, f64), // the view's bottom left, view units
    scale: (f64, f64),  // px a view unit
    corner: (f64, f64), // the rect's bottom left, px
}

impl Mapping {
    fn to(&self, (x, y): (f64, f64)) -> Pos2 {
        pos2(
            (self.corner.0 + (x - self.origin.0) * self.scale.0) as f32,
            (self.corner.1 - (y - self.origin.1) * self.scale.1) as f32,
        )
    }

    fn from(&self, p: Pos2) -> (f64, f64) {
        (
            self.origin.0 + (p.x as f64 - self.corner.0) / self.scale.0,
            self.origin.1 + (self.corner.1 - p.y as f64) / self.scale.1,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Hand {
    Pull { offset: f64 }, // where on the machine it was taken (view units from its center)
    Grip { name: &'static str, from: (f64, f64) }, // where the grip was taken
}

pub struct IsolationView {
    pub mount: Mount,
    pub block: bool,
    pub gain: f64,        // view units a meter
    pub force_scale: f64, // N an arrow's half length
    pub state: State,
    hand: Option<Hand>,
    labels: [String; 3], // M, δ, ζ
    pixel: (f64, f64),   // view units a pixel (x, y), as last drawn
}

impl Default for IsolationView {
    fn default() -> Self {
        Self {
            mount: Mount::Viscous,
            block: false,
            gain: SWING / 1e-4,
            force_scale: 1.0,
            state: State::default(),
            hand: None,
            labels: Default::default(),
            pixel: (0.01, 0.02),
        }
    }
}

/// A spring from y0 to y1 at x, its coils across (`animation.spring_path`, stood on end).
fn spring(y0: f64, y1: f64, x: f64, coils: usize, amp: f64) -> Vec<(f64, f64)> {
    let lead = 0.12 * (y1 - y0);
    let mut pts = vec![(x, y0), (x, y0 + lead)];
    let n = 2 * coils;
    for j in 1..n {
        let y = y0 + lead + (y1 - y0 - 2.0 * lead) * j as f64 / n as f64;
        pts.push((x + if j % 2 == 1 { amp } else { -amp }, y));
    }
    pts.extend([(x, y1 - lead), (x, y1)]);
    pts
}

/// A dashpot from y0 (its cylinder) to y1 (its rod) at x (`animation.damper_path`, stood on end): its pieces.
fn damper(y0: f64, y1: f64, x: f64, rest_gap: f64, h: f64) -> Vec<Vec<(f64, f64)>> {
    let (c0, c1) = (y0 + 0.15 * rest_gap, y0 + 0.7 * rest_gap);
    let mut piston = (y1 - 0.5 * rest_gap).clamp(c0 + 0.05 * rest_gap, c1 - 0.02 * rest_gap);
    if y1 < piston {
        piston = y1;
    }
    vec![
        vec![(x, y0), (x, c0)],
        vec![(x + h, c1), (x + h, c0), (x - h, c0), (x - h, c1)],
        vec![(x + 0.8 * h, piston), (x - 0.8 * h, piston)],
        vec![(x, piston), (x, y1)],
    ]
}

impl IsolationView {
    /// Which mounts to draw, and the block.
    pub fn set_layout(&mut self, mount: Mount, block: bool) {
        self.mount = mount;
        self.block = block;
    }

    /// `peak` (m) drawn SWING from rest (held still under the hand); `force_scale` (N) an arrow's half length.
    pub fn set_scale(&mut self, peak: f64, force_scale: f64) {
        if !matches!(self.hand, Some(Hand::Pull { .. })) {
            self.gain = SWING / peak.abs().max(1e-9);
        }
        self.force_scale = force_scale.max(1e-12);
    }

    /// What the grips' labels say: the machine's mass (with its block), the mounts' sag and damping.
    pub fn set_values(&mut self, mass: f64, sag_mm: f64, zeta: f64) {
        self.labels = [
            format!("M = {} kg", number(mass, 3)),
            format!("δ = {} mm", number(sag_mm, 3)),
            format!("ζ = {}", number(zeta, 3)),
        ];
    }

    /// Whether the hand holds the machine.
    pub fn pulling(&self) -> bool {
        matches!(self.hand, Some(Hand::Pull { .. }))
    }

    /// The machine's (or its block's) underside at rest.
    fn base(&self) -> f64 {
        if self.mount == Mount::TwoStage {
            LOWER + PLATE_H + UPPER
        } else {
            ONE_STAGE
        }
    }

    fn rest_centre(&self) -> f64 {
        self.base() + if self.block { BLOCK_H } else { 0.0 } + MACHINE_H / 2.0
    }

    /// The view's y range: from under the arrows to over the machine at the top of its swing.
    fn y_range(&self) -> (f64, f64) {
        (Y_BOTTOM, self.rest_centre() + MACHINE_H / 2.0 + MOST + 0.05)
    }

    fn lift(&self) -> f64 {
        (self.gain * self.state.x).clamp(-MOST - 0.1, MOST + 0.1)
    }

    /// The machine's rectangle (x₀, y₀, x₁, y₁), its block's under it if it has one.
    fn machine(&self) -> (f64, f64, f64, f64) {
        let bottom = self.base() + self.lift() + if self.block { BLOCK_H } else { 0.0 };
        (-MACHINE_HALF, bottom, MACHINE_HALF, bottom + MACHINE_H)
    }

    /// The grips' places: the machine's top right corner, the middles of the left mount's spring and damper (the
    /// upper stage's, on two).
    fn grip_spots(&self) -> [(&'static str, (f64, f64)); 3] {
        let (_, _, right, top) = self.machine();
        let low = if self.mount == Mount::TwoStage {
            LOWER + (self.gain * self.state.stage).clamp(-MOST, MOST) + PLATE_H
        } else {
            (self.gain * self.state.g).clamp(-MOST, MOST)
        };
        let mid = 0.5 * (low + self.base() + self.lift());
        [
            ("mass", (right, top)),
            ("deflection_mm", (-MOUNT_X - LEG, mid)),
            ("zeta", (-MOUNT_X + LEG, mid)),
        ]
    }

    /// Where a grip is, in view units (tests press there).
    pub fn grip_spot(&self, name: &str) -> (f64, f64) {
        self.grip_spots()
            .into_iter()
            .find(|(n, _)| *n == name)
            .expect("a grip")
            .1
    }

    /// The machine's center now, in view units (tests press there).
    pub fn machine_centre(&self) -> (f64, f64) {
        let (x0, y0, x1, y1) = self.machine();
        (0.5 * (x0 + x1), 0.5 * (y0 + y1))
    }

    /// View units to the screen and back, for a view drawn in `rect`.
    fn mapping(&self, rect: Rect) -> Mapping {
        let (y0, y1) = self.y_range();
        let (x0, x1) = X_RANGE;
        Mapping {
            origin: (x0, y0),
            scale: (rect.width() as f64 / (x1 - x0), rect.height() as f64 / (y1 - y0)),
            corner: (rect.left() as f64, rect.bottom() as f64),
        }
    }

    /// The view-unit point `at` on the screen, for a view drawn in `rect` (tests).
    pub fn screen(&self, rect: Rect, at: (f64, f64)) -> Pos2 {
        self.mapping(rect).to(at)
    }

    /// Both mounts between heights y0 and y1: the springs' lines and the dampers' pieces.
    fn mounts(&self, y0: f64, y1: f64) -> (Vec<Path>, Vec<Path>) {
        let (mut springs, mut dampers) = (Vec::new(), Vec::new());
        let gap = y1 - y0;
        for side in [-1.0, 1.0] {
            let cx = side * MOUNT_X;
            springs.push(spring(y0, y1, cx - LEG, 5, 0.06));
            if self.mount == Mount::Relaxation {
                // the damper sits on a spring of its own
                let mid = y0 + 0.4 * gap;
                springs.push(spring(y0, mid, cx + LEG, 3, 0.05));
                dampers.extend(damper(mid, y1, cx + LEG, 0.6 * gap, 0.06));
            } else {
                dampers.extend(damper(y0, y1, cx + LEG, gap, 0.06));
            }
        }
        (springs, dampers)
    }

    /// The machine on its mounts in the space given; what the hand did.
    pub fn ui(&mut self, ui: &mut egui::Ui, height: f32, paint: &Paint) -> Vec<Did> {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        let response = response.on_hover_ui(|ui| {
            ui.set_max_width(320.0);
            crate::rich::label(ui, TIP, false);
        });
        response
            .widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, "The machine on its mounts, moving"));
        let m = self.mapping(rect);
        let (to, from) = (|p| m.to(p), |p| m.from(p));
        let (y0, y1) = self.y_range();
        self.pixel = (
            (X_RANGE.1 - X_RANGE.0) / rect.width().max(1.0) as f64,
            (y1 - y0) / rect.height().max(1.0) as f64,
        );
        let did = self.hand_did(ui, &response, &from);
        self.paint(ui, rect, &to, paint);
        did
    }

    fn hand_did(&mut self, ui: &egui::Ui, response: &egui::Response, from: &dyn Fn(Pos2) -> (f64, f64)) -> Vec<Did> {
        let mut did = Vec::new();
        let (px, py) = self.pixel;
        // what's under the press, as Qt takes it there (egui starts a drag a few pixels on)
        let pressed_at = ui
            .input(|i| i.pointer.press_origin())
            .or(response.interact_pointer_pos());
        if response.drag_started()
            && let Some(p) = pressed_at
        {
            let at = from(p);
            let reach = (1.6 * GRIP_PX) as f64;
            let grip = self
                .grip_spots()
                .into_iter()
                .find(|(_, (gx, gy))| ((at.0 - gx) / px).powi(2) + ((at.1 - gy) / py).powi(2) <= reach * reach);
            let (mx0, my0, mx1, my1) = self.machine();
            if let Some((name, _)) = grip {
                self.hand = Some(Hand::Grip { name, from: at });
                did.push(Did::GripTaken(name));
            } else if (mx0 - 0.05..=mx1 + 0.05).contains(&at.0) && (my0 - 0.05..=my1 + 0.05).contains(&at.1) {
                self.hand = Some(Hand::Pull {
                    offset: at.1 - 0.5 * (my0 + my1),
                });
                did.push(Did::Grabbed);
            }
        }
        if let (Some(hand), Some(p)) = (self.hand, response.interact_pointer_pos())
            && (response.dragged() || response.drag_started())
        {
            let at = from(p);
            match hand {
                Hand::Grip { name, from } => {
                    let (dx, dy) = (at.0 - from.0, at.1 - from.1);
                    let distance = match name {
                        "mass" => dx + dy,
                        "deflection_mm" => -dy,
                        _ => dy,
                    };
                    did.push(Did::GripMoved(name, distance));
                }
                Hand::Pull { offset } => {
                    let moved = (at.1 - offset - self.rest_centre()).clamp(-MOST, MOST);
                    did.push(Did::Pulled(moved / self.gain));
                }
            }
        }
        if response.drag_stopped()
            && let Some(hand) = self.hand.take()
            && matches!(hand, Hand::Pull { .. })
        {
            did.push(Did::LetGo);
        }
        did
    }

    fn paint(&self, ui: &egui::Ui, rect: Rect, to: &dyn Fn((f64, f64)) -> Pos2, paint: &Paint) {
        let painter = ui.painter_at(rect);
        let line = |pts: &[(f64, f64)], stroke: Stroke| {
            painter.add(Shape::line(pts.iter().map(|p| to(*p)).collect(), stroke));
        };
        let s = self.state;
        let structure = look::stroke(2.0, paint.structure);
        let ground = (self.gain * s.g).clamp(-MOST, MOST); // the floor, shaking
        line(
            &[(-FLOOR_HALF, ground), (FLOOR_HALF, ground)],
            look::stroke(3.0, paint.structure),
        );
        for i in 0..16 {
            let hx = -FLOOR_HALF + 0.1 + (2.0 * FLOOR_HALF - 0.1) * i as f64 / 15.0;
            line(&[(hx, ground), (hx - 0.12, ground - 0.12)], structure);
        }
        let rest = self.base() + if self.block { BLOCK_H } else { 0.0 };
        painter.extend(Shape::dashed_line(
            &[to((MACHINE_HALF + 0.08, rest)), to((MACHINE_HALF + 0.55, rest))],
            look::stroke(1.0, paint.grey),
            5.0,
            3.0,
        ));
        let lift = self.lift();
        let box_at = |x0: f64, y0: f64, x1: f64, y1: f64, fill: Color32| {
            painter.rect(
                Rect::from_two_pos(to((x0, y0)), to((x1, y1))),
                0.0,
                fill,
                look::stroke(1.5, paint.structure),
                egui::StrokeKind::Middle,
            );
        };
        let parts = if self.mount == Mount::TwoStage {
            let plate = LOWER + (self.gain * s.stage).clamp(-MOST, MOST);
            box_at(-PLATE_HALF, plate, PLATE_HALF, plate + PLATE_H, paint.stage);
            let (mut a, mut b) = self.mounts(ground, plate);
            let (c, d) = self.mounts(plate + PLATE_H, self.base() + lift);
            a.extend(c);
            b.extend(d);
            (a, b)
        } else {
            self.mounts(ground, self.base() + lift)
        };
        for piece in parts.0.iter().chain(&parts.1) {
            line(piece, structure);
        }
        let mut bottom = self.base() + lift;
        if self.block {
            box_at(-BLOCK_HALF, bottom, BLOCK_HALF, bottom + BLOCK_H, paint.grey);
            bottom += BLOCK_H;
        }
        box_at(-MACHINE_HALF, bottom, MACHINE_HALF, bottom + MACHINE_H, paint.mass);

        // The unbalance: a disk and a mass on a crank, round in pixels.
        let centre = to((0.0, bottom + MACHINE_H / 2.0));
        let stroke = look::stroke(1.5, paint.structure);
        painter.circle(centre, DISC_PX, paint.background, stroke);
        let r = 0.7 * DISC_PX;
        let end = centre + vec2(r * s.phase.sin() as f32, -r * s.phase.cos() as f32);
        painter.line_segment([centre, end], structure);
        painter.circle(end, DOT_PX, paint.force, stroke);

        // The forces under the floor: up is positive (the mounts pulling the floor up).
        let font = FontId::proportional(crate::look::TEXT_PX);
        for (value, at, color, dashed) in [(s.floor, -0.25, paint.force, false), (s.force, 0.25, paint.grey, true)] {
            let half = ARROW_LEN * (value / self.force_scale).clamp(-1.0, 1.0);
            let (a, b) = (to((at, ARROW_Y - half)), to((at, ARROW_Y + half)));
            let shown = half.abs() > 0.02;
            let way = if b.y < a.y { -1.0 } else { 1.0 }; // the head's way on the screen
            let back = pos2(b.x, b.y - way * HEAD_PX.min((b.y - a.y).abs()));
            let tail = if shown { back } else { b };
            if (tail.y - a.y).abs() < 0.5 {
                continue; // no force: nothing drawn (a zero-length line would paint a dot)
            }
            if dashed {
                painter.extend(Shape::dashed_line(&[a, tail], look::stroke(2.0, color), 5.0, 3.0));
            } else {
                painter.line_segment([a, tail], look::stroke(4.0, color));
            }
            if shown {
                let wide = HEAD_PX * 20f32.to_radians().tan();
                painter.add(Shape::convex_polygon(
                    vec![b, pos2(back.x - wide, back.y), pos2(back.x + wide, back.y)],
                    color,
                    Stroke::NONE,
                ));
            }
        }
        for (text, at, align, color) in [
            ("on the floor", (-0.35, ARROW_Y), Align2::RIGHT_CENTER, paint.force),
            ("rigid mount", (0.35, ARROW_Y), Align2::LEFT_CENTER, paint.muted),
        ] {
            crate::shown::record("label", text);
            painter.text(to(at), align, text, font.clone(), color);
        }

        // The grips, round in pixels, and their labels.
        let (mx0, _, _, my1) = self.machine();
        let gap = 2.2 * GRIP_PX;
        for (name, spot) in self.grip_spots() {
            let p = to(spot);
            crate::grip::ring(&painter, p, GRIP_PX, paint.background, paint.strong);
            let (text, at, align) = match name {
                "mass" => (&self.labels[0], to((mx0, my1)), Align2::LEFT_BOTTOM),
                "deflection_mm" => (&self.labels[1], pos2(p.x - gap, p.y), Align2::RIGHT_CENTER),
                // under δ's, left of the mount: to the damper's right it ran into the other mount (#950 A11)
                _ => {
                    let spring = to((spot.0 - 2.0 * LEG, spot.1));
                    let line = painter.layout_no_wrap("ζ".into(), font.clone(), paint.muted).size().y;
                    (&self.labels[2], pos2(spring.x - gap, p.y + line), Align2::RIGHT_CENTER)
                }
            };
            crate::shown::record("label", text);
            painter.text(at, align, text, font.clone(), paint.muted);
        }
    }
}

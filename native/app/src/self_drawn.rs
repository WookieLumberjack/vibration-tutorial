//! Self-excited vibration's body drawn live, as `gui/self_view.py` draws it: the block on its moving belt, or a square
//! section, a cylinder or a wing section on its springs in a flow.
//!
//! `SelfView` draws what `vib_models::live_self::LiveSelf` runs (`set_body` for what it is; `ui` each frame):
//!
//! - **The belt**: the block on a spring and a damper from the wall, sitting on a belt whose marks move at its speed
//!   (drawn at a pace that grows with it), the belt's arrow and speed under it; "stuck" over the block while it rides
//!   the belt.
//! - **The sections** (a meter of each, seen end on): on a spring and a damper from the ground, moving up and down
//!   across the flow from the left (its arrows grow with the speed). The cylinder trails its wake: where the wake
//!   oscillator's q stood as each bit of it was shed, carried downstream (`ui`'s `trail`). The wing plunges and
//!   pitches about its elastic axis (the dot), its center of mass the ring behind it.
//!
//! The axes are held to one aspect, as the Python's. The motion is drawn magnified (the scale bar under it reads
//! it), the largest recent swing filling `SWING` display units; the wing's pitch with the same magnification as its
//! nose's travel.
//!
//! It only draws and reports what the hand does (`SelfDid`): the body pulled along its motion (m from rest along the
//! body's coordinate: the block's x, a section's y up, the wing's h down) and let go, and the grips: the handle on
//! the body (its mass: drag up or right), on the spring and the damper (drag up: more), on the belt's or the flow's
//! arrow (faster: drag right). What a drag means is the page's.

use crate::look;
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use vib_models::grips::body_size;
use vib_models::live_self::{Body, Params, defaults};
use vib_models::text::{fmt_with, number};

pub const NAME: &str = "The self-excited body, moving";
const VIEW: (f64, f64, f64, f64) = (-0.3, -0.95, 3.1, 1.75); // left, bottom, width, height
pub const SWING: f64 = 0.3; // display units the largest recent swing is drawn across
pub const MAX_DRAG: f64 = 0.4;
const GRIP_R: f64 = 0.06;
const SCALE_Y: f64 = -0.88;
// the belt
const REST_X: f64 = 1.45; // the block's center at rest
const SIDE: f64 = 0.4; // its side, at 1 kg
const BELT_TOP: f64 = -0.3;
const BELT_THICK: f64 = 0.12;
const BELT_LEFT: f64 = 0.35;
const BELT_RIGHT: f64 = 2.75;
const BELT_ARROW_Y: f64 = -0.58;
const MARK_GAP: f64 = 0.25; // between the belt's marks
// the sections
const BODY_X: f64 = 1.75; // at rest
const BODY_Y: f64 = 0.1;
const SECTION: f64 = 0.4; // the square's side and the cylinder's diameter, drawn
const SEMICHORD: f64 = 0.55; // the wing's, drawn
const GROUND: f64 = -0.62;
const SPREAD: f64 = 0.11; // the spring left of the body's axis, the damper right
const FLOW_ROWS: [f64; 4] = [-0.36, -0.06, 0.24, 0.54];
const FLOW_LEFT: f64 = -0.2;
pub const WAKE_WAVE: f64 = 0.35; // display units between the wake's crests
const WAKE_SWAY: f64 = 0.07; // display units a unit of the wake's q
const MAX_PITCH: f64 = 1.2; // rad, drawn
const WING_T: f64 = 0.12; // the section's thickness, of its chord

pub const TIP: &str = "<p>What runs, moving (magnified: the bar underneath is to scale).</p><p><b>Tap it:</b> drag \
the body a little off rest and let go. <b>Change it as it runs:</b> drag the handle on the body (heavier, up or right), \
on the spring or the damper (up: more), or on the belt's or the flow's arrow (right: faster).</p>";

/// The colors it's drawn in, the theme's.
pub struct SelfPaint {
    pub structure: Color32,
    pub fill: Color32, // mass.0
    pub grey: Color32,
    pub faint: Color32,
    pub muted: Color32,
    pub strong: Color32,
    pub background: Color32,
    pub on_fill: Color32, // text on the body
}

/// What the hand did this frame.
#[derive(Clone, Debug, PartialEq)]
pub enum SelfDid {
    Grabbed,
    Pulled(f64), // m from rest, along the body's coordinate
    LetGo,
    GripTaken(&'static str),
    GripMoved(&'static str, f64), // display units since taken, + to grow
    GripReleased(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Hand {
    Body { from: f64 }, // where along the motion it was taken, from the body's drawn place
    Grip { name: &'static str, from: (f64, f64) },
}

/// The cylinder's wake as shed: each bit's age (s), the cylinder's displacement (m) and q then.
pub struct Trail {
    pub ages: Vec<f64>,
    pub x: Vec<f64>,
    pub q: Vec<f64>,
}

/// A symmetric section, chord 2 (semichords) from x = −1 (the nose) to 1, as a closed polygon (`_wing_outline`).
fn wing_outline() -> Vec<(f64, f64)> {
    let n = 30;
    let x: Vec<f64> = (0..n)
        .map(|i| 1.0 - (std::f64::consts::PI * i as f64 / (n - 1) as f64).cos())
        .collect();
    let mut t: Vec<f64> = x
        .iter()
        .map(|x| {
            let h = x / 2.0;
            WING_T * 2.0 * 5.0 * (0.2969 * h.sqrt() - 0.126 * h - 0.3516 * h * h + 0.2843 * h * h * h)
        })
        .collect();
    let last = t[n - 1];
    for (ti, xi) in t.iter_mut().zip(&x) {
        *ti -= last * xi / 2.0; // a closed trailing edge
    }
    let mut pts: Vec<(f64, f64)> = x.iter().zip(&t).map(|(x, t)| (x - 1.0, *t)).collect();
    pts.extend(x.iter().zip(&t).rev().map(|(x, t)| (x - 1.0, -t)));
    pts
}

/// The wing's elastic axis, semichords behind mid-chord: e behind the quarter chord.
fn axis_x(p: &Params) -> f64 {
    -0.5 + p.e
}

/// A zigzag spring from a0 to a1 along its axis, at b across it (`animation.spring_path`).
fn spring(a0: f64, a1: f64, b: f64) -> Vec<(f64, f64)> {
    let (coils, amp) = (6, 0.05);
    let lead = 0.12 * (a1 - a0);
    let mut pts = vec![(a0, b), (a0 + lead, b)];
    let n = 2 * coils;
    for j in 1..n {
        let a = a0 + lead + (a1 - a0 - 2.0 * lead) * j as f64 / n as f64;
        pts.push((a, b + if j % 2 == 1 { amp } else { -amp }));
    }
    pts.extend([(a1 - lead, b), (a1, b)]);
    pts
}

/// A dashpot from a0 (its cylinder) to a1 (its rod) at b (`animation.damper_path`): its pieces.
fn damper(a0: f64, a1: f64, b: f64, rest_gap: f64) -> Vec<Vec<(f64, f64)>> {
    let h = 0.045;
    let (c0, c1) = (a0 + 0.15 * rest_gap, a0 + 0.7 * rest_gap);
    let mut piston = (a1 - 0.5 * rest_gap).clamp(c0 + 0.05 * rest_gap, c1 - 0.02 * rest_gap);
    if a1 < piston {
        piston = a1;
    }
    vec![
        vec![(a0, b), (c0, b)],
        vec![(c1, b + h), (c0, b + h), (c0, b - h), (c1, b - h)],
        vec![(piston, b + 0.8 * h), (piston, b - 0.8 * h)],
        vec![(piston, b), (a1, b)],
    ]
}

fn swap(pts: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    pts.into_iter().map(|(a, b)| (b, a)).collect()
}

fn length(m: f64) -> String {
    fmt_with(m, "m", 3, "", "µ", false)
}

/// Whether `at` is inside the polygon `poly` (odd–even).
fn inside(poly: &[(f64, f64)], at: (f64, f64)) -> bool {
    let mut odd = false;
    let n = poly.len();
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + n - 1) % n]);
        if (a.1 > at.1) != (b.1 > at.1) && at.0 < a.0 + (at.1 - a.1) * (b.0 - a.0) / (b.1 - a.1) {
            odd = !odd;
        }
    }
    odd
}

pub struct SelfView {
    pub params: Params,
    pub gain: f64, // display units a meter
    hand: Option<Hand>,
    offset: f64, // the body's drawn offset now (the wing's up, as drawn)
    pitch: f64,  // the wing's drawn pitch now
    side: f64,   // the block's, drawn
    wing: Vec<(f64, f64)>,
    mass_label: String,
    k_label: String,
    c_label: String,
    speed_label: String,
}

impl Default for SelfView {
    fn default() -> Self {
        let mut v = Self {
            params: defaults(Body::Belt),
            gain: 1.0,
            hand: None,
            offset: 0.0,
            pitch: 0.0,
            side: SIDE,
            wing: wing_outline(),
            mass_label: String::new(),
            k_label: String::new(),
            c_label: String::new(),
            speed_label: String::new(),
        };
        v.set_body(defaults(Body::Belt));
        v
    }
}

impl SelfView {
    fn belted(&self) -> bool {
        self.params.body == Body::Belt
    }

    /// What runs: its parts, fixed geometry and labels (`set_body`).
    pub fn set_body(&mut self, p: Params) {
        self.params = p;
        let belt = p.body == Body::Belt;
        self.side = if belt { SIDE * body_size(p.mass, 1.0) } else { SIDE };
        self.mass_label = if belt {
            format!("{} kg", number(p.mass, 3))
        } else {
            format!("{} kg/m", number(p.mass, 3))
        };
        self.k_label = format!("k = {}", fmt_with(p.stiffness, "N/m", 3, "M", "", false));
        self.c_label = format!("c = {}", fmt_with(p.damping, "N·s/m", 3, "k", "", false));
        self.speed_label = format!("{} = {} m/s", if belt { "V" } else { "U" }, number(p.speed, 3));
    }

    /// Magnify: the largest recent swing `peak` (m) to fill SWING; at once if it grew, slowly as it dies; never under
    /// the hand (`fit`).
    pub fn fit(&mut self, peak: f64, at_once: bool) {
        if self.hand.is_some() {
            return;
        }
        let target = SWING / peak.max(1e-7);
        self.gain = if at_once || target < self.gain {
            target
        } else {
            self.gain + 0.03 * (target - self.gain)
        };
    }

    /// Whether the hand holds the body.
    pub fn pulling(&self) -> bool {
        matches!(self.hand, Some(Hand::Body { .. }))
    }

    /// The belt's or the flow's arrows: longer as it's faster, against the body's default speed.
    fn arrow_length(&self) -> f64 {
        let (s, s0) = (self.params.speed, defaults(self.params.body).speed);
        0.12 + 0.5 * s / (s + s0)
    }

    fn body_points(&self, off: f64) -> Vec<(f64, f64)> {
        let p = &self.params;
        let y = BODY_Y + off;
        let h = SECTION / 2.0;
        match p.body {
            Body::Gallop => vec![
                (BODY_X - h, y - h),
                (BODY_X + h, y - h),
                (BODY_X + h, y + h),
                (BODY_X - h, y + h),
            ],
            Body::Viv => (0..48)
                .map(|i| {
                    let a = std::f64::consts::TAU * i as f64 / 47.0;
                    (BODY_X + h * a.cos(), y + h * a.sin())
                })
                .collect(),
            _ => {
                let ax = axis_x(p);
                let (ca, sa) = ((-self.pitch).cos(), (-self.pitch).sin()); // nose (left) up is clockwise
                self.wing
                    .iter()
                    .map(|(wx, wy)| {
                        let (px, py) = ((wx - ax) * SEMICHORD, wy * SEMICHORD);
                        (px * ca - py * sa + BODY_X, px * sa + py * ca + y)
                    })
                    .collect()
            }
        }
    }

    fn grip_spots(&self) -> [(&'static str, (f64, f64)); 4] {
        let (p, off) = (&self.params, self.offset);
        let n = self.arrow_length();
        if self.belted() {
            let s = self.side;
            let left = REST_X - s / 2.0 + off;
            let mid = BELT_TOP + s / 2.0;
            return [
                ("mass", (left + s, BELT_TOP + s)),
                ("stiffness", (0.5 * left, mid + 0.09)),
                ("damping", (0.3 * left, mid - 0.09)),
                ("speed", (1.0 + n, BELT_ARROW_Y)),
            ];
        }
        let y = BODY_Y + off;
        let bottom = if p.body == Body::Wing { y } else { y - SECTION / 2.0 };
        let mass = match p.body {
            Body::Gallop => (BODY_X + SECTION / 2.0, y + SECTION / 2.0),
            Body::Viv => {
                let q = std::f64::consts::FRAC_PI_4;
                (BODY_X + SECTION / 2.0 * q.cos(), y + SECTION / 2.0 * q.sin())
            }
            _ => {
                let tail = (1.0 - axis_x(p)) * SEMICHORD;
                (BODY_X + tail * self.pitch.cos(), y - tail * self.pitch.sin())
            }
        };
        [
            ("mass", mass),
            ("stiffness", (BODY_X - SPREAD, 0.5 * (GROUND + bottom))),
            ("damping", (BODY_X + SPREAD, GROUND + 0.3 * (bottom - GROUND))),
            ("speed", (FLOW_LEFT + n, FLOW_ROWS[2])),
        ]
    }

    /// Where a grip, or the body (`"body"`), is, in display units (tests press there).
    pub fn press_point(&self, name: &str) -> (f64, f64) {
        if name == "body" {
            if self.belted() {
                let s = self.side;
                return (REST_X - 0.2 * s + self.offset, BELT_TOP + 0.4 * s);
            }
            return (BODY_X - 0.05, BODY_Y + self.offset - 0.03);
        }
        self.grip_spots()
            .into_iter()
            .find(|(n, _)| *n == name)
            .expect("a grip")
            .1
    }

    fn along(&self, at: (f64, f64)) -> f64 {
        if self.belted() { at.0 } else { at.1 }
    }

    fn grab_at(&self, at: (f64, f64)) -> Option<Hand> {
        for (name, (gx, gy)) in self.grip_spots() {
            if (at.0 - gx).powi(2) + (at.1 - gy).powi(2) <= (1.5 * GRIP_R).powi(2) {
                return Some(Hand::Grip { name, from: at });
            }
        }
        let body = Hand::Body {
            from: self.along(at) - self.offset,
        };
        if self.belted() {
            let s = self.side;
            let left = REST_X - s / 2.0 + self.offset;
            let hit = left <= at.0 && at.0 <= left + s && BELT_TOP <= at.1 && at.1 <= BELT_TOP + s;
            return hit.then_some(body);
        }
        let near = (at.0 - BODY_X).abs() <= 0.15 && (at.1 - BODY_Y - self.offset).abs() <= 0.15;
        (inside(&self.body_points(self.offset), at) || near).then_some(body)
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

    /// Draw the body at `x` (m from rest, along its coordinate), the wing at pitch `theta` (rad, nose up), the block
    /// `stuck`, the belt's marks at time `t`, the cylinder's wake `trail`; what the hand did (`show`).
    #[allow(clippy::too_many_arguments)]
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        height: f32,
        x: f64,
        theta: f64,
        stuck: bool,
        t: f64,
        trail: Option<&Trail>,
        paint: &SelfPaint,
    ) -> Vec<SelfDid> {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, NAME));
        let response = crate::rich::tip(response, TIP);
        let (s, cx, cy) = Self::mapping(rect);
        let from = move |q: Pos2| ((q.x as f64 - cx) / s, (cy - q.y as f64) / s);
        let p = self.params;
        self.offset = self.gain * x;
        if p.body == Body::Wing {
            self.offset = -self.offset; // h is down
            self.pitch = (theta * self.gain * p.semichord / SEMICHORD).clamp(-MAX_PITCH, MAX_PITCH);
        }
        let did = self.hand_did(ui, &response, &from);
        self.paint(ui, rect, stuck, t, trail, paint);
        did
    }

    fn hand_did(
        &mut self,
        ui: &egui::Ui,
        response: &egui::Response,
        from: &dyn Fn(Pos2) -> (f64, f64),
    ) -> Vec<SelfDid> {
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
                Hand::Grip { name, .. } => SelfDid::GripTaken(name),
                Hand::Body { .. } => SelfDid::Grabbed,
            });
        }
        if let (Some(hand), Some(q)) = (self.hand, response.interact_pointer_pos())
            && (response.dragged() || response.drag_started())
        {
            let at = from(q);
            did.push(match hand {
                Hand::Body { from } => {
                    let offset = (self.along(at) - from).clamp(-MAX_DRAG, MAX_DRAG);
                    let sign = if self.params.body == Body::Wing { -1.0 } else { 1.0 };
                    SelfDid::Pulled(sign * offset / self.gain)
                }
                Hand::Grip { name, from } => {
                    let (dx, dy) = (at.0 - from.0, at.1 - from.1);
                    SelfDid::GripMoved(
                        name,
                        match name {
                            "mass" => dx + dy,
                            "speed" => dx,
                            _ => dy,
                        },
                    )
                }
            });
        }
        if response.drag_stopped()
            && let Some(hand) = self.hand.take()
        {
            did.push(match hand {
                Hand::Grip { name, .. } => SelfDid::GripReleased(name),
                Hand::Body { .. } => SelfDid::LetGo,
            });
        }
        did
    }

    fn paint(&self, ui: &egui::Ui, rect: Rect, stuck: bool, t: f64, trail: Option<&Trail>, paint: &SelfPaint) {
        let (s, cx, cy) = Self::mapping(rect);
        let to = |(x, y): (f64, f64)| pos2((cx + s * x) as f32, (cy - s * y) as f32);
        let painter = ui.painter_at(rect);
        let line = |pts: &[(f64, f64)], stroke: Stroke| {
            painter.add(Shape::line(pts.iter().map(|p| to(*p)).collect(), stroke));
        };
        let px = |d: f64| (s * d) as f32;
        let p = &self.params;
        let structure = look::stroke(2.0, paint.structure);
        let font = FontId::proportional(crate::look::TEXT_PX);
        let text = |at: (f64, f64), align: Align2, t: &str, c: Color32| {
            crate::shown::record("label", t);
            painter.text(to(at), align, t, font.clone(), c);
        };
        let dashed = |a: (f64, f64), b: (f64, f64), stroke: Stroke| {
            painter.extend(Shape::dashed_line(&[to(a), to(b)], stroke, 5.0, 3.0));
        };
        let off = self.offset;
        // the belt's or the flow's arrows
        let n = self.arrow_length();
        let rows: Vec<(f64, f64)> = if self.belted() {
            vec![(1.0, BELT_ARROW_Y)]
        } else {
            FLOW_ROWS.iter().map(|y| (FLOW_LEFT, *y)).collect()
        };
        let arrow = look::stroke(2.0, paint.faint);
        for (x, y) in &rows {
            line(&[(*x, *y), (x + n, *y)], arrow);
            line(&[(x + n, *y), (x + n - 0.08, y + 0.05)], arrow);
            line(&[(x + n, *y), (x + n - 0.08, y - 0.05)], arrow);
        }
        if self.belted() {
            text(
                (1.0 + n + 0.1, BELT_ARROW_Y),
                Align2::LEFT_CENTER,
                &self.speed_label,
                paint.muted,
            );
            // the wall
            let (bottom, top) = (BELT_TOP - 0.02, BELT_TOP + 0.75);
            line(&[(0.0, bottom), (0.0, top)], look::stroke(4.0, paint.structure));
            for i in 0..8 {
                let yy = bottom + 0.05 + (top - bottom - 0.05) * i as f64 / 7.0;
                line(&[(0.0, yy), (-0.1, yy - 0.1)], structure);
            }
            // the belt and its rollers
            let r = BELT_THICK / 2.0;
            let mid = BELT_TOP - r;
            line(&[(BELT_LEFT, BELT_TOP), (BELT_RIGHT, BELT_TOP)], structure);
            line(&[(BELT_LEFT, mid - r), (BELT_RIGHT, mid - r)], structure);
            for x in [BELT_LEFT, BELT_RIGHT] {
                painter.circle(to((x, mid)), px(r), paint.background, structure);
            }
            // its marks, moving at a pace that grows with its speed
            let pace = 0.6 * p.speed / (p.speed + defaults(Body::Belt).speed);
            let shift = (pace * t).rem_euclid(MARK_GAP);
            let low = BELT_TOP - BELT_THICK;
            let marks = look::stroke(2.0, paint.grey);
            let mut x = BELT_LEFT + shift;
            while x < BELT_RIGHT {
                line(
                    &[(x, BELT_TOP - 0.025), ((x + 0.06).min(BELT_RIGHT), BELT_TOP - 0.025)],
                    marks,
                );
                x += MARK_GAP;
            }
            let mut x = BELT_RIGHT - shift;
            while x > BELT_LEFT {
                line(&[(x, low + 0.025), ((x - 0.06).max(BELT_LEFT), low + 0.025)], marks);
                x -= MARK_GAP;
            }
            // the block on its spring and damper
            let sd = self.side;
            let left = REST_X - sd / 2.0 + off;
            let mid = BELT_TOP + sd / 2.0;
            let rest_left = REST_X - sd / 2.0;
            dashed(
                (REST_X, BELT_TOP + sd + 0.04),
                (REST_X, BELT_TOP + sd + 0.12),
                look::stroke(1.0, paint.grey),
            );
            line(&spring(0.0, left, mid + 0.09), structure);
            for piece in damper(0.0, left, mid - 0.09, rest_left) {
                line(&piece, structure);
            }
            painter.rect(
                Rect::from_two_pos(to((left, BELT_TOP)), to((left + sd, BELT_TOP + sd))),
                0.0,
                paint.fill,
                look::stroke(1.5, paint.structure),
                egui::StrokeKind::Middle,
            );
            text(
                (left + sd / 2.0, mid),
                Align2::CENTER_CENTER,
                &self.mass_label,
                paint.on_fill,
            );
            let labels = format!("{}\n{}", self.k_label, self.c_label);
            text(
                (0.62 * left, BELT_TOP + sd + 0.16),
                Align2::RIGHT_CENTER,
                &labels,
                paint.muted,
            );
            if stuck {
                text(
                    (left + sd / 2.0, BELT_TOP + sd + 0.2),
                    Align2::CENTER_BOTTOM,
                    "stuck",
                    paint.muted,
                );
            }
        } else {
            text(
                (FLOW_LEFT, FLOW_ROWS[3] + 0.15),
                Align2::LEFT_CENTER,
                &self.speed_label,
                paint.muted,
            );
            // the ground
            let (x0, x1) = (BODY_X - 0.42, BODY_X + 0.42);
            line(&[(x0, GROUND), (x1, GROUND)], look::stroke(4.0, paint.structure));
            for i in 0..9 {
                let xx = x0 + 0.05 + (x1 - x0 - 0.05) * i as f64 / 8.0;
                line(&[(xx, GROUND), (xx - 0.1, GROUND - 0.1)], structure);
            }
            dashed(
                (BODY_X + 0.5, BODY_Y),
                (BODY_X + 0.62, BODY_Y),
                look::stroke(1.0, paint.grey),
            );
            let y = BODY_Y + off;
            // the cylinder's wake, carried downstream
            if p.body == Body::Viv
                && let Some(tr) = trail
            {
                let pace = WAKE_WAVE * p.shedding_hz().max(1e-3);
                let pts: Vec<(f64, f64)> = tr
                    .ages
                    .iter()
                    .zip(&tr.x)
                    .zip(&tr.q)
                    .map(|((a, d), q)| {
                        (
                            BODY_X + SECTION / 2.0 + pace * a,
                            BODY_Y + self.gain * d + WAKE_SWAY * q,
                        )
                    })
                    .filter(|(wx, _)| *wx <= VIEW.0 + VIEW.2)
                    .collect();
                line(&pts, look::stroke(2.0, paint.faint));
            }
            let bottom = if p.body == Body::Wing { y } else { y - SECTION / 2.0 };
            line(&swap(spring(GROUND, bottom, BODY_X - SPREAD)), structure);
            let rest_bottom = if p.body == Body::Wing {
                BODY_Y
            } else {
                BODY_Y - SECTION / 2.0
            };
            for piece in damper(GROUND, bottom, BODY_X + SPREAD, rest_bottom - GROUND) {
                line(&swap(piece), structure);
            }
            let shape: Vec<Pos2> = self.body_points(off).into_iter().map(to).collect();
            if p.body == Body::Wing {
                // not convex: a fan from the elastic axis, inside the section
                let mut mesh = egui::Mesh::default();
                let centre = to((BODY_X, y));
                mesh.colored_vertex(centre, paint.fill);
                for q in &shape {
                    mesh.colored_vertex(*q, paint.fill);
                }
                let k = shape.len() as u32;
                for i in 0..k {
                    mesh.add_triangle(0, 1 + i, 1 + (i + 1) % k);
                }
                painter.add(Shape::mesh(mesh));
                let mut closed = shape.clone();
                closed.push(shape[0]);
                painter.add(Shape::line(closed, look::stroke(1.5, paint.structure)));
            } else {
                painter.add(Shape::convex_polygon(
                    shape,
                    paint.fill,
                    look::stroke(1.5, paint.structure),
                ));
            }
            if p.body != Body::Wing {
                text((BODY_X, y), Align2::CENTER_CENTER, &self.mass_label, paint.on_fill);
            }
            let labels = format!("{}\n{}", self.k_label, self.c_label);
            text(
                (BODY_X - SPREAD - 0.1, 0.5 * (GROUND + bottom)),
                Align2::RIGHT_CENTER,
                &labels,
                paint.muted,
            );
            if p.body == Body::Wing {
                painter.circle(
                    to((BODY_X, y)),
                    px(0.035),
                    paint.background,
                    look::stroke(1.0, paint.structure),
                );
                let gx = p.x_cg * SEMICHORD;
                let c = (BODY_X + gx * self.pitch.cos(), y - gx * self.pitch.sin());
                painter.circle_stroke(to(c), px(0.045), look::stroke(2.0, paint.strong));
            }
        }
        for (_, spot) in self.grip_spots() {
            painter.circle(to(spot), px(GRIP_R), paint.background, look::stroke(2.0, paint.strong));
        }
        line(&[(0.0, SCALE_Y), (SWING, SCALE_Y)], look::stroke(2.0, paint.grey));
        let scale = format!("= {}", length(SWING / self.gain));
        text((SWING + 0.05, SCALE_Y), Align2::LEFT_CENTER, &scale, paint.muted);
    }
}

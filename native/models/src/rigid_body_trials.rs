//! 3D rigid body's state and the page's constants: `view_models/rigid_body.py`'s `RigidTrial` and its settings,
//! which this mirrors. The body (a shape, its size and mass, a point mass and where it sits), how it is let go (spun
//! about a principal axis, nudged, posed by Euler's angles), the kick the Kick button gives, the view's options and
//! the tabs' settings; and how the Kick button, a drag on the body and the grips act.

use crate::grips::Grip;
use crate::rigid_body::{Body, Shape, Torque};
use crate::rotation::{V3, cross, norm};

pub const TAB_AXES: usize = 0;
pub const TAB_COMPONENTS: usize = 1;
pub const TAB_ENERGY: usize = 2;
pub const TAB_ORIENTATION: usize = 3;
pub const PATHS: [&str; 4] = ["In space", "On the body", "Both", "None"]; // where the view traces ω's direction
pub const PATH_SPACE: usize = 0;
pub const PATH_BODY: usize = 1;
pub const PATH_BOTH: usize = 2;
pub const PATH_NONE: usize = 3;
pub const SPIN_AXES: [&str; 3] = [
    "Principal axis 1 (least I)",
    "Principal axis 2 (middle I)",
    "Principal axis 3 (greatest I)",
];
pub const KICKS: [&str; 6] = [
    "About space's X",
    "About space's Y",
    "About space's Z",
    "About the body's x",
    "About the body's y",
    "About the body's z",
];
pub const DRIFT_STEPS: [(&str, usize); 2] = [("1/20 of a turn", 20), ("1/50 of a turn", 50)];
pub const DRIFT_SPANS: [f64; 3] = [5.0, 10.0, 20.0]; // s
pub const SNAP_DEGREES: f64 = 4.0; // a frame turned this near the principal axes clicks onto them
pub const KICK_GAIN: f64 = 2.0; // 1/s: a drag on the body kicks it with this times its mass times r × the drag
pub const SIDE_RANGE: (f64, f64) = (0.01, 1.0); // m, the boxes' range
pub const OFFSET_RANGE: f64 = 0.5; // m: the point mass stays within this of the shape's center

/// Whose axes the components are in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axes {
    Space,
    Body,
    Principal,
}

pub const FRAMES: [Axes; 3] = [Axes::Space, Axes::Body, Axes::Principal];

impl Axes {
    pub fn name(self) -> &'static str {
        match self {
            Axes::Space => "Space (fixed)",
            Axes::Body => "Body (its own x, y, z)",
            Axes::Principal => "Principal axes (1, 2, 3)",
        }
    }

    /// The enum's own name, as `core/plain.py` writes it.
    pub fn key(self) -> &'static str {
        match self {
            Axes::Space => "SPACE",
            Axes::Body => "BODY",
            Axes::Principal => "PRINCIPAL",
        }
    }

    pub fn from_key(key: &str) -> Self {
        match key {
            "SPACE" => Axes::Space,
            "BODY" => Axes::Body,
            _ => Axes::Principal,
        }
    }

    pub fn axis_names(self) -> [&'static str; 3] {
        match self {
            Axes::Space => ["X", "Y", "Z"],
            Axes::Body => ["x", "y", "z"],
            Axes::Principal => ["1", "2", "3"],
        }
    }

    pub fn where_(self) -> &'static str {
        match self {
            Axes::Space => "in fixed axes (X, Y, Z)",
            Axes::Body => "in the body's own axes (x, y, z: the shape's)",
            Axes::Principal => "in the body's principal axes (1, 2, 3)",
        }
    }
}

impl Shape {
    /// The enum's own name, as `core/plain.py` writes it.
    pub fn key(self) -> &'static str {
        match self {
            Shape::Cuboid => "CUBOID",
            Shape::Cylinder => "CYLINDER",
            Shape::Sphere => "SPHERE",
        }
    }

    pub fn from_key(key: &str) -> Self {
        match key {
            "CYLINDER" => Shape::Cylinder,
            "SPHERE" => Shape::Sphere,
            _ => Shape::Cuboid,
        }
    }
}

/// The page's state: its trials, `practice_state()` and `load_setup` all use one.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct RigidTrial {
    pub name: String,
    pub note: String,
    pub shape: Shape,
    pub mass: f64,
    pub a: f64, // m
    pub b: f64,
    pub c: f64,
    pub point: f64,   // kg
    pub point_x: f64, // m from the shape's center, in its axes
    pub point_y: f64,
    pub point_z: f64,
    pub spin_axis: usize, // principal axis, 0 to 2
    pub rate: f64,        // rad/s
    pub nudge: f64,       // degrees off the axis
    pub pose_phi: f64,    // the start's Euler angles, z-x-z, degrees
    pub pose_theta: f64,
    pub pose_psi: f64,
    pub kick_axis: usize, // `KICKS`
    pub kick_size: f64,   // N·m·s
    pub kicked: bool,     // a trial kicks it as it lets it go
    pub tab: usize,
    pub show: usize, // the Components tab's `SHOWS`
    pub frame: Axes,
    pub vectors: bool,
    pub principal: bool, // draw the principal axes
    pub path: usize,
    pub drift_step: usize,
    pub drift_span: usize,
    pub speed: f64, // a trial's playback speed (not a control the state keeps)
}

impl Default for RigidTrial {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            shape: Shape::Cuboid,
            mass: 1.0,
            a: 0.30,
            b: 0.20,
            c: 0.10,
            point: 0.0,
            point_x: 0.0,
            point_y: 0.0,
            point_z: 0.0,
            spin_axis: 1,
            rate: 6.0,
            nudge: 1.0,
            pose_phi: 0.0,
            pose_theta: 0.0,
            pose_psi: 0.0,
            kick_axis: 2,
            kick_size: 0.01,
            kicked: false,
            tab: TAB_COMPONENTS,
            show: 0,
            frame: Axes::Principal,
            vectors: true,
            principal: false,
            path: PATH_SPACE,
            drift_step: 0,
            drift_span: 1,
            speed: 1.0,
        }
    }
}

pub fn body_of(t: &RigidTrial) -> Body {
    Body {
        shape: t.shape,
        mass: t.mass,
        a: t.a,
        b: t.b,
        c: t.c,
        point: t.point,
        offset: [t.point_x, t.point_y, t.point_z],
    }
}

pub fn pose(t: &RigidTrial) -> [f64; 3] {
    [t.pose_phi, t.pose_theta, t.pose_psi]
}

/// The Kick button's impulse (N·m·s) and the axes it's held in: `size` about axis `axis` of `KICKS`.
pub fn kick_impulse(axis: usize, size: f64) -> (V3, Torque) {
    let mut j = [0.0; 3];
    j[axis % 3] = size;
    (j, if axis < 3 { Torque::Space } else { Torque::Body })
}

/// A drag on the body as a kick (N·m·s, in space): KICK_GAIN × mass × at × drag.
pub fn drag_kick(mass: f64, at: &V3, drag: &V3) -> V3 {
    cross(at, drag).map(|v| KICK_GAIN * mass * v)
}

/// The body's grips: the shape's mass and the point mass.
pub fn grip(name: &str) -> Grip {
    match name {
        "mass" => Grip::new("mass", 0.1, 50.0, 0.1, 0.0),
        _ => Grip::new("point", 0.01, 10.0, 0.1, 0.0),
    }
}

/// A side (m) after its face is dragged `out` m outward: the body stays centered, so the side grows by twice it.
pub fn side_dragged(start: f64, out: f64) -> f64 {
    (start + 2.0 * out).clamp(SIDE_RANGE.0, SIDE_RANGE.1)
}

/// The point mass's place (m, the body's axes) after it is dragged `moved`, kept within OFFSET_RANGE.
pub fn offset_dragged(start: &V3, moved: &V3) -> V3 {
    let p: V3 = std::array::from_fn(|i| start[i] + moved[i]);
    let reach = norm(&p);
    if reach <= OFFSET_RANGE {
        p
    } else {
        p.map(|v| v * OFFSET_RANGE / reach)
    }
}

crate::plain_by_name!(crate::rigid_body::Shape, |n: &str| Some(
    crate::rigid_body::Shape::from_key(n)
));
crate::plain_by_name!(Axes, |n: &str| Some(Axes::from_key(n)));

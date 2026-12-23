//! A live free-body diagram: the forces on a body, as arrows to draw, worked out each frame.
//! `view_models/free_body.py`, which this mirrors (its docstring has the rules), for one mass along a line: each
//! force an `Arrow` (its name, its label with its size, its value in newtons, + along the body's positive way, its
//! color a theme role's name), and the net force, the mass times its acceleration. A force of zero is still listed,
//! so the arrows keep their places. `ArrowScale` sizes the arrows to the largest force of the last `SHRINK_AFTER`
//! seconds. A body in the plane carries its forces where they act and their ways (`force`), drawn on its `Outline`
//! (Rotor stability's disk cut free). A turning body's diagram is the same in moments about its pivot (N·m, its net
//! Jθ̈), each an arc about `at` from `direction`, at `radius`, on a scale of its own (`turn`, radians of arc a
//! newton-meter): a pendulum's forces are its `arrows`, and its moments its `aside` list, their own net last.

use std::collections::VecDeque;

use crate::text::fmt;

pub const SHRINK_AFTER: f64 = 2.0; // s a force stays in the scale after it passed
pub const ROOM: f64 = 0.8; // the largest force fills this much of the arrows' room

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Arrow {
    pub name: String,   // what pushes: "spring", "damper", "friction", "arm", "drive", "hand", "net"
    pub label: String,  // its symbol and size, plain text
    pub value: f64,     // N, + along the body's positive way
    pub role: String,   // its color, a theme role's name
    pub symbol: String, // its symbol alone, short enough to write on the body
    pub unit: String,
    pub at: Option<(f64, f64)>,        // in the plane: where it acts (the diagram's units)
    pub direction: Option<(f64, f64)>, // in the plane: its way, a unit vector; a moment's arc's start
    pub radius: f64,                   // a moment's arc's
}

/// A body drawn as it is, in the diagram's units (about 1.2 across, centered on 0) (`Outline`).
#[derive(Clone, Debug, PartialEq)]
pub struct Outline {
    pub lines: Vec<[f64; 4]>,   // strings and stubs of rods (x₀, y₀, x₁, y₁)
    pub bars: Vec<[f64; 4]>,    // a rigid rod, thick
    pub circles: Vec<[f64; 3]>, // bobs and disks (x, y, r)
    pub boxes: Vec<[f64; 4]>,   // blocks (x₀, y₀, x₁, y₁)
    pub pins: Vec<(f64, f64)>,  // pivots
    pub role: String,           // the body's color, a theme role's name
    pub room: f64,              // its forces' arrows' room, over a body's 1.2 across
}

impl Default for Outline {
    fn default() -> Self {
        Self {
            lines: Vec::new(),
            bars: Vec::new(),
            circles: Vec::new(),
            boxes: Vec::new(),
            pins: Vec::new(),
            role: "mass.0".into(),
            room: 1.0,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FreeBody {
    pub arrows: Vec<Arrow>,
    pub net: Arrow,               // the sum of the forces: the mass times its acceleration
    pub scale: f64,               // display units a newton
    pub aside: Vec<Arrow>,        // rows under the net, not in its sum (a pendulum's moments, a wire's pull)
    pub aside_scale: f64,         // their display units a newton
    pub outline: Option<Outline>, // in the plane: the body drawn as it is, its arrows where they act
    pub turn: f64,                // in the plane: a moment's arc, radians a newton-meter
}

impl FreeBody {
    pub fn length(&self, arrow: &Arrow) -> f64 {
        arrow.value * self.scale
    }
}

/// Newtons to display units: the largest force of the last `SHRINK_AFTER` s fills the room.
#[derive(Clone, Debug, Default)]
pub struct ArrowScale {
    pub room: f64,                // display units the largest arrow may take
    pub largest: f64,             // N the scale fits now
    recent: VecDeque<(f64, f64)>, // (t, the largest force then), its peaks decreasing
}

impl ArrowScale {
    pub fn new(room: f64) -> Self {
        Self {
            room,
            ..Default::default()
        }
    }

    /// The scale (display units a newton) at time t, the largest force now `forces` (N).
    pub fn update(&mut self, t: f64, forces: f64) -> f64 {
        let forces = forces.abs();
        let recent = &mut self.recent;
        if recent.back().is_some_and(|(s, _)| t < *s) {
            recent.clear(); // back in time (scrubbed): start again from here
        }
        while recent.back().is_some_and(|(_, f)| *f <= forces) {
            recent.pop_back(); // outdone: it can never be the largest again
        }
        recent.push_back((t, forces));
        while recent.front().is_some_and(|(s, _)| *s < t - SHRINK_AFTER) {
            recent.pop_front();
        }
        self.largest = recent.front().expect("just pushed").1;
        if self.largest > 0.0 {
            ROOM * self.room / self.largest
        } else {
            0.0
        }
    }

    pub fn reset(&mut self) {
        self.largest = 0.0;
        self.recent.clear();
    }
}

pub fn arrow(name: &str, symbol: &str, value: f64, role: &str, short: Option<&str>) -> Arrow {
    Arrow {
        symbol: short.unwrap_or(symbol).into(),
        ..arrow_in(name, symbol, value, role, "N")
    }
}

/// A row in `unit` ("N·m" for a moment): its label its symbol and size.
pub fn arrow_in(name: &str, symbol: &str, value: f64, role: &str, unit: &str) -> Arrow {
    Arrow {
        name: name.into(),
        label: format!("{symbol} = {}", fmt(value.abs(), unit)),
        value,
        role: role.into(),
        symbol: symbol.into(),
        unit: unit.into(),
        ..Arrow::default()
    }
}

/// A moment in the plane (N·m, + counterclockwise on the page) about `at`, its arc from angle `start` (rad).
pub fn moment(name: &str, symbol: &str, value: f64, role: &str, at: (f64, f64), start: f64, radius: f64) -> Arrow {
    Arrow {
        at: Some(at),
        direction: Some((start.cos(), start.sin())),
        radius,
        ..arrow_in(name, symbol, value, role, "N·m")
    }
}

pub const TURN: f64 = 1.5 * std::f64::consts::PI; // the largest moment's arc (rad)

/// Radians of arc a newton-meter: the largest moment of the last few seconds sweeps `TURN`.
pub fn turn_scale(scale: Option<(&mut ArrowScale, f64)>, largest: f64) -> f64 {
    match scale {
        None if largest > 0.0 => TURN / largest,
        None => 0.0,
        Some((scale, t)) => {
            let s = scale.update(t, largest);
            if s != 0.0 { s * TURN / (ROOM * scale.room) } else { 0.0 }
        }
    }
}

/// A force in the plane, (x, y) in newtons, acting at `at`: its size and its way (`force`).
pub fn force(name: &str, symbol: &str, vector: (f64, f64), at: (f64, f64), role: &str) -> Arrow {
    let size = vector.0.hypot(vector.1);
    let way = if size > 0.0 {
        (vector.0 / size, vector.1 / size)
    } else {
        (0.0, 0.0)
    };
    Arrow {
        name: name.into(),
        label: format!("{symbol} = {}", fmt(size, "N")),
        value: size,
        role: role.into(),
        symbol: symbol.into(),
        unit: "N".into(),
        at: Some(at),
        direction: Some(way),
        radius: 0.0,
    }
}

/// What acts on one mass besides its spring and damper (`one_mass`'s keywords).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Also {
    pub drive: f64,
    pub friction: Option<f64>, // as the simulator found it (None: no friction)
    pub hand: Option<f64>,     // holding it (None: let go)
    pub arm: Option<f64>,      // a Zener arm's pull (None: none)
    pub ground: f64,
}

/// The forces on one mass at displacement x and velocity v: the spring's −k(x − x_g), the damper's −cv, the
/// drive's, friction's, a Zener arm's and a hand's holding it; scaled by `scale` at time `t` if given.
pub fn one_mass(
    stiffness: f64,
    damping: f64,
    x: f64,
    v: f64,
    also: Also,
    scale: Option<(&mut ArrowScale, f64)>,
) -> FreeBody {
    let mut arrows = vec![arrow(
        "spring",
        "kx",
        -stiffness * (x - also.ground),
        "energy.potential",
        None,
    )];
    if damping > 0.0 || (also.friction.is_none() && also.arm.is_none()) {
        arrows.push(arrow("damper", "cẋ", -damping * v, "energy.dissipated", None)); // a friction or Zener mass has none
    }
    if let Some(f) = also.friction {
        arrows.push(arrow("friction", "friction", f, "energy.friction", None));
    }
    if let Some(a) = also.arm {
        arrows.push(arrow("arm", "k₁(x − y)", a, "energy.added", Some("arm")));
    }
    arrows.push(arrow("drive", "f", also.drive, "force", None));
    if let Some(h) = also.hand {
        arrows.push(arrow("hand", "hand", h, "muted", None));
    }
    let total = fsum(arrows.iter().map(|a| a.value));
    let net = arrow("net", "mẍ", total, "strong", None);
    let largest = arrows.iter().chain([&net]).map(|a| a.value.abs()).fold(0.0, f64::max); // the net can outgrow all
    let s = match scale {
        Some((scale, t)) => scale.update(t, largest),
        None if largest > 0.0 => 1.0 / largest,
        None => 0.0,
    };
    FreeBody {
        arrows,
        net,
        scale: s,
        ..FreeBody::default()
    }
}

/// An exactly rounded sum (Python's `math.fsum`), by Shewchuk's partials.
pub fn fsum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    for mut x in values {
        let mut kept = 0;
        for i in 0..partials.len() {
            let mut y = partials[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[kept] = lo;
                kept += 1;
            }
            x = hi;
        }
        partials.truncate(kept);
        partials.push(x);
    }
    partials.iter().rev().fold(0.0, |acc, p| acc + p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_forces_add_up_to_the_net_and_the_scale_shrinks_after_a_while() {
        let fb = one_mass(
            400.0,
            2.0,
            0.01,
            -0.3,
            Also {
                drive: 1.5,
                ..Default::default()
            },
            None,
        );
        assert!((fb.net.value - (-4.0 + 0.6 + 1.5)).abs() < 1e-12);
        let mut s = ArrowScale::new(1.0);
        let big = s.update(0.0, 10.0);
        assert_eq!(s.update(1.0, 2.0), big); // held while the big one is recent
        assert!(s.update(2.5, 2.0) > big); // and then it's gone
    }
}

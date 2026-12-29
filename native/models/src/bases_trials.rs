//! Coordinates & bases' state, `view_models/bases.py`'s `BasesTrial`: Defaults, the trials and the problems share
//! it. It holds the two masses, the basis's two arrows v₁, v₂ (x = Vq), whether the masses run on a rail along v₁
//! (the page calls it *one arrow*), what's shown, and how a trial plucks them. Beside it, what the page asks of it
//! as it runs: the readout under the plane, the grips, and an arrow's drag with its snap. The trials themselves,
//! their notes and predictions are the export's (`native/data/bases_page.json`); the page keeps a trial's
//! prediction beside its state.

use crate::bases::{M2, TwoMass, angle};
use crate::grips::Grip;
use crate::text::number as sig;

pub const TAB_MATRICES: usize = 0;
pub const TAB_COUPLING: usize = 1;
pub const TAB_RAIL: usize = 2;
pub const TAB_ENERGY: usize = 3;
pub const TAB_THEORY: usize = 4;
pub const MM: f64 = 1e3; // the plane is drawn in mm
pub const ARROW: f64 = 0.04; // m: an arrow of length 1 is drawn this long
pub const LENGTHS: (f64, f64) = (0.25, 2.0); // an arrow's shortest and longest, dragged
pub const SNAP: f64 = 3.0; // ° from a mode or an axis, an arrow dragged snaps onto it
pub const REACH: f64 = 0.06; // m: the plane's half-width
pub const PLUCK: f64 = 0.05; // m: the farthest a pluck pulls either mass
pub const GRID: f64 = 0.02; // m: the coordinates' grid lines are this far apart in q
pub const COUPLED: f64 = 1e-3; // an off-diagonal under this of its diagonal's geometric mean is zero

/// The page's state (see the module): the masses, springs and dampers, the arrows (dimensionless), one arrow or
/// two, the mode lines, the mass-weighted plane, Rayleigh's quotient on the One arrow tab, where a trial plucks
/// from (m; (0, 0) at rest) and the tab.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct BasesTrial {
    pub name: String,
    pub note: String,
    pub m1: f64,
    pub m2: f64,
    pub k1: f64,
    pub k2: f64,
    pub k3: f64,
    pub c: f64,
    pub v1: [f64; 2],
    pub v2: [f64; 2],
    pub rail: bool,
    pub modes: bool,
    pub weighted: bool,
    pub theory: bool,
    pub pluck: [f64; 2],
    pub tab: usize,
}

impl Default for BasesTrial {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            m1: 1.0,
            m2: 1.0,
            k1: 400.0,
            k2: 100.0,
            k3: 400.0,
            c: 0.0,
            v1: [1.0, 0.0],
            v2: [0.0, 1.0],
            rail: false,
            modes: false,
            weighted: false,
            theory: false,
            pluck: [0.0, 0.0],
            tab: TAB_MATRICES,
        }
    }
}

impl BasesTrial {
    pub fn system(&self) -> TwoMass {
        TwoMass {
            m1: self.m1,
            m2: self.m2,
            k1: self.k1,
            k2: self.k2,
            k3: self.k3,
            c: self.c,
        }
    }

    /// V, the arrows as its columns.
    pub fn basis(&self) -> M2 {
        [[self.v1[0], self.v2[0]], [self.v1[1], self.v2[1]]]
    }

    /// The state with the system's numbers from `s`.
    pub fn with_system(&self, s: &TwoMass) -> Self {
        Self {
            m1: s.m1,
            m2: s.m2,
            k1: s.k1,
            k2: s.k2,
            k3: s.k3,
            c: s.c,
            ..self.clone()
        }
    }
}

/// What a rail's measured frequency belongs to: the masses and springs (the damping hardly moves it).
pub fn key(s: &TwoMass) -> [u64; 5] {
    [s.m1, s.m2, s.k1, s.k2, s.k3].map(f64::to_bits)
}

pub fn det(v: &M2) -> f64 {
    v[0][0] * v[1][1] - v[0][1] * v[1][0]
}

/// The two arrows (nearly) along one line: no basis.
pub fn singular(v: &M2) -> bool {
    let (a, b) = ([v[0][0], v[1][0]], [v[0][1], v[1][1]]);
    det(v).abs() < 1e-3 * a[0].hypot(a[1]) * b[0].hypot(b[1])
}

/// q = V⁻¹x.
pub fn solve(v: &M2, x: &[f64; 2]) -> [f64; 2] {
    let d = det(v);
    [
        (v[1][1] * x[0] - v[0][1] * x[1]) / d,
        (v[0][0] * x[1] - v[1][0] * x[0]) / d,
    ]
}

/// The sentence under the plane: x (m) held, waiting for a pluck, one arrow's frequency (`rail` the arrow, `hz`
/// measured or None while it times the swing), or x in the arrows' coordinates, q = V⁻¹x (in mm).
pub fn readout(x: &[f64; 2], v: &M2, held: bool, plucked: bool, rail: Option<&[f64; 2]>, hz: Option<f64>) -> String {
    let at = format!("({}, {}) mm", sig(x[0] * MM, 3), sig(x[1] * MM, 3));
    if held {
        return format!("Held at x = {at}: let go to pluck them.");
    }
    if !plucked {
        return "Pluck them: drag the point on the plane, or a mass, and let go.".into();
    }
    if let Some(r) = rail {
        let at = format!("One arrow at {}°", sig(angle(r), 3));
        return match hz {
            Some(f) if f != 0.0 => format!("{at}: {} Hz, measured.", sig(f, 4)),
            _ => format!("{at}: timing its swing…"),
        };
    }
    if singular(v) {
        return format!("x = {at}: the arrows make no basis.");
    }
    let q = solve(v, x);
    format!(
        "x = {at} = {} v₁ + {} v₂ (q in mm).",
        sig(q[0] * MM, 3),
        sig(q[1] * MM, 3)
    )
}

/// How the drawn chain's grips set m₁, m₂, k₁, k₂, k₃ and the dampers' c (`GRIPS`).
pub fn grips() -> [Grip; 6] {
    [
        Grip::new("m1", 0.05, 100.0, 0.4, 0.0),
        Grip::new("m2", 0.05, 100.0, 0.4, 0.0),
        Grip::new("k1", 1.0, 1e5, 0.3, 0.0),
        Grip::new("k2", 1.0, 1e5, 0.3, 0.0),
        Grip::new("k3", 1.0, 1e5, 0.3, 0.0),
        Grip::new("c", 0.2, 100.0, 0.2, 0.3), // the three dampers' one c; zero below 0.3 N·s/m
    ]
}

/// A grip by name.
pub fn grip(name: &str) -> Grip {
    grips()
        .into_iter()
        .find(|g| g.name == name)
        .unwrap_or_else(|| panic!("no grip {name}"))
}

/// The directions a dragged arrow snaps onto: the modes, then the axes.
pub fn snap_targets(s: &TwoMass) -> [[f64; 2]; 4] {
    let (_, p) = s.modes();
    [[p[0][0], p[1][0]], [p[0][1], p[1][1]], [1.0, 0.0], [0.0, 1.0]]
}

/// The arrow a drag to `tip` (m, in the plane) makes, its length within `LENGTHS`, and onto which of `targets`
/// (directions) it snapped, within `SNAP`° (keeping the side the hand is on), or None.
pub fn arrow_dragged(tip: [f64; 2], targets: &[[f64; 2]]) -> ([f64; 2], Option<usize>) {
    let mut v = [tip[0] / ARROW, tip[1] / ARROW];
    let mut n = v[0].hypot(v[1]);
    if n < 1e-9 {
        (v, n) = ([1.0, 0.0], 1.0);
    }
    let length = n.clamp(LENGTHS.0, LENGTHS.1);
    let mut u = [v[0] / n, v[1] / n];
    let mut snapped = None;
    for (i, d) in targets.iter().enumerate() {
        let off = ((angle(&u) - angle(d) + 90.0).rem_euclid(180.0) - 90.0).abs();
        if off < SNAP {
            let dn = d[0].hypot(d[1]);
            let d = [d[0] / dn, d[1] / dn];
            u = if d[0] * u[0] + d[1] * u[1] >= 0.0 {
                d
            } else {
                [-d[0], -d[1]]
            };
            snapped = Some(i);
            break;
        }
    }
    ([u[0] * length, u[1] * length], snapped)
}

/// What the plane multiplies x₁ and x₂ by: 1 and 1, or mass-weighted, √(mᵢ/m̄) with m̄ = √(m₁m₂).
pub fn weights(s: &TwoMass, weighted: bool) -> [f64; 2] {
    if !weighted {
        return [1.0, 1.0];
    }
    let bar = (s.m1 * s.m2).sqrt();
    [(s.m1 / bar).sqrt(), (s.m2 / bar).sqrt()]
}

pub fn axis_labels(weighted: bool) -> [&'static str; 2] {
    if weighted {
        ["√(m₁/m̄) x₁", "√(m₂/m̄) x₂"]
    } else {
        ["x₁", "x₂"]
    }
}

/// A place on the plane (m, as drawn) back in x (m).
pub fn unweighted(w: &[f64; 2], at: [f64; 2]) -> [f64; 2] {
    [at[0] / w[0], at[1] / w[1]]
}

/// The angle between the two modes as drawn (°, 0–90): 90 on the weighted plane, whatever the masses.
pub fn mode_angle(s: &TwoMass, weighted: bool) -> f64 {
    let (_, p) = s.modes();
    let w = weights(s, weighted);
    let a = [w[0] * p[0][0], w[1] * p[1][0]];
    let b = [w[0] * p[0][1], w[1] * p[1][1]];
    let c = (a[0] * b[0] + a[1] * b[1]).abs() / (a[0].hypot(a[1]) * b[0].hypot(b[1]));
    c.min(1.0).acos().to_degrees()
}

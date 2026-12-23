//! A plane frame or truss built element by element: the Frame builder's model (`core/frame.py`).
//!
//! Each node has three DOFs, (u, v, θ), numbered 3i, 3i + 1, 3i + 2. The elements: a bar (axial only), a beam
//! (Euler–Bernoulli's Hermite cubics, or Timoshenko's by Friedman and Kosmatka's interpolation, φ = 12EI/κGAL²), a
//! spring or damper along a line (between nodes, or to an anchor), a torsion spring or damper on a node's turn, a
//! point mass. Every element's local matrices act on d = T q_e (`Local`); its share of the global ones is Tᵀk'T
//! (`assemble`). Supports fix DOFs, and a DOF no element touches is unused: both are struck out. Free DOFs without
//! mass are condensed out exactly (Guyan) before K φ = ω² M φ (`modes`); a mechanism shows as a mode at 0 Hz, counted
//! from K's null space with K scaled to a unit diagonal (`mechanisms`).

use vib_kernels::linalg::{Mat, solve};

use crate::Result;
use crate::continuum::{generalized_eigen, symmetric_eigen, transposed};
use crate::modal::fix_signs;
use crate::substructure::cond;

pub const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
pub const DOF_NAMES: [&str; 3] = ["u", "v", "θ"];
pub const MAX_NODES: usize = 40;
pub const RIGID: f64 = 1e-10; // K scaled to a unit diagonal: an eigenvalue below this is a mechanism
pub const LOOSE: &str = "A massless node can move with nothing to stop it: add a mass, an element or a support.";

/// Which of (u, v, θ) a node's support fixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Support {
    Free,
    Pinned,
    RollerX,
    RollerY,
    Clamped,
    GuidedX,
    GuidedY,
    NoTurn,
}

pub const SUPPORTS: [Support; 8] = [
    Support::Free,
    Support::Pinned,
    Support::RollerX,
    Support::RollerY,
    Support::Clamped,
    Support::GuidedX,
    Support::GuidedY,
    Support::NoTurn,
];

impl Support {
    pub fn name(self) -> &'static str {
        match self {
            Support::Free => "Free",
            Support::Pinned => "Pinned",
            Support::RollerX => "Roller, slides along x",
            Support::RollerY => "Roller, slides along y",
            Support::Clamped => "Clamped",
            Support::GuidedX => "Guided, slides along x",
            Support::GuidedY => "Guided, slides along y",
            Support::NoTurn => "Held from turning",
        }
    }

    /// Its Python enum member's name (`core/plain.py`).
    pub fn key(self) -> &'static str {
        match self {
            Support::Free => "FREE",
            Support::Pinned => "PINNED",
            Support::RollerX => "ROLLER_X",
            Support::RollerY => "ROLLER_Y",
            Support::Clamped => "CLAMPED",
            Support::GuidedX => "GUIDED_X",
            Support::GuidedY => "GUIDED_Y",
            Support::NoTurn => "NO_TURN",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        SUPPORTS.into_iter().find(|s| s.key() == key)
    }

    pub fn fixed(self) -> [bool; 3] {
        match self {
            Support::Free => [false, false, false],
            Support::Pinned => [true, true, false],
            Support::RollerX => [false, true, false],
            Support::RollerY => [true, false, false],
            Support::Clamped => [true, true, true],
            Support::GuidedX => [false, true, true],
            Support::GuidedY => [true, false, true],
            Support::NoTurn => [false, false, true],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Bar,
    Beam,
    Spring,
    Damper,
    TorsionSpring,
    TorsionDamper,
    Mass,
}

pub const KINDS: [Kind; 7] = [
    Kind::Bar,
    Kind::Beam,
    Kind::Spring,
    Kind::Damper,
    Kind::TorsionSpring,
    Kind::TorsionDamper,
    Kind::Mass,
];

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Bar => "Bar",
            Kind::Beam => "Beam",
            Kind::Spring => "Spring",
            Kind::Damper => "Damper",
            Kind::TorsionSpring => "Torsion spring",
            Kind::TorsionDamper => "Torsion damper",
            Kind::Mass => "Point mass",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Kind::Bar => "BAR",
            Kind::Beam => "BEAM",
            Kind::Spring => "SPRING",
            Kind::Damper => "DAMPER",
            Kind::TorsionSpring => "TORSION_SPRING",
            Kind::TorsionDamper => "TORSION_DAMPER",
            Kind::Mass => "MASS",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        KINDS.into_iter().find(|k| k.key() == key)
    }

    pub fn member(self) -> bool {
        matches!(self, Kind::Bar | Kind::Beam)
    }

    /// A spring or damper along a line (between nodes, or to an anchor).
    pub fn link(self) -> bool {
        matches!(self, Kind::Spring | Kind::Damper)
    }

    pub fn torsion(self) -> bool {
        matches!(self, Kind::TorsionSpring | Kind::TorsionDamper)
    }

    pub fn damper(self) -> bool {
        matches!(self, Kind::Damper | Kind::TorsionDamper)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Theory {
    Euler,
    Timoshenko,
}

pub const THEORIES: [Theory; 2] = [Theory::Euler, Theory::Timoshenko];

impl Theory {
    pub fn name(self) -> &'static str {
        match self {
            Theory::Euler => "Euler–Bernoulli",
            Theory::Timoshenko => "Timoshenko (shear, rotary inertia)",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Theory::Euler => "EULER",
            Theory::Timoshenko => "TIMOSHENKO",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    pub name: &'static str,
    pub e: f64,   // Pa
    pub nu: f64,  // Poisson's ratio
    pub rho: f64, // kg/m³
}

impl Material {
    pub fn g(&self) -> f64 {
        self.e / (2.0 * (1.0 + self.nu))
    }
}

pub const STEEL: Material = Material {
    name: "Steel",
    e: 210e9,
    nu: 0.3,
    rho: 7850.0,
};
pub const ALUMINIUM: Material = Material {
    name: "Aluminum",
    e: 70e9,
    nu: 0.33,
    rho: 2700.0,
};
pub const TITANIUM: Material = Material {
    name: "Titanium",
    e: 114e9,
    nu: 0.34,
    rho: 4430.0,
};
pub const MATERIALS: [Material; 3] = [STEEL, ALUMINIUM, TITANIUM];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    Rectangle,
    Tube, // solid when the wall is half the diameter (or more)
}

pub const SHAPES: [Shape; 2] = [Shape::Rectangle, Shape::Tube];

impl Shape {
    pub fn name(self) -> &'static str {
        match self {
            Shape::Rectangle => "Rectangle",
            Shape::Tube => "Round tube",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Shape::Rectangle => "RECTANGLE",
            Shape::Tube => "TUBE",
        }
    }
}

/// A rectangle `width` × `depth` (depth in the frame's plane, so it bends about the width), or a round tube of outer
/// diameter `depth` and wall `wall` (solid at depth/2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Section {
    pub shape: Shape,
    pub depth: f64,
    pub width: f64,
    pub wall: f64,
}

impl Default for Section {
    fn default() -> Self {
        SQUARE_50
    }
}

pub const SQUARE_50: Section = Section {
    shape: Shape::Rectangle,
    depth: 0.05,
    width: 0.05,
    wall: 0.025,
};

impl Section {
    /// A rectangle `width` × `depth`, the wall the default's.
    pub const fn rect(depth: f64, width: f64) -> Self {
        Section {
            shape: Shape::Rectangle,
            depth,
            width,
            wall: 0.025,
        }
    }

    /// A tube's inner diameter (0 if solid).
    pub fn inner(&self) -> f64 {
        (self.depth - 2.0 * self.wall).max(0.0)
    }

    pub fn area(&self) -> f64 {
        match self.shape {
            Shape::Rectangle => self.width * self.depth,
            Shape::Tube => std::f64::consts::PI / 4.0 * (self.depth.powi(2) - self.inner().powi(2)),
        }
    }

    pub fn inertia(&self) -> f64 {
        match self.shape {
            Shape::Rectangle => self.width * self.depth.powi(3) / 12.0,
            Shape::Tube => std::f64::consts::PI / 64.0 * (self.depth.powi(4) - self.inner().powi(4)),
        }
    }

    /// The shear coefficient: Timoshenko's 5/6 for a rectangle, Cowper's for a round tube.
    pub fn kappa(&self, nu: f64) -> f64 {
        match self.shape {
            Shape::Rectangle => 5.0 / 6.0,
            Shape::Tube => {
                let m2 = (self.inner() / self.depth).powi(2);
                6.0 * (1.0 + nu) * (1.0 + m2).powi(2)
                    / ((7.0 + 6.0 * nu) * (1.0 + m2).powi(2) + (20.0 + 12.0 * nu) * m2)
            }
        }
    }
}

pub const COLUMN: Section = Section::rect(0.02, 0.05);
pub const FLOOR: Section = Section::rect(0.1, 0.02);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    pub x: f64,
    pub y: f64,
    pub support: Support,
}

impl Node {
    pub fn new(x: f64, y: f64, support: Support) -> Self {
        Self { x, y, support }
    }
}

/// One element; which fields count depends on its kind (`frame.Element`): a member joins `i` and `j` with a
/// `material` and a `section`; a spring or damper joins `i` to `j`, or with j None to `anchor`, `value` its k or c;
/// a torsion spring or damper turns `i` against `j`'s turn or the ground; a point mass sits at `i`, `value` its m and
/// `inertia` its J.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Element {
    pub kind: Kind,
    pub i: usize,
    pub j: Option<usize>,
    pub material: Material,
    pub section: Section,
    pub value: f64,
    pub inertia: f64,
    pub anchor: Option<(f64, f64)>,
}

impl Element {
    pub fn new(kind: Kind, i: usize, j: Option<usize>) -> Self {
        Self {
            kind,
            i,
            j,
            material: STEEL,
            section: SQUARE_50,
            value: 0.0,
            inertia: 0.0,
            anchor: None,
        }
    }

    /// A member of `kind` from i to j, its section `section`.
    pub fn member(kind: Kind, i: usize, j: usize, section: Section) -> Self {
        Self {
            section,
            ..Self::new(kind, i, Some(j))
        }
    }

    /// A point mass m at node i.
    pub fn mass(i: usize, m: f64) -> Self {
        Self {
            value: m,
            ..Self::new(Kind::Mass, i, None)
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub nodes: Vec<Node>,
    pub elements: Vec<Element>,
    pub lumped: bool,
    pub theory: Theory,
    pub zeta: f64, // Rayleigh damping αM + βK, ζ at the first two modes (`frame_response::rayleigh`)
}

impl Default for Frame {
    fn default() -> Self {
        Self {
            nodes: vec![],
            elements: vec![],
            lumped: false,
            theory: Theory::Euler,
            zeta: 0.0,
        }
    }
}

impl Frame {
    pub fn new(nodes: Vec<Node>, elements: Vec<Element>) -> Self {
        Self {
            nodes,
            elements,
            ..Self::default()
        }
    }

    pub fn n_dof(&self) -> usize {
        3 * self.nodes.len()
    }

    pub fn point(&self, i: usize) -> [f64; 2] {
        [self.nodes[i].x, self.nodes[i].y]
    }

    fn far_end(&self, e: &Element) -> [f64; 2] {
        match (e.j, e.anchor) {
            (Some(j), _) => self.point(j),
            (None, Some(a)) => [a.0, a.1],
            (None, None) => self.point(e.i),
        }
    }

    /// A member's or a line spring's length (to its anchor, if grounded).
    pub fn length(&self, e: &Element) -> f64 {
        let (a, b) = (self.point(e.i), self.far_end(e));
        (b[0] - a[0]).hypot(b[1] - a[1])
    }

    /// The unit vector from i toward j (or the anchor).
    pub fn direction(&self, e: &Element) -> [f64; 2] {
        let (a, b) = (self.point(e.i), self.far_end(e));
        let d = [b[0] - a[0], b[1] - a[1]];
        let n = d[0].hypot(d[1]);
        [d[0] / n, d[1] / n]
    }

    /// (x0, x1, y0, y1) round the nodes and anchors.
    pub fn extent(&self) -> (f64, f64, f64, f64) {
        let pts: Vec<(f64, f64)> = self
            .nodes
            .iter()
            .map(|n| (n.x, n.y))
            .chain(self.elements.iter().filter_map(|e| e.anchor))
            .collect();
        if pts.is_empty() {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let f = |g: fn(&(f64, f64)) -> f64, lo: bool| {
            pts.iter()
                .map(g)
                .fold(if lo { f64::INFINITY } else { f64::NEG_INFINITY }, |a, b| {
                    if lo { a.min(b) } else { a.max(b) }
                })
        };
        (f(|p| p.0, true), f(|p| p.0, false), f(|p| p.1, true), f(|p| p.1, false))
    }

    // ---------------------------------------------------------------- editing (each gives a new frame)
    pub fn with_node(&self, x: f64, y: f64, support: Support) -> Frame {
        let mut f = self.clone();
        f.nodes.push(Node::new(x, y, support));
        f
    }

    pub fn with_element(&self, e: Element) -> Frame {
        let mut f = self.clone();
        f.elements.push(e);
        f
    }

    pub fn replace_node(&self, i: usize, node: Node) -> Frame {
        let mut f = self.clone();
        f.nodes[i] = node;
        f
    }

    pub fn replace_element(&self, k: usize, e: Element) -> Frame {
        let mut f = self.clone();
        f.elements[k] = e;
        f
    }

    pub fn without_element(&self, k: usize) -> Frame {
        let mut f = self.clone();
        f.elements.remove(k);
        f
    }

    /// The node gone, with every element on it, the later nodes renumbered.
    pub fn without_node(&self, i: usize) -> Frame {
        let shift = |n: usize| if n < i { n } else { n - 1 };
        let mut f = self.clone();
        f.elements = self
            .elements
            .iter()
            .filter(|e| e.i != i && e.j != Some(i))
            .map(|e| Element {
                i: shift(e.i),
                j: e.j.map(shift),
                ..*e
            })
            .collect();
        f.nodes.remove(i);
        f
    }

    pub fn node_at(&self, x: f64, y: f64, tolerance: f64) -> Option<usize> {
        self.nodes
            .iter()
            .position(|n| (n.x - x).abs() <= tolerance && (n.y - y).abs() <= tolerance)
    }

    /// Member k cut into `parts` equal members, the new nodes between free.
    pub fn divide(&self, k: usize, parts: usize) -> Frame {
        let e = self.elements[k];
        let j = e.j.expect("a member has two ends");
        assert!(e.kind.member() && parts >= 1);
        if parts == 1 {
            return self.clone();
        }
        let (a, b) = (self.point(e.i), self.point(j));
        let mut frame = self.without_element(k);
        let mut ends = vec![e.i];
        for s in 1..parts {
            let t = s as f64 / parts as f64;
            frame = frame.with_node(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, Support::Free);
            ends.push(frame.nodes.len() - 1);
        }
        ends.push(j);
        for w in ends.windows(2) {
            frame = frame.with_element(Element {
                i: w[0],
                j: Some(w[1]),
                ..e
            });
        }
        frame
    }
}

/// "u3" for node 3's x DOF (nodes counted from 1).
pub fn dof_label(dof: usize) -> String {
    format!("{}{}", DOF_NAMES[dof % 3], dof / 3 + 1)
}

// -------------------------------------------------------------------- element matrices

/// One element's matrices in its own axes, and how they reach the global ones: d = T q[dofs].
#[derive(Clone)]
pub struct Local {
    pub dofs: Vec<usize>,
    pub local: Vec<&'static str>,
    pub t: Mat, // (local.len(), dofs.len())
    pub k: Mat,
    pub m: Mat,
    pub c: Mat,
    pub length: f64,
    pub angle: f64, // rad, the element's axis from x
    pub phi: f64,   // Timoshenko's shear parameter 12EI/κGAL²
    pub k_axial: Option<Mat>,
    pub k_bending: Option<Mat>,
}

/// Tᵀ A T.
fn congruent(t: &Mat, a: &Mat) -> Mat {
    transposed(t).matmul(&a.matmul(t))
}

impl Local {
    pub fn stiffness(&self) -> Mat {
        congruent(&self.t, &self.k)
    }

    pub fn mass(&self) -> Mat {
        congruent(&self.t, &self.m)
    }

    pub fn damping(&self) -> Mat {
        congruent(&self.t, &self.c)
    }
}

fn mat(rows: usize, cols: usize, data: &[f64]) -> Mat {
    Mat::from_rows(rows, cols, data.to_vec())
}

fn scaled(a: &Mat, s: f64) -> Mat {
    Mat::from_rows(a.rows, a.cols, a.data.iter().map(|x| x * s).collect())
}

/// Global (u, v, θ) at both ends to local (axial, transverse, θ).
fn rotation(c: f64, s: f64) -> Mat {
    let mut t = Mat::zeros(6, 6);
    for b in [0, 3] {
        t.set(b, b, c);
        t.set(b, b + 1, s);
        t.set(b + 1, b, -s);
        t.set(b + 1, b + 1, c);
        t.set(b + 2, b + 2, 1.0);
    }
    t
}

/// One plane's bending on [w1, θ1, w2, θ2]: (stiffness, translational mass, rotary inertia, φ) (`bending_matrices`).
#[allow(clippy::too_many_arguments)]
pub fn bending_matrices(
    e: f64,
    g: f64,
    rho: f64,
    a: f64,
    i: f64,
    kappa: f64,
    l: f64,
    shear: bool,
    rotary: bool,
) -> (Mat, Mat, Mat, f64) {
    let p = if shear {
        12.0 * e * i / (kappa * g * a * l * l)
    } else {
        0.0
    };
    let b = e * i / ((1.0 + p) * l.powi(3));
    let ll = l * l;
    let k = scaled(
        &mat(
            4,
            4,
            &[
                12.0,
                6.0 * l,
                -12.0,
                6.0 * l,
                6.0 * l,
                (4.0 + p) * ll,
                -6.0 * l,
                (2.0 - p) * ll,
                -12.0,
                -6.0 * l,
                12.0,
                -6.0 * l,
                6.0 * l,
                (2.0 - p) * ll,
                -6.0 * l,
                (4.0 + p) * ll,
            ],
        ),
        b,
    );
    let aa = 13.0 / 35.0 + 7.0 * p / 10.0 + p * p / 3.0;
    let bb = (11.0 / 210.0 + 11.0 * p / 120.0 + p * p / 24.0) * l;
    let c = 9.0 / 70.0 + 3.0 * p / 10.0 + p * p / 6.0;
    let d = (13.0 / 420.0 + 3.0 * p / 40.0 + p * p / 24.0) * l;
    let ee = (1.0 / 105.0 + p / 60.0 + p * p / 120.0) * ll;
    let f = (1.0 / 140.0 + p / 60.0 + p * p / 120.0) * ll;
    let trans = scaled(
        &mat(4, 4, &[aa, bb, c, -d, bb, ee, d, -f, c, d, aa, -bb, -d, -f, -bb, ee]),
        rho * a * l / (1.0 + p).powi(2),
    );
    let rot = if rotary {
        let gg = (1.0 / 10.0 - p / 2.0) * l;
        let h = (2.0 / 15.0 + p / 6.0 + p * p / 3.0) * ll;
        let j = (1.0 / 30.0 + p / 6.0 - p * p / 6.0) * ll;
        let s = 6.0 / 5.0;
        scaled(
            &mat(4, 4, &[s, gg, -s, gg, gg, h, -gg, -j, -s, -gg, s, -gg, gg, -j, -gg, h]),
            rho * i / ((1.0 + p).powi(2) * l),
        )
    } else {
        Mat::zeros(4, 4)
    };
    (k, trans, rot, p)
}

/// A plane beam's (k', m', k_axial, φ) in its own axes (u1, v1, θ1, u2, v2, θ2) (`beam_matrices`).
#[allow(clippy::too_many_arguments)]
pub fn beam_matrices(
    e: f64,
    g: f64,
    rho: f64,
    a: f64,
    i: f64,
    kappa: f64,
    l: f64,
    theory: Theory,
    lumped: bool,
) -> (Mat, Mat, Mat, f64) {
    let timoshenko = theory == Theory::Timoshenko;
    let (bend, trans, rot, phi) = bending_matrices(e, g, rho, a, i, kappa, l, timoshenko, timoshenko);
    let mut axial = Mat::zeros(6, 6);
    let ea = e * a / l;
    axial.set(0, 0, ea);
    axial.set(0, 3, -ea);
    axial.set(3, 0, -ea);
    axial.set(3, 3, ea);
    let mut k = axial.clone();
    let vt = [1, 2, 4, 5];
    for (p, &r) in vt.iter().enumerate() {
        for (q, &s) in vt.iter().enumerate() {
            k.set(r, s, k.at(r, s) + bend.at(p, q));
        }
    }
    let mut m = Mat::zeros(6, 6);
    let total = rho * a * l;
    if lumped {
        for n in [0, 1, 3, 4] {
            m.set(n, n, total / 2.0);
        }
        if timoshenko {
            m.set(2, 2, rho * i * l / 2.0);
            m.set(5, 5, rho * i * l / 2.0);
        }
        return (k, m, axial, phi);
    }
    m.set(0, 0, total / 3.0);
    m.set(3, 3, total / 3.0);
    m.set(0, 3, total / 6.0);
    m.set(3, 0, total / 6.0);
    for (p, &r) in vt.iter().enumerate() {
        for (q, &s) in vt.iter().enumerate() {
            m.set(r, s, m.at(r, s) + trans.at(p, q) + rot.at(p, q));
        }
    }
    (k, m, axial, phi)
}

/// Element k's matrices in its own axes, its T and its DOFs (`local`).
pub fn local(frame: &Frame, k: usize) -> Local {
    let e = &frame.elements[k];
    let z1 = Mat::zeros(1, 1);
    let one = mat(1, 1, &[e.value]);
    let bare = |dofs: Vec<usize>, local: Vec<&'static str>, t: Mat, k: Mat, m: Mat, c: Mat| Local {
        dofs,
        local,
        t,
        k,
        m,
        c,
        length: 0.0,
        angle: 0.0,
        phi: 0.0,
        k_axial: None,
        k_bending: None,
    };
    if e.kind == Kind::Mass {
        let mut m = Mat::zeros(3, 3);
        m.set(0, 0, e.value);
        m.set(1, 1, e.value);
        m.set(2, 2, e.inertia);
        return bare(
            (3 * e.i..3 * e.i + 3).collect(),
            vec!["u", "v", "θ"],
            Mat::eye(3),
            Mat::zeros(3, 3),
            m,
            Mat::zeros(3, 3),
        );
    }
    if e.kind.torsion() {
        let (dofs, t, names) = match e.j {
            None => (vec![3 * e.i + 2], Mat::eye(1), vec!["θ"]),
            Some(j) => (vec![3 * e.i + 2, 3 * j + 2], mat(1, 2, &[-1.0, 1.0]), vec!["θj − θi"]),
        };
        let (kk, cc) = if e.kind.damper() {
            (z1.clone(), one)
        } else {
            (one, z1.clone())
        };
        return bare(dofs, names, t, kk, z1, cc);
    }
    let l = frame.length(e);
    let [c, s] = frame.direction(e);
    let angle = s.atan2(c);
    if e.kind.link() {
        let (kk, cc) = if e.kind.damper() {
            (z1.clone(), one)
        } else {
            (one, z1.clone())
        };
        let (dofs, t) = match e.j {
            // stretched as node i moves away from the anchor: −(c u + s v)
            None => (vec![3 * e.i, 3 * e.i + 1], mat(1, 2, &[-c, -s])),
            Some(j) => (vec![3 * e.i, 3 * e.i + 1, 3 * j, 3 * j + 1], mat(1, 4, &[-c, -s, c, s])),
        };
        return Local {
            length: l,
            angle,
            ..bare(dofs, vec!["δ"], t, kk, z1, cc)
        };
    }
    let j = e.j.expect("a member has two ends");
    let (mt, sec) = (e.material, e.section);
    let (a, i) = (sec.area(), sec.inertia());
    if e.kind == Kind::Bar {
        let dofs = vec![3 * e.i, 3 * e.i + 1, 3 * j, 3 * j + 1];
        let mut t = Mat::zeros(4, 4);
        for b in [0, 2] {
            t.set(b, b, c);
            t.set(b, b + 1, s);
            t.set(b + 1, b, -s);
            t.set(b + 1, b + 1, c);
        }
        let ea = mt.e * a / l;
        let mut kb = Mat::zeros(4, 4);
        kb.set(0, 0, ea);
        kb.set(0, 2, -ea);
        kb.set(2, 0, -ea);
        kb.set(2, 2, ea);
        let total = mt.rho * a * l;
        let mb = if frame.lumped {
            scaled(&Mat::eye(4), total / 2.0)
        } else {
            // ρAL/6 [[2, 1], [1, 2]] along and across
            let mut m = Mat::zeros(4, 4);
            for d in 0..2 {
                m.set(d, d, total / 3.0);
                m.set(d + 2, d + 2, total / 3.0);
                m.set(d, d + 2, total / 6.0);
                m.set(d + 2, d, total / 6.0);
            }
            m
        };
        return Local {
            length: l,
            angle,
            k_axial: Some(kb.clone()),
            ..bare(dofs, vec!["u′1", "v′1", "u′2", "v′2"], t, kb, mb, Mat::zeros(4, 4))
        };
    }
    let dofs: Vec<usize> = (3 * e.i..3 * e.i + 3).chain(3 * j..3 * j + 3).collect();
    let (kl, ml, axial, phi) = beam_matrices(
        mt.e,
        mt.g(),
        mt.rho,
        a,
        i,
        sec.kappa(mt.nu),
        l,
        frame.theory,
        frame.lumped,
    );
    let bending = kl.combine(1.0, &axial, -1.0);
    Local {
        length: l,
        angle,
        phi,
        k_axial: Some(axial),
        k_bending: Some(bending),
        ..bare(
            dofs,
            vec!["u′1", "v′1", "θ1", "u′2", "v′2", "θ2"],
            rotation(c, s),
            kl,
            ml,
            Mat::zeros(6, 6),
        )
    }
}

// -------------------------------------------------------------------- assembly

/// The global M, C, K over every DOF, and which DOFs are fixed, unused and free.
#[derive(Clone)]
pub struct Assembly {
    pub m: Mat,
    pub c: Mat,
    pub k: Mat,
    pub fixed: Vec<bool>,  // a support holds it
    pub unused: Vec<bool>, // no element touches it
    pub locals: Vec<Local>,
}

impl Assembly {
    pub fn free(&self) -> Vec<bool> {
        self.fixed.iter().zip(&self.unused).map(|(f, u)| !(f | u)).collect()
    }

    pub fn free_dofs(&self) -> Vec<usize> {
        self.free()
            .iter()
            .enumerate()
            .filter(|(_, f)| **f)
            .map(|(i, _)| i)
            .collect()
    }

    /// M, C, K over the free DOFs.
    pub fn reduced(&self) -> (Mat, Mat, Mat) {
        let f = self.free_dofs();
        (self.m.select(&f, &f), self.c.select(&f, &f), self.k.select(&f, &f))
    }

    /// Per DOF: free, but with no mass (condensed out).
    pub fn massless(&self) -> Vec<bool> {
        let n = self.m.rows;
        let free = self.free();
        (0..n)
            .map(|i| free[i] && self.m.row(i).iter().all(|x| *x == 0.0))
            .collect()
    }
}

fn row_zero(a: &Mat, i: usize) -> bool {
    a.row(i).iter().all(|x| *x == 0.0)
}

pub fn assemble(frame: &Frame) -> Assembly {
    let n = frame.n_dof();
    let (mut m, mut c, mut k) = (Mat::zeros(n, n), Mat::zeros(n, n), Mat::zeros(n, n));
    let mut touched = vec![false; n];
    let mut parts = Vec::with_capacity(frame.elements.len());
    for e in 0..frame.elements.len() {
        let part = local(frame, e);
        let (ks, ms, cs) = (part.stiffness(), part.mass(), part.damping());
        for (p, &r) in part.dofs.iter().enumerate() {
            touched[r] = true;
            for (q, &s) in part.dofs.iter().enumerate() {
                k.set(r, s, k.at(r, s) + ks.at(p, q));
                m.set(r, s, m.at(r, s) + ms.at(p, q));
                c.set(r, s, c.at(r, s) + cs.at(p, q));
            }
        }
        parts.push(part);
    }
    let fixed: Vec<bool> = frame.nodes.iter().flat_map(|node| node.support.fixed()).collect();
    // a DOF the elements leave alone has nothing to vibrate
    let unused = (0..n)
        .map(|i| (!touched[i] || (row_zero(&k, i) && row_zero(&m, i) && row_zero(&c, i))) && !fixed[i])
        .collect();
    Assembly {
        m,
        c,
        k,
        fixed,
        unused,
        locals: parts,
    }
}

/// The undamped modes (`frame.Modes`).
#[derive(Clone)]
pub struct Modes {
    pub hz: Vec<f64>,          // ascending; mechanisms at 0
    pub shapes: Mat,           // (n_dof, n_modes), every DOF (0 where fixed or unused), mass-normalized
    pub energy: [Vec<f64>; 3], // each mode's strain energy share in axial, bending, springs
    pub mechanisms: usize,
    pub condensed: usize, // massless DOFs condensed out
}

fn indices(mask: &[bool], on: bool) -> Vec<usize> {
    mask.iter()
        .enumerate()
        .filter(|(_, m)| **m == on)
        .map(|(i, _)| i)
        .collect()
}

/// Guyan's reduction onto `keep`: exact for DOFs with no mass. (K_r, M_r, R), q = R q_keep (`condense`).
pub fn condense(k: &Mat, m: &Mat, keep: &[bool]) -> Result<(Mat, Mat, Mat)> {
    let (kept, drop) = (indices(keep, true), indices(keep, false));
    let kss = k.select(&drop, &drop);
    let g = solve(kss.clone(), k.select(&drop, &kept));
    if g.data.iter().any(|x| !x.is_finite()) || cond(&kss) > 1e14 {
        return Err(LOOSE.into());
    }
    let n = keep.len();
    let mut r = Mat::zeros(n, kept.len());
    for (c, &i) in kept.iter().enumerate() {
        r.set(i, c, 1.0);
    }
    for (p, &i) in drop.iter().enumerate() {
        for c in 0..kept.len() {
            r.set(i, c, -g.at(p, c));
        }
    }
    Ok((congruent(&r, k), congruent(&r, m), r))
}

fn symmetrized(a: &Mat) -> Mat {
    let n = a.rows;
    let mut out = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out.set(i, j, 0.5 * (a.at(i, j) + a.at(j, i)));
        }
    }
    out
}

/// The undamped modes, K φ = ω² M φ over the free DOFs, massless ones condensed out (`modes`).
pub fn modes(frame: &Frame, assembly: Option<&Assembly>) -> Result<Modes> {
    let owned;
    let a = match assembly {
        Some(a) => a,
        None => {
            owned = assemble(frame);
            &owned
        }
    };
    let free = a.free_dofs();
    if free.is_empty() {
        return Err("No free DOFs: add nodes and elements, or free a support.".into());
    }
    let k = a.k.select(&free, &free);
    let m = a.m.select(&free, &free);
    let has_mass: Vec<bool> = (0..free.len()).map(|i| !row_zero(&m, i)).collect();
    if !has_mass.iter().any(|h| *h) {
        return Err("Nothing has mass: add a bar, a beam or a point mass.".into());
    }
    let (kr, mr, r) = if has_mass.iter().all(|h| *h) {
        (k, m, Mat::eye(free.len()))
    } else {
        condense(&k, &m, &has_mass)?
    };
    let (kr, mr) = (symmetrized(&kr), symmetrized(&mr));
    let (w2, x) = generalized_eigen(&kr, &mr);
    let rigid = mechanisms(&kr);
    let w2: Vec<f64> = w2
        .iter()
        .enumerate()
        .map(|(i, w)| if i < rigid { 0.0 } else { w.max(0.0) })
        .collect();
    let rx = r.matmul(&x);
    let mut shapes = Mat::zeros(frame.n_dof(), w2.len());
    for (p, &dof) in free.iter().enumerate() {
        for c in 0..w2.len() {
            shapes.set(dof, c, rx.at(p, c));
        }
    }
    // its largest entry positive, so redraws (and other machines) don't flip it
    let shapes = fix_signs(&shapes, None, false);
    Ok(Modes {
        hz: w2.iter().map(|w| w.sqrt() / TWO_PI).collect(),
        energy: strain_shares(a, &shapes),
        shapes,
        mechanisms: rigid,
        condensed: has_mass.iter().filter(|h| !**h).count(),
    })
}

/// How many independent ways the structure moves with no strain: K's null space, with K scaled to a unit diagonal
/// (`mechanisms`).
pub fn mechanisms(k: &Mat) -> usize {
    let n = k.rows;
    let d: Vec<f64> = (0..n).map(|i| k.at(i, i)).collect();
    let loose: Vec<bool> = d.iter().map(|x| *x <= 0.0).collect();
    let scale: Vec<f64> = (0..n).map(|i| 1.0 / if loose[i] { 1.0 } else { d[i] }.sqrt()).collect();
    let mut ks = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            if !loose[i] && !loose[j] {
                ks.set(i, j, k.at(i, j) * scale[i] * scale[j]);
            }
        }
    }
    let (values, _) = symmetric_eigen(&symmetrized(&ks));
    values.iter().filter(|v| **v < RIGID).count()
}

/// xᵀ A x for each column of X.
fn quadratic(x: &Mat, a: &Mat) -> Vec<f64> {
    let ax = a.matmul(x);
    (0..x.cols)
        .map(|c| (0..x.rows).map(|i| x.at(i, c) * ax.at(i, c)).sum())
        .collect()
}

/// Each mode's strain energy split among the members' axial stretch, their bending (with shear), and the springs;
/// a mechanism's column is 0 (`strain_shares`).
pub fn strain_shares(a: &Assembly, shapes: &Mat) -> [Vec<f64>; 3] {
    let modes = shapes.cols;
    let mut out = [vec![0.0; modes], vec![0.0; modes], vec![0.0; modes]];
    for part in &a.locals {
        let d = part
            .t
            .matmul(&shapes.select(&part.dofs, &(0..modes).collect::<Vec<_>>()));
        let add = |out: &mut Vec<f64>, k: &Mat| {
            for (o, v) in out.iter_mut().zip(quadratic(&d, k)) {
                *o += v;
            }
        };
        match &part.k_axial {
            Some(ax) => {
                add(&mut out[0], ax);
                if let Some(b) = &part.k_bending {
                    add(&mut out[1], b);
                }
            }
            None => add(&mut out[2], &part.k),
        }
    }
    for m in 0..modes {
        let total = out[0][m] + out[1][m] + out[2][m];
        for row in out.iter_mut() {
            row[m] = if total > 0.0 { row[m] / total } else { 0.0 };
        }
    }
    out
}

/// Each element's axial force N (tension positive) and its end moments M₁, M₂, from its ends' displacements q
/// (every DOF); NaN for an element that isn't a member (`member_forces`).
pub fn member_forces(a: &Assembly, q: &[f64]) -> Vec<[f64; 3]> {
    a.locals
        .iter()
        .map(|part| {
            if part.k_axial.is_none() {
                return [f64::NAN; 3];
            }
            let qe: Vec<f64> = part.dofs.iter().map(|&d| q[d]).collect();
            let mut d = vec![0.0; part.t.rows];
            part.t.mul_add(&qe, &mut d);
            let mut f = vec![0.0; part.k.rows];
            part.k.mul_add(&d, &mut f);
            if part.k_bending.is_none() {
                [f[2], 0.0, 0.0]
            } else {
                [f[3], -f[2], f[5]]
            }
        })
        .collect()
}

/// Member k's displaced line under q (every DOF): x, y at `points` stations, a beam bent by its Hermite cubics, a
/// bar straight (`member_curve`).
pub fn member_curve(frame: &Frame, k: usize, q: &[f64], points: usize) -> (Vec<f64>, Vec<f64>) {
    let e = &frame.elements[k];
    let j = e.j.expect("a member has two ends");
    let (a, b) = (frame.point(e.i), frame.point(j));
    let (ua, ub) = ([q[3 * e.i], q[3 * e.i + 1]], [q[3 * j], q[3 * j + 1]]);
    let beam = (e.kind == Kind::Beam).then(|| {
        let l = frame.length(e);
        let [c, sn] = frame.direction(e);
        let across = [-sn, c];
        let chord = ((ub[0] - ua[0]) * across[0] + (ub[1] - ua[1]) * across[1]) / l;
        (l, across, q[3 * e.i + 2] - chord, q[3 * j + 2] - chord)
    });
    let (mut xs, mut ys) = (Vec::with_capacity(points), Vec::with_capacity(points));
    for p in 0..points {
        let s = if points > 1 {
            p as f64 / (points - 1) as f64
        } else {
            0.0
        };
        let mut x = a[0] + (b[0] - a[0]) * s + (1.0 - s) * ua[0] + s * ub[0];
        let mut y = a[1] + (b[1] - a[1]) * s + (1.0 - s) * ua[1] + s * ub[1];
        if let Some((l, across, t1, t2)) = beam {
            let h2 = l * (s - 2.0 * s * s + s.powi(3));
            let h4 = l * (-s * s + s.powi(3));
            let w = h2 * t1 + h4 * t2;
            x += w * across[0];
            y += w * across[1];
        }
        xs.push(x);
        ys.push(y);
    }
    (xs, ys)
}

// -------------------------------------------------------------------- presets

/// A horizontal beam clamped at its left end, cut into `parts` members.
pub fn cantilever(length: f64, parts: usize, section: Section, material: Material) -> Frame {
    let nodes = (0..=parts)
        .map(|i| {
            let support = if i == 0 { Support::Clamped } else { Support::Free };
            Node::new(length * i as f64 / parts as f64, 0.0, support)
        })
        .collect();
    let elements = (0..parts)
        .map(|i| Element {
            material,
            ..Element::member(Kind::Beam, i, i + 1, section)
        })
        .collect();
    Frame::new(nodes, elements)
}

/// A horizontal beam, pinned at its left end and on a roller at its right, cut into `parts` members.
pub fn simply_supported(length: f64, parts: usize, section: Section, material: Material) -> Frame {
    let nodes = (0..=parts)
        .map(|i| {
            let support = if i == 0 {
                Support::Pinned
            } else if i == parts {
                Support::RollerX
            } else {
                Support::Free
            };
            Node::new(length * i as f64 / parts as f64, 0.0, support)
        })
        .collect();
    let elements = (0..parts)
        .map(|i| Element {
            material,
            ..Element::member(Kind::Beam, i, i + 1, section)
        })
        .collect();
    Frame::new(nodes, elements)
}

/// Two columns and a girder, each cut into `parts` members, the bases `base`; numbered up the left column, across
/// and down (`portal`).
pub fn portal(span: f64, height: f64, parts: usize, column: Section, girder: Section, base: Support) -> Frame {
    let corners = [[0.0, 0.0], [0.0, height], [span, height], [span, 0.0]];
    let mut points = vec![corners[0]];
    for w in corners.windows(2) {
        let (a, b) = (w[0], w[1]);
        for s in 1..=parts {
            let t = s as f64 / parts as f64;
            points.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
        }
    }
    let last = points.len() - 1;
    let nodes = points
        .iter()
        .enumerate()
        .map(|(k, p)| Node::new(p[0], p[1], if k == 0 || k == last { base } else { Support::Free }))
        .collect();
    let elements = (0..last)
        .map(|k| {
            let section = if parts <= k && k < 2 * parts { girder } else { column };
            Element::member(Kind::Beam, k, k + 1, section)
        })
        .collect();
    Frame::new(nodes, elements)
}

/// A Warren truss of bars: `bays` along the bottom chord, pinned at the left, a roller at the right.
pub fn warren(bays: usize, bay: f64, height: f64, section: Section) -> Frame {
    let mut nodes: Vec<Node> = (0..=bays)
        .map(|i| Node::new(bay * i as f64, 0.0, Support::Free))
        .collect();
    nodes[0].support = Support::Pinned;
    nodes[bays].support = Support::RollerX;
    nodes.extend((0..bays).map(|i| Node::new(bay * (i as f64 + 0.5), height, Support::Free)));
    let n = bays + 1;
    let mut elements = Vec::new();
    for i in 0..bays {
        elements.push(Element::member(Kind::Bar, i, i + 1, section)); // bottom chord
        elements.push(Element::member(Kind::Bar, i, n + i, section)); // up diagonal
        elements.push(Element::member(Kind::Bar, n + i, i + 1, section)); // down diagonal
        if i + 1 < bays {
            elements.push(Element::member(Kind::Bar, n + i, n + i + 1, section)); // top chord
        }
    }
    Frame::new(nodes, elements)
}

/// A frame `count` stories high: clamped columns cut into `parts` members, a deep floor beam at each level, and
/// `floor_mass` on each floor, half at either end (`storeys`).
pub fn storeys(
    count: usize,
    span: f64,
    height: f64,
    column: Section,
    floor: Section,
    floor_mass: f64,
    parts: usize,
) -> Frame {
    let mut frame = Frame::new(
        vec![
            Node::new(0.0, 0.0, Support::Clamped),
            Node::new(span, 0.0, Support::Clamped),
        ],
        vec![],
    );
    let mut below = (0, 1);
    for level in 1..=count {
        let y = height * level as f64;
        frame = frame.with_node(0.0, y, Support::Free).with_node(span, y, Support::Free);
        let (left, right) = (frame.nodes.len() - 2, frame.nodes.len() - 1);
        for (end, top) in [(below.0, left), (below.1, right)] {
            frame = frame.with_element(Element::member(Kind::Beam, end, top, column));
            frame = frame.divide(frame.elements.len() - 1, parts);
        }
        frame = frame.with_element(Element::member(Kind::Beam, left, right, floor));
        for top in [left, right] {
            frame = frame.with_element(Element::mass(top, floor_mass / 2.0));
        }
        below = (left, right);
    }
    frame
}

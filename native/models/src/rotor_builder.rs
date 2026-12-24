//! A rotor built part by part: the Rotor builder page's model, `core/rotor_builder.py`.
//!
//! The shaft runs along z from 0, a row of `Section`s, each a round tube (solid when its bore is 0) of a material
//! from the library (`frame::MATERIALS`), cut into beam elements. On it sit, each at an axial position z: rigid
//! **disks** (`Disc`), **bearings** (`Bearing`: springs and dampers, a plain journal bearing's oil film, or an
//! active magnetic bearing; any of them in a **pedestal**, a block on springs to the ground) and annular **seals**
//! (`Seal`, their swirl's cross-coupled stiffness λΩc growing with the speed).
//!
//! The mesh (`Rotor::nodes`) puts a node at every section's ends and every part, then shares each stretch's elements
//! out by length. Every node has four DOFs, x, θx = dx/dz, y and θy, numbered 4i to 4i + 3; each pedestal adds its
//! x_p and y_p after the shaft's. Each shaft element is a rotating Timoshenko beam (or a Rayleigh beam, φ = 0), its
//! sections' polar inertia twice their diametral one, so their gyroscopic share is twice their rotary inertia; a
//! disk adds m, I_d and I_p. So (`Assembly`)
//!
//! ```text
//! M q'' + (C(Ω) + Ω G) q' + K(Ω) q = f,
//! ```
//!
//! K(Ω) = K + Ω H + K_f(Ω), C(Ω) = C + C_f(Ω): H the seals' skew λc and the internal damping's, K_f and C_f the oil
//! films' (linearized where each journal settles under its share of the weight, `Assembly::loads`). A magnet puts
//! -k_m in K and its controllers' states after q and q' in the state z = [q, q', x_c]; the modes come from the state
//! matrix A(Ω) (`Assembly::state_matrix`), in the full model or a Ritz basis of the lowest undamped modes
//! (`Assembly::basis`), which the sweeps (`rotor_builder_sweep`) use. A repeated pair (a round rotor's forward and
//! backward whirl at rest) is made again from the dynamic stiffness (`refine`): the eigensolver's vectors span it to
//! about 1e-3 and would leave its circular whirls 1e-4 off ±1.
//!
//! Working on it: each item mirrors its Python, checked by `tests/rotor_builder.rs` against
//! `tests/golden/rotor_builder_model.json` (every trial's rotor: its mesh, matrices, loads, modes at speed in full
//! and in the basis, its sweep and its steady response, and the edits). The beam matrices are the Frame builder's
//! (`frame::bending_matrices`).

use std::f64::consts::PI;

use faer::linalg::solvers::Solve;
use faer::{Mat, Side, c64};
use vib_kernels::linalg::{Mat as KMat, balanced};

use crate::Result;
use crate::continuum::generalized_eigen;
use crate::fluid_bearing::{BearingState, JournalBearing};
use crate::frame::{MATERIALS, Material, STEEL, Section as FrameSection, Shape, bending_matrices};
use crate::magnetic_bearing::MagneticBearing;
use crate::modal::log_decrement;
use crate::text::number;

pub const TWO_PI: f64 = 2.0 * PI;
/// rad/s per rpm.
pub const RPM: f64 = TWO_PI / 60.0;
pub const DOF_NAMES: [&str; 4] = ["x", "θx", "y", "θy"];
pub const MAX_NODES: usize = 61;
/// In one section.
pub const MAX_ELEMENTS: usize = 12;
/// m/s²: a horizontal rotor's.
pub const GRAVITY: f64 = 9.81;
/// rad/s: a root slower than this (0.01 Hz) is a rigid-body one, the rotor not held.
pub const STILL: f64 = TWO_PI * 0.01;
/// A root with |Im λ| below this times |Re λ| is taken as not oscillating.
pub const OVERDAMPED: f64 = 0.05;
/// Eigenvalues this close (relative) are a pair to make circular.
pub const REPEATED: f64 = 1e-7;
/// A mode shape's entries this close (relatively) to its largest are as large (`modes`).
pub const TIE: f64 = 1e-6;
/// A damping ratio smaller than this is round-off.
pub const NEUTRAL: f64 = 1e-9;
/// m: two positions this close are the same node.
pub const GAP: f64 = 1e-9;
/// m: a library disk's center of mass off the shaft's.
pub const ECCENTRICITY: f64 = 10e-6;
/// DOFs: a sweep works on the lowest this many undamped modes.
pub const REDUCED: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Theory {
    Timoshenko, // shear and rotary inertia
    Rayleigh,   // with rotary inertia: a Rayleigh beam
}

pub const THEORIES: [Theory; 2] = [Theory::Timoshenko, Theory::Rayleigh];

impl Theory {
    pub fn name(self) -> &'static str {
        match self {
            Theory::Timoshenko => "Timoshenko",
            Theory::Rayleigh => "Euler–Bernoulli",
        }
    }

    /// Its name as `core/plain.py` writes it.
    pub fn key(self) -> &'static str {
        match self {
            Theory::Timoshenko => "TIMOSHENKO",
            Theory::Rayleigh => "RAYLEIGH",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BearingKind {
    Springs,
    Film,
    Magnet,
}

pub const BEARING_KINDS: [BearingKind; 3] = [BearingKind::Springs, BearingKind::Film, BearingKind::Magnet];

impl BearingKind {
    pub fn name(self) -> &'static str {
        match self {
            BearingKind::Springs => "Springs and dampers",
            BearingKind::Film => "Oil film (plain journal)",
            BearingKind::Magnet => "Magnetic (PID)",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            BearingKind::Springs => "SPRINGS",
            BearingKind::Film => "FILM",
            BearingKind::Magnet => "MAGNET",
        }
    }
}

/// Python's `round`: half to even.
pub fn round_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// `np.linspace(a, b, n + 1)`: its steps as NumPy works them, the last exactly b.
pub fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let step = (b - a) / n as f64;
    let mut out: Vec<f64> = (0..=n).map(|k| k as f64 * step + a).collect();
    out[n] = b;
    out
}

/// A stretch of shaft: a round tube `outer` across with a bore `inner` (0: solid), `elements` beams long.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Section {
    pub length: f64,
    pub outer: f64,
    pub inner: f64,
    pub material: Material,
    pub elements: usize,
}

impl Default for Section {
    fn default() -> Self {
        Self {
            length: 0.25,
            outer: 0.05,
            inner: 0.0,
            material: STEEL,
            elements: 2,
        }
    }
}

impl Section {
    pub fn new(length: f64, outer: f64, inner: f64, material: Material, elements: usize) -> Self {
        Self {
            length,
            outer,
            inner,
            material,
            elements,
        }
    }

    pub fn area(&self) -> f64 {
        PI / 4.0 * (self.outer.powi(2) - self.inner.powi(2))
    }

    /// The diametral second moment of area, π(D⁴ - d⁴)/64; the polar one is twice it.
    pub fn inertia(&self) -> f64 {
        PI / 64.0 * (self.outer.powi(4) - self.inner.powi(4))
    }

    /// Cowper's shear coefficient for a round tube.
    pub fn kappa(&self) -> f64 {
        FrameSection {
            shape: Shape::Tube,
            depth: self.outer,
            width: self.outer,
            wall: (self.outer - self.inner) / 2.0,
        }
        .kappa(self.material.nu)
    }

    pub fn mass(&self) -> f64 {
        self.material.rho * self.area() * self.length
    }

    pub fn ei(&self) -> f64 {
        self.material.e * self.inertia()
    }
}

/// A rigid disk at z: mass, polar and diametral inertia; `diameter` and `thickness` for drawing it.
#[derive(Clone, Debug, PartialEq)]
pub struct Disc {
    pub z: f64,
    pub mass: f64,
    pub ip: f64,
    pub id: f64,
    pub diameter: f64,
    pub thickness: f64,
    pub name: String,
    /// kg·m, m e.
    pub unbalance: f64,
    /// rad, the heavy spot's angle from the shaft's keyphasor mark.
    pub unbalance_angle: f64,
}

impl Default for Disc {
    fn default() -> Self {
        Self {
            z: 0.5,
            mass: 10.0,
            ip: 0.05,
            id: 0.025,
            diameter: 0.2,
            thickness: 0.04,
            name: "Custom".into(),
            unbalance: 0.0,
            unbalance_angle: 0.0,
        }
    }
}

/// A disk cut from `material`: an annulus `diameter` across with a `bore`, `thickness` thick.
pub fn solid_disc(z: f64, material: Material, diameter: f64, thickness: f64, bore: f64, name: &str) -> Disc {
    let (r_out, r_in) = (diameter / 2.0, bore / 2.0);
    let m = material.rho * PI * (r_out * r_out - r_in * r_in) * thickness;
    let ip = m * (r_out * r_out + r_in * r_in) / 2.0;
    let id = m * (3.0 * (r_out * r_out + r_in * r_in) + thickness.powi(2)) / 12.0;
    Disc {
        z,
        mass: m,
        ip,
        id,
        diameter,
        thickness,
        name: name.into(),
        unbalance: m * ECCENTRICITY,
        unbalance_angle: 0.0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiscType {
    pub name: &'static str,
    pub material: Material,
    pub diameter: f64,
    pub thickness: f64,
    pub bore: f64,
}

impl DiscType {
    pub fn at(&self, z: f64) -> Disc {
        solid_disc(z, self.material, self.diameter, self.thickness, self.bore, self.name)
    }
}

const fn disc_type(name: &'static str, material: Material, diameter: f64, thickness: f64) -> DiscType {
    DiscType {
        name,
        material,
        diameter,
        thickness,
        bore: 0.0,
    }
}

pub const DISC_LIBRARY: [DiscType; 6] = [
    disc_type("Steel disk Ø200 × 30 mm", STEEL, 0.2, 0.03),
    disc_type("Steel disk Ø300 × 40 mm", STEEL, 0.3, 0.04),
    disc_type("Steel flywheel Ø400 × 80 mm", STEEL, 0.4, 0.08),
    disc_type("Aluminum impeller Ø350 × 60 mm", MATERIALS[1], 0.35, 0.06),
    disc_type("Titanium fan Ø500 × 20 mm", MATERIALS[2], 0.5, 0.02),
    disc_type("Steel coupling hub Ø120 × 80 mm", STEEL, 0.12, 0.08),
];

/// The block a bearing sits in: a mass on springs and dampers to the ground, sideways (x) and up (y) apart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pedestal {
    pub mx: f64,
    pub my: f64,
    pub kx: f64,
    pub ky: f64,
    pub cx: f64,
    pub cy: f64,
}

impl Default for Pedestal {
    fn default() -> Self {
        Self {
            mx: 100.0,
            my: 100.0,
            kx: 2e7,
            ky: 5e7,
            cx: 5e3,
            cy: 5e3,
        }
    }
}

impl Pedestal {
    /// (M, K, C) on its [x_p, y_p].
    pub fn matrices(&self) -> (Mat<f64>, Mat<f64>, Mat<f64>) {
        let d = |a: f64, b: f64| {
            Mat::from_fn(2, 2, |i, j| {
                if i != j {
                    0.0
                } else if i == 0 {
                    a
                } else {
                    b
                }
            })
        };
        (d(self.mx, self.my), d(self.kx, self.ky), d(self.cx, self.cy))
    }
}

/// A bearing at z: springs and dampers to the ground, an oil film or a magnet, perhaps in a pedestal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bearing {
    pub z: f64,
    pub kind: BearingKind,
    pub kxx: f64,
    pub kyy: f64,
    pub kxy: f64,
    pub kyx: f64,
    pub cxx: f64,
    pub cyy: f64,
    pub film: JournalBearing,
    pub magnet: MagneticBearing,
    pub pedestal: Option<Pedestal>,
}

impl Default for Bearing {
    fn default() -> Self {
        Self {
            z: 0.0,
            kind: BearingKind::Springs,
            kxx: 5e7,
            kyy: 5e7,
            kxy: 0.0,
            kyx: 0.0,
            cxx: 2e3,
            cyy: 2e3,
            film: JournalBearing {
                length: 0.025,
                diameter: 0.05,
                clearance: 50e-6,
                viscosity: 0.03,
                load: 0.0,
            },
            magnet: MagneticBearing::default(),
            pedestal: None,
        }
    }
}

impl Bearing {
    /// (K, C) on [x, y], speed-free: a film's are none, a magnet's -k_m.
    pub fn springs(&self) -> (Mat<f64>, Mat<f64>) {
        match self.kind {
            BearingKind::Film => (Mat::zeros(2, 2), Mat::zeros(2, 2)),
            BearingKind::Magnet => {
                let k = -self.magnet.negative_stiffness();
                (
                    Mat::from_fn(2, 2, |i, j| if i == j { k } else { 0.0 }),
                    Mat::zeros(2, 2),
                )
            }
            BearingKind::Springs => {
                let k = [[self.kxx, self.kxy], [self.kyx, self.kyy]];
                let c = [[self.cxx, 0.0], [0.0, self.cyy]];
                (Mat::from_fn(2, 2, |i, j| k[i][j]), Mat::from_fn(2, 2, |i, j| c[i][j]))
            }
        }
    }
}

/// An annular seal at z: direct k and c, an added mass, and the swirl λ that makes k_xy = λΩc.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seal {
    pub z: f64,
    pub k: f64,
    pub c: f64,
    pub swirl: f64,
    pub mass: f64,
}

impl Default for Seal {
    fn default() -> Self {
        Self {
            z: 0.5,
            k: 2e6,
            c: 2e3,
            swirl: 0.5,
            mass: 0.0,
        }
    }
}

pub const PART_KINDS: [&str; 3] = ["disc", "bearing", "seal"];
/// ("section", k), ("disc", i), ("bearing", i), ("seal", i) or ("pedestal", i): bearing i's pedestal.
pub type Selection = (&'static str, usize);

/// A part to add or put in place of another.
#[derive(Clone, Debug, PartialEq)]
pub enum AnyPart {
    Disc(Disc),
    Bearing(Bearing),
    Seal(Seal),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rotor {
    pub sections: Vec<Section>,
    pub discs: Vec<Disc>,
    pub bearings: Vec<Bearing>,
    pub seals: Vec<Seal>,
    pub theory: Theory,
    /// m/s², pulling in -y; 0 for a vertical rotor.
    pub gravity: f64,
    /// s, β: the shaft's internal damping.
    pub internal: f64,
}

impl Default for Rotor {
    fn default() -> Self {
        Self {
            sections: vec![Section {
                length: 0.5,
                ..Section::default()
            }],
            discs: Vec::new(),
            bearings: Vec::new(),
            seals: Vec::new(),
            theory: Theory::Timoshenko,
            gravity: GRAVITY,
            internal: 0.0,
        }
    }
}

impl Rotor {
    /// A rotor of these sections, nothing on it.
    pub fn of(sections: Vec<Section>) -> Self {
        Self {
            sections,
            ..Self::default()
        }
    }

    // --------------------------------------------------------- geometry
    pub fn length(&self) -> f64 {
        self.sections.iter().map(|s| s.length).sum()
    }

    /// The sections' ends, 0 first.
    pub fn ends(&self) -> Vec<f64> {
        let mut out = vec![0.0];
        let mut at = 0.0;
        for s in &self.sections {
            at += s.length;
            out.push(at);
        }
        out
    }

    /// The section z is in (the left one at a joint), None off the shaft.
    pub fn section_at(&self, z: f64) -> Option<usize> {
        let ends = self.ends();
        if self.sections.is_empty() || z < -GAP || z > ends[ends.len() - 1] + GAP {
            return None;
        }
        let i = ends.partition_point(|e| *e < z - GAP) as i64 - 1;
        Some(i.clamp(0, self.sections.len() as i64 - 1) as usize)
    }

    /// The shaft's diameter at z (the larger one at a step), 0 off it.
    pub fn outer_at(&self, z: f64) -> f64 {
        let ends = self.ends();
        self.sections
            .iter()
            .enumerate()
            .filter(|(k, _)| ends[*k] - GAP <= z && z <= ends[k + 1] + GAP)
            .map(|(_, s)| s.outer)
            .fold(0.0, f64::max)
    }

    /// The parts of `kind`'s positions.
    pub fn part_zs(&self, kind: &str) -> Vec<f64> {
        match kind {
            "disc" => self.discs.iter().map(|p| p.z).collect(),
            "bearing" => self.bearings.iter().map(|p| p.z).collect(),
            "seal" => self.seals.iter().map(|p| p.z).collect(),
            _ => Vec::new(),
        }
    }

    pub fn count(&self, kind: &str) -> usize {
        self.part_zs(kind).len()
    }

    /// Whether the section or part `selection` names is on it (a pedestal: its bearing is, and on one).
    pub fn holds(&self, selection: Selection) -> bool {
        let (kind, i) = selection;
        match kind {
            "section" => i < self.sections.len(),
            "pedestal" => i < self.bearings.len() && self.bearings[i].pedestal.is_some(),
            _ => i < self.count(kind),
        }
    }

    pub fn mass(&self) -> f64 {
        self.sections.iter().map(Section::mass).sum::<f64>() + self.discs.iter().map(|d| d.mass).sum::<f64>()
    }

    // --------------------------------------------------------- editing
    pub fn with_part(&self, part: AnyPart) -> Rotor {
        let mut r = self.clone();
        match part {
            AnyPart::Disc(d) => r.discs.push(d),
            AnyPart::Bearing(b) => r.bearings.push(b),
            AnyPart::Seal(s) => r.seals.push(s),
        }
        r
    }

    pub fn replace_part(&self, i: usize, part: AnyPart) -> Rotor {
        let mut r = self.clone();
        match part {
            AnyPart::Disc(d) => r.discs[i] = d,
            AnyPart::Bearing(b) => r.bearings[i] = b,
            AnyPart::Seal(s) => r.seals[i] = s,
        }
        r
    }

    pub fn without_part(&self, kind: &str, i: usize) -> Rotor {
        let mut r = self.clone();
        match kind {
            "disc" => {
                r.discs.remove(i);
            }
            "bearing" => {
                r.bearings.remove(i);
            }
            "seal" => {
                r.seals.remove(i);
            }
            _ => {}
        }
        r
    }

    /// The part of `kind` nearest z within `reach`.
    pub fn part_at(&self, kind: &str, z: f64, reach: f64) -> Option<usize> {
        let (mut best, mut near) = (None, reach);
        for (i, p) in self.part_zs(kind).iter().enumerate() {
            if (p - z).abs() <= near {
                best = Some(i);
                near = (p - z).abs();
            }
        }
        best
    }

    /// Every part at move(z), those it gives None dropped.
    fn moved(&self, f: impl Fn(f64) -> Option<f64>) -> Rotor {
        let mut r = self.clone();
        r.discs = self
            .discs
            .iter()
            .filter_map(|p| f(p.z).map(|z| Disc { z, ..p.clone() }))
            .collect();
        r.bearings = self
            .bearings
            .iter()
            .filter_map(|p| f(p.z).map(|z| Bearing { z, ..*p }))
            .collect();
        r.seals = self
            .seals
            .iter()
            .filter_map(|p| f(p.z).map(|z| Seal { z, ..*p }))
            .collect();
        r
    }

    /// Section k swapped for `section`; if its length changes, the parts on it stretch with it and those past it
    /// move along.
    pub fn replace_section(&self, k: usize, section: Section) -> Rotor {
        let ends = self.ends();
        let (a, b) = (ends[k], ends[k + 1]);
        let grow = section.length - (b - a);
        let scale = section.length / (b - a);
        let mut rotor = self.clone();
        rotor.sections[k] = section;
        if grow == 0.0 {
            return rotor;
        }
        rotor.moved(|z| {
            Some(if z > b + GAP {
                z + grow
            } else if z > a + GAP {
                a + (z - a) * scale
            } else {
                z
            })
        })
    }

    /// A section added at the right-hand end (a copy of the last one by default).
    pub fn with_section(&self, section: Option<Section>) -> Rotor {
        let new = section.unwrap_or_else(|| self.sections.last().copied().unwrap_or_default());
        let mut r = self.clone();
        r.sections.push(new);
        r
    }

    /// Section k taken out: the parts on it go with it, those past it move back.
    pub fn without_section(&self, k: usize) -> Rotor {
        let ends = self.ends();
        let (a, b) = (ends[k], ends[k + 1]);
        let last = self.sections.len() - 1;
        let mut rotor = self.clone();
        rotor.sections.remove(k);
        rotor.moved(|z| {
            if z >= b - GAP && k < last {
                Some(z - (b - a))
            } else if z <= a + GAP && k > 0 {
                Some(z)
            } else {
                None
            }
        })
    }

    /// Section k cut in two at z (its elements shared out by length).
    pub fn split(&self, k: usize, z: f64) -> Rotor {
        let ends = self.ends();
        let (a, b) = (ends[k], ends[k + 1]);
        if !(a + GAP < z && z < b - GAP) {
            return self.clone();
        }
        let s = self.sections[k];
        let left = (round_even(s.elements as f64 * (z - a) / (b - a)) as usize).max(1);
        let right = s.elements.saturating_sub(left).max(1);
        let mut r = self.clone();
        r.sections.splice(
            k..=k,
            [
                Section {
                    length: z - a,
                    elements: left,
                    ..s
                },
                Section {
                    length: b - z,
                    elements: right,
                    ..s
                },
            ],
        );
        r
    }

    // --------------------------------------------------------- the mesh
    /// (z of every node, the section each element is in).
    fn mesh(&self) -> (Vec<f64>, Vec<usize>) {
        if self.sections.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let ends = self.ends();
        let mut stops: Vec<f64> = PART_KINDS.iter().flat_map(|k| self.part_zs(k)).collect();
        stops.sort_by(f64::total_cmp);
        stops.dedup();
        let (mut z, mut owner) = (vec![0.0], Vec::new());
        for (k, s) in self.sections.iter().enumerate() {
            let (a, b) = (ends[k], ends[k + 1]);
            let mut cuts = vec![a];
            cuts.extend(stops.iter().copied().filter(|w| a + GAP < *w && *w < b - GAP));
            cuts.push(b);
            for w in cuts.windows(2) {
                let (z0, z1) = (w[0], w[1]);
                let n = (round_even(s.elements as f64 * (z1 - z0) / (b - a)) as usize).max(1);
                z.extend(&linspace(z0, z1, n)[1..]);
                owner.extend(std::iter::repeat_n(k, n));
            }
        }
        (z, owner)
    }

    pub fn nodes(&self) -> Vec<f64> {
        self.mesh().0
    }

    /// The section each element is in.
    pub fn element_sections(&self) -> Vec<usize> {
        self.mesh().1
    }

    /// The shaft's DOFs, 4 a node: the pedestals' come after.
    pub fn n_shaft(&self) -> usize {
        4 * self.nodes().len()
    }

    /// The bearings on a pedestal, in order: the k-th one's DOFs are n_shaft + 2k and the next.
    pub fn pedestals(&self) -> Vec<usize> {
        (0..self.bearings.len())
            .filter(|i| self.bearings[*i].pedestal.is_some())
            .collect()
    }

    /// Bearing `bearing`'s pedestal's x_p DOF (y_p is the next), None if it's on the ground.
    pub fn pedestal_dof(&self, bearing: usize) -> Option<usize> {
        let p = self.pedestals();
        p.iter().position(|b| *b == bearing).map(|k| self.n_shaft() + 2 * k)
    }

    pub fn n_dof(&self) -> usize {
        self.n_shaft() + 2 * self.pedestals().len()
    }

    /// What moves in the plane: every node, then every pedestal.
    pub fn points(&self) -> usize {
        self.nodes().len() + self.pedestals().len()
    }

    /// The x and the y DOFs of every point: each node's, then each pedestal's.
    pub fn translations(&self) -> (Vec<usize>, Vec<usize>) {
        let (n, k) = (self.n_shaft(), self.pedestals().len());
        let xs: Vec<usize> = (0..n).step_by(4).chain((0..k).map(|i| n + 2 * i)).collect();
        let ys = xs.iter().map(|x| if *x < n { x + 2 } else { x + 1 }).collect();
        (xs, ys)
    }

    /// The x plane's DOFs (each node's [x, θx], then each pedestal's x_p) and the y plane's beside them.
    pub fn planes(&self) -> (Vec<usize>, Vec<usize>) {
        let (mut x, mut y) = plane_dofs(self.nodes().len());
        let n = self.n_shaft();
        for k in 0..self.pedestals().len() {
            x.push(n + 2 * k);
            y.push(n + 2 * k + 1);
        }
        (x, y)
    }

    /// The node at z (the nearest, the first of a tie).
    pub fn node_at(&self, z: f64) -> usize {
        let nodes = self.nodes();
        let mut best = 0;
        for (i, w) in nodes.iter().enumerate() {
            if (w - z).abs() < (nodes[best] - z).abs() {
                best = i;
            }
        }
        best
    }

    /// An error if it can't be worked out.
    pub fn check(&self) -> Result<()> {
        if self.sections.is_empty() {
            return Err("There's no shaft: add a section.".into());
        }
        for s in &self.sections {
            if s.length <= 0.0 || s.outer <= 0.0 || !(0.0 <= s.inner && s.inner < s.outer) {
                return Err("Every section needs a length, and a bore smaller than its diameter.".into());
            }
        }
        let top = self.length();
        for kind in PART_KINDS {
            for z in self.part_zs(kind) {
                if !(-GAP <= z && z <= top + GAP) {
                    return Err(format!(
                        "A {kind} is off the shaft (at z = {} m; the shaft is {} m).",
                        g4(z),
                        g4(top)
                    ));
                }
            }
        }
        let mut zs: Vec<f64> = self.bearings.iter().map(|b| (b.z * 1e9).round() / 1e9).collect();
        let n = zs.len();
        zs.sort_by(f64::total_cmp);
        zs.dedup();
        if zs.len() < n {
            return Err("Two bearings are at the same place: take one away.".into());
        }
        for b in &self.bearings {
            if let Some(p) = b.pedestal
                && !(p.mx.min(p.my).min(p.kx).min(p.ky) > 0.0 && p.cx.min(p.cy) >= 0.0)
            {
                return Err(
                    "A pedestal needs a mass and a stiffness to the ground each way, and no negative damping.".into(),
                );
            }
        }
        let nodes = self.nodes().len();
        if nodes > MAX_NODES {
            return Err(format!(
                "The mesh has {nodes} nodes, more than {MAX_NODES}: use fewer elements."
            ));
        }
        Ok(())
    }
}

/// `f"{x:.4g}"`.
fn g4(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    let e = x.abs().log10().floor() as i32;
    if (-5..4).contains(&e) {
        let decimals = (3 - e).max(0) as usize;
        let s = format!("{x:.decimals$}");
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    } else {
        number(x, 4)
    }
}

/// x3, θy3 (node 3's); a pedestal's xp2, yp2 (bearing 2's).
pub fn dof_label(rotor: &Rotor, dof: usize) -> String {
    let n = rotor.n_shaft();
    if dof < n {
        return format!("{}{}", DOF_NAMES[dof % 4], dof / 4 + 1);
    }
    let k = (dof - n) / 2;
    format!(
        "{}p{}",
        if (dof - n).is_multiple_of(2) { "x" } else { "y" },
        rotor.pedestals()[k] + 1
    )
}

/// The x plane's DOFs [x, θx] node by node, and the y plane's [y, θy] beside them.
pub fn plane_dofs(n_nodes: usize) -> (Vec<usize>, Vec<usize>) {
    let x: Vec<usize> = (0..n_nodes).flat_map(|i| [4 * i, 4 * i + 1]).collect();
    let y = x.iter().map(|d| d + 2).collect();
    (x, y)
}

// ------------------------------------------------------------------ assembly

/// One element's share of the matrices, on its `dofs`: a shaft element, a disk, a bearing, a seal or a pedestal.
#[derive(Clone, Debug)]
pub struct Part {
    pub owner: Selection,
    pub label: String,
    pub dofs: Vec<usize>,
    pub m: Mat<f64>,
    pub k: Mat<f64>,
    pub c: Mat<f64>,
    pub g: Mat<f64>,
    /// The skew stiffness per unit speed (a seal's λc).
    pub h: Mat<f64>,
    /// An oil film and its load (N): K and C come with the speed.
    pub film: Option<(JournalBearing, f64)>,
    /// A Timoshenko element's φ.
    pub phi: f64,
    /// A shaft element's.
    pub length: f64,
}

fn two(a: [[f64; 2]; 2]) -> Mat<f64> {
    Mat::from_fn(2, 2, |i, j| a[i][j])
}

impl Part {
    pub fn stiffness(&self, omega: f64) -> Mat<f64> {
        if let Some((film, load)) = self.film {
            return &self.k + across(&two(film_state(&film, load, omega).k), self.dofs.len() == 4);
        }
        &self.k + faer::Scale(omega) * &self.h
    }

    pub fn damping(&self, omega: f64) -> Mat<f64> {
        if let Some((film, load)) = self.film {
            return &self.c + across(&two(film_state(&film, load, omega).c), self.dofs.len() == 4);
        }
        self.c.clone()
    }
}

/// A bearing's 2 × 2 on the journal's [x, y]; on a pedestal, acting across the gap: on [x, y, x_p, y_p].
pub fn across(k: &Mat<f64>, pedestal: bool) -> Mat<f64> {
    if !pedestal {
        return k.clone();
    }
    Mat::from_fn(4, 4, |i, j| {
        let s = if (i < 2) == (j < 2) { 1.0 } else { -1.0 };
        s * k[(i % 2, j % 2)]
    })
}

/// A bearing's DOFs: its journal's x and y, and its pedestal's after, if it has one.
pub fn gap_dofs(journal: usize, pedestal: Option<usize>) -> Vec<usize> {
    match pedestal {
        None => vec![journal, journal + 2],
        Some(p) => vec![journal, journal + 2, p, p + 1],
    }
}

/// The film's state at speed Ω under `load` (its sign only mirrors where the journal sits).
pub fn film_state(film: &JournalBearing, load: f64, omega: f64) -> BearingState {
    film.with_load(load.abs()).on_rotor(omega)
}

fn place(a: &mut Mat<f64>, dofs: &[usize], block: &Mat<f64>) {
    for (p, &i) in dofs.iter().enumerate() {
        for (q, &j) in dofs.iter().enumerate() {
            a[(i, j)] += block[(p, q)];
        }
    }
}

/// The row that reads a magnet's gap on one axis from q (n): the journal's displacement less its pedestal's.
pub fn gap_row(n: usize, journal: usize, pedestal: Option<usize>) -> Vec<f64> {
    let mut row = vec![0.0; n];
    row[journal] = 1.0;
    if let Some(p) = pedestal {
        row[p] = -1.0;
    }
    row
}

/// A Ritz basis for the displacements, q = T p (n_dof × size): see `Assembly::basis`.
#[derive(Clone, Debug)]
pub struct Basis {
    pub t: Mat<f64>,
}

/// An oil film in the assembly: (the journal's x DOF, its pedestal's, the film, its load).
pub type FilmAt = (usize, Option<usize>, JournalBearing, f64);
/// A magnet's axis: (the journal's DOF, its pedestal's on that axis, its bearing).
pub type AxisAt = (usize, Option<usize>, MagneticBearing);

/// The rotor's matrices without the speed's terms, on every node's [x, θx, y, θy]: see `stiffness`.
#[derive(Clone, Debug)]
pub struct Assembly {
    pub rotor: Rotor,
    pub m: Mat<f64>,
    pub k: Mat<f64>,
    pub c: Mat<f64>,
    pub g: Mat<f64>,
    pub h: Mat<f64>,
    pub parts: Vec<Part>,
    /// Each bearing's share of the weight (N, up).
    pub loads: Vec<f64>,
    pub films: Vec<FilmAt>,
    pub axes: Vec<AxisAt>,
    mass_inverse: Mat<f64>,
}

fn inverse(m: &Mat<f64>) -> Mat<f64> {
    let n = m.nrows();
    m.partial_piv_lu().solve(Mat::<f64>::identity(n, n))
}

fn transpose(a: &Mat<f64>) -> Mat<f64> {
    a.transpose().to_owned()
}

impl Assembly {
    pub fn n(&self) -> usize {
        self.m.nrows()
    }

    /// K + Ω H + the films' K_f(Ω).
    pub fn stiffness(&self, omega: f64) -> Mat<f64> {
        let mut k = &self.k + faer::Scale(omega) * &self.h;
        for (d, p, film, load) in &self.films {
            let b = across(&two(film_state(film, *load, omega).k), p.is_some());
            place(&mut k, &gap_dofs(*d, *p), &b);
        }
        k
    }

    /// C + the films' C_f(Ω) (without the gyroscopic Ω G).
    pub fn damping(&self, omega: f64) -> Mat<f64> {
        let mut c = self.c.clone();
        for (d, p, film, load) in &self.films {
            let b = across(&two(film_state(film, *load, omega).c), p.is_some());
            place(&mut c, &gap_dofs(*d, *p), &b);
        }
        c
    }

    pub fn n_control(&self) -> usize {
        self.axes.iter().map(|(_, _, m)| m.n_states()).sum()
    }

    pub fn n_states(&self) -> usize {
        2 * self.n() + self.n_control()
    }

    pub fn mass_inverse(&self) -> &Mat<f64> {
        &self.mass_inverse
    }

    /// A(Ω) for z = [q, q', x_c], or with a basis T for z = [p, p', x_c], q = T p.
    pub fn state_matrix(&self, omega: f64, basis: Option<&Basis>) -> Mat<f64> {
        let mut m = self.m.clone();
        let mut k = self.stiffness(omega);
        let mut c = self.damping(omega) + faer::Scale(omega) * &self.g;
        if let Some(b) = basis {
            let tt = transpose(&b.t);
            m = &tt * &m * &b.t;
            k = &tt * &k * &b.t;
            c = &tt * &c * &b.t;
        }
        let minv = match basis {
            None => self.mass_inverse.clone(),
            Some(_) => inverse(&m),
        };
        let n = m.nrows();
        let size = 2 * n + self.n_control();
        let mut a = Mat::<f64>::zeros(size, size);
        let (mk, mc) = (&minv * &k, &minv * &c);
        for i in 0..n {
            a[(i, n + i)] = 1.0;
            for j in 0..n {
                a[(n + i, j)] = -mk[(i, j)];
                a[(n + i, n + j)] = -mc[(i, j)];
            }
        }
        let mut s = 2 * n;
        for (d, p, mag) in &self.axes {
            let (ac, bc, cc) = mag.state_space();
            let full = gap_row(self.n(), *d, *p);
            let row: Vec<f64> = match basis {
                None => full,
                Some(b) => (0..n)
                    .map(|j| (0..self.n()).map(|i| full[i] * b.t[(i, j)]).sum())
                    .collect(),
            };
            let minv_row: Vec<f64> = (0..n).map(|i| (0..n).map(|j| minv[(i, j)] * row[j]).sum()).collect();
            let gain = mag.current_gain();
            for (p, arow) in ac.iter().enumerate() {
                for (q, v) in arow.iter().enumerate() {
                    a[(s + p, s + q)] = *v;
                }
                for j in 0..n {
                    a[(s + p, j)] = bc[p] * row[j];
                }
            }
            for i in 0..n {
                for (q, cq) in cc.iter().enumerate() {
                    a[(n + i, s + q)] += minv_row[i] * (-gain * cq);
                }
            }
            s += bc.len();
        }
        a
    }

    /// The lowest `size` undamped modes of a symmetric stand-in, as a Ritz basis (None: too few DOFs to need one),
    /// with the vectors `keep` added, mass-orthonormal.
    pub fn basis(&self, omega: f64, size: usize, keep: &[Vec<f64>]) -> Option<Basis> {
        let n = self.n();
        if n <= size {
            return None;
        }
        let mut k = Mat::from_fn(n, n, |i, j| 0.5 * (self.k[(i, j)] + self.k[(j, i)]));
        for (d, p, film, load) in &self.films {
            let f = film_state(film, *load, omega).k;
            let sym = two([
                [f[0][0], 0.5 * (f[0][1] + f[1][0])],
                [0.5 * (f[0][1] + f[1][0]), f[1][1]],
            ]);
            place(&mut k, &gap_dofs(*d, *p), &across(&sym, p.is_some()));
        }
        for (d, p, mag) in &self.axes {
            let row = gap_row(n, *d, *p);
            let s = mag.current_gain() * mag.kp;
            for i in 0..n {
                for j in 0..n {
                    k[(i, j)] += s * row[i] * row[j];
                }
            }
        }
        let (_, phi) = generalized_eigen(&kmat(&k), &kmat(&self.m));
        let t = Mat::from_fn(n, size, |i, j| phi.at(i, j));
        Some(Basis {
            t: if keep.is_empty() {
                t
            } else {
                spanning(&t, &self.m, keep)
            },
        })
    }

    /// The slowest undamped mode of the stiffness's symmetric part at speed Ω (rad/s; 0 if it isn't held).
    pub fn lowest_frequency(&self, omega: f64, basis: Option<&Basis>) -> f64 {
        let k = self.stiffness(omega);
        let ks = Mat::from_fn(k.nrows(), k.ncols(), |i, j| 0.5 * (k[(i, j)] + k[(j, i)]));
        let (kr, mr) = match basis {
            None => (ks, self.m.clone()),
            Some(b) => {
                let tt = transpose(&b.t);
                (&tt * &ks * &b.t, &tt * &self.m * &b.t)
            }
        };
        let (w2, _) = generalized_eigen(&kmat(&kr), &kmat(&mr));
        let top = w2.iter().copied().fold(0.0, f64::max).max(1.0);
        let least = w2
            .iter()
            .copied()
            .filter(|w| *w > 1e-9 * top)
            .fold(f64::INFINITY, f64::min);
        if least.is_finite() { least.sqrt() } else { 0.0 }
    }
}

fn kmat(a: &Mat<f64>) -> KMat {
    let mut k = KMat::zeros(a.nrows(), a.ncols());
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            k.set(i, j, a[(i, j)]);
        }
    }
    k
}

/// T with `vectors` added, mass-orthonormal (TᵀMT = I), those already in its span (or zero) left out: Gram–Schmidt
/// in M's inner product, twice over, each vector at its own scale first (`_spanning`'s QR, its kept columns).
fn spanning(t: &Mat<f64>, m: &Mat<f64>, vectors: &[Vec<f64>]) -> Mat<f64> {
    let n = t.nrows();
    let inner = |a: &[f64], b: &[f64]| -> f64 {
        (0..n)
            .map(|i| a[i] * (0..n).map(|j| m[(i, j)] * b[j]).sum::<f64>())
            .sum()
    };
    let mut cols: Vec<Vec<f64>> = (0..t.ncols()).map(|j| (0..n).map(|i| t[(i, j)]).collect()).collect();
    for v in vectors {
        let size = inner(v, v).sqrt();
        if size <= 0.0 {
            continue;
        }
        let mut r: Vec<f64> = v.iter().map(|x| x / size).collect();
        for _ in 0..2 {
            for q in &cols {
                let s = inner(q, &r);
                r.iter_mut().zip(q).for_each(|(a, b)| *a -= s * b);
            }
        }
        let left = inner(&r, &r).sqrt();
        if left > 1e-9 {
            cols.push(r.iter().map(|x| x / left).collect());
        }
    }
    Mat::from_fn(n, cols.len(), |i, j| cols[j][i])
}

/// The matrices, element by element (an error if the rotor can't be worked out).
pub fn assemble(rotor: &Rotor) -> Result<Assembly> {
    rotor.check()?;
    let z = rotor.nodes();
    let n = rotor.n_dof();
    let zeros = || Mat::<f64>::zeros(n, n);
    let (mut m, mut k, mut c, mut g, mut h) = (zeros(), zeros(), zeros(), zeros(), zeros());
    let mut parts: Vec<Part> = Vec::new();
    let timoshenko = rotor.theory == Theory::Timoshenko;
    for (e, &sk) in rotor.element_sections().iter().enumerate() {
        let s = rotor.sections[sk];
        let l = z[e + 1] - z[e];
        let mat = s.material;
        let (kb, mt, mr, phi) = bending_matrices(
            mat.e,
            mat.g(),
            mat.rho,
            s.area(),
            s.inertia(),
            s.kappa(),
            l,
            timoshenko,
            true,
        );
        let x = [4 * e, 4 * e + 1, 4 * e + 4, 4 * e + 5];
        let y = x.map(|d| d + 2);
        let mut dofs: Vec<usize> = x.iter().chain(&y).copied().collect();
        dofs.sort();
        let lx: Vec<usize> = x.iter().map(|d| dofs.iter().position(|q| q == d).unwrap()).collect();
        let ly: Vec<usize> = y.iter().map(|d| dofs.iter().position(|q| q == d).unwrap()).collect();
        let (mut lm, mut lk, mut lg, mut skew) = (
            Mat::<f64>::zeros(8, 8),
            Mat::<f64>::zeros(8, 8),
            Mat::<f64>::zeros(8, 8),
            Mat::<f64>::zeros(8, 8),
        );
        for own in [&lx, &ly] {
            for p in 0..4 {
                for q in 0..4 {
                    lk[(own[p], own[q])] += kb.at(p, q);
                    lm[(own[p], own[q])] += mt.at(p, q) + mr.at(p, q);
                }
            }
        }
        for p in 0..4 {
            for q in 0..4 {
                lg[(lx[p], ly[q])] += 2.0 * mr.at(p, q);
                lg[(ly[p], lx[q])] -= 2.0 * mr.at(p, q);
                skew[(lx[p], ly[q])] += rotor.internal * kb.at(p, q);
                skew[(ly[p], lx[q])] -= rotor.internal * kb.at(p, q);
            }
        }
        let damp = faer::Scale(rotor.internal) * &lk;
        parts.push(Part {
            owner: ("section", sk),
            label: format!("Element {}", e + 1),
            dofs,
            m: lm,
            k: lk,
            c: damp,
            g: lg,
            h: skew,
            film: None,
            phi,
            length: l,
        });
    }
    let four = || Mat::<f64>::zeros(4, 4);
    for (i, d) in rotor.discs.iter().enumerate() {
        let j = rotor.node_at(d.z);
        let diag = [d.mass, d.id, d.mass, d.id];
        let mut gd = four();
        gd[(1, 3)] = d.ip;
        gd[(3, 1)] = -d.ip;
        parts.push(Part {
            owner: ("disc", i),
            label: format!("Disk {}", i + 1),
            dofs: (0..4).map(|q| 4 * j + q).collect(),
            m: Mat::from_fn(4, 4, |p, q| if p == q { diag[p] } else { 0.0 }),
            k: four(),
            c: four(),
            g: gd,
            h: four(),
            film: None,
            phi: 0.0,
            length: 0.0,
        });
    }
    let eye2 = |v: f64| Mat::from_fn(2, 2, |p, q| if p == q { v } else { 0.0 });
    for (i, s) in rotor.seals.iter().enumerate() {
        let j = rotor.node_at(s.z);
        parts.push(Part {
            owner: ("seal", i),
            label: format!("Seal {}", i + 1),
            dofs: vec![4 * j, 4 * j + 2],
            m: eye2(s.mass),
            k: eye2(s.k),
            c: eye2(s.c),
            g: Mat::zeros(2, 2),
            h: two([[0.0, s.swirl * s.c], [-s.swirl * s.c, 0.0]]),
            film: None,
            phi: 0.0,
            length: 0.0,
        });
    }
    for part in &parts {
        place(&mut m, &part.dofs, &part.m);
        place(&mut k, &part.dofs, &part.k);
        place(&mut c, &part.dofs, &part.c);
        place(&mut g, &part.dofs, &part.g);
        place(&mut h, &part.dofs, &part.h);
    }
    let loads = if rotor.bearings.iter().any(|b| b.kind == BearingKind::Film) {
        loads(rotor, &m, &k)?
    } else {
        vec![0.0; rotor.bearings.len()]
    };
    let (mut films, mut axes) = (Vec::new(), Vec::new());
    for (i, (b, w)) in rotor.bearings.iter().zip(&loads).enumerate() {
        let j = rotor.node_at(b.z);
        let p = rotor.pedestal_dof(i);
        let dofs = gap_dofs(4 * j, p);
        let (ks, cs) = b.springs();
        let (kb, cb) = (across(&ks, p.is_some()), across(&cs, p.is_some()));
        let nd = dofs.len();
        parts.push(Part {
            owner: ("bearing", i),
            label: format!("Bearing {}", i + 1),
            dofs: dofs.clone(),
            m: Mat::zeros(nd, nd),
            k: kb.clone(),
            c: cb.clone(),
            g: Mat::zeros(nd, nd),
            h: Mat::zeros(nd, nd),
            film: (b.kind == BearingKind::Film).then_some((b.film, *w)),
            phi: 0.0,
            length: 0.0,
        });
        place(&mut k, &dofs, &kb);
        place(&mut c, &dofs, &cb);
        match b.kind {
            BearingKind::Film => films.push((4 * j, p, b.film, *w)),
            BearingKind::Magnet => {
                axes.push((4 * j, p, b.magnet));
                axes.push((4 * j + 2, p.map(|p| p + 1), b.magnet));
            }
            BearingKind::Springs => {}
        }
        if let (Some(ped), Some(p)) = (b.pedestal, p) {
            let (mp, kp, cp) = ped.matrices();
            parts.push(Part {
                owner: ("pedestal", i),
                label: format!("Pedestal {}", i + 1),
                dofs: vec![p, p + 1],
                m: mp.clone(),
                k: kp.clone(),
                c: cp.clone(),
                g: Mat::zeros(2, 2),
                h: Mat::zeros(2, 2),
                film: None,
                phi: 0.0,
                length: 0.0,
            });
            place(&mut m, &[p, p + 1], &mp);
            place(&mut k, &[p, p + 1], &kp);
            place(&mut c, &[p, p + 1], &cp);
        }
    }
    let mass_inverse = inverse(&m);
    Ok(Assembly {
        rotor: rotor.clone(),
        m,
        k,
        c,
        g,
        h,
        parts,
        loads,
        films,
        axes,
        mass_inverse,
    })
}

/// Each bearing's share of the weight (N, up) with every bearing held: worked out in the y plane.
fn loads(rotor: &Rotor, m: &Mat<f64>, k: &Mat<f64>) -> Result<Vec<f64>> {
    if rotor.gravity == 0.0 {
        return Ok(vec![0.0; rotor.bearings.len()]);
    }
    if rotor.bearings.len() < 2 {
        return Err("An oil film needs the rotor to rest on two bearings or more, to know its load.".into());
    }
    let (_, iy) = plane_dofs(rotor.nodes().len());
    let ny = iy.len();
    let my = Mat::from_fn(ny, ny, |i, j| m[(iy[i], iy[j])]);
    let ky = Mat::from_fn(ny, ny, |i, j| k[(iy[i], iy[j])]);
    let f: Vec<f64> = (0..ny)
        .map(|i| -rotor.gravity * (0..ny).step_by(2).map(|j| my[(i, j)]).sum::<f64>())
        .collect();
    let held: Vec<usize> = rotor.bearings.iter().map(|b| 2 * rotor.node_at(b.z)).collect();
    let free: Vec<usize> = (0..ny).filter(|d| !held.contains(d)).collect();
    let kf = Mat::from_fn(free.len(), free.len(), |i, j| ky[(free[i], free[j])]);
    let rhs = Mat::from_fn(free.len(), 1, |i, _| f[free[i]]);
    let sol = kf.partial_piv_lu().solve(rhs);
    let mut q = vec![0.0; ny];
    for (i, d) in free.iter().enumerate() {
        q[*d] = sol[(i, 0)];
    }
    Ok(held
        .iter()
        .map(|&h| (0..ny).map(|j| ky[(h, j)] * q[j]).sum::<f64>() - f[h])
        .collect())
}

// ------------------------------------------------------------------ modes at a speed

/// The rotor's damped modes at one speed, slowest first (one per conjugate pair).
#[derive(Clone, Debug)]
pub struct WhirlModes {
    /// rad/s
    pub omega: f64,
    /// Damped natural frequencies.
    pub hz: Vec<f64>,
    /// -Re λ / |λ|
    pub zeta: Vec<f64>,
    /// > 0 forward, < 0 backward.
    pub whirl: Vec<f64>,
    /// n_dof × modes: q = Re(shape e^{iωt}), its largest translation 1.
    pub shapes: Mat<c64>,
    /// Roots at 0: the rotor isn't held (each free motion counts twice).
    pub rigid: usize,
    /// The other real roots (rad/s, < 0 if they decay), fastest growing first.
    pub roots: Vec<f64>,
}

impl WhirlModes {
    /// δ = 2πζ/√(1 - ζ²).
    pub fn log_dec(&self) -> Vec<f64> {
        self.zeta.iter().map(|z| log_decrement(*z)).collect()
    }

    /// Mode `k`'s shape.
    pub fn shape(&self, k: usize) -> Vec<c64> {
        (0..self.shapes.nrows()).map(|i| self.shapes[(i, k)]).collect()
    }
}

/// One plane's mass matrix, the mean of the two.
fn plane_mass(assembly: &Assembly, ix: &[usize], iy: &[usize]) -> Mat<f64> {
    let p = ix.len();
    Mat::from_fn(p, p, |i, j| {
        0.5 * (assembly.m[(ix[i], ix[j])] + assembly.m[(iy[i], iy[j])])
    })
}

fn form(mp: &Mat<f64>, v: &[c64], w: &[c64]) -> c64 {
    let p = mp.nrows();
    (0..p)
        .map(|i| (0..p).map(|j| v[i].conj() * w[j] * mp[(i, j)]).sum::<c64>())
        .sum()
}

/// +1 a circular forward whirl, -1 backward, 0 a straight line, for each column of Q (n × modes).
pub fn whirl_ratio(assembly: &Assembly, q: &Mat<c64>) -> Vec<f64> {
    let (ix, iy) = assembly.rotor.planes();
    let mp = plane_mass(assembly, &ix, &iy);
    (0..q.ncols())
        .map(|k| {
            let x: Vec<c64> = ix.iter().map(|i| q[(*i, k)]).collect();
            let y: Vec<c64> = iy.iter().map(|i| q[(*i, k)]).collect();
            let num = 2.0 * form(&mp, &y, &x).im;
            let den = (form(&mp, &x, &x) + form(&mp, &y, &y)).re;
            if den > 0.0 { num / den } else { 0.0 }
        })
        .collect()
}

/// Within each group of repeated eigenvalues, the purely forward and backward combinations.
fn circularize(assembly: &Assembly, lam: &[c64], vec: &mut Mat<c64>) -> Result<()> {
    let (ix, iy) = assembly.rotor.planes();
    let mp = plane_mass(assembly, &ix, &iy);
    let mut i = 0;
    while i < lam.len() {
        let mut j = i + 1;
        while j < lam.len() && (lam[j] - lam[i]).norm() <= REPEATED * lam[i].norm() {
            j += 1;
        }
        let g = j - i;
        if g > 1 {
            let parts: Vec<(Vec<c64>, Vec<c64>)> = (i..j)
                .map(|k| {
                    (
                        ix.iter().map(|r| vec[(*r, k)]).collect(),
                        iy.iter().map(|r| vec[(*r, k)]).collect(),
                    )
                })
                .collect();
            let forms = |hermit: bool| {
                Mat::<c64>::from_fn(g, g, |p, q| {
                    let ((xp, yp), (xq, yq)) = (&parts[p], &parts[q]);
                    if hermit {
                        // the Python's Hf: i yᴴ mp x - i xᴴ mp y, negative on a forward whirl, so it comes first
                        c64::new(0.0, 1.0) * (form(&mp, yp, xq) - form(&mp, xp, yq))
                    } else {
                        form(&mp, xp, xq) + form(&mp, yp, yq)
                    }
                })
            };
            let (hf, df) = (forms(true), forms(false));
            let de = df
                .self_adjoint_eigen(Side::Lower)
                .map_err(|e| format!("circular whirls: {e:?}"))?;
            let w = Mat::<c64>::from_fn(g, g, |p, q| de.U()[(p, q)] / de.S()[q].re.sqrt());
            let cm = w.adjoint() * &hf * &w;
            let ce = cm
                .self_adjoint_eigen(Side::Lower)
                .map_err(|e| format!("circular whirls: {e:?}"))?;
            let coef = &w * ce.U();
            let old = Mat::<c64>::from_fn(vec.nrows(), g, |r, p| vec[(r, i + p)]);
            let new = &old * &coef;
            for r in 0..vec.nrows() {
                for p in 0..g {
                    vec[(r, i + p)] = new[(r, p)];
                }
            }
        }
        i = j;
    }
    Ok(())
}

/// The repeated groups refined (`refine`): the lowest this many, the sweeps' branches and the modes table's rows.
pub const REFINED: usize = 16;

/// Z(s) = K(Ω) + s (C(Ω) + Ω G) + s² M + the magnets' k_i G_c(s) on their axes: the dynamic stiffness, in the basis'
/// coordinates if one is given.
fn dynamic(assembly: &Assembly, omega: f64, s: c64, basis: Option<&Basis>) -> Mat<c64> {
    let a = assembly;
    let n = a.n();
    let (k, c) = (a.stiffness(omega), a.damping(omega));
    let mut z = Mat::<c64>::from_fn(n, n, |i, j| {
        s * s * a.m[(i, j)] + s * (c[(i, j)] + omega * a.g[(i, j)]) + k[(i, j)]
    });
    for (d, pd, m) in &a.axes {
        let row = gap_row(n, *d, *pd);
        let g = m.gain(s) * m.current_gain();
        for (i, ri) in row.iter().enumerate() {
            for (j, rj) in row.iter().enumerate() {
                if *ri != 0.0 && *rj != 0.0 {
                    z[(i, j)] += g * (ri * rj);
                }
            }
        }
    }
    match basis {
        None => z,
        Some(b) => {
            let t = Mat::<c64>::from_fn(n, b.t.ncols(), |i, j| c64::new(b.t[(i, j)], 0.0));
            t.adjoint() * &z * &t
        }
    }
}

/// A repeated group's displacement shapes, made again from its eigenspace: the eigensolver's vectors for an
/// eigenvalue repeated to round-off (a round rotor's pair) span it only to about 1e-3, nearly parallel at worst,
/// which leaves their circular whirls 1e-4 off ±1. One solve with the dynamic stiffness just off the eigenvalue,
/// Z(σ)⁻¹ B, from fixed starting vectors B, lands in the group's shapes to round-off (its pull 1/|λ - σ|, the other
/// modes' 1/gap). The lowest `REFINED` groups, which is what's drawn and swept.
fn refine(assembly: &Assembly, omega: f64, basis: Option<&Basis>, lam: &[c64], q: &mut Mat<c64>) {
    let mut i = 0;
    let mut groups = 0;
    while i < lam.len() && groups < REFINED {
        let mut j = i + 1;
        while j < lam.len() && (lam[j] - lam[i]).norm() <= REPEATED * lam[i].norm() {
            j += 1;
        }
        let g = j - i;
        if g > 1 {
            let sigma = lam[i] + c64::new(1e-9 * lam[i].norm(), 0.0);
            let z = dynamic(assembly, omega, sigma, basis);
            let size = z.nrows();
            let start = Mat::<c64>::from_fn(size, g, |r, k| {
                let (r, k) = (r as f64, k as f64);
                c64::new((1.3 * r + 0.7 * k + 1.0).sin(), (0.9 * r + 1.7 * k + 0.3).cos())
            });
            let x = z.partial_piv_lu().solve(start);
            let x = match basis {
                None => x,
                Some(b) => Mat::<c64>::from_fn(b.t.nrows(), b.t.ncols(), |r, c| c64::new(b.t[(r, c)], 0.0)) * x,
            };
            for k in 0..g {
                let norm = (0..x.nrows()).map(|r| x[(r, k)].norm_sqr()).sum::<f64>().sqrt();
                for r in 0..q.nrows() {
                    q[(r, i + k)] = x[(r, k)] / norm;
                }
            }
        }
        groups += 1;
        i = j;
    }
}

/// The eigenvalues and eigenvectors of A, balanced first as LAPACK's `geev` is: a rotor's state matrix is scaled
/// far apart (stiff bearings against light rotary inertia), and faer's solver unbalanced splits its repeated pairs
/// by 1e-5. A repeated pair's vectors it leaves to `refine`.
fn eigen(a: &Mat<f64>) -> Result<(Vec<c64>, Mat<c64>)> {
    let n = a.nrows();
    let (b, d) = balanced(&kmat(a));
    let b = Mat::<f64>::from_fn(n, n, |i, j| b.at(i, j));
    let e = b.eigen().map_err(|e| format!("the whirl modes: {e:?}"))?;
    let s = e.S();
    let lam = (0..n).map(|i| s[i]).collect();
    let u = e.U();
    Ok((lam, Mat::from_fn(n, n, |i, j| u[(i, j)] * d[i])))
}

/// The whirl modes at speed Ω (rad/s): exactly, or in a Ritz basis (`Assembly::basis`), much faster.
pub fn modes(assembly: &Assembly, omega: f64, basis: Option<&Basis>) -> Result<WhirlModes> {
    let n = assembly.n();
    let (lam, vec) = eigen(&assembly.state_matrix(omega, basis))?;
    let still: Vec<bool> = lam.iter().map(|l| l.norm() < STILL).collect();
    let real: Vec<bool> = lam
        .iter()
        .zip(&still)
        .map(|(l, s)| !s && l.im.abs() < OVERDAMPED * l.re.abs())
        .collect();
    let mut up: Vec<usize> = (0..lam.len())
        .filter(|&i| !still[i] && !real[i] && lam[i].im > 0.0)
        .collect();
    up.sort_by(|a, b| lam[*a].im.total_cmp(&lam[*b].im));
    let lam_up: Vec<c64> = up.iter().map(|i| lam[*i]).collect();
    let mut q = match basis {
        None => Mat::<c64>::from_fn(n, up.len(), |r, k| vec[(r, up[k])]),
        Some(b) => {
            let s = b.t.ncols();
            let p = Mat::<c64>::from_fn(s, up.len(), |r, k| vec[(r, up[k])]);
            let t = Mat::<c64>::from_fn(n, s, |i, j| c64::new(b.t[(i, j)], 0.0));
            &t * &p
        }
    };
    refine(assembly, omega, basis, &lam_up, &mut q);
    circularize(assembly, &lam_up, &mut q)?;
    let (tx, ty) = assembly.rotor.translations();
    let trans: Vec<usize> = tx.into_iter().chain(ty).collect();
    for k in 0..q.ncols() {
        let t = trans.iter().map(|i| q[(*i, k)].norm()).fold(0.0, f64::max);
        // the first entry within TIE of the largest: a circular whirl's x and y are equal
        let largest = (0..n).map(|r| q[(r, k)].norm()).fold(0.0, f64::max);
        let top = (0..n)
            .position(|r| q[(r, k)].norm() >= (1.0 - TIE) * largest)
            .unwrap_or(0);
        let size = if t > 0.0 { t } else { q[(top, k)].norm() };
        let a = q[(top, k)].arg();
        let turn = c64::new((-a).cos(), (-a).sin()) / size;
        for r in 0..n {
            q[(r, k)] *= turn;
        }
    }
    let whirl = whirl_ratio(assembly, &q);
    let zeta = lam_up
        .iter()
        .map(|l| {
            let w = l.norm();
            let z = -l.re / if w > 0.0 { w } else { 1.0 };
            if z.abs() < NEUTRAL { 0.0 } else { z }
        })
        .collect();
    let mut roots: Vec<f64> = (0..lam.len()).filter(|i| real[*i]).map(|i| lam[i].re).collect();
    roots.sort_by(|a, b| b.total_cmp(a));
    Ok(WhirlModes {
        omega,
        hz: lam_up.iter().map(|l| l.im / TWO_PI).collect(),
        zeta,
        whirl,
        shapes: q,
        rigid: still.iter().filter(|s| **s).count(),
        roots,
    })
}

/// (z, x, y): the shaft's center line drawn through q (real, n_dof) by each element's Hermite cubics.
pub fn deflection(rotor: &Rotor, q: &[f64], points: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let z = rotor.nodes();
    let (mut zs, mut xs, mut ys) = (Vec::new(), Vec::new(), Vec::new());
    let s = linspace(0.0, 1.0, points);
    for e in 0..z.len().saturating_sub(1) {
        let l = z[e + 1] - z[e];
        let first = usize::from(e != 0);
        for &u in &s[first..] {
            let (h1, h2) = (1.0 - 3.0 * u * u + 2.0 * u.powi(3), u - 2.0 * u * u + u.powi(3));
            let (h3, h4) = (3.0 * u * u - 2.0 * u.powi(3), -(u * u) + u.powi(3));
            zs.push(z[e] + u * l);
            for (out, d) in [(&mut xs, 0), (&mut ys, 2)] {
                let (a, b) = (4 * e + d, 4 * e + 4 + d);
                out.push(h1 * q[a] + h2 * l * q[a + 1] + h3 * q[b] + h4 * l * q[b + 1]);
            }
        }
    }
    if zs.is_empty() {
        let k = z.len();
        return (
            z,
            (0..k).map(|i| q[4 * i]).collect(),
            (0..k).map(|i| q[4 * i + 2]).collect(),
        );
    }
    (zs, xs, ys)
}

// ------------------------------------------------------------------ ready-made rotors

/// A shaft of `parts` equal sections.
pub fn uniform(length: f64, diameter: f64, parts: usize, elements: usize, material: Material) -> Vec<Section> {
    (0..parts)
        .map(|_| Section::new(length / parts as f64, diameter, 0.0, material, elements))
        .collect()
}

/// The rotor on very stiff, undamped bearings at its two ends (close to pinned).
pub fn pinned_ends(rotor: &Rotor, stiffness: f64) -> Rotor {
    let end = |z: f64| Bearing {
        z,
        kxx: stiffness,
        kyy: stiffness,
        cxx: 0.0,
        cyy: 0.0,
        ..Bearing::default()
    };
    Rotor {
        bearings: vec![end(0.0), end(rotor.length())],
        ..rotor.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pinned_shaft_rings_at_the_beams_first_frequency() {
        // A Rayleigh shaft on very stiff ends, 1 m of Ø50 steel: f₁ ≈ (π²/2π) √(EI/ρA) / L², a little lower for
        // the rotary inertia.
        let r = Rotor {
            theory: Theory::Rayleigh,
            ..pinned_ends(&Rotor::of(uniform(1.0, 0.05, 4, 3, STEEL)), 1e12)
        };
        let a = assemble(&r).unwrap();
        let m = modes(&a, 0.0, None).unwrap();
        let s = r.sections[0];
        let f1 = PI / 2.0 * (s.ei() / (s.material.rho * s.area())).sqrt();
        assert!((m.hz[0] / f1 - 1.0).abs() < 2e-3, "{} against {f1}", m.hz[0]);
        assert!((m.hz[1] / f1 - 1.0).abs() < 2e-3, "the pair at rest");
    }

    #[test]
    fn python_rounds_half_to_even() {
        assert_eq!(round_even(2.5), 2.0);
        assert_eq!(round_even(3.5), 4.0);
        assert_eq!(round_even(1.4), 1.0);
    }
}

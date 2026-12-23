//! The Continuous systems page's live run: the continuum and the mesh of masses that copies it, plucked, tapped
//! and shaken alike, changed as they run, and the dispersion plot they build (`view_models/live_continuum.py`,
//! whose docstring says what each action does and why).
//!
//! - `hold(at, value)` then `let_go()`: a pluck. `at` is s = x/L along a string, bar or beam, (x, y) in meters
//!   on a plate.
//! - `tap(at, speed)`: a narrow stretch given a speed, as a hammer does.
//! - `set_drive(drive)`: the left end shaken (a free one pushed; the plate pushed at a point), its phase running on.
//! - `set_setup(setup)`: the medium, its ends, the mesh or the damping changed as it runs, each body carrying on from
//!   its shape (a heavier medium keeping its momentum); a change of kind starts at rest.
//! - `advance(duration)`: run on, sampling for the dispersion plot while driven; a point lands when two windows of
//!   `PERIODS` periods agree (`DispersionRecorder`).
//!
//! Working on it: `tests/live_continuum.rs` replays `tests/golden/live_continuum.json`'s scripts.

use std::collections::VecDeque;
use std::f64::consts::PI;

use faer::c64;

use crate::beams_plates::{Plate, Theory};
use crate::continuum::{Continuum, End, Kind, Scheme, dispersion};
use crate::continuum_bodies::{
    self as cb, Body, Forcing, Mesh, MeshBody, MeshSpec, ModalBody, PlateGrid, Waveguide, Wavenumber,
};
use crate::periodic::interp;

pub const SAMPLES_A_PERIOD: usize = 32;
pub const PERIODS: usize = 3; // a window's whole periods
pub const KAPPA_TOLERANCE: f64 = 0.002; // two windows' wavenumbers within this, relatively ...
pub const STEADY: f64 = 0.05; // ... and their amplitudes within this (the swing steady): the point lands
pub const TAP_WIDTH: f64 = 0.06; // of the length (of a plate's longer side)
pub const POINT_SPACING: f64 = 0.6; // the fit's points about this over κ apart

/// What's run: a string, bar or beam, or a plate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Medium {
    Continuum(Continuum),
    Plate(Plate),
}

impl Medium {
    /// μ (a plate's ρh).
    fn mass(&self) -> f64 {
        match self {
            Medium::Continuum(c) => c.mass_per_length(),
            Medium::Plate(p) => p.surface_mass(),
        }
    }
}

/// What the page runs (`Setup`): the medium, the mesh, a thick beam's theory, each mode's damping ratio (none
/// where the continuum is a waveguide).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Setup {
    pub medium: Medium,
    pub mesh: MeshSpec,
    pub theory: Theory,
    pub damping: f64,
    pub poisson: f64,
}

impl Setup {
    pub fn new(medium: Medium) -> Self {
        Self {
            medium,
            mesh: MeshSpec::new(20),
            theory: Theory::Euler,
            damping: 0.01,
            poisson: cb::POISSON,
        }
    }

    /// Why the page can't run it, if it can't.
    pub fn check(&self) -> Result<(), &'static str> {
        if !(0.0..1.0).contains(&self.damping) {
            return Err("the damping ratio is between 0 and 1");
        }
        let Medium::Continuum(c) = self.medium else {
            return Ok(());
        };
        let spec = self.mesh;
        let string_like = c.kind != Kind::Beam;
        if (spec.matched || spec.joint_at.is_some()) && !string_like {
            return Err("only a string or a bar has a matched end or a joint here");
        }
        if spec.cell_ratio != 1.0 && !(string_like && spec.scheme == Scheme::Lumped) {
            return Err("two masses a cell are a lumped string's or bar's");
        }
        if spec.cell_ratio != 1.0 && (spec.matched || spec.joint_at.is_some()) {
            return Err("two masses a cell, or a matched end or a joint: one at a time");
        }
        Ok(())
    }

    pub fn plate(&self) -> bool {
        matches!(self.medium, Medium::Plate(_))
    }

    /// Whether the continuum is d'Alembert's waves (a matched end or a joint).
    pub fn waveguide(&self) -> bool {
        !self.plate() && (self.mesh.matched || self.mesh.joint_at.is_some())
    }

    pub fn zeta(&self) -> f64 {
        if self.waveguide() { 0.0 } else { self.damping }
    }

    /// What a dispersion point was measured on: everything but the damping.
    pub fn key(&self) -> Setup {
        Setup { damping: 0.0, ..*self }
    }
}

/// The drive: amplitude (m; 0 off) and frequency (Hz); on a plate, where it pushes (fractions of a and b, or of
/// the radius from the center).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drive {
    pub amplitude: f64,
    pub freq_hz: f64,
    pub at: (f64, f64),
}

impl Default for Drive {
    fn default() -> Self {
        Self {
            amplitude: 0.0,
            freq_hz: 100.0,
            at: (0.37, 0.29),
        }
    }
}

impl Drive {
    pub fn on(&self) -> bool {
        self.amplitude != 0.0 && self.freq_hz > 0.0
    }

    pub fn omega(&self) -> f64 {
        cb::TWO_PI * self.freq_hz
    }
}

/// Where a hand is: s along a 1D medium, (x, y) in meters on a plate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum At {
    Along(f64),
    Point(f64, f64),
}

impl At {
    fn s(self) -> f64 {
        match self {
            At::Along(s) => s,
            At::Point(x, _) => x,
        }
    }

    fn point(self) -> (f64, f64) {
        match self {
            At::Along(s) => (s, 0.0),
            At::Point(x, y) => (x, y),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    Continuum,
    Mesh,
}

impl Which {
    pub fn name(self) -> &'static str {
        match self {
            Which::Continuum => "continuum",
            Which::Mesh => "mesh",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DispersionPoint {
    pub freq_hz: f64,
    pub kappa: f64, // rad/m, where the plot places it
    pub body: Which,
    pub travels: bool,
    pub key: Setup,
}

/// The points landed so far: one per body and frequency on a setup (a new one in its place).
#[derive(Clone, Debug, Default)]
pub struct DispersionRecorder {
    pub points: Vec<DispersionPoint>,
}

impl DispersionRecorder {
    pub fn land(&mut self, point: DispersionPoint) {
        let same = 1e-6 * point.freq_hz;
        self.points
            .retain(|p| !(p.key == point.key && p.body == point.body && (p.freq_hz - point.freq_hz).abs() <= same));
        self.points.push(point);
    }

    pub fn current(&self, key: &Setup, body: Option<Which>) -> Vec<DispersionPoint> {
        let mut out: Vec<DispersionPoint> = self
            .points
            .iter()
            .filter(|p| p.key == *key && body.is_none_or(|b| b == p.body))
            .copied()
            .collect();
        out.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));
        out
    }

    pub fn earlier(&self, key: &Setup) -> Vec<DispersionPoint> {
        let mut out: Vec<DispersionPoint> = self.points.iter().filter(|p| p.key != *key).copied().collect();
        out.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));
        out
    }

    pub fn clear(&mut self) {
        self.points.clear();
    }
}

/// The lowest flexible mode's ω (rad/s).
pub fn first_omega(setup: &Setup) -> f64 {
    let omega = match &setup.medium {
        Medium::Plate(p) => cb::plate_body(p, 0.0, cb::PLATE_POINTS, cb::PLATE_MODES).omega,
        Medium::Continuum(c) => cb::continuum_omega(c, setup.theory, setup.poisson, cb::MODES_1D),
    };
    *omega.iter().find(|w| **w > 0.0).expect("a flexible mode")
}

/// Simulated seconds a second of the page's run at 1×: half the fundamental's period.
pub fn pace(setup: &Setup) -> f64 {
    PI / first_omega(setup)
}

/// The continuum's wavenumber at ω (Euler–Bernoulli's for a beam): where the fit's points are spaced.
pub fn expected_kappa(c: &Continuum, omega: f64) -> f64 {
    if c.kind != Kind::Beam {
        omega / c.speed()
    } else {
        (omega / c.speed()).sqrt()
    }
}

/// A body's samples since the last change, at its measurement points.
#[derive(Clone, Debug, Default)]
pub struct Window {
    pub t: VecDeque<f64>,
    pub rows: VecDeque<Vec<f64>>,
    pub landed: bool,
}

/// A 1D body's measurement points (output indices), their spacing (m) and the fit's stride.
#[derive(Clone, Debug, PartialEq)]
pub struct Points {
    pub idx: Vec<usize>,
    pub spacing: f64,
    pub stride: usize,
}

/// The continuum and its mesh, live.
#[derive(Clone)]
pub struct LiveContinuum {
    pub setup: Setup,
    pub drive: Drive,
    pub recorder: DispersionRecorder,
    pub t: f64,
    theta0: f64,
    theta_t: f64,
    pub held: Option<(At, f64)>,
    pub edits: Vec<f64>,
    pub grid: Option<PlateGrid>,
    pub guide: Option<Waveguide>,
    pub continuum: Option<ModalBody>,
    pub mesh: Option<Mesh>,
    pub mesh_body: Option<MeshBody>,
    pub windows: [Window; 2], // the continuum's, the mesh's
}

fn zeros(n: usize) -> Vec<f64> {
    vec![0.0; n]
}

impl LiveContinuum {
    pub fn new(setup: Setup, drive: Drive) -> Self {
        let mut live = Self {
            setup,
            drive,
            recorder: DispersionRecorder::default(),
            t: 0.0,
            theta0: 0.0,
            theta_t: 0.0,
            held: None,
            edits: Vec::new(),
            grid: None,
            guide: None,
            continuum: None,
            mesh: None,
            mesh_body: None,
            windows: Default::default(),
        };
        live.reset();
        live
    }

    // ------------------------------------------------------------- building

    /// Back to t = 0 at rest, the drive's phase 0; the landed points kept.
    pub fn reset(&mut self) {
        self.t = 0.0;
        self.theta0 = 0.0;
        self.theta_t = 0.0;
        self.held = None;
        self.edits.clear();
        self.build(self.setup, false);
        self.apply_drive();
        self.restart_windows();
    }

    fn build(&mut self, setup: Setup, keep_continuum: bool) {
        if !keep_continuum {
            self.grid = None;
            self.guide = None;
            self.continuum = None;
            match &setup.medium {
                Medium::Plate(p) => {
                    self.grid = Some(cb::plate_grid(p, cb::PLATE_POINTS));
                    self.continuum = Some(cb::plate_body(p, setup.damping, cb::PLATE_POINTS, cb::PLATE_MODES));
                }
                Medium::Continuum(c) if setup.waveguide() => {
                    let mut g = Waveguide::new(c, &setup.mesh);
                    g.t = self.t;
                    self.guide = Some(g);
                }
                Medium::Continuum(c) => {
                    self.continuum = Some(cb::continuum_body(
                        c,
                        setup.zeta(),
                        setup.theory,
                        setup.poisson,
                        cb::MODES_1D,
                    ));
                }
            }
            if let Some(b) = self.continuum.as_mut() {
                b.t0 = self.t;
            }
        }
        match &setup.medium {
            Medium::Plate(_) => {
                self.mesh = None;
                self.mesh_body = None;
            }
            Medium::Continuum(c) => {
                let mesh = Mesh::new(c, &setup.mesh);
                let mut body = cb::mesh_body(&mesh, setup.zeta());
                match &mut body {
                    MeshBody::Modal(b) => b.t0 = self.t,
                    MeshBody::Complex(b) => b.t0 = self.t,
                }
                self.mesh = Some(mesh);
                self.mesh_body = Some(body);
            }
        }
    }

    fn continuum_1d(&self) -> &Continuum {
        match &self.setup.medium {
            Medium::Continuum(c) => c,
            Medium::Plate(_) => panic!("a string, bar or beam"),
        }
    }

    fn mesh(&self) -> &Mesh {
        self.mesh.as_ref().expect("a 1D medium has its mesh")
    }

    fn mesh_body(&self) -> &dyn Body {
        self.mesh_body.as_ref().expect("a 1D medium has its mesh").body()
    }

    fn modal(&self) -> &ModalBody {
        self.continuum
            .as_ref()
            .expect("a modal continuum unless it's a waveguide")
    }

    fn plate_grid(&self) -> (&Plate, &PlateGrid) {
        match (&self.setup.medium, &self.grid) {
            (Medium::Plate(p), Some(g)) => (p, g),
            _ => panic!("a plate is built with its grid"),
        }
    }

    // ------------------------------------------------------------- the drive

    pub fn theta(&self, t: f64) -> f64 {
        self.theta0 + self.drive.omega() * (t - self.theta_t)
    }

    fn forcings(&self) -> (Forcing, Option<Forcing>) {
        let (d, s) = (&self.drive, &self.setup);
        let amp = if d.on() { d.amplitude } else { 0.0 };
        if let Medium::Plate(_) = s.medium {
            let (_, grid) = self.plate_grid();
            return (
                cb::plate_forcing(self.modal(), grid, self.drive_point(), amp, d.omega()),
                None,
            );
        }
        let c = self.continuum_1d();
        let cont = if let Some(b) = &self.continuum {
            cb::continuum_forcing(b, c, amp, d.omega())
        } else if amp != 0.0 {
            Forcing {
                amplitude: amp,
                omega: d.omega(),
                p: Some(vec![c64::new(0.0, 0.0)]),
                support: c.left != End::Free,
            }
        } else {
            Forcing::default()
        };
        let mesh = cb::mesh_forcing(
            self.mesh_body.as_ref().expect("a 1D medium has its mesh"),
            self.mesh(),
            amp,
            d.omega(),
        );
        (cont, Some(mesh))
    }

    fn apply_drive(&mut self) {
        let (cont, mesh) = self.forcings();
        let (t, theta) = (self.t, self.theta(self.t));
        if let Some(b) = self.continuum.as_mut() {
            b.set_drive(t, cont.clone(), theta);
        }
        if let Some(g) = self.guide.as_mut() {
            g.set_drive(t, cont, theta);
        }
        if let (Some(b), Some(f)) = (self.mesh_body.as_mut(), mesh) {
            b.body_mut().set_drive(t, f, theta);
        }
    }

    /// Where a plate is pushed, in meters (a circular plate's from its center).
    pub fn drive_point(&self) -> (f64, f64) {
        let Medium::Plate(p) = &self.setup.medium else {
            panic!("only a plate is pushed at a point");
        };
        let (fx, fy) = self.drive.at;
        if p.circular {
            (fx * p.a, fy * p.a)
        } else {
            (fx * p.a, fy * p.b)
        }
    }

    pub fn set_drive(&mut self, drive: Drive) {
        if drive == self.drive {
            return;
        }
        self.theta0 = self.theta(self.t);
        self.theta_t = self.t;
        self.drive = drive;
        self.apply_drive();
        self.restart_windows();
    }

    // ------------------------------------------------------------- the shapes now

    /// The continuum's displacement and velocity now: along `s_grid` (1D), or over the plate's grid (flattened).
    pub fn continuum_fields(&self) -> (Vec<f64>, Vec<f64>) {
        if let Some(g) = &self.guide {
            let (u, v) = g.fields();
            let x: Vec<f64> = g.x.iter().map(|x| x / g.continuum.length).collect();
            let s = cb::s_grid(cb::S_POINTS);
            return (
                s.iter().map(|s| interp(*s, &x, &u)).collect(),
                s.iter().map(|s| interp(*s, &x, &v)).collect(),
            );
        }
        self.modal().outputs(self.t)
    }

    /// The mesh's every DOF's displacement and velocity now.
    pub fn mesh_fields(&self) -> (Vec<f64>, Vec<f64>) {
        self.mesh_body().outputs(self.t)
    }

    /// The 1D continuum now: x (m) and its displacement.
    pub fn continuum_shape(&self) -> (Vec<f64>, Vec<f64>) {
        let c = self.continuum_1d();
        if let Some(g) = &self.guide {
            return (g.x.clone(), g.displacement());
        }
        let x = cb::s_grid(cb::S_POINTS).iter().map(|s| s * c.length).collect();
        (x, self.continuum_fields().0)
    }

    /// The plate's displacement over its grid (flattened, a row a y), NaN off a circular plate.
    pub fn plate_shape(&self) -> Vec<f64> {
        let (_, grid) = self.plate_grid();
        let u = self.continuum_fields().0;
        u.iter()
            .zip(&grid.inside)
            .map(|(u, inside)| if *inside { *u } else { f64::NAN })
            .collect()
    }

    /// The mesh's nodes (m) and their deflections now.
    pub fn mesh_shape(&self) -> (Vec<f64>, Vec<f64>) {
        let mesh = self.mesh();
        (mesh.nodes.clone(), mesh.deflections(&self.mesh_fields().0))
    }

    /// The mesh's shape between its nodes along s, as its elements interpolate it.
    pub fn mesh_curve(&self, s: &[f64]) -> Vec<f64> {
        cb::dof_curve(self.mesh(), &self.mesh_fields().0, s)
    }

    // ------------------------------------------------------------- starting from shapes

    fn start_continuum(&mut self, u: &[f64], v: &[f64]) {
        let t = self.t;
        let setup = self.setup;
        if let Some(g) = self.guide.as_mut() {
            let s = cb::s_grid(cb::S_POINTS);
            let x: Vec<f64> = g.x.iter().map(|x| x / g.continuum.length).collect();
            let ug: Vec<f64> = x.iter().map(|x| interp(*x, &s, u)).collect();
            let vg: Vec<f64> = x.iter().map(|x| interp(*x, &s, v)).collect();
            g.start(t, &ug, &vg);
            return;
        }
        let coords = match &setup.medium {
            Medium::Plate(p) => cb::plate_coords(self.modal(), p, self.grid.as_ref().expect("a plate's grid"), u, v),
            Medium::Continuum(c) => cb::continuum_coords(self.modal(), c, u, v, t),
        };
        self.continuum
            .as_mut()
            .expect("a modal continuum")
            .start(t, &coords.0, &coords.1);
    }

    /// The mesh from the continuum's shape along s (its nodes' values, a beam's slopes).
    fn start_mesh_from(&mut self, u: &[f64], v: &[f64]) {
        if self.mesh.is_none() {
            return;
        }
        let (c, s) = (*self.continuum_1d(), cb::s_grid(cb::S_POINTS));
        let x = cb::mesh_field_from(&c, self.mesh(), &s, u);
        let w = cb::mesh_field_from(&c, self.mesh(), &s, v);
        self.start_mesh_body(&x, &w);
    }

    fn start_mesh_body(&mut self, x: &[f64], v: &[f64]) {
        let t = self.t;
        let mesh = self.mesh.as_ref().expect("a 1D medium has its mesh");
        let body = self.mesh_body.as_mut().expect("a 1D medium has its mesh");
        let (q, w) = cb::mesh_coords(body, mesh, x, v);
        body.body_mut().start(t, &q, &w);
    }

    /// The shaken support's static part now along s (0 where it isn't shaken).
    fn support_shape(&self) -> Vec<f64> {
        let Medium::Continuum(c) = &self.setup.medium else {
            return zeros(cb::S_POINTS);
        };
        let y = match (&self.continuum, &self.guide) {
            (Some(b), _) => b.support(self.t).0,
            (None, Some(g)) => g.support(self.t).0,
            _ => return zeros(cb::S_POINTS),
        };
        match cb::support_shape(c) {
            Some(shape) if y != 0.0 => shape.iter().map(|s| y * s).collect(),
            _ => zeros(cb::S_POINTS),
        }
    }

    /// The continuum's shape with a hand holding `at` at `value`.
    pub fn held_shape(&self, at: At, value: f64) -> Vec<f64> {
        let s = &self.setup;
        let shape = match &s.medium {
            Medium::Plate(_) => {
                let (_, grid) = self.plate_grid();
                let (x, y) = at.point();
                cb::plate_static(self.modal(), grid, x, y)
            }
            Medium::Continuum(c) if s.waveguide() => {
                // a joint's far side: its own compliance and mass
                let sg = cb::s_grid(cb::S_POINTS);
                let far = cb::far_side(c, s.mesh.joint_ratio);
                let joint = cb::joint_node(&s.mesh);
                let past: Vec<bool> = sg
                    .iter()
                    .map(|x| joint.is_some_and(|j| x * s.mesh.elements as f64 > j as f64))
                    .collect();
                let compliance: Vec<f64> = past
                    .iter()
                    .map(|p| if *p { c.rigidity() / far.rigidity() } else { 1.0 })
                    .collect();
                let mass: Vec<f64> = past
                    .iter()
                    .map(|p| {
                        if *p {
                            far.mass_per_length() / c.mass_per_length()
                        } else {
                            1.0
                        }
                    })
                    .collect();
                let right = if s.mesh.matched { End::Free } else { c.right };
                cb::string_static(&sg, at.s(), c.left, right, &compliance, &mass)
            }
            Medium::Continuum(c) => cb::static_shape(c, at.s(), s.theory),
        };
        shape.iter().map(|x| value * x).collect()
    }

    /// A hand holds `at` at `value`: false where that point can't move.
    pub fn hold(&mut self, at: At, value: f64) -> bool {
        let shape = self.held_shape(at, 1.0);
        if shape.iter().all(|x| *x == 0.0) {
            return false;
        }
        self.held = Some((at, value));
        let mut u: Vec<f64> = shape.iter().map(|x| value * x).collect();
        if !self.setup.plate() {
            for (u, s) in u.iter_mut().zip(self.support_shape()) {
                *u += s;
            }
        }
        let zero = zeros(u.len());
        self.start_continuum(&u, &zero);
        if !self.setup.plate() {
            self.start_mesh_from(&u, &zero);
        }
        self.restart_windows();
        true
    }

    pub fn let_go(&mut self) {
        if self.held.is_none() {
            return;
        }
        self.held = None;
        self.edits.push(self.t);
        self.restart_windows();
    }

    /// A tap at `at` gives a narrow stretch a speed.
    pub fn tap(&mut self, at: At, speed: f64) {
        if self.held.is_some() {
            return;
        }
        let (u, v) = self.continuum_fields();
        let raised = |r: f64| {
            if r.abs() < 1.0 {
                0.5 * (1.0 + (PI * r).cos())
            } else {
                0.0
            }
        };
        if let Medium::Plate(p) = self.setup.medium {
            let (_, grid) = self.plate_grid();
            let (x0, y0) = at.point();
            let radius = 0.5 * TAP_WIDTH * p.a.max(p.b);
            let bump: Vec<f64> = grid
                .y
                .iter()
                .flat_map(|y| grid.x.iter().map(move |x| raised((x - x0).hypot(y - y0) / radius)))
                .collect();
            let v: Vec<f64> = v.iter().zip(&bump).map(|(v, b)| v + speed * b).collect();
            self.start_continuum(&u, &v);
        } else {
            let sg = cb::s_grid(cb::S_POINTS);
            let bump: Vec<f64> = sg
                .iter()
                .map(|s| speed * raised((s - at.s()) / (0.5 * TAP_WIDTH)))
                .collect();
            let v: Vec<f64> = v.iter().zip(&bump).map(|(v, b)| v + b).collect();
            self.start_continuum(&u, &v);
            let (x, w) = self.mesh_fields();
            let kick = cb::mesh_field_from(self.continuum_1d(), self.mesh(), &sg, &bump);
            let w: Vec<f64> = w.iter().zip(&kick).map(|(w, k)| w + k).collect();
            self.start_mesh_body(&x, &w);
        }
        self.edits.push(self.t);
        self.restart_windows();
    }

    // ------------------------------------------------------------- live changes

    /// A live change: each body carries on from its shape (see the module).
    pub fn set_setup(&mut self, setup: Setup) {
        let old = self.setup;
        if setup == old {
            return;
        }
        let same_kind = match (&old.medium, &setup.medium) {
            (Medium::Plate(a), Medium::Plate(b)) => a.circular == b.circular,
            (Medium::Continuum(a), Medium::Continuum(b)) => a.kind == b.kind,
            _ => false,
        };
        let continuum_same = old.medium == setup.medium
            && old.theory == setup.theory
            && old.poisson == setup.poisson
            && old.waveguide() == setup.waveguide()
            && old.zeta() == setup.zeta()
            && (!setup.waveguide()
                || (old.mesh.matched, old.mesh.joint_at, old.mesh.joint_ratio)
                    == (setup.mesh.matched, setup.mesh.joint_at, setup.mesh.joint_ratio));
        if !same_kind {
            self.setup = setup;
            self.build(setup, false);
            self.apply_drive();
            self.edits.push(self.t);
            self.restart_windows();
            return;
        }
        let (mut u, mut v) = self.continuum_fields();
        if let (Medium::Plate(op), Medium::Plate(np), Some(grid)) = (&old.medium, &setup.medium, &self.grid) {
            let new_grid = cb::plate_grid(np, cb::PLATE_POINTS);
            u = cb::plate_resample(&u, grid, op, &new_grid, np);
            v = cb::plate_resample(&v, grid, op, &new_grid, np);
        }
        let mut mesh_curves = None;
        if let Some(mesh) = &self.mesh {
            let (x, w) = self.mesh_fields();
            let sg = cb::s_grid(cb::S_POINTS);
            mesh_curves = Some((cb::dof_curve(mesh, &x, &sg), cb::dof_curve(mesh, &w, &sg)));
        }
        let ratio = old.medium.mass() / setup.medium.mass();
        v.iter_mut().for_each(|x| *x *= ratio);
        if let Some((_, speed)) = mesh_curves.as_mut() {
            speed.iter_mut().for_each(|x| *x *= ratio);
        }
        self.setup = setup;
        let keep = continuum_same && ratio == 1.0;
        self.build(setup, keep);
        self.apply_drive();
        if !keep {
            self.start_continuum(&u, &v);
        }
        if let (Some((curve, speed)), Some(mesh), Medium::Continuum(c)) = (mesh_curves, &self.mesh, &setup.medium) {
            let sg = cb::s_grid(cb::S_POINTS);
            let x = cb::mesh_field_from(c, mesh, &sg, &curve);
            let w = cb::mesh_field_from(c, mesh, &sg, &speed);
            self.start_mesh_body(&x, &w);
        }
        self.edits.push(self.t);
        self.restart_windows();
    }

    // ------------------------------------------------------------- running

    /// Run on by `duration` (nothing while held): the samples taken for the dispersion plot.
    pub fn advance(&mut self, duration: f64) -> usize {
        if self.held.is_some() || duration <= 0.0 {
            return 0;
        }
        let t1 = self.t + duration;
        let mut taken = 0;
        if self.drive.on() && !self.setup.plate() && !self.all_landed() {
            let dt = 1.0 / (self.drive.freq_hz * SAMPLES_A_PERIOD as f64);
            let k0 = (self.t / dt).floor() as i64 + 1;
            let k1 = (t1 / dt + 1e-9).floor() as i64;
            let times: Vec<f64> = (k0..=k1).map(|k| k as f64 * dt).collect();
            if !times.is_empty() {
                self.sample(&times);
                taken = times.len();
            }
        }
        if let Some(g) = self.guide.as_mut() {
            g.steps(t1);
        }
        self.t = t1;
        if taken > 0 {
            self.measure();
        }
        taken
    }

    // ------------------------------------------------------------- the dispersion plot

    fn restart_windows(&mut self) {
        self.windows = Default::default();
    }

    pub fn all_landed(&self) -> bool {
        self.windows.iter().all(|w| w.landed)
    }

    pub fn window(&self, which: Which) -> &Window {
        &self.windows[which as usize]
    }

    /// Each 1D body's measurement points, spacing and the fit's stride (None on a plate).
    pub fn measuring_points(&self) -> Option<[Points; 2]> {
        let (Medium::Continuum(c), Some(mesh)) = (&self.setup.medium, &self.mesh) else {
            return None;
        };
        let s = &self.setup;
        let kappa = expected_kappa(c, self.drive.omega());
        let joint_node = cb::joint_node(&s.mesh);
        let joint = joint_node.map(|j| j as f64 / s.mesh.elements as f64);
        let terms = if c.kind == Kind::Beam { 5 } else { 3 };
        let (idx, spacing) = if let Some(g) = &self.guide {
            let edge = joint.unwrap_or(1.0) + 1e-12;
            let idx: Vec<usize> = (0..g.x.len()).filter(|i| g.x[*i] / c.length <= edge).collect();
            let spacing = if idx.len() > 1 {
                let diffs: Vec<f64> = idx.windows(2).map(|w| g.x[w[1]] - g.x[w[0]]).collect();
                diffs.iter().sum::<f64>() / diffs.len() as f64
            } else {
                c.length
            };
            (idx, spacing)
        } else {
            ((0..cb::S_POINTS).collect(), c.length / (cb::S_POINTS - 1) as f64)
        };
        let stride = fit_stride(kappa, spacing, idx.len(), terms);
        let continuum = Points { idx, spacing, stride };
        let step = if s.mesh.cell_ratio != 1.0 { 2 } else { 1 };
        let nodes: Vec<usize> = (0..=s.mesh.elements)
            .filter(|n| joint_node.is_none_or(|j| *n <= j))
            .step_by(step)
            .collect();
        let spacing = mesh.h * step as f64;
        let stride = fit_stride(kappa, spacing, nodes.len(), terms);
        let mesh_points = Points {
            idx: nodes.iter().map(|n| n * mesh.d).collect(),
            spacing,
            stride,
        };
        Some([continuum, mesh_points])
    }

    fn sample(&mut self, times: &[f64]) {
        let Some([cont_points, mesh_points]) = self.measuring_points() else {
            return;
        };
        let cont: Vec<Vec<f64>> = if let Some(g) = self.guide.as_mut() {
            times
                .iter()
                .map(|t| {
                    g.steps(*t);
                    let u = g.displacement();
                    cont_points.idx.iter().map(|i| u[*i]).collect()
                })
                .collect()
        } else {
            self.modal().outputs_many(times, Some(&cont_points.idx))
        };
        let mesh = self.mesh_body().outputs_many(times, Some(&mesh_points.idx));
        let span = 2.0 * PERIODS as f64 / self.drive.freq_hz * 1.05;
        for (w, values) in self.windows.iter_mut().zip([cont, mesh]) {
            if w.landed {
                continue;
            }
            w.t.extend(times);
            w.rows.extend(values);
            while w.t.len() > 1 && w.t[w.t.len() - 1] - w.t[0] > span {
                w.t.pop_front();
                w.rows.pop_front();
            }
        }
    }

    fn measure(&mut self) {
        let Some(points) = self.measuring_points() else {
            return;
        };
        let f = self.drive.freq_hz;
        let window = PERIODS as f64 / f;
        let omega = self.drive.omega();
        let terms = match &self.setup.medium {
            Medium::Continuum(c) if c.kind == Kind::Beam => 5,
            _ => 3,
        };
        for which in [Which::Continuum, Which::Mesh] {
            let w = &self.windows[which as usize];
            if w.landed || w.t.len() < 2 * PERIODS * SAMPLES_A_PERIOD {
                continue;
            }
            let t: Vec<f64> = w.t.iter().copied().collect();
            let last = t[t.len() - 1];
            if last - t[0] < 2.0 * window * (1.0 - 1e-9) {
                continue;
            }
            let p = &points[which as usize];
            let (mut found, mut amps) = (Vec::new(), Vec::new());
            for start in [last - window, last - 2.0 * window] {
                let lo = start - 1e-12 * window;
                let hi = start + window + 1e-12 * window;
                let (i0, i1) = (t.partition_point(|x| *x < lo), t.partition_point(|x| *x < hi));
                let ts = &t[i0..i1];
                let span = ts[ts.len() - 1] - ts[0];
                let e: Vec<c64> = ts
                    .iter()
                    .map(|x| c64::cis(-omega * x) * (PI * (x - ts[0]) / span).sin().powi(2))
                    .collect();
                let cols = w.rows[0].len();
                let amplitudes: Vec<c64> = (0..cols)
                    .map(|j| {
                        (0..ts.len() - 1)
                            .map(|k| {
                                (e[k] * w.rows[i0 + k][j] + e[k + 1] * w.rows[i0 + k + 1][j])
                                    * (0.5 * (ts[k + 1] - ts[k]))
                            })
                            .sum()
                    })
                    .collect();
                found.push(cb::wavenumber(&amplitudes, p.spacing, terms, p.stride));
                amps.push(amplitudes);
            }
            let norm = |a: &[c64]| a.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            let diff: Vec<c64> = amps[0].iter().zip(&amps[1]).map(|(a, b)| a - b).collect();
            if norm(&diff) > STEADY * norm(&amps[0]) {
                continue;
            }
            let (Some(now), Some(before)) = (found[0], found[1]) else {
                continue;
            };
            if now.travels != before.travels {
                continue;
            }
            if now.travels && (now.kappa - before.kappa).abs() > KAPPA_TOLERANCE * now.kappa {
                continue;
            }
            let point = DispersionPoint {
                freq_hz: f,
                kappa: self.placed(which, now),
                body: which,
                travels: now.travels,
                key: self.setup.key(),
            };
            self.recorder.land(point);
            self.windows[which as usize].landed = true;
        }
    }

    /// Where the plot places a wavenumber: a consistent or mixed beam mesh's past its first branch's top on the
    /// second, at 2π/h − κ.
    fn placed(&self, which: Which, found: Wavenumber) -> f64 {
        let s = &self.setup;
        let Medium::Continuum(c) = &s.medium else {
            return found.kappa;
        };
        if which != Which::Mesh || c.kind != Kind::Beam || s.mesh.scheme == Scheme::Lumped {
            return found.kappa;
        }
        let h = self.mesh().h;
        let top = dispersion(c, h, s.mesh.scheme, &[PI / h])[0][0];
        if found.travels && self.drive.omega() > top {
            2.0 * PI / h - found.kappa
        } else {
            found.kappa
        }
    }
}

/// Points about `POINT_SPACING`/κ apart, enough of them left for the recurrence.
fn fit_stride(kappa: f64, spacing: f64, count: usize, terms: usize) -> usize {
    let want = ((POINT_SPACING / (kappa * spacing).max(1e-12)).round_ties_even() as usize).max(1);
    let most = (count.saturating_sub(1) / (terms + 3)).max(1);
    want.min(most)
}

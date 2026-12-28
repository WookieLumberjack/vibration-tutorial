//! `view_models/live_acoustics.py`: the Vibro-acoustics page's live run, a panel in a wall, driven by a shaker or by
//! sound, moving by its modes, and what it sends into the room built up as it runs.
//!
//! **The panel** is Continuous systems' simply supported rectangle (`continuum_bodies::plate_body`: every mode below
//! `F_MODES`, at most `MAX_MODES`) in a rigid baffle, each mode an oscillator of damping ratio η/2 in closed form.
//! **The drive** (`Drive`) runs at f, its phase carried through any change: a shaker's force at a point, or a plane
//! wave of sound from the room behind at an angle (`radiation::plane_wave_forces`).
//!
//! **What the reader does**: `set_panel` (the panel carries on from its shape, a heavier one keeping its momentum,
//! projected onto the new modes; a new loss factor only changes the damping), `set_drive`, `advance`, `reset`. Each
//! change restarts the measurement; the landed points stay.
//!
//! **What's measured, by dwelling**: while driven, the modes' velocities are sampled `SAMPLES_A_PERIOD` times a
//! period; the phasors are fitted over the last `PERIODS` periods and the `PERIODS` before, and once settled
//! (`SETTLE` decay times) and steady (within `STEADY`) a `Point` lands: ⟨v²⟩, the radiated power, σ, η_rad, the
//! power in and dissipated, and for sound the transmission loss. Its phasors are kept for the pressure slice
//! (`slice`). Golden-checked against the Python (`tests/golden/live_acoustics.json`).

use std::f64::consts::PI;

use faer::Mat as FMat;
use faer::c64;

use crate::beams_plates::{Material, Plate, rect_modes};
use crate::continuum_bodies::{
    Body, Forcing, ModalBody, PLATE_POINTS, PlateGrid, plate_body, plate_coords, plate_grid, plate_resample,
};
use crate::identification::lstsq_real;
use crate::live_signals::SampleBuffer;
use crate::radiation::{self, AIR};

pub const F_MODES: f64 = 12_000.0; // Hz: the panel's modes up to here (1.5 × the drive's top)
pub const MAX_MODES: usize = 900;
pub const SAMPLES_A_PERIOD: f64 = 16.0;
pub const PERIODS: f64 = 4.0; // a window's whole periods
pub const STEADY: f64 = 0.004; // the two windows' relative difference in ⟨v²⟩, and in phase (rad)
pub const SETTLE: f64 = 7.0; // decay times 1/ζΩ after a change before a point may land
pub const SLICE_X: usize = 48; // the field's slice: at least this many points along a, ...
pub const SLICE_Z: usize = 24; // ... and out into the room;
pub const SLICE_WAVE: f64 = 6.0; // at least this many a wavelength of sound, ...
pub const SLICE_MOST: usize = 100; // ... to this many each way
pub const P_REF: f64 = radiation::P_REF;
pub const W_REF: f64 = 1e-12; // W, for sound power levels
pub const MARK_GAP: f64 = 0.25; // s: changes closer than this share one mark
const TWO_PI: f64 = 2.0 * PI;

pub const MATERIALS: [(&str, Material); 3] = [
    (
        "Steel",
        Material {
            e: 210e9,
            nu: 0.3,
            rho: 7850.0,
        },
    ),
    (
        "Aluminum",
        Material {
            e: 70e9,
            nu: 0.33,
            rho: 2700.0,
        },
    ),
    (
        "Glass",
        Material {
            e: 70e9,
            nu: 0.22,
            rho: 2500.0,
        },
    ),
];

/// A `MATERIALS` entry by its name.
pub fn material(name: &str) -> Material {
    MATERIALS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, m)| *m)
        .unwrap_or_else(|| panic!("no material {name}"))
}

/// The panel: a × b (m), thickness (m), its material (a `MATERIALS` name) and loss factor η.
#[derive(Clone, Debug, PartialEq)]
pub struct Panel {
    pub a: f64,
    pub b: f64,
    pub thickness: f64,
    pub material: String,
    pub loss: f64,
}

impl Default for Panel {
    fn default() -> Self {
        Self {
            a: 0.6,
            b: 0.4,
            thickness: 0.003,
            material: "Steel".into(),
            loss: 0.01,
        }
    }
}

impl Panel {
    pub fn plate(&self) -> Plate {
        Plate {
            a: self.a,
            b: self.b,
            thickness: self.thickness,
            material: material(&self.material),
            circular: false,
        }
    }

    pub fn zeta(&self) -> f64 {
        0.5 * self.loss
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Shaker,
    Sound,
}

impl Kind {
    /// Its name, the Python's value.
    pub fn text(self) -> &'static str {
        match self {
            Kind::Shaker => "A shaker",
            Kind::Sound => "Sound",
        }
    }
}

/// What a landed point is measured under, besides the panel and the frequency: the shaker's point or the sound's
/// angle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DriveKey {
    Shaker(f64, f64),
    Sound(f64),
}

/// The panel and the drive's key: what a point was measured on.
#[derive(Clone, Debug, PartialEq)]
pub struct Key {
    pub panel: Panel,
    pub drive: DriveKey,
}

/// The drive: its kind, frequency (Hz; 0 is off), the shaker's force amplitude (N) and point (fractions of a and
/// b), the sound's amplitude (Pa) and angle from the normal (degrees).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drive {
    pub kind: Kind,
    pub freq_hz: f64,
    pub force: f64,
    pub at: (f64, f64),
    pub pressure: f64,
    pub angle: f64,
}

impl Default for Drive {
    fn default() -> Self {
        Self {
            kind: Kind::Shaker,
            freq_hz: 0.0,
            force: 1.0,
            at: (0.35, 0.33),
            pressure: 1.0,
            angle: 0.0,
        }
    }
}

impl Drive {
    pub fn on(&self) -> bool {
        self.freq_hz > 0.0
    }

    pub fn omega(&self) -> f64 {
        TWO_PI * self.freq_hz
    }

    pub fn key(&self) -> DriveKey {
        match self.kind {
            Kind::Shaker => DriveKey::Shaker(self.at.0, self.at.1),
            Kind::Sound => DriveKey::Sound(self.angle),
        }
    }
}

/// A landed measurement at one frequency (see the module).
#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    pub freq_hz: f64,
    pub key: Key,
    pub v2: f64,       // (m/s)²
    pub radiated: f64, // W
    pub sigma: f64,
    pub eta_rad: f64,
    pub power_in: f64,   // W: the shaker's (0 for sound)
    pub dissipated: f64, // W: what the loss factor takes
    pub tl: f64,         // dB: for sound (NaN for a shaker)
}

impl Point {
    /// The sound power level, dB re 1 pW.
    pub fn level(&self) -> f64 {
        10.0 * (self.radiated.max(1e-30) / W_REF).log10()
    }
}

fn isclose(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6 * a.abs().max(b.abs())
}

/// The landed points, one a frequency for each key (a new one at the same frequency takes its place), by frequency.
#[derive(Clone, Debug, Default)]
pub struct Recorder {
    pub points: Vec<Point>,
}

impl Recorder {
    pub fn land(&mut self, point: Point) {
        self.points
            .retain(|p| !(p.key == point.key && isclose(p.freq_hz, point.freq_hz)));
        self.points.push(point);
        self.points.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz)); // stable, as Python's sort
    }

    pub fn current(&self, key: &Key) -> Vec<&Point> {
        self.points.iter().filter(|p| p.key == *key).collect()
    }

    pub fn earlier(&self, key: &Key) -> Vec<&Point> {
        self.points.iter().filter(|p| p.key != *key).collect()
    }

    pub fn clear(&mut self) {
        self.points.clear();
    }
}

/// The panel's modes below `F_MODES`, at most `MAX_MODES`.
pub fn mode_count(plate: &Plate) -> usize {
    let s = plate.scale();
    let reach = (TWO_PI * F_MODES / s).sqrt();
    let m_top = (plate.a / PI * reach) as usize + 1;
    let n_top = (plate.b / PI * reach) as usize + 1;
    let mut count = 0;
    for m in 1..=m_top {
        for n in 1..=n_top {
            let f = PI * PI * ((m as f64 / plate.a).powi(2) + (n as f64 / plate.b).powi(2)) * s / TWO_PI;
            if f < F_MODES {
                count += 1;
            }
        }
    }
    count.clamp(1, MAX_MODES)
}

/// The panel's first mode (Hz).
pub fn first_mode(panel: &Panel) -> f64 {
    let p = panel.plate();
    PI * PI * (1.0 / (p.a * p.a) + 1.0 / (p.b * p.b)) * p.scale() / TWO_PI
}

/// Simulated seconds a second of the page's run at 1×: two of the drive's periods (or of the first mode's).
pub fn pace(panel: &Panel, drive: &Drive) -> f64 {
    let f = if drive.on() { drive.freq_hz } else { first_mode(panel) };
    2.0 / f
}

pub struct LiveAcoustics {
    pub panel: Panel,
    pub drive: Drive,
    pub recorder: Recorder,
    pub edits: Vec<f64>,
    pub t: f64,
    pub changed_at: f64,
    pub plate: Plate,
    pub grid: PlateGrid,
    pub body: ModalBody,
    pub m: Vec<usize>,
    pub n: Vec<usize>,
    pub norm: f64,
    pub record: SampleBuffer, // the modes' velocities and, last, the drive's phase
    pub landed: bool,
    pub landed_phasors: Option<Vec<c64>>, // the last point's modes' phasors ...
    pub landed_hz: f64,                   // ... and its frequency
}

impl LiveAcoustics {
    pub fn new(panel: Panel, drive: Drive) -> Self {
        let plate = panel.plate();
        let mut live = Self {
            body: plate_body(&plate, panel.zeta(), PLATE_POINTS, 1),
            grid: plate_grid(&plate, PLATE_POINTS),
            plate,
            panel,
            drive,
            recorder: Recorder::default(),
            edits: Vec::new(),
            t: 0.0,
            changed_at: 0.0,
            m: Vec::new(),
            n: Vec::new(),
            norm: 1.0,
            record: SampleBuffer::new(1, 1),
            landed: false,
            landed_phasors: None,
            landed_hz: 0.0,
        };
        live.reset();
        live
    }

    // ------------------------------------------------------------- building

    /// Back to t = 0 at rest, the drive's phase 0; the landed points kept.
    pub fn reset(&mut self) {
        self.t = 0.0;
        self.build();
        self.body.t0 = 0.0;
        self.body.theta0 = 0.0;
        self.apply_drive();
        self.record.clear();
        self.changed_at = 0.0;
        self.edits.clear();
        self.landed = false;
        self.landed_phasors = None;
        self.landed_hz = 0.0;
    }

    fn build(&mut self) {
        let plate = self.panel.plate();
        let count = mode_count(&plate);
        self.plate = plate;
        self.grid = plate_grid(&plate, PLATE_POINTS);
        self.body = plate_body(&plate, self.panel.zeta(), PLATE_POINTS, count);
        let modes = rect_modes(&plate, count);
        self.m = modes.iter().map(|md| md.m).collect();
        self.n = modes.iter().map(|md| md.n).collect();
        self.norm = (plate.surface_mass() * plate.a * plate.b / 4.0).sqrt(); // a mass-normalized shape's sin sin over this
        let capacity = (4.0 * 2.0 * PERIODS * SAMPLES_A_PERIOD) as usize;
        self.record = SampleBuffer::new(count + 1, capacity);
    }

    fn forcing(&self) -> Forcing {
        let d = &self.drive;
        if !d.on() {
            return Forcing::default();
        }
        if d.kind == Kind::Shaker {
            let (x0, y0) = self.drive_point();
            let p = self.shapes_at(x0, y0).iter().map(|v| c64::new(*v, 0.0)).collect();
            return Forcing {
                amplitude: d.force,
                omega: d.omega(),
                p: Some(p),
                support: false,
            };
        }
        let f = radiation::plane_wave_forces(&self.plate, &self.m, &self.n, d.angle.to_radians(), d.freq_hz, &AIR);
        // the body's force is Im(p A e^{iθ}); the blocked pressure is Re(2p₀ X Y e^{iθ}) = Im(i 2p₀ X Y e^{iθ})
        Forcing {
            amplitude: d.pressure,
            omega: d.omega(),
            p: Some(f.iter().map(|z| c64::new(-z.im, z.re) / self.norm).collect()),
            support: false,
        }
    }

    fn apply_drive(&mut self) {
        let theta = self.body.theta(self.t);
        let forcing = self.forcing();
        self.body.set_drive(self.t, forcing, theta);
    }

    /// The drive's phase at t.
    pub fn theta(&self, t: f64) -> f64 {
        self.body.theta(t)
    }

    // ------------------------------------------------------------- live changes

    pub fn set_drive(&mut self, drive: Drive) {
        if drive == self.drive {
            return;
        }
        self.drive = drive;
        self.apply_drive();
        self.restart();
    }

    pub fn set_panel(&mut self, panel: Panel) {
        let old = self.panel.clone();
        if panel == old {
            return;
        }
        let theta = self.theta(self.t);
        let same_modes = Panel {
            loss: old.loss,
            ..panel.clone()
        } == old;
        if same_modes {
            let (q, v) = self.body.coords(self.t);
            self.panel = panel;
            let forcing = self.body.forcing.clone();
            self.body = plate_body(&self.plate, self.panel.zeta(), PLATE_POINTS, self.m.len());
            self.body.set_drive(self.t, forcing, theta);
            self.body.start(self.t, &q, &v);
        } else {
            let (u, v) = self.body.outputs(self.t);
            let (old_grid, old_plate) = (self.grid.clone(), self.plate);
            self.panel = panel;
            self.build();
            let u = plate_resample(&u, &old_grid, &old_plate, &self.grid, &self.plate);
            let ratio = old_plate.surface_mass() / self.plate.surface_mass(); // momentum kept
            let v: Vec<f64> = plate_resample(&v, &old_grid, &old_plate, &self.grid, &self.plate)
                .iter()
                .map(|x| x * ratio)
                .collect();
            let forcing = self.forcing();
            self.body.set_drive(self.t, forcing, theta);
            let (q, qd) = plate_coords(&self.body, &self.plate, &self.grid, &u, &v);
            self.body.start(self.t, &q, &qd);
        }
        self.restart();
    }

    /// A change's mark now: a drag's run of changes, each within `MARK_GAP` of the last, is one mark.
    fn mark(&mut self) {
        match self.edits.last_mut() {
            Some(last) if self.t - *last < MARK_GAP => *last = self.t,
            _ => self.edits.push(self.t),
        }
    }

    /// A change: the measurement starts again (the landed points stay).
    fn restart(&mut self) {
        self.changed_at = self.changed_at.max(self.t);
        self.mark();
        self.landed = false;
    }

    // ------------------------------------------------------------- the panel now

    /// The panel's displacement over its grid now (a row a y, flattened).
    pub fn shape(&self) -> Vec<f64> {
        self.body.outputs(self.t).0
    }

    /// The shaker's point (m).
    pub fn drive_point(&self) -> (f64, f64) {
        (self.drive.at.0 * self.plate.a, self.drive.at.1 * self.plate.b)
    }

    pub fn key(&self) -> Key {
        Key {
            panel: self.panel.clone(),
            drive: self.drive.key(),
        }
    }

    /// The modes' count.
    pub fn modes(&self) -> usize {
        self.m.len()
    }

    // ------------------------------------------------------------- running

    /// Run on by `duration`: the samples taken for the measurement.
    pub fn advance(&mut self, duration: f64) -> usize {
        if duration <= 0.0 {
            return 0;
        }
        let t1 = self.t + duration;
        let mut taken = 0;
        if self.drive.on() && !self.landed {
            let dt = 1.0 / (self.drive.freq_hz * SAMPLES_A_PERIOD);
            let start = self.t.max(t1 - 2.0 * PERIODS / self.drive.freq_hz - dt);
            let k0 = (start / dt).floor() as i64 + 1;
            let k1 = (t1 / dt + 1e-9).floor() as i64;
            let times: Vec<f64> = (k0..=k1).map(|k| k as f64 * dt).collect();
            if !times.is_empty() {
                let (_, qd) = self.body.coords_many(&times);
                let mut rows = Vec::with_capacity(times.len() * (self.m.len() + 1));
                for (row, t) in qd.iter().zip(&times) {
                    rows.extend(row);
                    rows.push(self.body.theta(*t));
                }
                self.record.extend(&times, &rows);
                taken = times.len();
            }
        }
        self.t = t1;
        if taken > 0 {
            self.measure();
        }
        taken
    }

    /// The first row after the last change (not at it).
    pub fn since_change(&self) -> usize {
        self.record.t.partition_point(|t| *t <= self.changed_at)
    }

    /// The modes' velocity phasors over the `newest`-th window back (0 the last): `PERIODS` whole periods, or None
    /// if the run since the last change doesn't reach back so far.
    fn fit(&self, newest: usize) -> Option<Vec<c64>> {
        let from = self.since_change();
        let len = self.record.len();
        if len < from + 4 {
            return None;
        }
        let last = self.record.columns - 1;
        let phase = |i: usize| self.record.row(i)[last];
        let end = phase(len - 1) - newest as f64 * PERIODS * TWO_PI;
        let start = end - PERIODS * TWO_PI;
        if phase(from) > start + TWO_PI / SAMPLES_A_PERIOD {
            return None;
        }
        let keep: Vec<usize> = (from..len)
            .filter(|&i| phase(i) > start && phase(i) <= end + 1e-12)
            .collect();
        let basis = FMat::<f64>::from_fn(keep.len(), 3, |r, c| {
            let p = phase(keep[r]);
            [p.cos(), p.sin(), 1.0][c]
        });
        let y = FMat::<f64>::from_fn(keep.len(), last, |r, c| self.record.row(keep[r])[c]);
        let coef = lstsq_real(&basis, &y);
        Some((0..last).map(|c| c64::new(coef[(0, c)], -coef[(1, c)])).collect())
    }

    fn measure(&mut self) {
        if self.t - self.changed_at < self.settle_time() {
            return;
        }
        let (Some(new), Some(old)) = (self.fit(0), self.fit(1)) else {
            return;
        };
        let (probe_new, probe_old) = (self.probe(&new), self.probe(&old));
        let e_new: f64 = new.iter().map(|z| z.norm_sqr()).sum();
        let e_old: f64 = old.iter().map(|z| z.norm_sqr()).sum();
        if e_new <= 0.0 || (e_new - e_old).abs() > STEADY * e_new {
            return;
        }
        if probe_new.norm() == 0.0 || (probe_new / probe_old).arg().abs() > STEADY {
            return;
        }
        let point = self.measured(&new);
        self.recorder.land(point);
        self.landed_phasors = Some(new);
        self.landed_hz = self.drive.freq_hz;
        self.landed = true;
    }

    /// What the phase check (and the page's trace) follows, as weights on the modes' coordinates: the velocity at
    /// the shaker's point, or the panel's mean velocity.
    pub fn probe_weights(&self) -> Vec<f64> {
        if self.drive.kind == Kind::Shaker {
            let (x, y) = self.drive_point();
            return self.shapes_at(x, y);
        }
        self.mean_shapes()
    }

    /// Each mass-normalized mode's mean over the panel (odd m and n only).
    pub fn mean_shapes(&self) -> Vec<f64> {
        self.m
            .iter()
            .zip(&self.n)
            .map(|(m, n)| {
                let odd = |k: usize| if k % 2 == 1 { 2.0 } else { 0.0 };
                odd(*m) * odd(*n) / ((m * n) as f64 * PI * PI) / self.norm
            })
            .collect()
    }

    fn probe(&self, x: &[c64]) -> c64 {
        x.iter()
            .zip(self.probe_weights())
            .fold(c64::new(0.0, 0.0), |s, (z, w)| s + z * w)
    }

    /// Simulated seconds after a change before a point may land (`SETTLE` decay times), ∞ when off.
    pub fn settle_time(&self) -> f64 {
        if self.drive.on() {
            SETTLE / (self.panel.zeta() * self.drive.omega())
        } else {
            f64::INFINITY
        }
    }

    fn shapes_at(&self, x: f64, y: f64) -> Vec<f64> {
        let p = &self.plate;
        self.m
            .iter()
            .zip(&self.n)
            .map(|(m, n)| (*m as f64 * PI * x / p.a).sin() * (*n as f64 * PI * y / p.b).sin() / self.norm)
            .collect()
    }

    /// What a point says, from the modes' velocity phasors X (mass-normalized coordinates; see the module).
    pub fn measured(&self, x: &[c64]) -> Point {
        let (p, d) = (&self.plate, &self.drive);
        let (s, mass) = (p.a * p.b, p.surface_mass() * p.a * p.b);
        let u: Vec<c64> = x.iter().map(|z| z / self.norm).collect(); // the velocity's sin sin amplitudes
        let v2 = x.iter().map(|z| z.norm_sqr()).sum::<f64>() / (2.0 * mass);
        let w = radiation::radiated_power(p, &self.m, &self.n, &u, d.freq_hz, &AIR);
        let energy = mass * v2;
        let sigma = if v2 > 0.0 { w / (AIR.impedance() * s * v2) } else { 0.0 };
        let eta_rad = if energy > 0.0 { w / (d.omega() * energy) } else { 0.0 };
        let dissipated: f64 = x
            .iter()
            .enumerate()
            .map(|(i, z)| self.body.zeta[i] * self.body.omega[i] * z.norm_sqr())
            .sum();
        let (power_in, tl) = if d.kind == Kind::Shaker {
            // the force is Im(F e^{iθ}) = Re(−iF e^{iθ}); the point's velocity Re(V e^{iθ})
            let (px, py) = self.drive_point();
            let v_point = x
                .iter()
                .zip(self.shapes_at(px, py))
                .fold(c64::new(0.0, 0.0), |s, (z, w)| s + z * w);
            (0.5 * (c64::new(0.0, -d.force).conj() * v_point).re, f64::NAN)
        } else {
            let incident = d.pressure * d.pressure * radiation::incident_power(p, d.angle.to_radians(), &AIR);
            (
                0.0,
                if w > 0.0 {
                    10.0 * (incident / w).log10()
                } else {
                    f64::INFINITY
                },
            )
        };
        Point {
            freq_hz: d.freq_hz,
            key: self.key(),
            v2,
            radiated: w,
            sigma,
            eta_rad,
            power_in,
            dissipated,
            tl,
        }
    }

    /// The pressure across the panel's middle on the room's side (rows out from the panel, `slice_axes`), from the
    /// modes' phasors `x` at the drive's frequency, or the last point's at its own (None).
    pub fn slice(&self, x: Option<&[c64]>) -> Vec<Vec<c64>> {
        self.slice_job(x)()
    }

    /// `slice(x)` as a job owning what it reads, for a worker thread (0.04 to 0.3 s at the panel's defaults).
    pub fn slice_job(&self, x: Option<&[c64]>) -> impl FnOnce() -> Vec<Vec<c64>> + Send + 'static {
        let (x, f) = match x {
            Some(x) => (x.to_vec(), self.drive.freq_hz),
            None => (self.landed_phasors.clone().expect("a point has landed"), self.landed_hz),
        };
        let (xs, zs) = self.slice_axes(f);
        let u: Vec<c64> = x.iter().map(|z| z / self.norm).collect();
        let (plate, m, n) = (self.plate, self.m.clone(), self.n.clone());
        move || radiation::pressure_slice(&plate, &m, &n, &u, f, &xs, &zs, 0.5 * plate.b, &AIR)
    }

    /// The slice's x (along a, a fifth of a beyond each edge) and z (out to the panel's length) (m): at least
    /// `SLICE_WAVE` points to sound's wavelength (at most `SLICE_MOST`).
    pub fn slice_axes(&self, f: f64) -> (Vec<f64>, Vec<f64>) {
        let a = self.plate.a;
        let per = SLICE_WAVE * f / AIR.c; // points a meter
        let nx = SLICE_MOST.min(SLICE_X.max((1.4 * a * per).ceil() as usize));
        let nz = SLICE_MOST.min(SLICE_Z.max((a * per).ceil() as usize));
        let xs = (0..nx)
            .map(|i| -0.2 * a + 1.4 * a * i as f64 / (nx - 1) as f64)
            .collect();
        let zs = (0..nz)
            .map(|i| a / nz as f64 + (a - a / nz as f64) * i as f64 / (nz - 1) as f64)
            .collect();
        (xs, zs)
    }

    /// The modes' exact steady velocity phasors under the drive now, as Re(V e^{iθ}).
    pub fn steady_phasors(&self) -> Vec<c64> {
        self.body.steady.iter().map(|g| g * self.drive.omega()).collect()
    }
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Kind, |n: &str| Some(if n == "SOUND" {
    Kind::Sound
} else {
    Kind::Shaker
}));

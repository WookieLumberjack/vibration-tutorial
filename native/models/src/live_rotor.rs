//! The Jeffcott rotor live, `view_models/live_rotor.py`'s `LiveRotor`: spun up, held at a speed, pushed and
//! tapped by hand, weighted and changed as it runs; for Rotor stability, its whirl's spectra fed to a waterfall and
//! the run tripped once the disk whirls past a limit.
//!
//! `advance` steps the simulator and keeps a row every `RECORD_DT` (`COLUMNS`: the speed and the mark's angle,
//! the shaft's center at bearing A, the disk, midspan and bearing B about where gravity holds it, the disk's
//! slopes, and the forces on the disk cut free, `DISK_FORCES`). `sweeps` holds the run's 1X vectors, a revolution
//! a point (`RevolutionTracker`), one `Sweep` for each rotor the run has had, stale once it's changed: the Jeffcott
//! page's Bode and polar points. Each tap or let-go rings: over `RING_TIME` its full spectrum's peaks, the disk's
//! whirl's and its tilt's, land on the Campbell diagram (`rings`, `ring_peaks`), and its least damped whirl's decay
//! is measured (`ring_decay`, the matrix pencil), a point on Rotor stability's Stability tab.

use std::collections::HashMap;
use std::f64::consts::PI;

use faer::linalg::solvers::{DenseSolveCore, SolveLstsq};
use faer::{Mat, c64};

use crate::Result;
use crate::numeric::gradient;
use crate::rotor_simulator::{RPM, RotorSamples, RotorSimulator};
use crate::rotor_sweep::{RevolutionTracker, TrackedSweep, station_positions};
use crate::rotor_system::{RotorSystem, XD, YD, plane_part};
use crate::rotor_waterfall::{Waterfall, interp, whirl_spectrum};

/// s a row.
pub const RECORD_DT: f64 = 5e-4;
/// s a ring is measured over.
pub const RING_TIME: f64 = 1.0;
/// s: and over its first part, for the well damped modes.
const SHORT_RING: f64 = 0.25;
const RING_DRIFT: f64 = 0.03;
/// The most peaks a ring lands.
const RING_PEAKS: usize = 4;
/// A peak under this share of the ring's largest isn't landed.
const RING_FLOOR: f64 = 0.1;
/// Nor on its tilt, where the bouncing modes tilt the disk too, and more.
const TILT_FLOOR: f64 = 0.005;
/// Samples the ring's spectrum is taken over (resampled evenly).
const RING_POINTS: usize = 4096;
/// N·s: a tap on the disk, downward.
pub const TAP_IMPULSE: f64 = 5e-3;
/// N·m·s on θx + iθy: and on its face, tilting it.
pub const TAP_TILT: c64 = c64 { re: 0.0, im: 2.5e-4 };
pub const RAMP: f64 = 500.0;
const DECAY_POINTS: usize = 1200;
const DECAY_ORDER: usize = 8;
const DECAY_RANK: f64 = 1e-3;
const DECAY_FLOOR: f64 = 0.1;
const MIN_DECAY: f64 = 0.2;
const MIN_HZ: f64 = 2.0;
pub const WATERFALL_BLOCK: f64 = 0.5;
pub const WATERFALL_HZ: f64 = 300.0;
/// s: changes closer than this share one mark (`live_run.MARK_GAP`).
const MARK_GAP: f64 = 0.25;
const CAPACITY: usize = 200_000;
/// rad/s: a turning shaft's sag through a ramp is interpolated between speeds this far apart.
const SAG_NODE: f64 = 1.0;

pub const STATION_NAMES: [&str; 4] = ["A", "D", "M", "B"];
pub const DISK_FORCES: [&str; 8] = [
    "unbalance",
    "shaft",
    "cross",
    "damping",
    "rub",
    "gravity",
    "hand",
    "net",
];
pub const N_COLUMNS: usize = 2 + 8 + 2 + 16;
pub type Row = [f64; N_COLUMNS];

/// The column named `name` (`COL`): rpm, phase, xA, yA, … xB, yB, tx, ty, unbalance_x, unbalance_y, …, net_y.
pub fn col(name: &str) -> usize {
    let fixed = [
        "rpm", "phase", "xA", "yA", "xD", "yD", "xM", "yM", "xB", "yB", "tx", "ty",
    ];
    if let Some(i) = fixed.iter().position(|c| *c == name) {
        return i;
    }
    let (force, axis) = name.rsplit_once('_').expect("a force's column is force_x or force_y");
    12 + 2 * DISK_FORCES.iter().position(|f| *f == force).expect("a disk force") + usize::from(axis == "y")
}

/// What a ring's least damped whirl did (`DecayPoint`): the speed it rang at (rpm), its frequency (Hz, + forward,
/// − backward), its damping ratio (negative: it grew) and which of the run's rotors it rang on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecayPoint {
    pub rpm: f64,
    pub hz: f64,
    pub zeta: f64,
    pub rotor: usize,
}

/// A peak a ring landed (`RingPoint`): the speed it rang at (rpm), its frequency (Hz, + forward, − backward) and
/// its height on the ring's full spectrum, as a share of its largest.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RingPoint {
    pub rpm: f64,
    pub hz: f64,
    pub size: f64,
}

/// The 1X vectors measured on one rotor (`Sweep`), and whether that rotor has since been changed.
#[derive(Debug, Clone, PartialEq)]
pub struct Sweep {
    pub sweep: TrackedSweep,
    pub stale: bool,
}

#[derive(Debug, Clone)]
struct Ring {
    t0: f64,
    rpm: f64,
    t: Vec<f64>,
    /// The disk's vibration, x + iy.
    z: Vec<c64>,
    /// Its slopes, θx + iθy.
    tilt: Vec<c64>,
    phase: Vec<f64>,
}

/// The rows kept, oldest first, the oldest half dropped when full (`SampleBuffer`); a row the live rotor's
/// `COLUMNS` unless another is given.
#[derive(Debug, Clone)]
pub struct RotorRecord<R = Row> {
    pub t: Vec<f64>,
    pub rows: Vec<R>,
    /// The most rows kept: the oldest half dropped when full.
    pub capacity: usize,
}

impl<R> Default for RotorRecord<R> {
    fn default() -> Self {
        Self::with_capacity(CAPACITY)
    }
}

impl<R> RotorRecord<R> {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            t: Vec::new(),
            rows: Vec::new(),
            capacity,
        }
    }

    pub fn clear(&mut self) {
        self.t.clear();
        self.rows.clear();
    }

    /// The first row after `t0` (not at it): `live_run.after`'s.
    pub fn after(&self, t0: f64) -> usize {
        self.t.partition_point(|t| *t <= t0)
    }
}

impl<R: Copy> RotorRecord<R> {
    pub fn extend(&mut self, t: &[f64], rows: &[R]) {
        let cap = self.capacity;
        let k = t.len().min(cap);
        if self.t.len() + k > cap {
            let keep = self.t.len().min(cap / 2).min(cap - k);
            let start = self.t.len() - keep;
            self.t.drain(..start);
            self.rows.drain(..start);
        }
        self.t.extend(&t[t.len() - k..]);
        self.rows.extend(&rows[rows.len() - k..]);
    }

    /// The first row within the last `seconds` (`SampleBuffer.window`).
    pub fn window_start(&self, seconds: f64) -> usize {
        self.t
            .last()
            .map_or(0, |end| self.t.partition_point(|t| *t < end - seconds))
    }
}

/// The steps to keep: the first at or after each multiple of `RECORD_DT` from `next` on, `next` moved past them.
pub fn record_rows(t: &[f64], next: &mut f64) -> Vec<usize> {
    let slot: Vec<f64> = t.iter().map(|v| (v / RECORD_DT).floor()).collect();
    let keep: Vec<usize> = (0..t.len())
        .filter(|&i| slot[i] >= *next / RECORD_DT - 1e-9 && (i == 0 || slot[i] - slot[i - 1] > 0.0))
        .collect();
    if let Some(&last) = keep.last() {
        *next = (slot[last] + 1.0) * RECORD_DT;
    }
    keep
}

/// The rotor stepped live (`LiveRotor`).
pub struct LiveRotor {
    pub record: RotorRecord,
    pub changed_at: f64,
    pub edits: Vec<f64>,
    pub sim: RotorSimulator,
    /// Each rotor the run has had: its 1X vectors, and whether it has since been changed.
    pub sweeps: Vec<Sweep>,
    pub rings: Vec<RingPoint>,
    pub decays: Vec<DecayPoint>,
    pub waterfall: Option<Waterfall>,
    /// m: the disk's whirl past which the run trips.
    pub trip: Option<f64>,
    pub tripped: bool,
    ring: Option<Ring>,
    tracker: RevolutionTracker,
    next_row: f64,
    sags: HashMap<i64, Vec<f64>>,
}

impl LiveRotor {
    pub fn new(system: RotorSystem, rpm: f64) -> Result<Self> {
        let mut live = Self {
            record: RotorRecord::default(),
            changed_at: 0.0,
            edits: Vec::new(),
            sim: RotorSimulator::new(system.clone())?,
            sweeps: Vec::new(),
            rings: Vec::new(),
            decays: Vec::new(),
            waterfall: None,
            trip: None,
            tripped: false,
            ring: None,
            tracker: RevolutionTracker::default(),
            next_row: 0.0,
            sags: HashMap::new(),
        };
        live.start(system, rpm)?;
        Ok(live)
    }

    pub fn t(&self) -> f64 {
        self.sim.t
    }

    pub fn system(&self) -> &RotorSystem {
        &self.sim.system
    }

    pub fn rpm(&self) -> f64 {
        self.sim.omega * RPM
    }

    pub fn set_rpm(&self) -> f64 {
        self.sim.target * RPM
    }

    pub fn held(&self) -> bool {
        self.sim.hand != c64::new(0.0, 0.0)
    }

    pub fn ringing(&self) -> bool {
        self.ring.is_some()
    }

    /// The latest row (zeros before the first).
    pub fn last(&self) -> Row {
        self.record.rows.last().copied().unwrap_or([0.0; N_COLUMNS])
    }

    pub fn value(&self, name: &str) -> f64 {
        self.last()[col(name)]
    }

    fn mark(&mut self) {
        let t = self.t();
        match self.edits.last_mut() {
            Some(last) if t - *last < MARK_GAP => *last = t,
            _ => self.edits.push(t),
        }
    }

    /// A change, marked: what's read since the last one starts from now.
    pub fn mark_change(&mut self) {
        self.changed_at = self.changed_at.max(self.t());
        self.mark();
    }

    /// From rest, heading for `rpm`: the clock, the record, the sweeps and the rings start again.
    pub fn start(&mut self, system: RotorSystem, rpm: f64) -> Result<()> {
        let accel = self.sim.accel;
        self.sim = RotorSimulator::new(system)?;
        self.sim.accel = accel;
        self.sim.target = rpm / RPM;
        self.record = RotorRecord::default();
        self.changed_at = 0.0;
        self.edits.clear();
        self.sweeps.clear();
        self.rings.clear();
        self.decays.clear();
        self.tripped = false;
        if let Some(w) = self.waterfall.as_mut() {
            w.clear();
        }
        self.ring = None;
        self.next_row = 0.0;
        self.sags.clear();
        self.new_sweep();
        Ok(())
    }

    /// A new sweep for the rotor as it now is, tracked from here.
    fn new_sweep(&mut self) {
        self.sweeps.push(Sweep {
            sweep: TrackedSweep::new(self.sim.accel * RPM, true),
            stale: false,
        });
        self.tracker = RevolutionTracker::default();
    }

    /// The old rotors' sweeps gone, a new one begun.
    pub fn clear_sweeps(&mut self) {
        self.sweeps.clear();
        self.new_sweep();
    }

    /// A live change: the motion carries on (a heavier disk keeps its momentum), the change marked; the old
    /// rotor's sweeps go stale.
    pub fn set_system(&mut self, system: RotorSystem) -> Result<()> {
        if system == self.sim.system {
            return Ok(());
        }
        let (old, n_old) = (self.sim.system.disc_mass, self.sim.n_dof());
        let new = system.disc_mass;
        self.sim.set_system(system)?;
        let n = self.sim.n_dof();
        if new != old && n == n_old {
            for d in [XD, YD] {
                self.sim.state[n + d] *= old / new;
            }
        }
        self.sags.clear();
        self.mark_change();
        self.sweeps.iter_mut().for_each(|s| s.stale = true);
        self.new_sweep();
        self.ring = None;
        Ok(())
    }

    /// Head for `rpm` at the ramp rate.
    pub fn set_speed(&mut self, rpm: f64) {
        self.sim.target = rpm.max(0.0) / RPM;
    }

    pub fn set_ramp(&mut self, rpm_per_s: f64) {
        self.sim.accel = rpm_per_s / RPM;
    }

    /// The reader's push on the disk (N) while held; 0 lets go, and it rings.
    pub fn hand(&mut self, force: c64) {
        let was = self.held();
        self.sim.hand = force;
        if force != c64::new(0.0, 0.0) {
            self.mark();
            self.ring = None;
        } else if was {
            self.mark_change();
            self.start_ring();
        }
    }

    /// A sharp hit on the disk, downward and off center: it rings.
    pub fn tap(&mut self) {
        self.tap_with(c64::new(0.0, -TAP_IMPULSE), TAP_TILT);
    }

    pub fn tap_with(&mut self, impulse: c64, tilt: c64) {
        self.sim.tap(impulse.re, impulse.im, tilt.re, tilt.im);
        self.mark_change();
        self.start_ring();
    }

    pub fn clear_rings(&mut self) {
        self.rings.clear();
        self.decays.clear();
    }

    /// Take the disk's full spectrum a block at a time from now on.
    pub fn watch_spectra(&mut self) {
        self.waterfall = Some(Waterfall::new(WATERFALL_BLOCK, WATERFALL_HZ));
    }

    fn start_ring(&mut self) {
        self.ring = Some(Ring {
            t0: self.t(),
            rpm: self.rpm(),
            t: Vec::new(),
            z: Vec::new(),
            tilt: Vec::new(),
            phase: Vec::new(),
        });
    }

    /// Step on by `duration` s (looping over the simulator's cap); the steps taken. Tripped, nothing.
    pub fn advance(&mut self, duration: f64) -> Result<usize> {
        self.advance_with(duration, |_, _| Ok(()))
    }

    /// `advance`, `after` given each batch of samples once the rotor has taken it (what a page built on the live
    /// rotor adds to `_take`; it may trip the run).
    pub fn advance_with(
        &mut self,
        duration: f64,
        mut after: impl FnMut(&mut Self, &RotorSamples) -> Result<()>,
    ) -> Result<usize> {
        let end = self.t() + duration;
        let mut steps = 0;
        while self.t() < end - 1e-12 && !self.tripped {
            let s = self.sim.advance(end - self.t())?;
            if s.t.is_empty() {
                break;
            }
            steps += s.t.len();
            self.take(&s)?;
            after(self, &s)?;
        }
        Ok(steps)
    }

    /// Where gravity holds the rotor at Ω (n_dof), as `vibration` takes it off q (`rotor_sweep.sag_at`): a turning
    /// shaft's own sag at a steady speed, and through a ramp interpolated between the sags SAG_NODE apart either
    /// side of Ω; zero without gravity. Read from the kept sags where the record's steps left them, else worked
    /// out. The 3D view draws q less this, about the same origin as the record's orbits (#910).
    pub fn sag_at(&self, omega: f64, steady: bool) -> Vec<f64> {
        let system = &self.sim.system;
        let n = system.n_dof();
        if system.gravity == 0.0 {
            return vec![0.0; n];
        }
        let sag = |w: f64| -> Vec<f64> {
            match self.sags.get(&(w.to_bits() as i64)) {
                Some(s) => s.clone(),
                None => system.static_deflection(w).unwrap_or_else(|_| vec![0.0; n]),
            }
        };
        if !system.periodic() {
            return system.static_deflection(omega).unwrap_or_else(|_| vec![0.0; n]);
        }
        if steady {
            return sag(omega);
        }
        let lo = (omega / SAG_NODE).floor();
        let grid = [SAG_NODE * lo, SAG_NODE * (lo + 1.0)];
        let (a, b) = (sag(grid[0]), sag(grid[1]));
        (0..n).map(|i| interp(omega, &grid, &[a[i], b[i]])).collect()
    }

    /// A turning shaft's sag at Ω, kept (its harmonic balance is the costly part).
    fn sag(&mut self, omega: f64) -> Result<Vec<f64>> {
        let key = omega.to_bits() as i64;
        if let Some(s) = self.sags.get(&key) {
            return Ok(s.clone());
        }
        if self.sags.len() > 512 {
            self.sags.clear();
        }
        let s = self.sim.system.static_deflection(omega)?;
        self.sags.insert(key, s.clone());
        Ok(s)
    }

    /// q less where gravity holds the rotor at each step's speed (`rotor_sweep.vibration`).
    fn vibration(&mut self, q: &[Vec<f64>], omega: &[f64]) -> Result<Vec<Vec<f64>>> {
        let system = self.sim.system.clone();
        if system.gravity == 0.0 {
            return Ok(q.to_vec());
        }
        let (lo, hi) = omega
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), w| (a.min(*w), b.max(*w)));
        let less = |q: &[f64], s: &[f64]| -> Vec<f64> { q.iter().zip(s).map(|(a, b)| a - b).collect() };
        if system.periodic() && omega.len() > 1 && hi > lo {
            let first = (lo / SAG_NODE).floor() as i64;
            let last = (hi / SAG_NODE).ceil() as i64;
            let grid: Vec<f64> = (first..=last).map(|k| SAG_NODE * k as f64).collect();
            let sags: Vec<Vec<f64>> = grid.iter().map(|&w| self.sag(w)).collect::<Result<_>>()?;
            let cols: Vec<Vec<f64>> = (0..sags[0].len())
                .map(|i| sags.iter().map(|s| s[i]).collect())
                .collect();
            return Ok(q
                .iter()
                .zip(omega)
                .map(|(q, &w)| {
                    q.iter()
                        .enumerate()
                        .map(|(i, v)| v - interp(w, &grid, &cols[i]))
                        .collect()
                })
                .collect());
        }
        if system.periodic() && !omega.is_empty() {
            let s = self.sag(omega[0])?;
            return Ok(q.iter().map(|q| less(q, &s)).collect());
        }
        if !system.speed_dependent() {
            let s = system.static_deflection(0.0)?;
            return Ok(q.iter().map(|q| less(q, &s)).collect());
        }
        q.iter()
            .zip(omega)
            .map(|(q, &w)| Ok(less(q, &system.static_deflection(w)?)))
            .collect()
    }

    fn take(&mut self, s: &RotorSamples) -> Result<()> {
        let system = self.sim.system.clone();
        let vib = self.vibration(&s.q, &s.omega)?;
        let shape = system.shape_matrix(&station_positions(&system));
        let xy: Vec<[f64; 8]> = vib
            .iter()
            .map(|q| {
                let (x, y) = (plane_part(q, 0), plane_part(q, 1));
                let mut out = [0.0; 8];
                for (st, row) in shape.iter().enumerate() {
                    out[2 * st] = row.iter().zip(&x).map(|(a, b)| a * b).sum();
                    out[2 * st + 1] = row.iter().zip(&y).map(|(a, b)| a * b).sum();
                }
                out
            })
            .collect();
        let stations: Vec<Vec<[f64; 2]>> = xy
            .iter()
            .map(|p| (0..4).map(|k| [p[2 * k], p[2 * k + 1]]).collect())
            .collect();
        let sweep = &mut self.sweeps.last_mut().expect("a sweep from the start").sweep;
        self.tracker.feed(sweep, &s.phase, &s.omega, &stations);
        let z: Vec<c64> = xy.iter().map(|p| c64::new(p[2], p[3])).collect();
        if let Some(w) = self.waterfall.as_mut() {
            w.feed(&s.t, &z, &s.omega);
        }
        if self.ring.is_some() {
            let tilt: Vec<c64> = vib.iter().map(|q| c64::new(q[XD + 1], q[YD + 1])).collect();
            self.feed_ring(s, &z, &tilt);
        }
        let mut k = self.rows(&s.t);
        if let Some(trip) = self.trip
            && let Some(first) = z.iter().position(|v| v.norm() > trip)
        {
            self.tripped = true;
            k.retain(|&i| i < first);
            k.push(first);
            if self.ring.is_some() {
                self.end_ring()?;
            }
        }
        if !k.is_empty() {
            let rows = self.table(s, &k, &xy);
            let t: Vec<f64> = k.iter().map(|&i| s.t[i]).collect();
            self.record.extend(&t, &rows);
        }
        Ok(())
    }

    /// The steps to keep: the first at or after each multiple of RECORD_DT.
    fn rows(&mut self, t: &[f64]) -> Vec<usize> {
        record_rows(t, &mut self.next_row)
    }

    fn table(&mut self, s: &RotorSamples, k: &[usize], xy: &[[f64; 8]]) -> Vec<Row> {
        let n = s.t.len();
        let nd = self.sim.n_dof();
        let (qdot, alpha): (Vec<Vec<f64>>, Vec<f64>) = if n > 1 {
            let cols: Vec<Vec<f64>> = (0..nd)
                .map(|i| gradient(&s.q.iter().map(|q| q[i]).collect::<Vec<_>>(), &s.t))
                .collect();
            (
                (0..n).map(|r| (0..nd).map(|i| cols[i][r]).collect()).collect(),
                gradient(&s.omega, &s.t),
            )
        } else {
            (vec![self.sim.qdot().to_vec()], vec![0.0])
        };
        let pick = |v: &[f64]| k.iter().map(|&i| v[i]).collect::<Vec<_>>();
        let (phase, omega, al) = (
            pick(&s.phase),
            pick(&s.omega),
            k.iter().map(|&i| alpha[i]).collect::<Vec<_>>(),
        );
        let q: Vec<Vec<f64>> = k.iter().map(|&i| s.q[i].clone()).collect();
        let qd: Vec<Vec<f64>> = k.iter().map(|&i| qdot[i].clone()).collect();
        let rub: Option<Vec<[f64; 4]>> = s.rub.as_ref().map(|r| k.iter().map(|&i| r[i]).collect());
        let f = disk_forces(&mut self.sim, &q, &qd, &phase, &omega, &al, rub.as_deref());
        k.iter()
            .enumerate()
            .map(|(r, &i)| {
                let mut row = [0.0; N_COLUMNS];
                row[0] = s.omega[i] * RPM;
                row[1] = s.phase[i].rem_euclid(2.0 * PI);
                row[2..10].copy_from_slice(&xy[i]);
                row[10] = s.q[i][XD + 1];
                row[11] = s.q[i][YD + 1];
                for (j, c) in f[r].iter().enumerate() {
                    row[12 + 2 * j] = c.re;
                    row[13 + 2 * j] = c.im;
                }
                row
            })
            .collect()
    }

    fn feed_ring(&mut self, s: &RotorSamples, z: &[c64], tilt: &[c64]) {
        let (rpm, now) = (self.rpm(), self.t());
        let ring = self.ring.as_mut().expect("ringing");
        if ring.rpm > 0.0 && (rpm - ring.rpm).abs() > RING_DRIFT * ring.rpm {
            self.ring = None;
            return;
        }
        ring.t.extend(&s.t);
        ring.z.extend(z);
        ring.tilt.extend(tilt);
        ring.phase.extend(&s.phase);
        if now - ring.t0 >= RING_TIME {
            let _ = self.end_ring();
        }
    }

    /// The ring is over (its time is up, or the run tripped): land its peaks and its decay.
    fn end_ring(&mut self) -> Result<()> {
        let Some(ring) = self.ring.take() else { return Ok(()) };
        if ring.t.is_empty() {
            return Ok(());
        }
        // A well damped mode has died away long before the ring's end: its first part too, on the tilt.
        let short = ring.t.partition_point(|&t| t <= ring.t[0] + SHORT_RING);
        let parts = [
            ring_peaks(ring.rpm, &ring.t, &ring.z, &ring.phase, RING_FLOOR),
            ring_peaks(ring.rpm, &ring.t, &ring.tilt, &ring.phase, TILT_FLOOR),
            ring_peaks(
                ring.rpm,
                &ring.t[..short],
                &ring.tilt[..short],
                &ring.phase[..short],
                TILT_FLOOR,
            ),
        ];
        let mut found: Vec<RingPoint> = Vec::new();
        for part in parts {
            let before = found.len();
            for p in part {
                if found[..before].iter().all(|q| (p.hz - q.hz).abs() > 3.0 / SHORT_RING) {
                    found.push(p);
                }
            }
        }
        self.rings.extend(found);
        if let Some(mut d) = ring_decay(ring.rpm, &ring.t, &ring.z, &ring.phase)? {
            d.rotor = self.sweeps.len() - 1;
            self.decays.push(d);
        }
        Ok(())
    }
}

/// The forces on the disk, cut free, each f_x + i f_y (N) (`disk_forces`): the unbalance's, the shaft's spring,
/// the cross-coupled push, the damping, a ring's, gravity, the hand's, and their sum, m a.
pub fn disk_forces(
    sim: &mut RotorSimulator,
    q: &[Vec<f64>],
    qdot: &[Vec<f64>],
    phase: &[f64],
    omega: &[f64],
    alpha: &[f64],
    rub: Option<&[[f64; 4]]>,
) -> Vec<[c64; 8]> {
    let s = sim.system.clone();
    let w = if omega.is_empty() {
        0.0
    } else {
        omega.iter().sum::<f64>() / omega.len() as f64
    };
    let g = s.gravity_load(w);
    let grav = c64::new(g[XD], g[YD]);
    let hand = if sim.hand_at == XD {
        sim.hand
    } else {
        c64::new(0.0, 0.0)
    };
    let k = s.stiffness(w);
    let skew = |i: usize, j: usize| 0.5 * (k[(i, j)] - k[(j, i)]);
    let (_, c0, gm, _) = s.matrices();
    let c = s.damping(w) + faer::Scale(w) * gm;
    let _ = c0;
    let harmonics = if s.periodic() { s.harmonics() } else { Vec::new() };
    (0..q.len())
        .map(|r| {
            let every = sim.force(phase[r], omega[r], alpha[r], w, None);
            let unb = s.mass_unbalance() * c64::new(omega[r] * omega[r], -alpha[r]) * c64::from_polar(1.0, phase[r]);
            let dot = |row: usize, m: &dyn Fn(usize, usize) -> f64, v: &[f64]| -> f64 {
                v.iter().enumerate().map(|(j, x)| m(row, j) * x).sum()
            };
            let cross = c64::new(-dot(XD, &skew, &q[r]), -dot(YD, &skew, &q[r]));
            // `stiffness_at(w, φ)`, its harmonics built once a call: they took a cracked shaft's every frame (#911)
            let mut kt = k.clone();
            for (h, e) in &harmonics {
                let turn = c64::from_polar(2.0, *h as f64 * phase[r]);
                kt += Mat::from_fn(e.nrows(), e.ncols(), |i, j| (turn * e[(i, j)]).re);
            }
            let sym = |i: usize, j: usize| kt[(i, j)] - skew(i, j);
            let bend = c64::new(-dot(XD, &sym, &q[r]), -dot(YD, &sym, &q[r]));
            let spring = bend + c64::new(every[XD], every[YD]) - unb - grav - hand;
            let cm = |i: usize, j: usize| c[(i, j)];
            let damp = c64::new(-dot(XD, &cm, &qdot[r]), -dot(YD, &cm, &qdot[r]));
            let ring = rub.map_or(c64::new(0.0, 0.0), |b| c64::new(b[r][0], b[r][1]));
            let parts = [unb, spring, cross, damp, ring, grav, hand];
            let net: c64 = parts.iter().sum();
            [
                parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], parts[6], net,
            ]
        })
        .collect()
}

/// z less its steady part, a constant and 1X forward and backward, by least squares (`_without_1x`): z less its
/// projection on the basis's span, which every least-squares fit leaves. At rest the three are one column (φ
/// constant): the span's rank is NumPy's `lstsq`'s, the singular values above max(n, 3) ε of the largest.
fn without_1x(z: &[c64], phase: &[f64]) -> Vec<c64> {
    let n = z.len();
    let basis = Mat::<c64>::from_fn(n, 3, |i, j| match j {
        0 => c64::new(1.0, 0.0),
        1 => c64::from_polar(1.0, phase[i]),
        _ => c64::from_polar(1.0, -phase[i]),
    });
    let Ok(svd) = basis.thin_svd() else {
        return z.to_vec();
    };
    let sv: Vec<f64> = (0..svd.S().dim()).map(|i| svd.S()[i].re).collect();
    let top = sv.iter().copied().fold(0.0, f64::max);
    let u = svd.U();
    let mut rest = z.to_vec();
    for (k, _) in sv
        .iter()
        .enumerate()
        .filter(|(_, s)| **s > top * n.max(3) as f64 * f64::EPSILON)
    {
        let along: c64 = (0..n).map(|i| u[(i, k)].conj() * z[i]).sum();
        rest.iter_mut().enumerate().for_each(|(i, r)| *r -= u[(i, k)] * along);
    }
    rest
}

/// The poles s (1/s) of the damped complex exponentials in z, evenly sampled at dt, and their amplitudes: the
/// matrix pencil (`pencil_poles`), at most `DECAY_ORDER`, the singular values above `DECAY_RANK` of the largest.
pub fn pencil_poles(z: &[c64], dt: f64) -> Result<(Vec<c64>, Vec<f64>)> {
    let n = z.len();
    let l = n / 3;
    let y = Mat::<c64>::from_fn(n - l, l + 1, |i, j| z[i + j]);
    let svd = y.thin_svd().map_err(|e| format!("the pencil's SVD: {e:?}"))?;
    let sv: Vec<f64> = (0..svd.S().dim()).map(|i| svd.S()[i].re).collect();
    let m = DECAY_ORDER.min(sv.iter().filter(|s| **s > DECAY_RANK * sv[0]).count());
    if m == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    // Vh's first m rows: the conjugates of V's first m columns.
    let v = Mat::<c64>::from_fn(m, l + 1, |i, j| svd.V()[(j, i)].conj());
    let a = Mat::<c64>::from_fn(m, l, |i, j| v[(i, j + 1)]);
    let b = Mat::<c64>::from_fn(m, l, |i, j| v[(i, j)]);
    // pinv(B) = Bᴴ (B Bᴴ)⁻¹, B of full row rank.
    let bbh = &b * b.adjoint();
    let pinv = b.adjoint() * bbh.partial_piv_lu().inverse();
    let pencil = &a * &pinv;
    let e = pencil.eigen().map_err(|e| format!("the pencil's eigenvalues: {e:?}"))?;
    let lam: Vec<c64> = (0..m).map(|i| e.S()[i]).filter(|l| l.norm() > 1e-12).collect();
    let vand = Mat::<c64>::from_fn(n, lam.len(), |i, j| lam[j].powi(i as i32));
    let rhs = Mat::<c64>::from_fn(n, 1, |i, _| z[i]);
    let amps = vand.qr().solve_lstsq(&rhs);
    let poles = lam.iter().map(|l| l.ln() / dt).collect();
    Ok((poles, (0..lam.len()).map(|i| amps[(i, 0)].norm()).collect()))
}

/// How the ring's least damped whirl died away (or grew) (`ring_decay`): its steady 1X taken out, resampled
/// evenly and split by the matrix pencil; of the whirls at least `DECAY_FLOOR` of the largest, the least damped.
pub fn ring_decay(rpm: f64, t: &[f64], z: &[c64], phase: &[f64]) -> Result<Option<DecayPoint>> {
    if t.len() < 64 || t[t.len() - 1] - t[0] < MIN_DECAY {
        return Ok(None);
    }
    let rest = without_1x(z, phase);
    let (re, im): (Vec<f64>, Vec<f64>) = rest.iter().map(|c| (c.re, c.im)).unzip();
    let (t0, t1) = (t[0], t[t.len() - 1]);
    let even: Vec<f64> = (0..DECAY_POINTS)
        .map(|i| t0 + (t1 - t0) * i as f64 / (DECAY_POINTS - 1) as f64)
        .collect();
    let zs: Vec<c64> = even
        .iter()
        .map(|&x| c64::new(interp(x, t, &re), interp(x, t, &im)))
        .collect();
    let (poles, amps) = pencil_poles(&zs, even[1] - even[0])?;
    if poles.is_empty() {
        return Ok(None);
    }
    let big = amps.iter().copied().fold(0.0, f64::max);
    let keep: Vec<usize> = (0..poles.len())
        .filter(|&i| amps[i] >= DECAY_FLOOR * big && poles[i].im.abs() > 2.0 * PI * MIN_HZ)
        .collect();
    let zeta = |i: usize| -poles[i].re / poles[i].norm();
    let Some(&i) = keep.iter().min_by(|&&a, &&b| zeta(a).total_cmp(&zeta(b))) else {
        return Ok(None);
    };
    Ok(Some(DecayPoint {
        rpm,
        hz: poles[i].im / (2.0 * PI),
        zeta: zeta(i),
        rotor: 0,
    }))
}

/// The whirl frequencies a ring rang at (`ring_peaks`): the disk's whirl z = x + iy (or its tilt), its steady 1X
/// taken out, resampled evenly, its full spectrum's peaks (forward +, backward −), the largest `RING_PEAKS` above
/// `floor` of the largest, each refined between its bins.
pub fn ring_peaks(rpm: f64, t: &[f64], z: &[c64], phase: &[f64], floor: f64) -> Vec<RingPoint> {
    if t.len() < 64 || t[t.len() - 1] <= t[0] {
        return Vec::new();
    }
    let rest = without_1x(z, phase);
    let (re, im): (Vec<f64>, Vec<f64>) = rest.iter().map(|c| (c.re, c.im)).unzip();
    let n = RING_POINTS.min(t.len());
    let (t0, t1) = (t[0], t[t.len() - 1]);
    let step = (t1 - t0) / (n - 1) as f64;
    let even: Vec<f64> = (0..n)
        .map(|i| if i == n - 1 { t1 } else { i as f64 * step + t0 })
        .collect();
    let zs: Vec<c64> = even
        .iter()
        .map(|&x| c64::new(interp(x, t, &re), interp(x, t, &im)))
        .collect();
    let (f, a) = whirl_spectrum(&zs, even[1] - even[0]);
    let df = f[1] - f[0];
    let one_x = rpm / 60.0;
    // The 1X's leftover too.
    let clear = |i: usize| f[i].abs() > 2.0 * df && (f[i].abs() - one_x).abs() > 3.0 * df;
    let mut top: Vec<usize> = (1..a.len() - 1)
        .filter(|&i| a[i] > a[i - 1] && a[i] >= a[i + 1] && clear(i))
        .collect();
    if top.is_empty() {
        return Vec::new();
    }
    let big = top.iter().map(|&i| a[i]).fold(0.0, f64::max);
    top.retain(|&i| a[i] >= floor * big);
    // np.argsort (stable, ascending), reversed: the largest first, of equals the later first.
    top.sort_by(|&p, &q| a[p].total_cmp(&a[q]));
    top.reverse();
    top.truncate(RING_PEAKS);
    let first = a[top[0]];
    top.iter()
        .map(|&i| {
            let ln = |k: usize| (a[k] + 1e-300).ln();
            let (lo, mid, hi) = (ln(i - 1), ln(i), ln(i + 1));
            let bend = lo - 2.0 * mid + hi;
            let shift = if bend < 0.0 { 0.5 * (lo - hi) / bend } else { 0.0 };
            RingPoint {
                rpm,
                hz: f[i] + shift * df,
                size: a[i] / first,
            }
        })
        .collect()
}

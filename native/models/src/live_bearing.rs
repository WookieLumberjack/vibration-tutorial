//! The Bearings page's rotor live, `view_models/live_bearing.py`: the Jeffcott rotor in plain journal bearings or
//! in active magnetic bearings, run as Rotor stability ran it (`live_rotor::LiveRotor`), watched at journal A.
//!
//! - `hand` pushes journal A, not the disk (the simulator's `hand_at`): held, it moves the journal off its place
//!   in the film; let go, it returns, or whirls.
//! - `shake`: a shaker on journal A, amplitude cos(2π f t) (N, f_x + i f_y); 0 stops it.
//! - `journal` records journal A every `RECORD_DT` (`JOURNAL_COLUMNS`): where it is in its bearing, its velocity,
//!   the bearing's push on it (`bearing_push`: the film's whole force, or the magnets' pull and their controller's
//!   current) and the coils' control currents.
//! - `loci`: a point each time the speed has been held `SETTLE` s, the journal's mean place over the next
//!   `LOCUS_TIME` s (left alone: no hand, no shaker), a point a held speed.
//! - A magnet's journal past its backup bearing's clearance (`MagneticBearing::touchdown`) trips the run
//!   (`landed`).
//! - `stiffness`: a point each time the shaker has run `SHAKE_SETTLE` s at one frequency: the bearing's push back
//!   on the journal over the next whole periods, against the journal's motion at the shaker's frequency (a
//!   lock-in), as a spring and a damper along the shake.
//!
//! A box changed (`set_system`) marks the points taken on the rotor before it stale.

use std::f64::consts::PI;

use faer::c64;
use vib_kernels::film::pi_film;

use crate::Result;
use crate::live_rotor::{LiveRotor, RotorRecord, record_rows};
use crate::numeric::gradient;
use crate::rotor_simulator::{RPM, RotorSamples};
use crate::rotor_system::{RotorSystem, XA};

const YA: usize = XA + 4;
pub const JOURNAL_COLUMNS: [&str; 8] = ["x", "y", "vx", "vy", "fx", "fy", "ix", "iy"];
/// s a speed is held before its locus point is taken.
pub const SETTLE: f64 = 1.0;
/// s it is averaged over.
pub const LOCUS_TIME: f64 = 0.5;
/// s the shaker runs at a frequency before it is measured.
pub const SHAKE_SETTLE: f64 = 0.5;
/// Whole periods it is measured over.
pub const SHAKE_PERIODS: f64 = 40.0;
/// s: and at least this long.
pub const SHAKE_TIME: f64 = 0.25;

/// A journal row's column, by name (`COL`).
pub fn col(name: &str) -> usize {
    JOURNAL_COLUMNS
        .iter()
        .position(|c| *c == name)
        .unwrap_or_else(|| panic!("no journal column {name}"))
}

/// The journal's mean place at a held speed: x and y as fractions of the clearance (a magnet's: of its gap).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocusPoint {
    pub rpm: f64,
    pub x: f64,
    pub y: f64,
    pub stale: bool,
}

/// The bearing's push back at one shaking frequency, as a spring k (N/m) and a damper c (N·s/m).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StiffnessPoint {
    pub hz: f64,
    pub k: f64,
    pub c: f64,
    pub stale: bool,
}

/// A measurement under way: from `t0`, until `t1`, its sums so far (a locus's ∫x, ∫y, ∫1; a shake's
/// ∫x e^{-iωt}, ∫f e^{-iωt} along it), and the previous sample (t, x, f) for the trapezoid.
#[derive(Debug, Clone)]
struct Window {
    t0: f64,
    t1: f64,
    sums: Vec<c64>,
    last: Option<(f64, c64, c64)>,
}

impl Window {
    fn new(t0: f64, t1: f64, n: usize) -> Self {
        Self {
            t0,
            t1,
            sums: vec![c64::new(0.0, 0.0); n],
            last: None,
        }
    }

    /// Done: nothing more is measured until something changes.
    fn done(n: usize) -> Self {
        Self::new(f64::INFINITY, f64::INFINITY, n)
    }
}

/// What the journal's place is measured against (m): its film's clearance, or half its magnet's gap (where the
/// backup bearing catches it); a plain support's: 0.1 mm.
pub fn journal_size(system: &RotorSystem) -> f64 {
    let b = system.bearing_a;
    if let Some(f) = b.film {
        return f.clearance;
    }
    if let Some(m) = b.magnet {
        return m.touchdown();
    }
    1e-4
}

/// Journal A's bearing's push on it, f_x + i f_y (N), and its coils' control currents i_x + i_y (A), a step each,
/// for the journal at q with velocity qdot and the controllers' states at speed Ω.
pub fn bearing_push(
    system: &RotorSystem,
    omega: f64,
    q: &[Vec<f64>],
    qdot: &[Vec<f64>],
    control: Option<&[Vec<f64>]>,
) -> (Vec<c64>, Vec<c64>) {
    let b = system.bearing_a;
    let zero = vec![c64::new(0.0, 0.0); q.len()];
    if let Some(film) = b.film {
        let film = film.with_load(system.bearing_loads().0.abs());
        let w = omega.abs().max(film.slowest());
        let (k, c) = (film.film_scale(), film.clearance);
        if system.whole_films() {
            let push = q
                .iter()
                .zip(qdot)
                .map(|(q, v)| {
                    let f = pi_film(k, c, q[XA], q[YA], v[XA], v[YA], w);
                    c64::new(f.0, f.1)
                })
                .collect();
            return (push, zero);
        }
        let terms = system.film_terms(omega);
        let n = system.n_dof();
        let push = q
            .iter()
            .zip(qdot)
            .map(|(q, v)| {
                let row = |d: usize| {
                    terms.p[d]
                        - (0..n).map(|j| q[j] * terms.k[(d, j)]).sum::<f64>()
                        - (0..n).map(|j| v[j] * terms.c[(d, j)]).sum::<f64>()
                };
                c64::new(row(XA), row(YA))
            })
            .collect();
        return (push, zero);
    }
    if let (Some(m), Some(control)) = (b.magnet, control) {
        let fc = system.control().2;
        let (push, current) = q
            .iter()
            .zip(control)
            .map(|(q, x)| {
                // the control currents' push, k_i i: f = k_m x + k_i i
                let at = |d: usize| x.iter().enumerate().map(|(j, v)| v * fc[(d, j)]).sum::<f64>();
                let ctrl = c64::new(at(XA), at(YA));
                (
                    m.negative_stiffness() * c64::new(q[XA], q[YA]) + ctrl,
                    ctrl / m.current_gain(),
                )
            })
            .unzip();
        return (push, current);
    }
    let (k, c) = b.springs();
    let push = q
        .iter()
        .zip(qdot)
        .map(|(q, v)| {
            let (x, y, vx, vy) = (q[XA], q[YA], v[XA], v[YA]);
            c64::new(
                -(k[0][0] * x + k[0][1] * y) - (c[0][0] * vx + c[0][1] * vy),
                -(k[1][0] * x + k[1][1] * y) - (c[1][0] * vx + c[1][1] * vy),
            )
        })
        .collect();
    (push, zero)
}

/// What the Bearings page watches at journal A, beside the live rotor.
#[derive(Debug, Clone, Default)]
pub struct Watch {
    pub journal: RotorRecord<[f64; 8]>,
    pub loci: Vec<LocusPoint>,
    pub stiffness: Vec<StiffnessPoint>,
    /// A magnet's journal landed on its backup bearing (the trip's reason).
    pub landed: bool,
    locus: Option<Window>,
    shake: Option<Window>,
    held_since: f64,
    next_journal: f64,
}

/// The rotor stepped live, watched at journal A (`LiveBearing`).
pub struct LiveBearing {
    pub live: LiveRotor,
    pub watch: Watch,
}

impl LiveBearing {
    pub fn new(system: RotorSystem, rpm: f64) -> Result<Self> {
        let mut out = Self {
            live: LiveRotor::new(system, rpm)?,
            watch: Watch::default(),
        };
        out.live.sim.hand_at = XA;
        Ok(out)
    }

    pub fn t(&self) -> f64 {
        self.live.t()
    }

    pub fn system(&self) -> &RotorSystem {
        self.live.system()
    }

    /// From rest, heading for `rpm`: the clock, the record and the points start again.
    pub fn start(&mut self, system: RotorSystem, rpm: f64) -> Result<()> {
        self.live.start(system, rpm)?;
        self.live.sim.hand_at = XA;
        self.watch = Watch::default();
        Ok(())
    }

    /// A live change: the motion carries on, the points taken on the rotor before it stale.
    pub fn set_system(&mut self, system: RotorSystem) -> Result<()> {
        if &system == self.system() {
            return Ok(());
        }
        self.live.set_system(system)?;
        self.watch.loci.iter_mut().for_each(|p| p.stale = true);
        self.watch.stiffness.iter_mut().for_each(|p| p.stale = true);
        self.restart();
        Ok(())
    }

    pub fn set_speed(&mut self, rpm: f64) {
        self.live.set_speed(rpm);
        self.restart();
    }

    /// The reader's push on journal A (N) while held; 0 lets go.
    pub fn hand(&mut self, force: c64) {
        self.live.hand(force);
        self.restart();
    }

    /// A shaker on journal A, `amplitude` cos(2π `hz` t) (N, f_x + i f_y); 0 stops it.
    pub fn shake(&mut self, amplitude: c64, hz: f64) {
        let on = amplitude != c64::new(0.0, 0.0);
        self.live.sim.shake = amplitude;
        self.live.sim.shake_hz = if on { hz } else { 0.0 };
        self.restart();
    }

    pub fn shaking(&self) -> bool {
        self.live.sim.shake != c64::new(0.0, 0.0)
    }

    pub fn clear_points(&mut self) {
        self.watch.loci.clear();
        self.watch.stiffness.clear();
    }

    /// Something changed: what was being measured starts again, from now.
    fn restart(&mut self) {
        self.watch.held_since = self.t();
        self.watch.locus = None;
        self.watch.shake = None;
    }

    /// Step on by `duration` s; the steps taken.
    pub fn advance(&mut self, duration: f64) -> Result<usize> {
        let watch = &mut self.watch;
        self.live.advance_with(duration, |live, s| watch.take(live, s))
    }

    /// The latest journal row's `name` column (0 before the first).
    pub fn journal_value(&self, name: &str) -> f64 {
        self.watch.journal.rows.last().map_or(0.0, |r| r[col(name)])
    }
}

impl Watch {
    fn take(&mut self, live: &mut LiveRotor, s: &RotorSamples) -> Result<()> {
        let system = live.system().clone();
        let n = system.n_dof();
        let qdot: Vec<Vec<f64>> = if s.t.len() > 1 {
            let cols: Vec<Vec<f64>> = (0..n)
                .map(|i| gradient(&s.q.iter().map(|q| q[i]).collect::<Vec<_>>(), &s.t))
                .collect();
            (0..s.t.len()).map(|r| (0..n).map(|i| cols[i][r]).collect()).collect()
        } else {
            vec![live.sim.qdot().to_vec()]
        };
        let w = s.omega.iter().sum::<f64>() / s.omega.len() as f64;
        let (push, current) = bearing_push(&system, w, &s.q, &qdot, s.control.as_deref());
        let z: Vec<c64> = s.q.iter().map(|q| c64::new(q[XA], q[YA])).collect();
        let keep = record_rows(&s.t, &mut self.next_journal);
        if !keep.is_empty() {
            let rows: Vec<[f64; 8]> = keep
                .iter()
                .map(|&i| {
                    [
                        z[i].re,
                        z[i].im,
                        qdot[i][XA],
                        qdot[i][YA],
                        push[i].re,
                        push[i].im,
                        current[i].re,
                        current[i].im,
                    ]
                })
                .collect();
            let t: Vec<f64> = keep.iter().map(|&i| s.t[i]).collect();
            self.journal.extend(&t, &rows);
        }
        if let Some(m) = system.bearing_a.magnet
            && !live.tripped
            && z.iter().any(|v| v.norm() > m.touchdown())
        {
            // on its backup bearing: the run stops, as a machine's would
            live.tripped = true;
            self.landed = true;
        }
        self.measure(live, &s.t, &z, &push, &s.omega);
        Ok(())
    }

    fn measure(&mut self, live: &LiveRotor, t: &[f64], z: &[c64], push: &[c64], omega: &[f64]) {
        if live.held() || live.tripped {
            return;
        }
        let sim = &live.sim;
        let steady = sim.omega == sim.target && omega.iter().all(|&w| w == sim.target);
        if !steady {
            self.held_since = live.t();
            return;
        }
        if sim.shake != c64::new(0.0, 0.0) {
            self.measure_shake(live, t, z, push);
        } else {
            self.measure_locus(live, t, z);
        }
    }

    fn measure_locus(&mut self, live: &LiveRotor, t: &[f64], z: &[c64]) {
        let now = live.t();
        if self.locus.is_none() {
            let t0 = self.held_since + SETTLE;
            if now < t0 {
                return;
            }
            self.locus = Some(Window::new(t0, t0 + LOCUS_TIME, 3));
        }
        let w = self.locus.as_mut().expect("just set");
        let (mut sx, mut sy, mut count) = (0.0, 0.0, 0.0);
        for (&ti, zi) in t.iter().zip(z) {
            if ti > w.t0 && ti <= w.t1 {
                sx += zi.re;
                sy += zi.im;
                count += 1.0;
            }
        }
        w.sums[0] += sx;
        w.sums[1] += sy;
        w.sums[2] += count;
        if now >= w.t1 && w.sums[2].re > 0.0 {
            let size = journal_size(live.system());
            let (x, y) = (w.sums[0].re / w.sums[2].re, w.sums[1].re / w.sums[2].re);
            let rpm = live.sim.omega * RPM;
            if !self.loci.iter().any(|p| !p.stale && (p.rpm - rpm).abs() < 0.5) {
                self.loci.push(LocusPoint {
                    rpm,
                    x: x / size,
                    y: y / size,
                    stale: false,
                });
            }
            self.locus = Some(Window::done(3)); // one point a held speed
        }
    }

    fn measure_shake(&mut self, live: &LiveRotor, t: &[f64], z: &[c64], push: &[c64]) {
        let sim = &live.sim;
        let now = live.t();
        if self.shake.is_none() {
            let t0 = self.held_since + SHAKE_SETTLE;
            if now < t0 {
                return;
            }
            let period = 1.0 / sim.shake_hz;
            let span = period * SHAKE_PERIODS.max((SHAKE_TIME / period).ceil());
            self.shake = Some(Window::new(t0, t0 + span, 2));
        }
        let w = self.shake.as_mut().expect("just set");
        let along = sim.shake / sim.shake.norm(); // the shake's direction, as a unit x + iy
        let (mut ts, mut xs, mut fs) = (Vec::new(), Vec::new(), Vec::new());
        for ((&ti, zi), pi) in t.iter().zip(z).zip(push) {
            if ti > w.t0 && ti <= w.t1 {
                let r = c64::from_polar(1.0, -2.0 * PI * sim.shake_hz * ti);
                ts.push(ti);
                xs.push((zi * along.conj()).re * r); // the journal's motion along it
                fs.push((pi * along.conj()).re * r);
            }
        }
        if !ts.is_empty() {
            if let Some((t_, x_, f_)) = w.last {
                // the trapezoid across from the last advance
                ts.insert(0, t_);
                xs.insert(0, x_);
                fs.insert(0, f_);
            }
            let trap = |v: &[c64]| -> c64 {
                (1..ts.len())
                    .map(|k| 0.5 * (ts[k] - ts[k - 1]) * (v[k] + v[k - 1]))
                    .sum()
            };
            w.sums[0] += trap(&xs);
            w.sums[1] += trap(&fs);
            let last = ts.len() - 1;
            w.last = Some((ts[last], xs[last], fs[last]));
        }
        if now >= w.t1 && w.sums[0] != c64::new(0.0, 0.0) {
            let k = -w.sums[1] / w.sums[0]; // the push back is -K x
            let hz = sim.shake_hz;
            let omega = 2.0 * PI * hz;
            self.stiffness.retain(|p| p.stale || (p.hz - hz).abs() > 1e-6 * hz);
            self.stiffness.push(StiffnessPoint {
                hz,
                k: k.re,
                c: k.im / omega,
                stale: false,
            });
            self.shake = Some(Window::done(2)); // one point a frequency
        }
    }
}

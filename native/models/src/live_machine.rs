//! Machinery diagnostics live, `view_models/live_machine.py`: one machine, run as it's watched, its faults read
//! from its signals.
//!
//! The machine is the Jeffcott rotor (`LiveRotor`'s run), horizontal and well balanced, driving a pinion in a
//! gearbox. Two kinds of pickup watch it:
//!
//! - an accelerometer on the casing (`diagnostics::CasingStepper`, fed the shaft's own angle and speed each step):
//!   the gear and bearing faults and the casing's spectra are read from it (`recent`, `spectrum`,
//!   `envelope_spectrum`, `cepstrum`, `kurtosis`), and a run-up's record, low-passed and kept at `RUN_FS`
//!   (`run_record`), for the order and frequency maps;
//! - two proximity probes at the disk, x and y: the shaft's vibration (the rotor's record, `orbit`) and its 1X
//!   vector a revolution a point (`trend`), where the shaft's faults show (`ShaftFault`: a breathing crack, a rub
//!   that bows it, a journal its film heats).
//!
//! What the reader does: `start`, `set_speed`, `run_up` (or `queue_run_up`, once the speed reaches where it's
//! heading), `set_casing` (the casing's filters ring on, a new defect's impacts start from the shaft's angle now,
//! the change marked), `set_shaft` (the motion carries on, the 1X trend starts again), `knock`, `advance`.

use std::f64::consts::TAU;

use faer::c64;

use crate::Result;
use crate::diagnostics::{
    self as dg, BLOCK, BearingFault, Casing, CasingStepper, Decimator, FS, KNOCK, RUN_FS, RunRecord,
};
use crate::live_rotor::{LiveRotor, RotorRecord, col};
use crate::rotor_simulator::{RPM, RotorSamples};
use crate::rotor_sweep::probe;
use crate::rotor_system::{Crack, Morton, RotorSystem, Stator, YD};
use crate::rotor_waterfall::interp;
use crate::signals::Spectrum;

/// s of the casing's record the spectra take (19 blocks of 8192 at half overlap).
pub const SIGNAL_S: f64 = 4.0;
/// The disk's station in the tracker's vectors.
pub const DISK: usize = 1;
/// m/s²: the machine is horizontal.
pub const GRAVITY: f64 = 9.81;
/// kg·m: a well balanced shaft.
pub const UNBALANCE: f64 = 5e-6;
/// m: the Newkirk ring, round the disk where gravity holds it, set this much low.
pub const RING_GAP: f64 = 10e-6;
/// The casing's record's rows (acceleration, angle, speed), and the run-up's.
const SIGNAL_CAPACITY: usize = 200_000;
const RUN_CAPACITY: usize = 300_000;
/// The seed of the casing's draws.
const SEED: u64 = 1;

/// The Newkirk ring.
pub fn ring() -> Stator {
    Stator {
        clearance: 15e-6,
        stiffness: 2e4,
        friction: 0.2,
        thermal_gain: 120e-6,
        thermal_lag: 5.0,
        ..Stator::default()
    }
}

pub fn crack() -> Crack {
    Crack {
        position: 0.5,
        depth: 0.4,
        ..Crack::default()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaftFault {
    None,
    Crack,
    Rub,
    Morton,
}

crate::plain_by_name!(
    ShaftFault,
    [ShaftFault::None, ShaftFault::Crack, ShaftFault::Rub, ShaftFault::Morton]
);

pub const SHAFT_FAULTS: [ShaftFault; 4] = [ShaftFault::None, ShaftFault::Crack, ShaftFault::Rub, ShaftFault::Morton];

impl ShaftFault {
    pub fn name(self) -> &'static str {
        match self {
            ShaftFault::None => "None",
            ShaftFault::Crack => "Cracked shaft",
            ShaftFault::Rub => "Rub that bows it (Newkirk)",
            ShaftFault::Morton => "Hot journal (Morton)",
        }
    }
}

/// The machine's shaft with `fault`: the Jeffcott rotor, horizontal, well balanced. A rub's ring sits round the
/// disk where gravity holds it, `RING_GAP` low, so the disk brushes its top as it whirls.
pub fn shaft_system(fault: ShaftFault) -> Result<RotorSystem> {
    let s = RotorSystem {
        gravity: GRAVITY,
        unbalance: UNBALANCE,
        ..RotorSystem::default()
    };
    Ok(match fault {
        ShaftFault::None => s,
        ShaftFault::Crack => RotorSystem {
            crack: Some(crack()),
            ..s
        },
        ShaftFault::Rub => {
            let sag = -s.static_deflection(0.0)?[YD];
            RotorSystem {
                stator: Some(Stator {
                    offset: sag + RING_GAP,
                    ..ring()
                }),
                ..s
            }
        }
        ShaftFault::Morton => RotorSystem {
            morton: Some(Morton::default()),
            ..s
        },
    })
}

/// What the machine adds to the rotor's run: the casing and its records, the revolutions' times, the run-up.
struct Watch {
    stepper: CasingStepper,
    decimator: Decimator,
    signal: RotorRecord<[f64; 3]>,
    run: RotorRecord<[f64; 3]>,
    run_from: f64,
    impacts: Vec<f64>,
    rev_times: Vec<f64>,
    /// The revolutions of the rotor's sweep already timed.
    seen: usize,
}

impl Watch {
    fn new(casing: Casing) -> Self {
        Self {
            stepper: CasingStepper::new(casing, FS, SEED),
            decimator: Decimator::default(),
            signal: RotorRecord::with_capacity(SIGNAL_CAPACITY),
            run: RotorRecord::with_capacity(RUN_CAPACITY),
            run_from: 0.0,
            impacts: Vec::new(),
            rev_times: Vec::new(),
            seen: 0,
        }
    }

    fn take(&mut self, live: &mut LiveRotor, s: &RotorSamples) -> Result<()> {
        let sweep = &live.sweeps.last().expect("a sweep from the start").sweep;
        let new = sweep.len().saturating_sub(self.seen);
        self.seen = sweep.len();
        // each new revolution's middle, the last completed the batch's last
        let last = s.phase.last().map_or(0, |p| (p / TAU).floor() as i64 - 1);
        for k in last - new as i64 + 1..=last {
            self.rev_times.push(interp(TAU * (k as f64 + 0.5), &s.phase, &s.t));
        }
        let c = self.stepper.feed(&s.t, &s.phase, &s.omega);
        if c.t.is_empty() {
            return Ok(());
        }
        let rows: Vec<[f64; 3]> = (0..c.t.len()).map(|k| [c.x[k], c.theta[k], c.speed[k]]).collect();
        self.signal.extend(&c.t, &rows);
        let (keep, low) = self.decimator.feed(&c.x);
        if !keep.is_empty() {
            let t: Vec<f64> = keep.iter().map(|&k| c.t[k]).collect();
            let rows: Vec<[f64; 3]> = keep
                .iter()
                .zip(&low)
                .map(|(&k, &v)| [v, c.theta[k], c.speed[k]])
                .collect();
            self.run.extend(&t, &rows);
        }
        let from = self.impacts.len().saturating_sub(15);
        self.impacts.drain(..from);
        self.impacts.extend(&c.impacts);
        Ok(())
    }
}

/// The machine run live: the shaft, and the casing it turns in (see the module).
pub struct LiveMachine {
    pub live: LiveRotor,
    pub fault: ShaftFault,
    pub casing: Casing,
    /// A run-up (rpm, seconds) waiting for the speed.
    pub queued: Option<(f64, f64)>,
    /// When the casing was knocked (s), the last few.
    pub knocks: Vec<f64>,
    watch: Watch,
}

impl LiveMachine {
    pub fn new(fault: ShaftFault, casing: Casing, rpm: f64) -> Result<Self> {
        Ok(Self {
            live: LiveRotor::new(shaft_system(fault)?, rpm)?,
            fault,
            casing,
            queued: None,
            knocks: Vec::new(),
            watch: Watch::new(casing),
        })
    }

    pub fn t(&self) -> f64 {
        self.live.t()
    }

    pub fn rpm(&self) -> f64 {
        self.live.rpm()
    }

    pub fn system(&self) -> &RotorSystem {
        self.live.system()
    }

    /// From rest, heading for `rpm`: the shaft (with the fault's system, unless one is given), the casing and every
    /// record start again.
    pub fn start(&mut self, system: Option<RotorSystem>, rpm: f64) -> Result<()> {
        let system = match system {
            Some(s) => s,
            None => shaft_system(self.fault)?,
        };
        self.live.start(system, rpm)?;
        self.watch = Watch::new(self.casing);
        self.queued = None;
        self.knocks.clear();
        Ok(())
    }

    pub fn set_system(&mut self, system: RotorSystem) -> Result<()> {
        if &system != self.live.system() {
            self.watch.rev_times.clear();
            self.watch.seen = 0;
        }
        self.live.set_system(system)
    }

    /// A shaft fault as it runs: the motion carries on, the 1X trend starts again.
    pub fn set_shaft(&mut self, fault: ShaftFault) -> Result<()> {
        self.fault = fault;
        self.set_system(shaft_system(fault)?)
    }

    /// A gear or bearing fault, or the noise, changed as it runs: the filters ring on, a new defect's impacts start
    /// from the shaft's angle now, the change marked.
    pub fn set_casing(&mut self, casing: Casing) {
        if casing == self.casing {
            return;
        }
        self.casing = casing;
        self.watch.stepper.set_casing(casing, self.live.sim.phase);
        self.live.mark_change();
    }

    /// A hammer's knock on the casing: it rings.
    pub fn knock(&mut self) {
        self.watch.stepper.knock(KNOCK);
        let from = self.knocks.len().saturating_sub(3);
        self.knocks.drain(..from);
        self.knocks.push(self.t());
        self.live.mark_change();
    }

    pub fn set_speed(&mut self, rpm: f64) {
        self.live.set_speed(rpm);
    }

    pub fn set_ramp(&mut self, rpm_per_s: f64) {
        self.live.set_ramp(rpm_per_s);
    }

    /// Run up (or down) to `rpm` over `seconds`, the run-up's record taken from now.
    pub fn run_up(&mut self, rpm: f64, seconds: f64) {
        self.live.set_ramp((rpm - self.rpm()).abs().max(1.0) / seconds);
        self.live.set_speed(rpm);
        self.watch.run.clear();
        self.watch.run_from = self.t();
        self.queued = None;
    }

    /// `run_up(rpm, seconds)` once the speed reaches where it's heading now.
    pub fn queue_run_up(&mut self, rpm: f64, seconds: f64) {
        self.queued = Some((rpm, seconds));
    }

    /// Step on by `duration` s (the casing fed every step); the steps taken.
    pub fn advance(&mut self, duration: f64) -> Result<usize> {
        if let Some((rpm, seconds)) = self.queued
            && (self.rpm() - self.live.set_rpm()).abs() < 0.5
        {
            self.run_up(rpm, seconds);
        }
        let watch = &mut self.watch;
        self.live.advance_with(duration, |live, s| watch.take(live, s))
    }

    /// The casing's draws from now on (`CasingStepper::set_draws`), until the next `start`.
    pub fn set_draws(&mut self, draws: Box<dyn dg::Draws>) {
        self.watch.stepper.set_draws(draws);
    }

    // ------------------------------------------------------------- what's read from it
    /// (t, the casing's acceleration): since the last change, the last `seconds` of it.
    pub fn recent(&self, seconds: f64) -> (Vec<f64>, Vec<f64>) {
        let r = &self.watch.signal;
        let i = r.after(self.live.changed_at.max(self.t() - seconds));
        (r.t[i..].to_vec(), r.rows[i..].iter().map(|row| row[0]).collect())
    }

    fn block(&self) -> Option<Vec<f64>> {
        let (_, x) = self.recent(SIGNAL_S);
        (x.len() >= BLOCK).then_some(x)
    }

    /// The casing's amplitude spectrum (flat-top, averaged), once a block has filled since the change.
    pub fn spectrum(&self) -> Option<Spectrum> {
        dg::amplitude_spectrum(&self.block()?, FS, BLOCK)
    }

    pub fn envelope_spectrum(&self, band: (f64, f64)) -> Option<Spectrum> {
        dg::envelope_spectrum(&self.block()?, FS, band, BLOCK)
    }

    pub fn cepstrum(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        dg::cepstrum(&self.block()?, FS, BLOCK)
    }

    /// The record's kurtosis (3 for noise), or its band's; NaN with too little of it.
    pub fn kurtosis(&self, band: Option<(f64, f64)>) -> f64 {
        match (self.block(), band) {
            (None, _) => f64::NAN,
            (Some(x), None) => dg::kurtosis(&x),
            (Some(x), Some(b)) => dg::kurtosis(&dg::band_pass(&x, FS, b)),
        }
    }

    /// The run-up's record since it started, low-passed and kept at RUN_FS: for the order and frequency maps.
    pub fn run_record(&self) -> RunRecord {
        let r = &self.watch.run;
        let i = r.after(self.watch.run_from);
        let column = |c: usize| r.rows[i..].iter().map(|row| row[c]).collect();
        RunRecord {
            t: r.t[i..].to_vec(),
            x: column(0),
            theta: column(1),
            speed: column(2),
            fs: RUN_FS,
        }
    }

    /// The casing's record: a row a sample, (acceleration, the shaft's angle, its speed in Hz).
    pub fn signal(&self) -> &RotorRecord<[f64; 3]> {
        &self.watch.signal
    }

    /// When the run-up's record began (s; 0: none yet).
    pub fn run_from(&self) -> f64 {
        self.watch.run_from
    }

    /// The bearing defect's latest impacts (s).
    pub fn impacts(&self) -> &[f64] {
        &self.watch.impacts
    }

    /// (t, rpm, the 1X vector at the disk) a revolution a point, since the shaft last changed: the probe in x or y,
    /// or the orbit's forward whirl ("forward", (x + iy) = F e^{iφ} + …).
    pub fn trend(&self, direction: &str) -> (Vec<f64>, Vec<f64>, Vec<c64>) {
        let sweep = &self.live.sweeps.last().expect("a sweep from the start").sweep;
        let times = &self.watch.rev_times;
        let n = times.len().min(sweep.len());
        let from = sweep.len() - n;
        let at: Vec<(c64, c64)> = sweep.vectors[from..].iter().map(|v| (v[DISK][0], v[DISK][1])).collect();
        let one = if direction == "forward" {
            at.iter().map(|(x, y)| 0.5 * (x + c64::new(0.0, 1.0) * y)).collect()
        } else {
            probe(&at, direction)
        };
        let rpm = sweep.speed[from..].iter().map(|w| w * RPM).collect();
        (times[times.len() - n..].to_vec(), rpm, one)
    }

    /// (t, x, y): the probes at the disk over the last `seconds` (m).
    pub fn orbit(&self, seconds: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let r = &self.live.record;
        let i = r.window_start(seconds);
        let (x, y) = (col("xD"), col("yD"));
        (
            r.t[i..].to_vec(),
            r.rows[i..].iter().map(|row| row[x]).collect(),
            r.rows[i..].iter().map(|row| row[y]).collect(),
        )
    }

    // ------------------------------------------------------------- the parts, to draw
    /// The cage's angle (rad), with the shaft at `theta` (now's if None): it turns at FTF, the balls riding round
    /// with it.
    pub fn cage_angle(&self, theta: Option<f64>) -> f64 {
        theta.unwrap_or(self.live.sim.phase) * self.casing.bearing.frequencies(1.0).ftf
    }

    /// Where the defect is with the shaft at `theta` (now's if None; rad, from the bottom of the bearing, the load
    /// zone): an outer race's stays put, an inner race's turns with the shaft, a ball's rides round with the cage;
    /// None without one.
    pub fn defect_angle(&self, theta: Option<f64>) -> Option<f64> {
        let theta = theta.unwrap_or(self.live.sim.phase);
        match self.casing.bearing_fault {
            BearingFault::Outer => Some(0.0),
            BearingFault::Inner => Some(theta),
            BearingFault::Ball => Some(self.cage_angle(Some(theta))),
            BearingFault::None => None,
        }
    }
}

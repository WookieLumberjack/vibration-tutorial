//! The Rotor measurements page's live run, `view_models/live_measurement.py`'s `LiveMeasurement`: the Rotor
//! builder's rotor run up through its criticals and coasted down, measured as a machine is, by probes at its bearings
//! and transducers on its pedestals.
//!
//! It's the Rotor builder's live run (`live_builder::LiveBuilder`), a bow's load and a constant force's turning with
//! the shaft added (`LiveBuilder::turning`), its own Bode points off, on a schedule:
//!
//! 1. **Slow roll**: turning steadily at the slow-roll speed, in its steady state there (`LiveBuilder::hold_steady`;
//!    a bow's shape put in the Ritz basis, so the shaft lying in its bow is held exactly), for `SLOW_ROLL_REVS`
//!    revolutions: their 1X vectors' mean is the slow-roll vector (`slow_roll`).
//! 2. **Run-up** at the acceleration set, to the top speed; `TOP_REVS` revolutions there.
//! 3. **Coast-down** at the deceleration set, back to slow roll; then it turns on there (`finished`).
//!
//! Every step it reads every sensor (`rotor_measurements::Sensor`): the probes' displacement with the runout and
//! white noise added, the pedestals' velocity with noise; the raw readings go to `raw`, and to both trackers, the
//! one-revolution DFT (`Revolutions`) and the band filter (`BandFilter`, seeded where it has settled at the start).
//! Each leg (`Leg`) keeps both trackers' vectors, a revolution a row.
//!
//! The noise is the app's generator's (`practice::Rng`, seeded by `Setup::seed`), drawn a sample at a time, each
//! sensor in turn, as NumPy's `standard_normal((samples, sensors))` fills its array.
//!
//! Working on it: each item mirrors its Python, checked by `tests/live_measurement.rs` against
//! `tests/golden/rotor_measurements_live.json` (whole runs of the opening rotor, a bowed one with runout and a
//! single mode, the Python's generator replaced by the app's).

use std::cell::OnceCell;

use faer::c64;

use crate::Result;
use crate::live_builder::{LiveBuilder, Samples};
use crate::live_signals::SampleBuffer;
use crate::practice::Rng;
use crate::rotor_builder::{RPM, Rotor, TWO_PI};
use crate::rotor_measurements::{
    BandFilter, Bow, Compatibility, Kind, PROBE_INBOARD, Reading, Revolutions, Runout, Sensor, bow_load, bow_shape,
    compatibility, push_load, rows, sensors, steady_vectors,
};

/// Revolutions at slow roll before the run-up.
pub const SLOW_ROLL_REVS: f64 = 10.0;
/// Revolutions at the top speed.
pub const TOP_REVS: f64 = 20.0;
/// Raw samples kept (seconds of the strip chart).
pub const RAW_CAPACITY: usize = 60_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    SlowRoll,
    Up,
    Top,
    Down,
    Done,
}

impl Stage {
    pub const ALL: [Stage; 5] = [Stage::SlowRoll, Stage::Up, Stage::Top, Stage::Down, Stage::Done];

    /// Its label (the Python's value).
    pub fn label(self) -> &'static str {
        match self {
            Stage::SlowRoll => "Slow roll",
            Stage::Up => "Run-up",
            Stage::Top => "At top speed",
            Stage::Down => "Coast-down",
            Stage::Done => "Done",
        }
    }

    /// The Python's name (`Stage.SLOW_ROLL`).
    pub fn key(self) -> &'static str {
        match self {
            Stage::SlowRoll => "SLOW_ROLL",
            Stage::Up => "UP",
            Stage::Top => "TOP",
            Stage::Down => "DOWN",
            Stage::Done => "DONE",
        }
    }

    fn next(self) -> Stage {
        let i = Stage::ALL.iter().position(|s| *s == self).expect("a stage");
        Stage::ALL[(i + 1).min(Stage::ALL.len() - 1)]
    }
}

/// How a run is measured: the probes' angles at each bearing (`DIAGONAL` where none is given) and their distance
/// inboard of it (negative: outboard), the bow, a constant force turning with the shaft (N, at the first disk), the
/// runout, the noise's RMS on every raw sample, the band filter's settling time and the two ramps.
#[derive(Clone, Debug, PartialEq)]
pub struct Setup {
    pub angles: Vec<(f64, f64)>,
    /// m.
    pub distance: f64,
    pub bow: Bow,
    /// N.
    pub push: f64,
    pub runout: Runout,
    /// m.
    pub probe_noise: f64,
    /// m/s.
    pub velocity_noise: f64,
    /// s.
    pub settling: f64,
    /// rpm/s.
    pub accel: f64,
    /// rpm/s.
    pub decel: f64,
    pub seed: u64,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            angles: vec![],
            distance: PROBE_INBOARD,
            bow: Bow::default(),
            push: 0.0,
            runout: Runout::default(),
            probe_noise: 0.25e-6,
            velocity_noise: 0.02e-3,
            settling: 1.0,
            accel: 500.0,
            decel: 250.0,
            seed: 0,
        }
    }
}

/// One leg of the run, a revolution a row: its speeds (rpm) and each tracker's 1X vectors (one per sensor).
#[derive(Clone, Debug, PartialEq)]
pub struct Leg {
    pub stage: Stage,
    /// rpm/s (0 at a steady speed).
    pub rate: f64,
    pub dft_rpm: Vec<f64>,
    pub dft: Vec<Vec<c64>>,
    pub band_rpm: Vec<f64>,
    pub band: Vec<Vec<c64>>,
}

impl Leg {
    fn new(stage: Stage, rate: f64) -> Self {
        Self {
            stage,
            rate,
            dft_rpm: vec![],
            dft: vec![],
            band_rpm: vec![],
            band: vec![],
        }
    }

    /// (rpm, vectors [revolution][sensor]) from the DFT, or the band filter.
    pub fn arrays(&self, band: bool) -> (&[f64], &[Vec<c64>]) {
        if band {
            (&self.band_rpm, &self.band)
        } else {
            (&self.dft_rpm, &self.dft)
        }
    }
}

pub struct LiveMeasurement {
    /// The Rotor builder's run it is: the rotor, the motion, the record.
    pub live: LiveBuilder,
    pub setup: Setup,
    /// rpm.
    pub top: f64,
    /// rpm.
    pub slow: f64,
    pub sensors: Vec<Sensor>,
    /// Each sensor's row on the DOFs.
    c: Vec<Vec<f64>>,
    velocity: Vec<bool>,
    noise: Vec<f64>,
    pub runout_vectors: Vec<c64>,
    probes: Vec<usize>,
    rng: Rng,
    pub revolutions: Revolutions,
    pub filter: BandFilter,
    /// The speed (rpm), the shaft's angle, each reading.
    pub raw: SampleBuffer,
    pub legs: Vec<Leg>,
    pub stage: Stage,
    since: f64,
    /// The rotor's criticals to the top speed, worked out once a run (`compatibility`): its Campbell sweep is
    /// far too slow for a frame (#911).
    compat: OnceCell<Compatibility>,
    /// The steady 1X curve (`rotor_measurements_views::exact`), worked out once a run, for the same reason.
    pub(crate) steady: OnceCell<(Vec<f64>, Vec<Vec<c64>>)>,
}

impl LiveMeasurement {
    pub fn new(rotor: Rotor, top_rpm: f64, slow_rpm: f64, setup: Setup) -> Result<Self> {
        let mut live = LiveBuilder::new(rotor.clone(), slow_rpm, true)?;
        live.track = false;
        live.samples = Some(Samples::default());
        let mut run = Self {
            live,
            setup,
            top: top_rpm,
            slow: slow_rpm,
            sensors: vec![],
            c: vec![],
            velocity: vec![],
            noise: vec![],
            runout_vectors: vec![],
            probes: vec![],
            rng: Rng::new(0),
            revolutions: Revolutions::new(0),
            filter: BandFilter::new(1.0, &[], 0.0, 0.0),
            raw: SampleBuffer::new(2, RAW_CAPACITY),
            legs: vec![],
            stage: Stage::SlowRoll,
            since: 0.0,
            compat: OnceCell::new(),
            steady: OnceCell::new(),
        };
        run.start(rotor)?;
        Ok(run)
    }

    /// `rotor_measurements::compatibility` of the run's rotor and top speed, worked out the first time it's asked.
    pub fn compatibility(&self) -> &Compatibility {
        self.compat.get_or_init(|| compatibility(&self.live.rotor, self.top))
    }

    /// Hand the run `compatibility(rotor, top)` worked out already, kept if it's this run's rotor and top speed.
    pub fn knows(&self, rotor: &Rotor, top: f64, c: &Compatibility) {
        if *rotor == self.live.rotor && top == self.top {
            let _ = self.compat.set(c.clone());
        }
    }

    // ------------------------------------------------------------- the run

    /// From slow roll, steady, under `setup`.
    pub fn start(&mut self, rotor: Rotor) -> Result<()> {
        let slow_rpm = self.slow;
        self.live.start(rotor, slow_rpm, true)?;
        self.compat = OnceCell::new();
        self.steady = OnceCell::new();
        let s = self.setup.clone();
        let rotor = self.live.rotor.clone();
        self.sensors = sensors(&rotor, &s.angles, s.distance);
        self.c = rows(&rotor, &self.sensors);
        self.velocity = self.sensors.iter().map(|x| x.kind == Kind::Velocity).collect();
        let bow = bow_load(&self.live.assembly, s.bow);
        let push = push_load(&rotor, s.push);
        self.live.turning = bow.iter().zip(&push).map(|(a, b)| a + b).collect();
        if s.bow.size != 0.0 {
            let b = bow_shape(&rotor, s.bow);
            let re = b.iter().map(|x| x.re).collect();
            let im = b.iter().map(|x| x.im).collect();
            self.live.hold_in_basis(&[re, im]);
        }
        self.rng = Rng::new(s.seed);
        self.noise = self
            .velocity
            .iter()
            .map(|v| if *v { s.velocity_noise } else { s.probe_noise })
            .collect();
        self.runout_vectors = self.sensors.iter().map(|x| s.runout.vector(x)).collect();
        self.probes = (0..self.sensors.len())
            .filter(|k| self.sensors[*k].kind == Kind::Probe)
            .collect();
        self.live.hold_steady();
        let start: Vec<c64> = steady_vectors(&self.live.assembly, &self.sensors, &[slow_rpm], s.bow, s.push)[0]
            .iter()
            .zip(&self.runout_vectors)
            .map(|(a, b)| a + b)
            .collect();
        self.revolutions = Revolutions::new(self.sensors.len());
        self.filter = BandFilter::new(s.settling, &start, self.live.omega, self.live.phase);
        self.raw = SampleBuffer::new(2 + self.sensors.len(), RAW_CAPACITY);
        self.legs.clear();
        self.live.samples = Some(Samples::default());
        self.enter(Stage::SlowRoll);
        Ok(())
    }

    fn enter(&mut self, stage: Stage) {
        self.stage = stage;
        self.since = self.live.t();
        let rate = match stage {
            Stage::Up => self.setup.accel,
            Stage::Down => self.setup.decel,
            _ => 0.0,
        };
        if stage == Stage::Up {
            self.live.set_ramp(rate);
            self.live.set_speed(self.top);
        } else if stage == Stage::Down {
            self.live.set_ramp(rate);
            self.live.set_speed(self.slow);
        }
        if stage != Stage::Done {
            self.legs.push(Leg::new(stage, rate));
        }
    }

    /// The seconds left in this stage.
    fn left(&self) -> f64 {
        if matches!(self.stage, Stage::Up | Stage::Down) {
            return (self.live.target - self.live.omega).abs() / self.live.ramp;
        }
        let revs = if self.stage == Stage::SlowRoll {
            SLOW_ROLL_REVS
        } else {
            TOP_REVS
        };
        (revs * TWO_PI / self.live.omega - (self.live.t() - self.since)).max(0.0)
    }

    /// Run on `duration` s through the schedule; the steps taken.
    pub fn advance(&mut self, duration: f64) -> usize {
        let mut steps = 0;
        let mut left = duration;
        while left > 1e-12 && !self.live.tripped {
            if self.stage == Stage::Done {
                return steps + self.stepped(left);
            }
            let span = left.min(self.left());
            if span > 1e-12 {
                steps += self.stepped(span);
                left -= span;
            }
            if self.left() <= 1e-9
                || (matches!(self.stage, Stage::Up | Stage::Down) && self.live.omega == self.live.target)
            {
                self.enter(self.stage.next());
            }
        }
        steps
    }

    /// The Rotor builder's `advance`, its steps then read (`_take`).
    fn stepped(&mut self, duration: f64) -> usize {
        let steps = self.live.advance(duration);
        let kept = self.live.samples.replace(Samples::default()).unwrap_or_default();
        let mut from = 0;
        for end in kept.ends.iter().copied() {
            // a chunk at a time, as the Python's `_take` is called
            self.take(&kept, from..end);
            from = end;
        }
        steps
    }

    pub fn finished(&self) -> bool {
        self.stage == Stage::Done
    }

    pub fn leg(&self, stage: Stage) -> Option<&Leg> {
        self.legs.iter().find(|g| g.stage == stage)
    }

    /// The slow-roll vector of every sensor: the mean of its revolutions' DFT vectors at slow roll.
    pub fn slow_roll(&self) -> Vec<c64> {
        let n = self.sensors.len();
        match self.leg(Stage::SlowRoll) {
            Some(g) if !g.dft.is_empty() => {
                let k = g.dft.len() as f64;
                (0..n).map(|j| g.dft.iter().map(|v| v[j]).sum::<c64>() / k).collect()
            }
            _ => vec![c64::new(0.0, 0.0); n],
        }
    }

    // ------------------------------------------------------------- the readings

    fn take(&mut self, kept: &Samples, span: std::ops::Range<usize>) {
        let (t, omega, phase) = (
            &kept.t[span.clone()],
            &kept.omega[span.clone()],
            &kept.phase[span.clone()],
        );
        let r = self.live.basis_t().ncols();
        let t_mat = self.live.basis_t();
        // C T: each sensor's row on the basis
        let ct: Vec<Vec<f64>> = self
            .c
            .iter()
            .map(|row| {
                (0..r)
                    .map(|j| (0..row.len()).map(|i| row[i] * t_mat[(i, j)]).sum())
                    .collect()
            })
            .collect();
        let n = self.sensors.len();
        let mut s: Vec<Vec<f64>> = Vec::with_capacity(t.len());
        for (i, z) in kept.z[span].iter().enumerate() {
            let mut row: Vec<f64> = (0..n)
                .map(|k| {
                    let from = if self.velocity[k] { r } else { 0 };
                    ct[k].iter().zip(&z[from..from + r]).map(|(a, b)| a * b).sum()
                })
                .collect();
            for k in &self.probes {
                row[*k] += self.setup.runout.at(&self.sensors[*k], phase[i]);
            }
            s.push(row);
        }
        for row in s.iter_mut() {
            for (x, sd) in row.iter_mut().zip(&self.noise) {
                *x += self.rng.normal() * sd;
            }
        }
        let mut flat = Vec::with_capacity(t.len() * (2 + n));
        for (i, row) in s.iter().enumerate() {
            flat.push(omega[i] / RPM);
            flat.push(phase[i]);
            flat.extend(row);
        }
        self.raw.extend(t, &flat);
        if self.stage == Stage::Done {
            return;
        }
        let dft: Vec<Reading> = self.revolutions.feed(phase, omega, &s);
        let band: Vec<Reading> = self.filter.feed(t, phase, omega, &s);
        let leg = self.legs.last_mut().expect("a leg once started");
        for (w, v) in dft {
            leg.dft_rpm.push(w / RPM);
            leg.dft.push(v);
        }
        for (w, v) in band {
            leg.band_rpm.push(w / RPM);
            leg.band.push(v);
        }
    }
}

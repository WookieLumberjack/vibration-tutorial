//! The Single oscillator's session: what the page does with its run, its recorder and its sweep, with no UI.
//! `view_models/sdof_session.py`, which this mirrors (its docstring has the rules).
//!
//! - A setup (`setup`, a trial or Defaults): the oscillator and drive as the state says, from rest, the points
//!   cleared and any sweep stopped; then plucked from `x0_mm`. It returns whether the run should go.
//! - A change (`push`): the mass and the viscous ghost take m, k, c, the law and the drive as they run; the first
//!   since the setup is kept (`handled_at`), the time the reader played.
//! - A pluck: `grab` holds both masses where the mass is, `pull(x)` moves them, `let_go` lets them run.
//! - The recorder's look (`measure`): every `MEASURE_EVERY` s of driven run (never while held), the last
//!   2.5 × `PERIODS` periods since the last change are fitted at the drive; a steady swing lands a point. A sweep
//!   then moves on to its next frequency, or ends after its last.
//! - The ghost runs whatever the law, so it's in step when it shows.
//! - The scrub (`scrub`): paused, the run at an earlier time, read off the record, and the swing the body's scale
//!   fits in the `PEAK_SECONDS` before it.

use crate::Result;
use crate::live_mass::{F, LiveMass, Params, V, X};
use crate::recorder::{self as rec, Recorder, Sweep};
use crate::sdof::{Key, SdofTrial};
use crate::stepping::Stepper;
use crate::text::number;

pub const PEAK_SECONDS: f64 = 3.0; // the body's scale fits the largest swing this recent
pub const MEASURE_EVERY: f64 = 0.2; // s of run between the recorder's looks
const CAPACITY: usize = 200_000; // the record's samples (`LiveMass`'s default)

/// What one look by the recorder did: a point landed, and the sweep's next frequency (None: no sweep running, or
/// it has just ended, `ended`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measured {
    pub landed: bool,
    pub next_hz: Option<f64>,
    pub ended: bool,
}

/// The run at an earlier time, paused: the mass's x, v and force, the ghost's x (None: not shown), the swing the
/// body's scale fits, and the clock's text.
#[derive(Clone, Debug, PartialEq)]
pub struct ScrubView {
    pub t: f64,
    pub x: f64,
    pub v: f64,
    pub f: f64,
    pub ghost: Option<f64>,
    pub swing: f64,
    pub clock: String,
}

pub struct SdofSession {
    pub live: LiveMass,
    pub ghost: LiveMass, // the viscous mass, beside it under another law
    pub recorder: Recorder<Key>,
    pub sweep: Option<Sweep>,
    pub handled_at: Option<f64>, // the run's time at the reader's first change since the last setup
    pub measured_at: f64,
}

impl SdofSession {
    pub fn new() -> Result<Self> {
        Ok(Self {
            live: LiveMass::new(Params::default(), Default::default(), CAPACITY)?,
            ghost: LiveMass::new(Params::default(), Default::default(), CAPACITY)?,
            recorder: Recorder::default(),
            sweep: None,
            handled_at: None,
            measured_at: -1.0,
        })
    }

    /// A setup (see the module): true if the run should go.
    pub fn setup(&mut self, state: &SdofTrial) -> Result<bool> {
        self.recorder.clear();
        self.sweep = None;
        self.push(state)?;
        self.reset();
        self.handled_at = None;
        if state.x0_mm != 0.0 {
            for live in [&mut self.live, &mut self.ghost] {
                live.hold(1e-3 * state.x0_mm);
                live.let_go();
            }
        }
        Ok(state.x0_mm != 0.0 || state.drive || state.sweep)
    }

    /// The mass and the ghost to `state`: a live change, the drive with it (the hysteretic stand-in's c follows
    /// the drive's frequency).
    pub fn push(&mut self, state: &SdofTrial) -> Result<()> {
        self.ghost.set_params(state.viscous())?;
        let d = state.drive();
        self.live.set_drive(d);
        self.ghost.set_drive(d);
        self.live.set_params(state.params(None)?)
    }

    /// The reader changed something: the first time since the setup is kept.
    pub fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t());
        }
    }

    /// Both masses held where the mass is: its x.
    pub fn grab(&mut self) -> f64 {
        self.handled();
        let x = self.live.x();
        self.pull(x);
        x
    }

    pub fn pull(&mut self, x: f64) {
        self.live.hold(x);
        self.ghost.hold(x);
    }

    pub fn let_go(&mut self) {
        self.live.let_go();
        self.ghost.let_go();
    }

    pub fn held(&self) -> bool {
        self.live.held.is_some()
    }

    /// Back to rest at t = 0; the points kept, a sweep back to its first frequency.
    pub fn reset(&mut self) {
        self.live.reset();
        self.ghost.reset();
        self.measured_at = -1.0;
        if let Some(s) = &self.sweep {
            self.sweep = Some(Sweep::new(s.freqs.clone()));
        }
    }

    /// The mass on by `duration`, and the ghost to its time.
    pub fn advance(&mut self, duration: f64) {
        self.live.advance(duration);
        let behind = self.live.t() - self.ghost.t();
        self.ghost.advance(behind);
    }

    /// The recorder's look, if one is due (see the module): None if it isn't, or nothing landed.
    pub fn measure(&mut self, key: &Key) -> Option<Measured> {
        let live = &self.live;
        if !live.drive.on || live.held.is_some() || live.t() - self.measured_at < MEASURE_EVERY {
            return None;
        }
        self.measured_at = live.t();
        let freq = live.drive.freq_hz;
        let from = live.record.window_start(2.5 * rec::PERIODS / freq);
        let t: Vec<f64> = live.record.t.range(from..).copied().collect();
        let (x, f) = (live.record.column(X, from), live.record.column(F, from));
        let m = rec::measure(&t, &x, &f, freq, live.changed_at)?;
        self.recorder.land(&m, key)?;
        let Some(sweep) = &mut self.sweep else {
            return Some(Measured {
                landed: true,
                next_hz: None,
                ended: false,
            });
        };
        if sweep.landed().is_none() {
            self.sweep = None;
            return Some(Measured {
                landed: true,
                next_hz: None,
                ended: true,
            });
        }
        Some(Measured {
            landed: true,
            next_hz: sweep.frequency(),
            ended: false,
        })
    }

    /// A sweep over the state's range about f_n: its first frequency.
    pub fn start_sweep(&mut self, state: &SdofTrial) -> Result<Option<f64>> {
        let o = state.oscillator()?;
        let freqs = rec::sweep_frequencies(
            o.natural_hz(),
            o.zeta(),
            state.sweep_points,
            state.sweep_from,
            state.sweep_to,
        );
        let sweep = Sweep::new(freqs);
        let first = sweep.frequency();
        self.sweep = Some(sweep);
        Ok(first)
    }

    pub fn stop_sweep(&mut self) {
        self.sweep = None;
    }

    /// The run at time `t`, read off the record (see the module).
    pub fn scrub(&self, t: f64, ghosted: bool) -> ScrubView {
        let r = &self.live.record;
        let at = |c| r.interp(c, t).unwrap_or(0.0);
        let (x, v, f) = (at(X), at(V), at(F));
        let ghost = if ghosted { self.ghost.record.interp(X, t) } else { None };
        let recent =
            r.t.iter()
                .zip(&r.rows)
                .filter(|(s, _)| **s >= t - PEAK_SECONDS && **s <= t) // the swing then, not at the pause
                .map(|(_, row)| row[X].abs())
                .fold(0.0, f64::max);
        let clock = format!("t = {} s (paused at {} s)", number(t, 4), number(self.live.t(), 4));
        ScrubView {
            t,
            x,
            v,
            f,
            ghost,
            swing: recent.max(x.abs()),
            clock,
        }
    }
}

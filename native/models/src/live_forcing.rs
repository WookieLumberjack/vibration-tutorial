//! One mass forced live: `view_models/live_forcing.py`, which this mirrors (its docstring has the rules).
//! Forcing an oscillator's body, hit, pushed, pulsed or driven by a periodic wave as it runs, changed as it runs.
//!
//! The run steps the oscillator exactly by first-order hold, the force linear between samples, `STEPS` a period
//! of the oscillator and `EDGE_STEPS` of the wave and of the shortest pulse acting. Each sample is the force's mean
//! over its step (`SUB` points), so an edge anywhere keeps its impulse and place, and a hammer's blow inside a step
//! lands at its own instant. What the reader does: `apply` (a one-off `Pulse` from now: a hit, a push or a ramp
//! held until `release`, a pulse that ends by itself), `set_wave` (a periodic `Forcing` from now, or none),
//! `set_params` (m, k or c by the live-change rules), `hold` then `let_go` (a pluck), and `advance`.
//!
//! From the record: `pulse_peak` (a pulse's largest response over its static one, the Pulse spectrum's point),
//! `harmonics` (the wave's and the response's line spectra from the steady run) and `convolution` (Duhamel's
//! integral at an instant, from the record since the last change).

use faer::c64;
use vib_kernels::linalg::{Mat, expm_balanced, expm_foh, solve};

use crate::chain::change_masses;
use crate::live_mass::Record;
use crate::oscillator::{Oscillator, TWO_PI};
use crate::periodic::{Forcing, Wave};
use crate::stepping::{StepClock, Stepper};
use crate::transient::{Pulse, PulseKind};

pub const STEPS: f64 = 100.0; // steps a period of the oscillator
pub const EDGE_STEPS: f64 = 400.0; // of the wave and of the shortest pulse acting
pub const MAX_STEP: f64 = 1.0 / 512.0; // s
pub const MAX_STEPS: usize = 100_000; // in one advance
pub const PERIODS: f64 = 1.0; // whole periods in each estimate of the harmonics
pub const TOLERANCE: f64 = 0.005; // the two estimates' relative difference that counts as steady
pub const FITTED: usize = 50; // harmonics fitted in a window, whatever's shown
pub const SUB: usize = 128; // points a step the force is averaged over
pub const QUIET: f64 = 0.01; // a pulse lands its peak only if the mass was this near rest, of its own response
pub const CAPACITY: usize = 400_000;
const MARK_GAP: f64 = 0.25; // s: changes closer than this (a grip's drag) share one mark (`live_run.MARK_GAP`)

pub const N_COLUMNS: usize = 3;
pub const COLUMNS: [&str; N_COLUMNS] = ["x", "v", "f"];
pub const X: usize = 0;
pub const V: usize = 1;
pub const F: usize = 2;

/// A one-off force applied at `start` (s); a step or a ramp lasts until released (`end`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Push {
    pub pulse: Pulse,
    pub start: f64,
    pub end: f64,    // a step's or ramp's release (inf until then); a pulse ends by itself
    pub quiet: bool, // the mass was at rest when it was applied
    pub alone: bool, // no other force acted while it did
}

impl Push {
    /// When its force stops changing the motion's source: the pulse's end, or the release.
    pub fn finish(&self) -> f64 {
        match self.pulse.kind {
            PulseKind::Rectangle | PulseKind::HalfSine => self.start + self.pulse.duration,
            PulseKind::Impulse => self.start,
            _ => self.end,
        }
    }

    pub fn force(&self, t: f64) -> f64 {
        if t < self.start || t >= self.end {
            return 0.0;
        }
        self.pulse.force(t - self.start)
    }

    /// A step or a ramp still held.
    pub fn held(&self) -> bool {
        self.end == f64::INFINITY && matches!(self.pulse.kind, PulseKind::Step | PulseKind::Ramp)
    }
}

#[derive(Clone)]
struct Steps {
    h: f64,
    phi: Mat,
    g0: Mat,
    g1: Mat,
    f_prev: f64, // the force at the last sample
}

#[derive(Clone)]
pub struct LiveForcing {
    pub osc: Oscillator,
    pub edits: Vec<f64>,
    pub changed_at: f64,
    pub record: Record<N_COLUMNS>,
    pub clock: StepClock,
    pub t: f64,
    pub z: [f64; 2],
    pub pushes: Vec<Push>,
    pub hits: Vec<(f64, f64)>, // (t, I): the impulses, applied as jumps in momentum
    pub wave: Option<Forcing>,
    pub wave_start: f64,
    pub held_at: Option<f64>,
    pub since: f64, // the last reset, let-go or change of m, k or c: where Duhamel's integral starts
    next_blow: f64, // a hammer train's next blow
    steps: Option<Steps>,
}

impl LiveForcing {
    pub fn new(osc: Oscillator, capacity: usize) -> Self {
        let mut live = Self {
            osc,
            edits: Vec::new(),
            changed_at: 0.0,
            record: Record::new(capacity),
            clock: StepClock::default(),
            t: 0.0,
            z: [0.0; 2],
            pushes: Vec::new(),
            hits: Vec::new(),
            wave: None,
            wave_start: 0.0,
            held_at: None,
            since: 0.0,
            next_blow: f64::INFINITY,
            steps: None,
        };
        live.reset();
        live
    }

    /// Back to t = 0 at rest, no force acting.
    pub fn reset(&mut self) {
        self.t = 0.0;
        self.z = [0.0; 2];
        self.pushes.clear();
        self.hits.clear();
        self.wave = None;
        self.wave_start = 0.0;
        self.next_blow = f64::INFINITY;
        self.held_at = None;
        self.since = 0.0;
        self.record.clear();
        self.changed_at = 0.0;
        self.edits.clear();
        self.clock.reset();
        self.steps = None;
    }

    pub fn x(&self) -> f64 {
        self.z[0]
    }

    pub fn v(&self) -> f64 {
        self.z[1]
    }

    /// Every force acting at t but the impulses (N).
    pub fn force_at(&self, t: f64) -> f64 {
        let mut f = 0.0;
        for p in &self.pushes {
            if p.pulse.kind != PulseKind::Impulse {
                f += p.force(t);
            }
        }
        if let Some(w) = &self.wave
            && w.wave != Wave::Impulses
            && t >= self.wave_start
        {
            f += w.force(t - self.wave_start);
        }
        f
    }

    /// The force from now on (a push applied now included): what the next step starts from.
    pub fn force_now(&self) -> f64 {
        self.force_at(self.t + 1e-6 * self.step_size())
    }

    /// The force as the steps take it: its mean over the step around t (`SUB` points).
    fn sampled(&self, t: f64, h: f64) -> f64 {
        let sum: f64 = (0..SUB)
            .map(|i| self.force_at(t + h * ((i as f64 + 0.5) / SUB as f64 - 0.5)))
            .sum();
        sum / SUB as f64
    }

    fn mark(&mut self) {
        match self.edits.last_mut() {
            Some(last) if self.t - *last < MARK_GAP => *last = self.t,
            _ => self.edits.push(self.t),
        }
    }

    fn mark_change(&mut self) {
        self.changed_at = self.changed_at.max(self.t);
        self.mark();
    }

    // ------------------------------------------------------------- what the reader does

    /// Is any force acting now?
    fn acting(&self) -> bool {
        self.pushes.iter().any(|p| p.finish() > self.t) || self.wave.is_some()
    }

    fn at_rest(&self, pulse: &Pulse) -> bool {
        let (k, w) = (self.osc.stiffness(), self.osc.omega_n());
        let per = if pulse.kind == PulseKind::Impulse { w } else { 1.0 };
        let scale = pulse.amplitude.abs() * per / k; // its own response's size
        self.x().hypot(self.v() / w) <= QUIET * scale && !self.acting()
    }

    /// A one-off force from now (see the module): its index in `pushes`.
    pub fn apply(&mut self, pulse: Pulse) -> usize {
        let mut push = Push {
            pulse,
            start: self.t,
            end: f64::INFINITY,
            quiet: self.at_rest(&pulse),
            alone: !self.acting(),
        };
        let t = self.t;
        for p in self.pushes.iter_mut() {
            if p.finish() > t {
                p.alone = false;
            }
        }
        if self.wave.is_some() {
            push.alone = false;
        }
        self.pushes.push(push);
        if pulse.kind == PulseKind::Impulse {
            self.hit(pulse.amplitude);
        }
        self.steps = None;
        self.mark_change();
        self.pushes.len() - 1
    }

    /// Let go of a step or a ramp being held.
    pub fn release(&mut self) {
        let t = self.t;
        for p in self.pushes.iter_mut() {
            if p.held() {
                p.end = t;
            }
        }
        self.steps = None;
        self.mark_change();
    }

    /// A step or a ramp is being held.
    pub fn holding(&self) -> bool {
        self.pushes.iter().any(Push::held)
    }

    /// A periodic force from now, its period counted from now (None stops it); the same wave with its size or
    /// frequency changed runs on from where it is in its period.
    pub fn set_wave(&mut self, forcing: Option<Forcing>) {
        if forcing == self.wave {
            return;
        }
        match (&forcing, &self.wave) {
            (Some(new), Some(old)) if new.wave == old.wave => {
                let phase = ((self.t - self.wave_start) / old.period()).rem_euclid(1.0);
                self.wave_start = self.t - phase * new.period();
            }
            _ => self.wave_start = self.t,
        }
        let t = self.t;
        for p in self.pushes.iter_mut() {
            if p.finish() > t {
                p.alone = false;
            }
        }
        self.wave = forcing;
        self.next_blow = match forcing {
            Some(f) if f.wave == Wave::Impulses => {
                self.wave_start + ((self.t - self.wave_start) / f.period() - 1e-9).ceil() * f.period()
            }
            _ => f64::INFINITY,
        };
        self.steps = None;
        self.mark_change();
    }

    /// m, k or c changed as it runs: a heavier mass captures its extra at rest, keeping the momentum; a lighter
    /// one keeps its speed; a spring keeps x and v.
    pub fn set_params(&mut self, osc: Oscillator) {
        if osc == self.osc {
            return;
        }
        if self.held_at.is_none() {
            self.z[1] = change_masses(&[self.osc.mass()], &[osc.mass()], &[self.z[1]]).rates[0];
        }
        self.osc = osc;
        self.steps = None;
        self.since = self.t;
        self.mark_change();
    }

    /// A hand holds the mass still at x; the clock stops.
    pub fn hold(&mut self, x: f64) {
        self.held_at = Some(x);
        self.z = [x, 0.0];
    }

    pub fn let_go(&mut self) {
        if self.held_at.take().is_none() {
            return;
        }
        self.since = self.t;
        self.mark_change();
    }

    fn hit(&mut self, impulse: f64) {
        self.z[1] += impulse / self.osc.mass();
        self.hits.push((self.t, impulse));
    }

    // ------------------------------------------------------------- stepping

    /// STEPS a period of the oscillator, EDGE_STEPS of the wave and of the shortest pulse acting; at most
    /// MAX_STEP; a power of two, so few sizes are discretized.
    pub fn step_size(&self) -> f64 {
        let mut edge = f64::INFINITY;
        if let Some(w) = &self.wave {
            edge = edge.min(w.period() * if w.wave == Wave::Pulses { w.duty } else { 1.0 });
        }
        for p in &self.pushes {
            if p.finish() > self.t && p.pulse.has_duration() {
                edge = edge.min(p.pulse.duration);
            }
        }
        let h = MAX_STEP.min(1.0 / self.osc.natural_hz() / STEPS).min(edge / EDGE_STEPS);
        2f64.powf(h.log2().floor())
    }

    fn stepper(&mut self, h: f64) -> &mut Steps {
        if self.steps.as_ref().is_none_or(|s| s.h != h) {
            // new, or something changed the force or the system: it starts from the force now
            let (a, b) = self.osc.matrices();
            let (phi, g1, g2) = expm_foh(&a, &b, h);
            let f_prev = self.force_now();
            self.steps = Some(Steps {
                h,
                phi,
                g0: g1.combine(1.0, &g2, -1.0),
                g1: g2,
                f_prev,
            });
        }
        self.steps.as_mut().expect("just made")
    }

    /// Step on by about `duration` s (nothing while held): the number of samples recorded.
    pub fn advance(&mut self, duration: f64) -> usize {
        if self.held_at.is_some() {
            return 0;
        }
        let mut total = 0;
        let h = self.step_size();
        let mut n = self.clock.steps(duration, h, MAX_STEPS);
        while n > 0 {
            let mut m = n;
            let blow = self.next_blow;
            if blow < f64::INFINITY {
                // up to the end of the step a hammer blow falls in
                m = n.min(((blow - self.t) / h - 1e-9).ceil().max(0.0) as usize);
                if m == 0 {
                    // it falls on this instant: a jump in momentum now
                    let w = self.wave.expect("a blow belongs to a hammer train");
                    self.hit(w.amplitude);
                    self.next_blow += w.period();
                    continue;
                }
            }
            let t0 = self.t;
            let ts: Vec<f64> = (1..=m).map(|i| t0 + h * i as f64).collect();
            let fs: Vec<f64> = ts.iter().map(|&t| self.sampled(t, h)).collect();
            let mut z = self.z;
            let steps = self.stepper(h);
            let mut zs = Vec::with_capacity(m);
            let mut before = steps.f_prev;
            for &f in &fs {
                z = [
                    steps.phi.at(0, 0) * z[0]
                        + steps.phi.at(0, 1) * z[1]
                        + steps.g0.at(0, 0) * before
                        + steps.g1.at(0, 0) * f,
                    steps.phi.at(1, 0) * z[0]
                        + steps.phi.at(1, 1) * z[1]
                        + steps.g0.at(1, 0) * before
                        + steps.g1.at(1, 0) * f,
                ];
                before = f;
                zs.push(z);
            }
            steps.f_prev = before;
            self.t = ts[m - 1];
            self.z = z;
            if blow <= self.t {
                // the blow fell inside the last step: its jump, carried on to the step's end
                let w = self.wave.expect("a blow belongs to a hammer train");
                self.blow_within(blow, w.amplitude);
                zs[m - 1] = self.z;
                self.next_blow += w.period();
            }
            for ((t, z), f) in ts.iter().zip(&zs).zip(&fs) {
                self.record.push(*t, [z[0], z[1], *f]);
            }
            total += m;
            n -= m;
        }
        total
    }

    /// A blow at `at`, inside the step just taken: its momentum jump I/m, carried on freely to the step's end (the
    /// system is linear: the jump's own response adds), so it lands at its own instant, not a step's.
    fn blow_within(&mut self, at: f64, impulse: f64) {
        let (a, _) = self.osc.matrices();
        let e = expm_balanced(&a.combine(self.t - at, &a, 0.0));
        let dv = impulse / self.osc.mass();
        self.z = [self.z[0] + e.at(0, 1) * dv, self.z[1] + e.at(1, 1) * dv];
        self.hits.push((at, impulse));
        self.steps = None; // the stepper restarts from the new state
    }
}

impl Stepper for LiveForcing {
    fn t(&self) -> f64 {
        self.t
    }

    fn advance(&mut self, duration: f64) -> usize {
        LiveForcing::advance(self, duration)
    }
}

// ------------------------------------------------------------------ what's measured

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PulsePeak {
    pub kind: PulseKind,
    pub ratio: f64, // its length over the natural period (0 for a hit or a step)
    pub peak: f64,  // its largest response over its static deflection F/k (a hit's over Iω_n/k)
    pub zeta: f64,
}

/// The push's peak response, or None: not yet a period after it ended, or the mass not at rest when it was
/// applied, or another force acting meanwhile.
pub fn pulse_peak(live: &LiveForcing, push: &Push) -> Option<PulsePeak> {
    let osc = &live.osc;
    let p = &push.pulse;
    if !(push.quiet && push.alone) || live.wave.is_some() {
        return None;
    }
    let held = matches!(p.kind, PulseKind::Step | PulseKind::Ramp);
    let end = if held {
        push.start + if p.kind == PulseKind::Ramp { p.duration } else { 0.0 }
    } else {
        push.finish()
    };
    let after = end + 1.05 * osc.period();
    if live.t < after || (held && push.end < after) {
        return None; // not yet a period on; or a step or ramp let go before its peak
    }
    let t = &live.record.t;
    let i0 = t.partition_point(|s| *s < push.start);
    let i1 = t.partition_point(|s| *s < after);
    if i1 < i0 + 4 {
        return None;
    }
    let (k, w) = (osc.stiffness(), osc.omega_n());
    let per = if p.kind == PulseKind::Impulse { w } else { 1.0 };
    let scale = p.amplitude.abs() * per / k;
    let ratio = if p.has_duration() {
        p.duration / osc.period()
    } else {
        0.0
    };
    let big = live.record.rows.range(i0..i1).fold(0.0f64, |m, r| m.max(r[X].abs()));
    Some(PulsePeak {
        kind: p.kind,
        ratio,
        peak: big / scale,
        zeta: osc.zeta(),
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct Harmonics {
    pub freq_hz: f64,
    pub force: Vec<c64>, // each harmonic's complex amplitude, 0 (the mean) to count
    pub response: Vec<c64>,
    pub steady: bool,
}

/// y's harmonics 0…count at freq_hz by least squares: C_k with y ≈ Re Σ C_k e^(ikωt). By the normal equations
/// (`signals::phasor`'s way): over a whole period the columns are nearly orthogonal, so BᵀB is well conditioned.
fn fit(t: &[f64], ys: &[&[f64]], freq_hz: f64, count: usize) -> Vec<Vec<c64>> {
    let cols = 2 * count + 1;
    let mut btb = Mat::zeros(cols, cols);
    let mut bty = Mat::zeros(cols, ys.len());
    let mut row = vec![0.0; cols];
    for (i, &ti) in t.iter().enumerate() {
        let w = TWO_PI * freq_hz * ti;
        row[0] = 1.0;
        for k in 1..=count {
            let (s, c) = (k as f64 * w).sin_cos();
            row[2 * k - 1] = c;
            row[2 * k] = s;
        }
        for a in 0..cols {
            let ra = row[a];
            let line = &mut btb.data[a * cols..(a + 1) * cols];
            for (x, rb) in line[a..].iter_mut().zip(&row[a..]) {
                *x += ra * rb;
            }
            for (j, y) in ys.iter().enumerate() {
                bty.data[a * ys.len() + j] += ra * y[i];
            }
        }
    }
    for a in 0..cols {
        for b in 0..a {
            btb.data[a * cols + b] = btb.data[b * cols + a];
        }
    }
    let coef = solve(btb, bty);
    (0..ys.len())
        .map(|j| {
            let c = |a: usize| coef.data[a * ys.len() + j];
            std::iter::once(c64::new(c(0), 0.0))
                .chain((1..=count).map(|k| c64::new(c(2 * k - 1), -c(2 * k))))
                .collect()
        })
        .collect()
}

/// The wave's and the response's harmonics from the steady run (the last `PERIODS` whole periods, steady when the
/// periods before them agree), or None: no wave, held, or too little run since it changed.
pub fn harmonics(live: &LiveForcing, count: usize) -> Option<Harmonics> {
    let wave = live.wave?;
    if live.held_at.is_some() {
        return None;
    }
    let span = PERIODS * wave.period();
    let rec = &live.record;
    let n = rec.len();
    if n < 2 || rec.t[n - 1] - 2.0 * span < live.changed_at.max(rec.t[0]) {
        return None;
    }
    let fitted = count.max(FITTED); // those above the ones shown fitted too, so a jump's don't leak into them
    let last = rec.t[n - 1];
    let mut estimates = Vec::with_capacity(2);
    for end in [last, last - span] {
        let i0 = rec.t.partition_point(|s| *s <= end - span);
        let i1 = rec.t.partition_point(|s| *s <= end);
        if i1 < i0 + 4 * (fitted + 1) {
            return None;
        }
        // the wave's own time, so its harmonics' phases are the series'
        let t: Vec<f64> = rec.t.range(i0..i1).map(|t| t - live.wave_start).collect();
        let f: Vec<f64> = rec.rows.range(i0..i1).map(|r| r[F]).collect();
        let x: Vec<f64> = rec.rows.range(i0..i1).map(|r| r[X]).collect();
        let mut both = fit(&t, &[&f, &x], wave.freq_hz, fitted);
        for c in both.iter_mut() {
            c.truncate(count + 1);
        }
        estimates.push(both);
    }
    let (now, before) = (&estimates[0], &estimates[1]);
    let force = if wave.wave == Wave::Impulses {
        wave.coefficients(count) // the blows aren't in the force column: their series is the train's own
    } else {
        now[0].clone()
    };
    let xn = &now[1];
    let size = xn.iter().map(|c| c.norm()).fold(0.0, f64::max);
    let size = if size == 0.0 { 1.0 } else { size };
    let moved = xn
        .iter()
        .zip(&before[1])
        .map(|(a, b)| (a - b).norm())
        .fold(0.0, f64::max);
    Some(Harmonics {
        freq_hz: wave.freq_hz,
        force,
        response: xn.clone(),
        steady: moved <= TOLERANCE * size,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct Convolution {
    pub tau: Vec<f64>,         // the times before `at` (s)
    pub force: Vec<f64>,       // F(τ)
    pub h: Vec<f64>,           // h(at − τ), the impulse response flipped and slid to `at`
    pub product: Vec<f64>,     // F(τ) h(at − τ)
    pub hits: Vec<(f64, f64)>, // the impulses (t, I) before `at`, each adding I h(at − t)
    pub area: f64,             // ∫ F h dτ + Σ I h: the motion at `at`, from the forces alone
    pub x: f64,                // the motion the run recorded there
    pub since: f64,            // the integral's start
    pub at: f64,               // the instant it's worked out at
}

/// Duhamel's integral at `at` (now if None) from the record since the last change of the system; None with too
/// little record.
pub fn convolution(live: &LiveForcing, at: Option<f64>) -> Option<Convolution> {
    let osc = &live.osc;
    let rec = &live.record;
    let n = rec.len();
    let since = live.since;
    let at = at.unwrap_or(live.t);
    let i0 = rec.t.partition_point(|s| *s < since);
    let i1 = (rec.t.partition_point(|s| *s < at) + 1).min(n);
    if i1 < i0 + 2 {
        return None;
    }
    let mut tau: Vec<f64> = rec.t.range(i0..i1).copied().collect();
    let mut f: Vec<f64> = rec.rows.range(i0..i1).map(|r| r[F]).collect();
    if tau[0] > since {
        // from the start itself: the first step's slice of force counts too
        tau.insert(0, since);
        f.insert(0, f[0]);
    }
    let f_at = crate::periodic::interp(at, &tau, &f);
    let keep = tau.partition_point(|s| *s < at); // to the instant itself: h(at − τ) starts from 0 there
    tau.truncate(keep);
    f.truncate(keep);
    tau.push(at);
    f.push(f_at);
    let lags: Vec<f64> = tau.iter().map(|t| at - t).collect();
    let h = osc.impulse_response(&lags);
    let product: Vec<f64> = f.iter().zip(&h).map(|(f, h)| f * h).collect();
    let hits: Vec<(f64, f64)> = live
        .hits
        .iter()
        .copied()
        .filter(|(t, _)| since <= *t && *t <= at)
        .collect();
    let area = crate::numeric::trapezoid(&product, &tau)
        + hits
            .iter()
            .map(|(t, i)| i * osc.impulse_response(&[at - t])[0])
            .sum::<f64>();
    Some(Convolution {
        tau,
        force: f,
        h,
        product,
        hits,
        area,
        x: hermite(rec, at),
        since,
        at,
    })
}

/// x at `at` between two samples, from their x and v (cubic Hermite).
fn hermite(rec: &Record<N_COLUMNS>, at: f64) -> f64 {
    let n = rec.len();
    let i = (rec.t.partition_point(|s| *s < at) as isize - 1).clamp(0, n as isize - 2) as usize;
    let (t0, t1) = (rec.t[i], rec.t[i + 1]);
    let h = t1 - t0;
    let s = (at - t0) / h;
    let (h00, h10, h01, h11) = (
        2.0 * s.powi(3) - 3.0 * s * s + 1.0,
        s.powi(3) - 2.0 * s * s + s,
        -2.0 * s.powi(3) + 3.0 * s * s,
        s.powi(3) - s * s,
    );
    let (a, b) = (rec.rows[i], rec.rows[i + 1]);
    h00 * a[X] + h10 * h * a[V] + h01 * b[X] + h11 * h * b[V]
}

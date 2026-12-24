//! Shock and earthquakes' live run: a shaking table carrying a row of oscillators and the course's chain stood up as
//! a building, a pulse or an earthquake record fired on it as it runs. The Python's `view_models/live_shock.py`,
//! checked against it by `tests/golden/live_shock.json`.
//!
//! **What's stepped.** One linear system, stepped exactly by the FOH update, its one input the table's acceleration
//! a: the table's own x and v; the building, each floor's z relative to the table, M z'' + C z' + K z = −M 1 a; the
//! row of oscillators, each q relative to its mount, q'' + 2ζω q' + ω² q = −a_mount, a_mount the table's or a
//! floor's absolute acceleration (a row of the state). Each oscillator's absolute acceleration is
//! ÿ = −2ζω q' − ω² q.
//!
//! **A shot.** `fire` starts a pulse (`shock::record`) or a ground motion (`seismic::records`) on the table now: the
//! record's samples fall on the steps (its spacing over a whole number), the input linear between them. Its end
//! splits each oscillator's peaks into the primary and the residual.
//!
//! **The peaks, live** (`Peaks`): each oscillator's largest |ÿ| in the primary and the residual and when it came,
//! and whether it's *reached*: after the record its energy only falls, and |ÿ| ≤ ω √(1 + 4ζ²) √(2E), so once that
//! bound is under the peak no later swing can pass it (on a floor, once the floor is also still to `STILL` of its
//! peak). The building's: each floor's largest |z|, each story's drift and shear, and the base shear.
//!
//! What the reader does: `fire` (marked; the peaks start again); `set_row` (an oscillator's frequency or the row's
//! damping: each keeps its q and q'; a changed one's peaks start again); `set_mount` (the row at rest on a floor);
//! `set_building` (m, k, c as it runs, by `Simulator.set_system`'s rules on the floors' absolute speeds; another
//! number of floors starts the building at rest); `reset`.

use std::collections::HashMap;

use vib_kernels::linalg::Mat;

use crate::Result;
use crate::chain::{ChainSystem, change_masses};
use crate::live_signals::SampleBuffer;
use crate::modal::normal_modes;
use crate::oscillator::TWO_PI;
use crate::seismic::{Accelerogram, Design, RECORDS, accelerogram, geomspace};
use crate::shock::{Pulse, Record, record, sample_rate};
use crate::simulator::foh_input_step;
use crate::stepping::StepClock;

pub const STEPS_PER_PERIOD: f64 = 20.0; // of the fastest oscillator or mode, at least
pub const IDLE_STEP: f64 = 1.0 / 512.0; // s, at most, with nothing fired
pub const MAX_STEPS: usize = 200_000; // in one `advance`
pub const ROW: usize = 12; // oscillators in a row
pub const ROW_SPAN: (f64, f64) = (0.1, 10.0); // a pulse's row: f T over this span
pub const QUAKE_SPAN: (f64, f64) = (0.25, 12.0); // Hz, a ground motion's row
pub const STILL: f64 = 0.01; // a floor this share of its peak is still enough
const MARK_GAP: f64 = 0.25; // s: changes closer than this share one mark (`live_run.MARK_GAP`)
const RECORD: usize = 200_000; // the record's rows (`SampleBuffer`'s capacity)

/// What's fired on the table (`Shot`): a pulse, or (`quake`) a ground motion matched to `design`, record `seed`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shot {
    pub pulse: Pulse,
    pub quake: bool,
    pub design: Design,
    pub seed: u64,
}

impl Default for Shot {
    fn default() -> Self {
        Shot {
            pulse: Pulse::default(),
            quake: false,
            design: Design::default(),
            seed: 1,
        }
    }
}

/// The ground motions made at 1 g, kept by ground type and ζ (`seismic._unit_records`' cache).
#[derive(Default)]
pub struct Records {
    unit: HashMap<(usize, u64), Vec<Accelerogram>>,
}

impl Records {
    /// The RECORDS ground motions to the design spectrum's ground and ζ, at a_g = 1 g (made once, then kept).
    pub fn unit(&mut self, design: &Design) -> Result<&[Accelerogram]> {
        let key = (design.ground, design.zeta.to_bits());
        if let std::collections::hash_map::Entry::Vacant(e) = self.unit.entry(key) {
            let unit = Design { pga_g: 1.0, ..*design };
            let all = (1..=RECORDS as u64)
                .map(|s| accelerogram(&unit, s))
                .collect::<Result<Vec<_>>>()?;
            e.insert(all);
        }
        Ok(&self.unit[&key])
    }

    /// Record `seed` (1-based, wrapping at RECORDS) to the design spectrum.
    pub fn get(&mut self, design: &Design, seed: u64) -> Result<Record> {
        let g = &self.unit(design)?[((seed.max(1) - 1) as usize) % RECORDS];
        let a = g.a.iter().map(|v| v * design.pga_g).collect();
        Ok(Record::new(Pulse::default(), g.fs, a, None))
    }
}

impl Shot {
    /// Its samples, fine enough for oscillators up to `f_top` Hz (a pulse's; a ground motion's are its own).
    pub fn record(&self, f_top: f64, records: &mut Records) -> Result<Record> {
        if self.quake {
            return records.get(&self.design, self.seed);
        }
        record(&self.pulse, sample_rate(&self.pulse, f_top), None)
    }
}

/// A row's frequencies (Hz), log-spaced: a pulse's over f T in `ROW_SPAN`, a ground motion's over `QUAKE_SPAN`.
pub fn row(shot: &Shot, count: usize) -> Vec<f64> {
    let (lo, hi) = if shot.quake {
        QUAKE_SPAN
    } else {
        let t = shot.pulse.length();
        (ROW_SPAN.0 / t, ROW_SPAN.1 / t)
    };
    geomspace(lo, hi, count)
}

/// Each oscillator's peaks since the shot (m/s²), and the building's (m, N).
#[derive(Clone, Debug, PartialEq)]
pub struct Peaks {
    pub primary: Vec<f64>,
    pub residual: Vec<f64>,
    pub when: Vec<f64>,     // s after the shot, the maximax's
    pub reached: Vec<bool>, // no later swing can pass it
    pub floor: Vec<f64>,    // each floor's largest |z|, relative to the table
    pub drift: Vec<f64>,    // each story's largest |Δz|
    pub shear: Vec<f64>,    // each story's largest |k Δz|
    pub base_shear: f64,    // story 1's spring and damper together
}

impl Peaks {
    fn none(row: usize, floors: usize) -> Self {
        Peaks {
            primary: vec![0.0; row],
            residual: vec![0.0; row],
            when: vec![0.0; row],
            reached: vec![false; row],
            floor: vec![0.0; floors],
            drift: vec![0.0; floors],
            shear: vec![0.0; floors],
            base_shear: 0.0,
        }
    }

    pub fn maximax(&self) -> Vec<f64> {
        self.primary
            .iter()
            .zip(&self.residual)
            .map(|(a, b)| a.max(*b))
            .collect()
    }
}

/// The building's fastest mode (Hz).
pub fn fastest_mode(system: &ChainSystem) -> Result<f64> {
    let (m, _, k) = system.matrices();
    let (w2, _) = normal_modes(&k, &m, None, false)?;
    Ok(w2.iter().fold(0.0f64, |a, v| a.max(v.max(0.0).sqrt())) / TWO_PI)
}

/// Φ, G0, G1: the FOH update of one step, kept by A and the step.
type Update = (Mat, Vec<f64>, Vec<f64>);

pub struct LiveShock {
    pub building: ChainSystem,
    pub freqs: Vec<f64>,
    pub zeta: f64,
    pub mount: Option<usize>,
    pub shot: Option<Shot>,
    pub rec: Option<Record>,
    pub clock: StepClock,
    pub t: f64,
    pub dropped: f64,
    pub changed_at: f64,
    pub edits: Vec<f64>,
    pub h: f64,
    pub s: Vec<f64>,
    pub peaks: Peaks,
    pub record: SampleBuffer, // a, x_t, each floor's z, each oscillator's ÿ
    pub records: Records,
    a: Mat,
    b: Vec<f64>,
    fastest: f64,
    per: usize,
    knot: f64, // the table's acceleration at the last step
    k: usize,  // steps since the shot
    cache: HashMap<(Vec<u64>, u64), Update>,
}

impl LiveShock {
    pub fn new(building: &ChainSystem, freqs: Option<&[f64]>, zeta: f64, mount: Option<usize>) -> Result<LiveShock> {
        let building = building.linear();
        let freqs = freqs.map_or_else(|| row(&Shot::default(), ROW), <[f64]>::to_vec);
        let mut run = LiveShock {
            mount: mount.map(|k| k.min(building.n() - 1)),
            building,
            freqs,
            zeta,
            shot: None,
            rec: None,
            clock: StepClock::default(),
            t: 0.0,
            dropped: 0.0,
            changed_at: 0.0,
            edits: Vec::new(),
            h: IDLE_STEP,
            s: Vec::new(),
            peaks: Peaks::none(0, 0),
            record: SampleBuffer::new(1, 1),
            records: Records::default(),
            a: Mat::zeros(0, 0),
            b: Vec::new(),
            fastest: 1.0,
            per: 1,
            knot: 0.0,
            k: 0,
            cache: HashMap::new(),
        };
        run.reset()?;
        Ok(run)
    }

    /// The building's floors.
    pub fn n(&self) -> usize {
        self.building.n()
    }

    /// The row's oscillators.
    pub fn m(&self) -> usize {
        self.freqs.len()
    }

    fn floor_of(&self, k: Option<usize>) -> Option<usize> {
        k.map(|k| k.min(self.n() - 1))
    }

    fn columns(&self) -> usize {
        2 + self.n() + self.m()
    }

    /// A and B: the state is [x_t, v_t, z, z', q, q'], the input the table's acceleration.
    fn build(&mut self) -> Result<()> {
        let (n, m) = (self.n(), self.m());
        let (_, c, k) = self.building.matrices();
        let mass = self.building.masses().to_vec();
        let size = 2 + 2 * n + 2 * m;
        let mut a = Mat::zeros(size, size);
        let mut b = vec![0.0; size];
        a.set(0, 1, 1.0);
        b[1] = 1.0;
        let (z, v, q, qd) = (2, 2 + n, 2 + 2 * n, 2 + 2 * n + m);
        for i in 0..n {
            a.set(z + i, v + i, 1.0);
            for j in 0..n {
                a.set(v + i, z + j, -k.at(i, j) / mass[i]);
                a.set(v + i, v + j, -c.at(i, j) / mass[i]);
            }
            b[v + i] = -1.0;
        }
        for (i, f) in self.freqs.iter().enumerate() {
            let w = TWO_PI * f;
            a.set(q + i, qd + i, 1.0);
            a.set(qd + i, q + i, -(w * w));
            a.set(qd + i, qd + i, -(2.0 * self.zeta * w));
        }
        match self.mount {
            None => {
                for i in 0..m {
                    b[qd + i] = -1.0;
                }
            }
            Some(floor) => {
                // the floor's absolute acceleration: its relative one plus the table's
                let r = v + floor;
                let row: Vec<f64> = (0..size).map(|j| a.at(r, j)).collect();
                for i in 0..m {
                    for (j, x) in row.iter().enumerate() {
                        a.set(qd + i, j, a.at(qd + i, j) - x);
                    }
                    b[qd + i] -= b[r] + 1.0;
                }
            }
        }
        self.a = a;
        self.b = b;
        let top = self.freqs.iter().fold(0.0f64, |x, f| x.max(*f));
        self.fastest = top.max(fastest_mode(&self.building)?);
        self.choose_step();
        Ok(())
    }

    /// The step: the record's spacing over a whole number (or IDLE_STEP's power of two), fine enough.
    fn choose_step(&mut self) {
        let need = 1.0 / (STEPS_PER_PERIOD * self.fastest);
        match &self.rec {
            None => {
                self.h = 2f64.powf(need.min(IDLE_STEP).log2().floor());
                self.per = 1;
            }
            Some(rec) => {
                self.per = 1usize.max((rec.h() / need - 1e-9).ceil() as usize);
                self.h = rec.h() / self.per as f64;
            }
        }
    }

    fn update(&mut self) -> (Mat, Vec<f64>, Vec<f64>) {
        let key = (
            (0..self.a.rows)
                .flat_map(|i| (0..self.a.cols).map(move |j| (i, j)))
                .map(|(i, j)| self.a.at(i, j).to_bits())
                .collect::<Vec<u64>>(),
            self.h.to_bits(),
        );
        if !self.cache.contains_key(&key) {
            if self.cache.len() > 8 {
                self.cache.clear();
            }
            let u = foh_input_step(&self.a, &self.b, None, self.h);
            self.cache.insert(key.clone(), u);
        }
        self.cache[&key].clone()
    }

    fn mark(&mut self) {
        match self.edits.last_mut() {
            Some(last) if self.t - *last < MARK_GAP => *last = self.t,
            _ => self.edits.push(self.t),
        }
    }

    fn mark_change(&mut self) {
        self.changed_at = self.t.max(self.changed_at);
        self.mark();
    }

    /// Back to t = 0, at rest, no shot.
    pub fn reset(&mut self) -> Result<()> {
        self.t = 0.0;
        self.dropped = 0.0;
        self.clock = StepClock::default();
        self.changed_at = 0.0;
        self.edits.clear();
        self.shot = None;
        self.rec = None;
        self.build()?;
        self.s = vec![0.0; self.a.rows];
        self.knot = 0.0;
        self.k = 0;
        self.peaks = Peaks::none(self.m(), self.n());
        self.record = SampleBuffer::new(self.columns(), RECORD);
        Ok(())
    }

    /// A shot on the table now.
    pub fn fire(&mut self, shot: Shot) -> Result<()> {
        let rec = shot.record(self.fastest, &mut self.records)?;
        self.shot = Some(shot);
        self.rec = Some(rec);
        self.choose_step();
        self.k = 0;
        self.peaks = Peaks::none(self.m(), self.n());
        self.mark_change();
        Ok(())
    }

    fn restart_row(&mut self, which: &[bool]) {
        let p = &mut self.peaks;
        for (i, w) in which.iter().enumerate() {
            if *w {
                p.primary[i] = 0.0;
                p.residual[i] = 0.0;
                p.when[i] = 0.0;
                p.reached[i] = false;
            }
        }
    }

    /// Another frequency or damping in the row; another number of oscillators: a new row.
    pub fn set_row(&mut self, freqs: &[f64], zeta: Option<f64>) -> Result<()> {
        let zeta = zeta.unwrap_or(self.zeta);
        if freqs == self.freqs.as_slice() && zeta == self.zeta {
            return Ok(());
        }
        let (n, m) = (self.n(), self.m());
        let same = freqs.len() == m;
        let (q, qd) = (2 + 2 * n, 2 + 2 * n + m);
        let kept = same.then(|| (self.s[q..qd].to_vec(), self.s[qd..].to_vec()));
        let changed: Vec<bool> = if same {
            freqs
                .iter()
                .zip(&self.freqs)
                .map(|(a, b)| a != b || zeta != self.zeta)
                .collect()
        } else {
            vec![true; freqs.len()]
        };
        let old = self.s[..2 + 2 * n].to_vec();
        self.freqs = freqs.to_vec();
        self.zeta = zeta;
        self.build()?;
        self.s = vec![0.0; self.a.rows];
        self.s[..old.len()].copy_from_slice(&old);
        let (q, qd) = (2 + 2 * n, 2 + 2 * n + self.m());
        if let Some((kq, kqd)) = kept {
            self.s[q..qd].copy_from_slice(&kq);
            self.s[qd..].copy_from_slice(&kqd);
            self.restart_row(&changed);
        } else {
            self.peaks = Peaks::none(self.m(), self.n());
            self.record = SampleBuffer::new(self.columns(), RECORD);
        }
        self.mark();
        Ok(())
    }

    /// The row on floor k (None: the table), at rest there.
    pub fn set_mount(&mut self, k: Option<usize>) -> Result<()> {
        let k = self.floor_of(k);
        if k == self.mount {
            return Ok(());
        }
        self.mount = k;
        let old = self.s[..2 + 2 * self.n()].to_vec();
        self.build()?;
        self.s = vec![0.0; self.a.rows];
        self.s[..old.len()].copy_from_slice(&old);
        self.restart_row(&vec![true; self.m()]);
        self.mark();
        Ok(())
    }

    /// The building changed as it runs: a heavier floor keeps its momentum; another number of floors starts it at
    /// rest on the table.
    pub fn set_building(&mut self, system: &ChainSystem) -> Result<()> {
        let system = system.linear();
        if system.same_as(&self.building) {
            return Ok(());
        }
        let (n, m) = (self.n(), self.m());
        let (z, v, q) = (2, 2 + n, 2 + 2 * n);
        let table = [self.s[0], self.s[1]];
        let row_state = self.s[q..].to_vec();
        let floors = (system.n() == n).then(|| {
            let absolute: Vec<f64> = self.s[v..v + n].iter().map(|x| x + table[1]).collect();
            let speeds = change_masses(self.building.masses(), system.masses(), &absolute).rates;
            (
                self.s[z..z + n].to_vec(),
                speeds.iter().map(|x| x - table[1]).collect::<Vec<f64>>(),
            )
        });
        self.building = system;
        self.mount = self.floor_of(self.mount);
        self.build()?;
        let n = self.n();
        self.s = vec![0.0; self.a.rows];
        self.s[0] = table[0];
        self.s[1] = table[1];
        let (z, v, q) = (2, 2 + n, 2 + 2 * n);
        if let Some((pos, vel)) = &floors {
            self.s[z..z + n].copy_from_slice(pos);
            self.s[v..v + n].copy_from_slice(vel);
        }
        self.s[q..q + m].copy_from_slice(&row_state[..m]);
        self.s[q + m..].copy_from_slice(&row_state[m..]);
        self.peaks.floor = vec![0.0; n];
        self.peaks.drift = vec![0.0; n];
        self.peaks.shear = vec![0.0; n];
        self.peaks.base_shear = 0.0;
        if floors.is_none() {
            self.record = SampleBuffer::new(self.columns(), RECORD);
        }
        self.mark_change();
        Ok(())
    }

    pub fn step_size(&self) -> f64 {
        self.h
    }

    /// The table's acceleration at step `k` since the shot (m/s²): the record's, linear between its samples.
    fn input(&self, k: usize) -> f64 {
        let Some(rec) = &self.rec else { return 0.0 };
        let a = &rec.a;
        let (i, frac) = (k / self.per, (k % self.per) as f64 / self.per as f64);
        let at = |j: usize| if j < a.len() { a[j] } else { 0.0 };
        at(i) * (1.0 - frac) + at(i + 1) * frac
    }

    /// The shot's record's end, s after it (inf with none): primary before, residual after.
    pub fn end(&self) -> f64 {
        match &self.rec {
            None => f64::INFINITY,
            Some(rec) => rec.end.unwrap_or_else(|| rec.duration()),
        }
    }

    fn acceleration_of(&self, s: &[f64]) -> Vec<f64> {
        let (n, m) = (self.n(), self.m());
        let (q, qd) = (2 + 2 * n, 2 + 2 * n + m);
        self.freqs
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let w = TWO_PI * f;
                -(2.0 * self.zeta * w) * s[qd + i] - (w * w) * s[q + i]
            })
            .collect()
    }

    /// Run on by `duration` (s), in at most `most` steps (past them the rest is dropped, `dropped` s): the steps
    /// taken.
    pub fn advance(&mut self, duration: f64, most: usize) -> usize {
        let steps = self.clock.steps(duration, self.h, most.min(MAX_STEPS));
        self.dropped = self.clock.dropped;
        if steps == 0 {
            return 0;
        }
        let (phi, g0, g1) = self.update();
        let (n, ns) = (self.n(), self.s.len());
        let end = self.end();
        let mut ts = Vec::with_capacity(steps);
        let mut ys = Vec::with_capacity(steps * self.columns());
        let mut prev = self.knot;
        for step in 1..=steps {
            let u = self.input(self.k + step);
            let next: Vec<f64> = (0..ns)
                .map(|i| (0..ns).map(|j| phi.at(i, j) * self.s[j]).sum::<f64>() + g0[i] * prev + g1[i] * u)
                .collect();
            self.s = next;
            prev = u;
            let t = self.t + self.h * step as f64;
            let y = self.acceleration_of(&self.s);
            ts.push(t);
            ys.push(u);
            ys.push(self.s[0]);
            ys.extend_from_slice(&self.s[2..2 + n]);
            ys.extend_from_slice(&y);
            if self.rec.is_some() {
                let since = self.h * (self.k + step) as f64;
                self.count(since, end, &y);
            }
        }
        self.record.extend(&ts, &ys);
        self.knot = prev;
        self.k += steps;
        self.t = *ts.last().unwrap();
        if self.rec.is_some() {
            self.reach();
        }
        steps
    }

    /// One step's peaks (the Python's over a block: the same running maxima).
    fn count(&mut self, since: f64, end: f64, y: &[f64]) {
        let n = self.n();
        let (z, v) = (2, 2 + n);
        let maximax = self.peaks.maximax();
        let p = &mut self.peaks;
        for (i, yi) in y.iter().enumerate() {
            let size = yi.abs();
            if size > maximax[i] {
                p.when[i] = since;
            }
            if since <= end {
                p.primary[i] = p.primary[i].max(size);
            } else {
                p.residual[i] = p.residual[i].max(size);
            }
        }
        let k = self.building.stiffness();
        let mut below = 0.0;
        for i in 0..n {
            let zi = self.s[z + i];
            let drift = (zi - below).abs();
            below = zi;
            p.floor[i] = p.floor[i].max(zi.abs());
            p.drift[i] = p.drift[i].max(drift);
            p.shear[i] = p.shear[i].max(drift * k[i]);
        }
        let base = k[0] * self.s[z] + self.building.damping()[0] * self.s[v];
        p.base_shear = p.base_shear.max(base.abs());
    }

    /// Mark each peak no later swing can pass: past the record, ω √(1 + 4ζ²) √(2E) under it.
    fn reach(&mut self) {
        if self.h * self.k as f64 <= self.end() {
            return;
        }
        let (n, m) = (self.n(), self.m());
        let (q, qd) = (2 + 2 * n, 2 + 2 * n + m);
        let still = self.mount.is_none() || self.floor_still();
        let maximax = self.peaks.maximax();
        for (i, f) in self.freqs.iter().enumerate() {
            let w = TWO_PI * f;
            let bound = w
                * (1.0 + 4.0 * self.zeta * self.zeta).sqrt()
                * (self.s[qd + i].powi(2) + (w * self.s[q + i]).powi(2)).sqrt();
            if bound <= maximax[i] && still {
                self.peaks.reached[i] = true;
            }
        }
    }

    fn floor_still(&self) -> bool {
        let n = self.n();
        let (z, v) = (2, 2 + n);
        let scale = self.peaks.floor.iter().fold(0.0f64, |a, b| a.max(*b)).max(1e-12);
        let w = TWO_PI * fastest_mode(&self.building).unwrap_or(1.0);
        let zmax = self.s[z..z + n].iter().fold(0.0f64, |a, b| a.max(b.abs()));
        let vmax = self.s[v..v + n].iter().fold(0.0f64, |a, b| a.max(b.abs()));
        zmax < STILL * scale && vmax < STILL * w * scale
    }

    /// The record's first sample after the last change (not at it).
    pub fn since_change(&self) -> usize {
        self.record.t.partition_point(|t| *t <= self.changed_at)
    }

    /// The table's displacement now (m).
    pub fn table(&self) -> f64 {
        self.s[0]
    }

    /// Each floor's displacement relative to the table now (m).
    pub fn floors(&self) -> Vec<f64> {
        self.s[2..2 + self.n()].to_vec()
    }

    /// Each oscillator's displacement relative to its mount now (m).
    pub fn swings(&self) -> Vec<f64> {
        let q = 2 + 2 * self.n();
        self.s[q..q + self.m()].to_vec()
    }

    /// Each oscillator's absolute acceleration now (m/s²).
    pub fn accelerations(&self) -> Vec<f64> {
        self.acceleration_of(&self.s)
    }
}

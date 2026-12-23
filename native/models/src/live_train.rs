//! The drive train live (`view_models/live_train.py`): run up, held at a speed, twisted by hand and changed as it
//! runs.
//!
//! The run steps `torsional_run::TrainSimulator`. `start` switches the motor on from rest (the clock, the books and
//! the tracker start again); `set_train` changes a disk, a shaft, a mesh or the excitation as it runs (false for a
//! new shape: the page starts it again); `set_speed` heads the drive for a new speed; `set_motor` changes the motor's
//! torques or the load (false for another kind of motor); `hand` holds a disk with a torque (0 lets go); `advance`
//! steps on, a row every `RECORD_DT` into `record` and every step into `tracker`.
//!
//! The record's columns (`columns(n)`): the motor's speed and the drive's synchronous speed; the motor's angle less
//! its whole turns; each disk's twist (its angle referred to the motor's shaft less the motor's); each disk's speed;
//! each link's torque at the row's time and its highest and lowest over the row's `RECORD_DT`; the motor's, the
//! load's and the hand's torque, the held disk, the pulses' on each disk; and the books.
//!
//! `OrderTracker` builds the interference diagram from the run: each link's torque fitted with a mean and a sinusoid
//! at each source's order of the motor's angle by least squares, its sums kept in blocks of `BLOCK` s, a point a
//! block (the motor's speed and each order's swing in each link, over at least `PERIODS` of the order and `WINDOW`
//! s). A change starts its window again.

use std::collections::VecDeque;

use faer::c64;
use vib_kernels::linalg::{Mat, solve};

use crate::live_run::{EnergyRow, EnergyView, balance};
use crate::live_signals::SampleBuffer;
use crate::torsional::{DriveTrain, TWO_PI, fan, sources};
use crate::torsional_run::{TrainSamples, TrainSimulator};
use crate::torsional_startup::{Motor, MotorKind};

pub const RECORD_DT: f64 = 1e-3; // s a row
pub const BLOCK: f64 = 0.05; // s: the tracker's block
pub const WINDOW: f64 = 0.25; // s: an order's swing is measured over at least this
pub const PERIODS: f64 = 4.0; // and over at least this many of its periods
pub const MOST_BLOCKS: usize = 40; // 2 s: the longest window
pub const STEADY: f64 = 0.01; // a window whose speed stays within this share of its mean is a dwell
pub const BOOKS: [&str; 7] = [
    "stored",
    "motor_work",
    "load_work",
    "pulse_work",
    "hand_work",
    "lost",
    "changes",
];
const MARK_GAP: f64 = 0.25; // s: changes closer than this share one mark (`live_run.MARK_GAP`)

/// The default motor: a 4-pole drive on 50 Hz, 1600 N·m at most (`DRIVE`).
pub fn drive() -> Motor {
    Motor {
        kind: MotorKind::Drive,
        breakdown: 1600.0,
        ..Motor::default()
    }
}

/// The record's columns for a train of n disks (see the module).
pub fn columns(n: usize) -> Vec<String> {
    let links = n - 1;
    let mut out: Vec<String> = ["rpm", "sync_rpm", "angle"].iter().map(|s| s.to_string()).collect();
    out.extend((0..n).map(|i| format!("twist{i}")));
    out.extend((0..n).map(|i| format!("speed{i}")));
    out.extend((0..links).map(|i| format!("link{i}")));
    out.extend((0..links).map(|i| format!("high{i}")));
    out.extend((0..links).map(|i| format!("low{i}")));
    out.extend(["motor", "load", "hand", "hand_disc"].iter().map(|s| s.to_string()));
    out.extend((0..n).map(|i| format!("pulse{i}")));
    out.extend(BOOKS.iter().map(|s| s.to_string()));
    out
}

/// A block's measure: the motor's speed (rpm) and each source's swing in each link (N·m, NaN where its window is too
/// short yet), and whether the speed held over the window.
#[derive(Clone, Debug, PartialEq)]
pub struct OrderPoint {
    pub t: f64,
    pub rpm: f64,
    pub swing: Vec<Vec<f64>>, // [source][link]
    pub steady: bool,
}

/// Each link's swing: T ≈ m + A cos x + B sin x by least squares over n samples, from the sums ΣT (a link each),
/// Σe^{−ix}, Σe^{−2ix} and ΣT e^{−ix} (a link each); √(A² + B²).
fn fit(n: f64, total: &[f64], s0: c64, s2: c64, s1: &[c64]) -> Vec<f64> {
    let (c, s) = (s0.re, -s0.im); // Σcos, Σsin
    let (cc, ss, cs) = (0.5 * (n + s2.re), 0.5 * (n - s2.re), -0.5 * s2.im);
    let links = total.len();
    let normal = Mat::from_rows(3, 3, vec![n, c, s, c, cc, cs, s, cs, ss]);
    let mut rhs = Mat::zeros(3, links);
    for j in 0..links {
        rhs.set(0, j, total[j]);
        rhs.set(1, j, s1[j].re);
        rhs.set(2, j, -s1[j].im);
    }
    let x = solve(normal, rhs);
    (0..links).map(|j| x.at(1, j).hypot(x.at(2, j))).collect()
}

/// A block's sums: steps, Σ speed, its lowest and highest, ΣT, Σe^{−ix}, Σe^{−2ix}, ΣT e^{−ix}.
#[derive(Clone, Debug)]
struct Block {
    n: usize,
    speed: f64,
    lo: f64,
    hi: f64,
    sum: Vec<f64>,
    s0: Vec<c64>,
    s2: Vec<c64>,
    s1: Vec<Vec<c64>>, // [source][link]
}

impl Block {
    fn open(k: usize, links: usize) -> Self {
        Block {
            n: 0,
            speed: 0.0,
            lo: f64::INFINITY,
            hi: f64::NEG_INFINITY,
            sum: vec![0.0; links],
            s0: vec![c64::new(0.0, 0.0); k],
            s2: vec![c64::new(0.0, 0.0); k],
            s1: vec![vec![c64::new(0.0, 0.0); links]; k],
        }
    }
}

/// Each order's swing in each link, measured from the run (see the module).
#[derive(Clone, Debug)]
pub struct OrderTracker {
    pub train: DriveTrain,
    pub h: f64,
    pub orders: Vec<f64>,
    pub points: Vec<OrderPoint>,
    per_block: usize,
    blocks: VecDeque<Block>,
    open: Block,
}

impl OrderTracker {
    pub fn new(train: DriveTrain, h: f64) -> Self {
        let mut t = OrderTracker {
            train: train.clone(),
            h,
            orders: vec![],
            points: vec![],
            per_block: 1,
            blocks: VecDeque::new(),
            open: Block::open(0, 0),
        };
        t.reset(train, h);
        t
    }

    /// Another train (or other orders): the points go too.
    pub fn reset(&mut self, train: DriveTrain, h: f64) {
        self.orders = sources(&train).iter().map(|s| s.order).collect();
        self.train = train;
        self.h = h;
        self.points.clear();
        self.restart(None);
    }

    /// A change: the window starts again (the points stay); `h` the step, if it changed.
    pub fn restart(&mut self, h: Option<f64>) {
        if let Some(h) = h {
            self.h = h;
        }
        self.per_block = ((BLOCK / self.h).round() as usize).max(1);
        self.blocks.clear();
        self.open = Block::open(self.orders.len(), self.train.n() - 1);
    }

    /// Every step of an advance, into the blocks; a point for each block finished.
    pub fn add(&mut self, s: &TrainSamples) {
        let mut i = 0;
        while i < s.t.len() {
            let j = s.t.len().min(i + self.per_block - self.open.n);
            self.take(s, i, j);
            i = j;
            if self.open.n == self.per_block {
                self.close(s.t[j - 1]);
            }
        }
    }

    fn take(&mut self, s: &TrainSamples, i: usize, j: usize) {
        if j <= i {
            return;
        }
        let b = &mut self.open;
        b.n += j - i;
        b.speed += (i..j).map(|q| s.speeds[q][0]).sum::<f64>();
        for row in &s.speeds[i..j] {
            b.lo = b.lo.min(row[0]);
            b.hi = b.hi.max(row[0]);
        }
        let links = b.sum.len();
        for (l, total) in b.sum.iter_mut().enumerate() {
            *total += (i..j).map(|q| s.links[q][l]).sum::<f64>();
        }
        for (a, &order) in self.orders.iter().enumerate() {
            let phase: Vec<c64> = (i..j).map(|q| c64::cis(-order * s.angles[q][0])).collect();
            b.s0[a] += phase.iter().copied().sum::<c64>();
            b.s2[a] += phase.iter().map(|p| p * p).sum::<c64>();
            for l in 0..links {
                b.s1[a][l] += phase.iter().zip(i..j).map(|(p, q)| p * s.links[q][l]).sum::<c64>();
            }
        }
    }

    fn close(&mut self, t: f64) {
        let block = std::mem::replace(&mut self.open, Block::open(self.orders.len(), self.train.n() - 1));
        if self.blocks.len() == MOST_BLOCKS {
            self.blocks.pop_front();
        }
        self.blocks.push_back(block);
        let point = self.measure(t);
        self.points.push(point);
    }

    fn measure(&self, t: f64) -> OrderPoint {
        let blocks: Vec<&Block> = self.blocks.iter().collect();
        let recent = &blocks[blocks.len().saturating_sub(((WINDOW / BLOCK).round() as usize).max(1))..];
        let n: usize = recent.iter().map(|b| b.n).sum();
        let rpm = recent.iter().map(|b| b.speed).sum::<f64>() / n as f64 * 60.0 / TWO_PI;
        let links = self.train.n() - 1;
        let mut swing = vec![vec![f64::NAN; links]; self.orders.len()];
        let mut steady = true;
        for (a, &order) in self.orders.iter().enumerate() {
            let hz = order * rpm / 60.0;
            if hz.is_nan() || hz <= 0.0 {
                continue; // standing or turning back: no swing at an order of it
            }
            let k = (WINDOW.max(PERIODS / hz) / BLOCK - 1e-9).ceil();
            if k > blocks.len() as f64 {
                continue;
            }
            let use_ = &blocks[blocks.len() - k as usize..];
            let total: Vec<f64> = (0..links).map(|l| use_.iter().map(|b| b.sum[l]).sum()).collect();
            let s1: Vec<c64> = (0..links).map(|l| use_.iter().map(|b| b.s1[a][l]).sum()).collect();
            swing[a] = fit(
                use_.iter().map(|b| b.n).sum::<usize>() as f64,
                &total,
                use_.iter().map(|b| b.s0[a]).sum(),
                use_.iter().map(|b| b.s2[a]).sum(),
                &s1,
            );
            let lo = use_.iter().map(|b| b.lo).fold(f64::INFINITY, f64::min);
            let hi = use_.iter().map(|b| b.hi).fold(f64::NEG_INFINITY, f64::max);
            let mid = 0.5 * (lo + hi);
            steady = steady && mid > 0.0 && (hi - lo) <= STEADY * mid;
        }
        OrderPoint { t, rpm, swing, steady }
    }

    pub fn clear(&mut self) {
        self.points.clear();
    }
}

/// The train, live (see the module).
#[derive(Clone)]
pub struct LiveTrain {
    pub capacity: usize,
    pub edits: Vec<f64>,
    pub changed_at: f64,
    pub sim: TrainSimulator,
    pub names: Vec<String>,
    pub record: SampleBuffer,
    pub tracker: OrderTracker,
    bin: f64,
}

impl Default for LiveTrain {
    fn default() -> Self {
        LiveTrain::new(fan(), drive(), 300.0, Some(1480.0), 60_000)
    }
}

impl LiveTrain {
    pub fn new(train: DriveTrain, motor: Motor, load: f64, rpm: Option<f64>, capacity: usize) -> Self {
        let sim = TrainSimulator::new(train.clone(), motor, load, rpm).expect("a train to run");
        let h = sim.h;
        let mut live = LiveTrain {
            capacity,
            edits: vec![],
            changed_at: 0.0,
            sim,
            names: vec![],
            record: SampleBuffer::new(1, capacity),
            tracker: OrderTracker::new(train, h),
            bin: -1.0,
        };
        let (train, motor) = (live.sim.train.clone(), live.sim.motor.clone());
        live.start(train, motor, load, rpm);
        live
    }

    // ------------------------------------------------------------- the state
    pub fn t(&self) -> f64 {
        self.sim.t
    }

    pub fn train(&self) -> &DriveTrain {
        &self.sim.train
    }

    pub fn motor(&self) -> &Motor {
        &self.sim.motor
    }

    /// s of the time last asked for that the step budget left out.
    pub fn dropped(&self) -> f64 {
        self.sim.dropped()
    }

    pub fn held(&self) -> bool {
        self.sim.held()
    }

    /// A column's index by name.
    pub fn col(&self, name: &str) -> usize {
        self.names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("no column {name}"))
    }

    /// The latest row.
    pub fn last(&self) -> &[f64] {
        self.record.row(self.record.len() - 1)
    }

    /// A column of the latest row.
    pub fn value(&self, name: &str) -> f64 {
        self.last()[self.col(name)]
    }

    /// The first sample after `t0` (not at it).
    pub fn after(&self, t0: f64) -> usize {
        self.record.t.partition_point(|t| *t <= t0)
    }

    /// The first sample after the last change.
    pub fn since_change(&self) -> usize {
        self.after(self.changed_at)
    }

    fn mark(&mut self) {
        let t = self.t();
        match self.edits.last_mut() {
            Some(last) if t - *last < MARK_GAP => *last = t,
            _ => self.edits.push(t),
        }
    }

    fn mark_change(&mut self) {
        self.changed_at = self.t().max(self.changed_at);
        self.mark();
    }

    // ------------------------------------------------------------- what the reader does
    /// From rest (see the module).
    pub fn start(&mut self, train: DriveTrain, motor: Motor, load: f64, rpm: Option<f64>) {
        self.sim = TrainSimulator::new(train.clone(), motor, load, rpm).expect("a train to run");
        self.names = columns(train.n());
        self.record = SampleBuffer::new(self.names.len(), self.capacity);
        self.changed_at = 0.0;
        self.edits.clear();
        self.tracker = OrderTracker::new(train, self.sim.h);
        self.bin = -1.0;
        self.keep_now();
    }

    /// A live change (see the module): true if it carries on.
    pub fn set_train(&mut self, train: DriveTrain) -> bool {
        if &train == self.train() {
            return true;
        }
        if !self.sim.set_train(train.clone()) {
            return false;
        }
        let orders: Vec<f64> = sources(&train).iter().map(|s| s.order).collect();
        if orders == self.tracker.orders {
            self.tracker.train = train;
            self.tracker.restart(Some(self.sim.h));
        } else {
            // other orders: the points so far were of those
            self.tracker.reset(train, self.sim.h);
        }
        self.mark_change();
        self.keep_now();
        true
    }

    /// The drive's new speed (rpm): a new stretch.
    pub fn set_speed(&mut self, rpm: f64) {
        let set = self.sim.set_rpm();
        if self.motor().kind != MotorKind::Drive || (rpm - set).abs() <= 1e-9 * rpm.abs().max(set.abs()) {
            return;
        }
        self.sim.set_speed(rpm);
        self.tracker.restart(Some(self.sim.h));
        self.mark_change();
    }

    /// The motor's torques or the load changed as it runs; false if it's another kind of motor.
    pub fn set_motor(&mut self, motor: Motor, load: f64) -> bool {
        if motor.kind != self.motor().kind || motor.pole_pairs != self.motor().pole_pairs {
            return false;
        }
        if (&motor, load) != (self.motor(), self.sim.load) {
            self.sim.set_motor(motor, load).expect("the same kind of motor");
            self.tracker.restart(None);
            self.mark_change();
        }
        true
    }

    /// The reader's torque on a disk while held (N·m, + with the turning); 0 lets go.
    pub fn hand(&mut self, disc: usize, torque: f64) {
        if (torque != 0.0) != self.held() || (torque != 0.0 && disc != self.sim.hand_disc) {
            self.tracker.restart(None);
            self.mark_change();
        }
        self.sim.hand(disc, torque).expect("a disk on the train");
    }

    // ------------------------------------------------------------- stepping
    /// Step on by about `duration` s: the number of rows recorded.
    pub fn advance(&mut self, duration: f64) -> usize {
        if duration <= 0.0 {
            return 0;
        }
        let s = self.sim.advance(duration);
        if s.t.is_empty() {
            return 0;
        }
        self.tracker.add(&s);
        let (rows, ts) = self.rows(&s);
        self.record.extend(&ts, &rows);
        ts.len()
    }

    /// A row every RECORD_DT (the bin's last step), each link's highest and lowest over its bin.
    fn rows(&mut self, s: &TrainSamples) -> (Vec<f64>, Vec<f64>) {
        let bins: Vec<f64> = s.t.iter().map(|t| (t / RECORD_DT).floor()).collect();
        let m = bins.len();
        let last: Vec<usize> = (0..m).filter(|&i| i == m - 1 || bins[i + 1] > bins[i]).collect();
        let links = self.train().n() - 1;
        let mut high = Vec::with_capacity(last.len());
        let mut low = Vec::with_capacity(last.len());
        let mut first = 0;
        for &l in &last {
            let mut hi = s.links[first].clone();
            let mut lo = s.links[first].clone();
            for row in &s.links[first + 1..=l] {
                for q in 0..links {
                    hi[q] = hi[q].max(row[q]);
                    lo[q] = lo[q].min(row[q]);
                }
            }
            high.push(hi);
            low.push(lo);
            first = l + 1;
        }
        if bins[0] == self.bin && !self.record.is_empty() {
            // the bin the last advance left open: fold it in
            let prev = self.last().to_vec();
            let (hi0, lo0) = (self.col("high0"), self.col("low0"));
            for q in 0..links {
                high[0][q] = high[0][q].max(prev[hi0 + q]);
                low[0][q] = low[0][q].min(prev[lo0 + q]);
            }
            let k = self.record.len() - 1;
            self.record.t.truncate(k);
            self.record.y.truncate(k * self.record.columns);
        }
        self.bin = bins[m - 1];
        let ts = last.iter().map(|&k| s.t[k]).collect();
        (self.table(s, &last, &high, &low), ts)
    }

    fn table(&self, s: &TrainSamples, k: &[usize], high: &[Vec<f64>], low: &[Vec<f64>]) -> Vec<f64> {
        let sim = &self.sim;
        let speeds = sim.train.speeds();
        let n = sim.n();
        let sync = sim.sync_rpm();
        let mut out = Vec::with_capacity(k.len() * self.names.len());
        for (r, &i) in k.iter().enumerate() {
            let angles = &s.angles[i];
            out.push(s.speeds[i][0] * 60.0 / TWO_PI);
            out.push(sync);
            out.push(angles[0].rem_euclid(TWO_PI));
            out.extend((0..n).map(|d| angles[d] / speeds[d] - angles[0]));
            out.extend(&s.speeds[i]);
            out.extend(&s.links[i]);
            out.extend(&high[r]);
            out.extend(&low[r]);
            out.extend([s.motor[i], s.load[i], sim.hand_torque, sim.hand_disc as f64]);
            let state: Vec<f64> = angles.iter().chain(&s.speeds[i]).copied().collect();
            out.extend(sim.pulse_torques(&state));
            out.extend([
                s.stored[i],
                s.motor_work[i],
                s.load_work[i],
                s.pulse_work[i],
                s.hand_work[i],
                s.lost[i],
                s.changes[i],
            ]);
        }
        out
    }

    /// A row now (a start, a change), replacing one at the same instant.
    fn keep_now(&mut self) {
        let s = self.sim.now();
        let row = self.table(&s, &[0], &s.links, &s.links);
        let t = self.sim.t;
        if self.record.t.last().is_some_and(|last| *last >= t) {
            let k = self.record.len() - 1;
            let c = self.record.columns;
            self.record.y[k * c..(k + 1) * c].copy_from_slice(&row);
        } else {
            self.record.extend(&[t], &row);
        }
        self.bin = (t / RECORD_DT).floor();
    }

    // ------------------------------------------------------------- the books
    /// The books over the record: the stored energy against the motor's, the pulses', the hand's and the changes'
    /// work, less what the load and the dampers took.
    pub fn energy_view(&self) -> Option<EnergyView> {
        if self.record.is_empty() {
            return None;
        }
        let total = |name: &str| -> Vec<f64> {
            let col = self.record.column(self.col(name), 0);
            col.iter().map(|v| v - col[0]).collect()
        };
        let stored = self.record.column(self.col("stored"), 0);
        let start = stored[0];
        let (motor, pulse, hand) = (total("motor_work"), total("pulse_work"), total("hand_work"));
        let (load, lost, changes) = (total("load_work"), total("lost"), total("changes"));
        let put_in: Vec<f64> = (0..stored.len())
            .map(|i| start + motor[i] + pulse[i] + hand[i])
            .collect();
        let taken_out: Vec<f64> = (0..stored.len()).map(|i| load[i] + lost[i]).collect();
        let end = |v: &[f64]| v[v.len() - 1];
        let rows = vec![
            EnergyRow::new("Stored at the start", start, "muted"),
            EnergyRow::new("Put in by the motor", end(&motor), "energy.added"),
            EnergyRow::new("Put in by the pulsing torques", end(&pulse), "force"),
            EnergyRow::new("Put in by your hand", end(&hand), "muted"),
            EnergyRow::new("Changing the train", end(&changes), "energy.potential"),
            EnergyRow::new("Taken out by the load", -end(&load), "energy.dissipated"),
            EnergyRow::new("Taken out by the dampers", -end(&lost), "energy.friction"),
            EnergyRow::new("Stored now", end(&stored), "energy.stored"),
        ];
        let story = "what it had at the start, plus the motor's, the pulsing torques', your hand's and the changes' \
                     work, less what the load and the dampers took";
        Some(balance(
            self.record.t.clone(),
            stored,
            put_in,
            taken_out,
            changes,
            rows,
            story,
        ))
    }
}

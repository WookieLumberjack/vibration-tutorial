//! The Quarter-car page's live run (`view_models/live_car.py`): a car driven over a road laid as it goes, stepped
//! exactly, its body's acceleration, its suspension's travel and its tire's load counted, their PSDs built as it runs.
//!
//! The road is `quarter_car::LaidRoad`'s, `AHEAD` knots of it laid ahead of the front wheel; a half car's rear wheel
//! reads it a wheelbase later. The car is the quarter car (q = [x_body, x_wheel]) or the half car (q = [x_G, θ, x_f,
//! x_r]), stepped by the exact FOH update (`expm_foh`, a column a wheel's road) with a step the time the car takes to
//! cover `DS`, so the road is linear over each step. Since the last change: each channel's running RMS (`CHANNELS`),
//! their PSDs by Welch (`oma::WelchSums`, half-overlapping Hann blocks of about `BLOCK_SECONDS`) and the share of the
//! time the front tire would leave the road; `prediction` is the exact PSD |H|² times `road_psd`.
//!
//! What the reader does: `set_car` / `set_half` (m, k, c as it drives: a heavier mass keeps its momentum, a spring's
//! change keeps the stretch, each jump booked in `jumps`), `set_body` (the quarter car switched for the half, set down
//! at rest on its springs where it is), `set_speed`, `set_grade`, `bump`, `reset` (the same road, by its seed). Each but
//! the bump restarts the counts.
//!
//! Working on it: `tests/quarter_car.rs` checks it against the Python's golden fixture (`live_car`).

use std::collections::{HashMap, VecDeque};

use vib_kernels::linalg::{Mat, expm_foh, solve};

use crate::Result;
use crate::chain::change_masses;
use crate::cms_response::second_order;
use crate::live_signals::SampleBuffer;
use crate::oma::WelchSums;
use crate::quarter_car::{Car, DS, HalfCar, LaidRoad, road_psd};
use crate::stepping::StepClock;

pub const G: f64 = 9.80665;
pub const MAX_STEPS: usize = 200_000; // in one `advance`
pub const BLOCK_SECONDS: f64 = 8.0; // a Welch block, about
pub const AHEAD: usize = 80; // knots of road laid ahead of the front wheel (4 m)
pub const CHANNELS: [&str; 3] = ["Body acceleration", "Suspension travel", "Dynamic tire load"];
pub const UNITS: [&str; 3] = ["m/s²", "m", "N"];
/// The record's columns: the road under each wheel, the three channels front then rear (the body's acceleration at
/// G both times), the pitch, then q (the quarter car's rear and pitch columns 0).
pub const COLUMNS: [&str; 12] = [
    "z_f", "z_r", "body", "travel_f", "travel_r", "tyre_f", "tyre_r", "pitch", "x_G", "theta", "x_f", "x_r",
];
const RECORD: usize = 200_000; // the record's rows (`SampleBuffer`'s capacity)
const MARK_GAP: f64 = 0.25; // s: changes closer than this share one mark (`live_run.MARK_GAP`)

/// A live change at t: the energy it changed (J) and what changed it (`Jump`).
#[derive(Clone, Debug, PartialEq)]
pub struct Jump {
    pub t: f64,
    pub energy: f64,
    pub cause: String,
}

/// Each channel's PSD by Welch since the last change (`Spectra`).
#[derive(Clone, Debug, PartialEq)]
pub struct Spectra {
    pub f: Vec<f64>,
    pub psd: Vec<[f64; 3]>, // (lines, channels), one-sided
    pub blocks: usize,
}

type Foh = (Mat, Mat, Mat); // Φ, G0, G1

pub struct LiveCar {
    pub car: Car,
    pub half: Option<HalfCar>,
    pub speed: f64,
    pub grade: String,
    pub seed: u64,
    pub clock: StepClock,
    cache: HashMap<(Vec<u64>, u64), Foh>,
    pub t: f64,
    pub distance: f64,
    pub dropped: f64,
    pub changed_at: f64,
    pub edits: Vec<f64>,
    pub jumps: Vec<Jump>,
    pub road: LaidRoad,
    ahead: VecDeque<f64>,  // the road laid ahead of the front wheel, nearest first
    behind: VecDeque<f64>, // knots from the rear wheel to the front
    knot: (f64, f64),      // the road under the wheels now
    pub a: Mat,
    pub b: Mat,
    pub h: f64,
    rows: Vec<Vec<f64>>, // body, travel_f, travel_r, tyre_f, tyre_r, pitch, on [state, input]
    pub z: Vec<f64>,
    pub record: SampleBuffer,
    sums: [f64; 3],
    steps: usize,
    lifted: usize,
    welch: WelchSums,
    buffer: Vec<Vec<f64>>,
}

impl LiveCar {
    pub fn new(car: Car, speed: f64, grade: &str, half: Option<HalfCar>, seed: u64) -> Result<Self> {
        let mut run = Self {
            car,
            half,
            speed,
            grade: grade.into(),
            seed,
            clock: StepClock::default(),
            cache: HashMap::new(),
            t: 0.0,
            distance: 0.0,
            dropped: 0.0,
            changed_at: 0.0,
            edits: vec![],
            jumps: vec![],
            road: LaidRoad::new(grade, seed)?,
            ahead: VecDeque::new(),
            behind: VecDeque::new(),
            knot: (0.0, 0.0),
            a: Mat::zeros(1, 1),
            b: Mat::zeros(1, 1),
            h: DS / speed,
            rows: vec![],
            z: vec![],
            record: SampleBuffer::new(COLUMNS.len(), 1),
            sums: [0.0; 3],
            steps: 0,
            lifted: 0,
            welch: WelchSums::new(2, 3, 0.5),
            buffer: vec![],
        };
        run.reset()?;
        Ok(run)
    }

    // ------------------------------------------------------------- the model

    pub fn n(&self) -> usize {
        if self.half.is_some() { 4 } else { 2 }
    }

    /// Knots between the front wheel and the rear (0 for the quarter car).
    pub fn delay(&self) -> usize {
        self.half.map_or(0, |h| (h.wheelbase() / DS).round_ties_even() as usize)
    }

    /// Each tire's static load (N); the quarter car's rear is its front's.
    pub fn weights(&self) -> (f64, f64) {
        match self.half {
            Some(h) => h.weights(),
            None => (self.car.weight(), self.car.weight()),
        }
    }

    fn matrices(&self) -> (Mat, Mat, Mat, Vec<Vec<f64>>) {
        match self.half {
            Some(h) => {
                let (m, c, k, [f, r]) = h.matrices();
                (m, c, k, vec![f, r])
            }
            None => {
                let (m, c, k) = self.car.matrices();
                (m, c, k, vec![vec![0.0, self.car.tyre]])
            }
        }
    }

    /// A, B (a column a wheel's road), and the outputs' rows on [state, input].
    fn build(&mut self) {
        let (m, c, k, e) = self.matrices();
        let cols: Vec<&[f64]> = e.iter().map(Vec::as_slice).collect();
        let (a, b) = second_order(&m, &c, &k, &cols);
        self.h = DS / self.speed;
        let (n, w) = (self.n(), e.len());
        let size = 2 * n + w;
        let mut rows = vec![vec![0.0; size]; 6];
        let acc = |i: usize| -> Vec<f64> {
            a.row(n + i)
                .iter()
                .copied()
                .chain(b.row(n + i).iter().copied())
                .collect()
        };
        match self.half {
            None => {
                rows[0] = acc(0);
                rows[1][0] = 1.0;
                rows[1][1] = -1.0;
                rows[2] = rows[1].clone();
                rows[3][1] = -self.car.tyre;
                rows[3][2 * n] = self.car.tyre;
                rows[4] = rows[3].clone();
            }
            Some(h) => {
                let (fa, rb, kt) = (h.front, h.rear, h.tyre);
                rows[0] = acc(0);
                rows[1][..4].copy_from_slice(&[1.0, fa, -1.0, 0.0]);
                rows[2][..4].copy_from_slice(&[1.0, -rb, 0.0, -1.0]);
                rows[3][2] = -kt;
                rows[3][2 * n] = kt;
                rows[4][3] = -kt;
                rows[4][2 * n + 1] = kt;
                rows[5] = acc(1);
            }
        }
        self.a = a;
        self.b = b;
        self.rows = rows;
    }

    fn update(&mut self) -> Foh {
        let key = (
            self.a.data.iter().map(|x| x.to_bits()).collect::<Vec<u64>>(),
            self.h.to_bits(),
        );
        if let Some(f) = self.cache.get(&key) {
            return f.clone();
        }
        if self.cache.len() > 8 {
            self.cache.clear();
        }
        let (phi, g1, g2) = expm_foh(&self.a, &self.b, self.h);
        let f = (phi, g1.combine(1.0, &g2, -1.0), g2);
        self.cache.insert(key, f.clone());
        f
    }

    // ------------------------------------------------------------- the run's life

    /// Back to the start of the road (the same road, by its seed), at rest on it.
    pub fn reset(&mut self) -> Result<()> {
        self.t = 0.0;
        self.distance = 0.0;
        self.dropped = 0.0;
        self.changed_at = 0.0;
        self.edits.clear();
        self.jumps.clear();
        self.road = LaidRoad::new(&self.grade, self.seed)?;
        self.ahead = self.road.take(AHEAD).into();
        self.build();
        self.z = vec![0.0; 2 * self.n()];
        self.behind = vec![0.0; self.delay() + 1].into();
        self.knot = (0.0, 0.0);
        self.record = SampleBuffer::new(COLUMNS.len(), RECORD);
        self.clock.reset();
        self.restart();
        Ok(())
    }

    /// What's counted, from now (a change).
    fn restart(&mut self) {
        self.changed_at = self.t;
        self.sums = [0.0; 3];
        self.steps = 0;
        self.lifted = 0;
        let block = 2f64.powf((BLOCK_SECONDS * self.speed / DS).log2().round_ties_even()) as usize;
        self.welch = WelchSums::new(block, 3, 0.5);
        self.buffer.clear();
    }

    fn mark(&mut self) {
        match self.edits.last_mut() {
            Some(last) if self.t - *last < MARK_GAP => *last = self.t,
            _ => self.edits.push(self.t),
        }
    }

    fn change(&mut self) {
        self.mark();
        self.restart();
    }

    // ------------------------------------------------------------- what the reader changes

    /// The car's matrices went from `before` to now: the masses' rule on the rates, the energy booked.
    fn changed(&mut self, before: (Mat, Mat, Mat, Vec<Vec<f64>>), cause: &str) {
        let n = self.n();
        let (x, v) = (self.z[..n].to_vec(), self.z[n..].to_vec());
        let (m_old, _, k_old, _) = before;
        let (m_new, _, k_new, _) = self.matrices();
        let diag = |m: &Mat| (0..n).map(|i| m.at(i, i)).collect::<Vec<f64>>();
        let moved = change_masses(&diag(&m_old), &diag(&m_new), &v);
        self.z = x.iter().copied().chain(moved.rates.iter().copied()).collect();
        let mut stretch = 0.0;
        for i in 0..n {
            for j in 0..n {
                stretch += x[i] * (k_new.at(i, j) - k_old.at(i, j)) * x[j];
            }
        }
        let energy = 0.5 * stretch - moved.carried_off - moved.capture_loss;
        if energy != 0.0 {
            self.jumps.push(Jump {
                t: self.t,
                energy,
                cause: cause.into(),
            });
        }
        self.build();
        self.change();
    }

    /// The quarter car's m, k, c changed as it drives; kept for later if the half car's on.
    pub fn set_car(&mut self, car: Car) {
        if self.half.is_some() || car == self.car {
            self.car = car;
            return;
        }
        let before = self.matrices();
        self.car = car;
        self.changed(before, "the car");
    }

    /// The half car's m, k, c, its axles' places changed as it drives; a new wheelbase sets it down afresh.
    pub fn set_half(&mut self, half: HalfCar) -> Result<()> {
        let Some(now) = self.half else {
            return Ok(());
        };
        if half == now {
            return Ok(());
        }
        if half.wheelbase() != now.wheelbase() {
            return self.set_body(Some(half));
        }
        let before = self.matrices();
        self.half = Some(half);
        self.changed(before, "the car");
        Ok(())
    }

    /// The quarter car switched for the half car (None: back), set down on the road where it is: at rest on its
    /// springs, its wheels and body lifted by the road under them.
    pub fn set_body(&mut self, half: Option<HalfCar>) -> Result<()> {
        self.half = half;
        self.build();
        let n = self.n();
        let front = self.knot.0;
        let keep = self.delay() + 1;
        let back: Vec<f64> = self.behind.iter().copied().collect();
        let padded: Vec<f64> = std::iter::repeat_n(front, keep.saturating_sub(back.len()))
            .chain(back)
            .collect();
        self.behind = padded[padded.len() - keep..].iter().copied().collect();
        let rear = if half.is_some() { self.behind[0] } else { front };
        self.knot = (front, rear);
        let rest = self.rest(front, rear);
        self.z = rest.into_iter().chain(std::iter::repeat_n(0.0, n)).collect();
        self.change();
        Ok(())
    }

    /// q at rest on the springs over road heights front and rear: K q = E u.
    fn rest(&self, front: f64, rear: f64) -> Vec<f64> {
        let (_, _, k, e) = self.matrices();
        let n = self.n();
        let u = if self.half.is_none() {
            vec![front]
        } else {
            vec![front, rear]
        };
        let rhs: Vec<f64> = (0..n)
            .map(|i| e.iter().zip(&u).map(|(col, u)| col[i] * u).sum())
            .collect();
        solve(k, Mat::from_rows(n, 1, rhs)).data
    }

    /// Another speed: another step (the road goes on); the counts restart.
    pub fn set_speed(&mut self, speed: f64) {
        if speed == self.speed {
            return;
        }
        self.speed = speed;
        self.build();
        self.change();
    }

    /// Another class of road from here on; the counts restart.
    pub fn set_grade(&mut self, grade: &str) -> Result<()> {
        if grade == self.grade {
            return Ok(());
        }
        self.road.set_grade(grade)?;
        self.grade = grade.into();
        self.change();
        Ok(())
    }

    /// A bump laid on the road `AHEAD` knots on, where the road ahead drawn ends: the car meets it soon.
    pub fn bump(&mut self, height: f64, length: f64) {
        self.road.lay_bump(height, length, 0);
        self.mark();
    }

    // ------------------------------------------------------------- stepping

    pub fn step_size(&self) -> f64 {
        self.h
    }

    /// Drive on by `duration` (s), in at most `most` steps (past them the rest is dropped, `dropped` s): the steps
    /// taken.
    pub fn advance(&mut self, duration: f64, most: usize) -> usize {
        let steps = self.clock.steps(duration, self.h, most.min(MAX_STEPS));
        self.dropped = self.clock.dropped;
        if steps == 0 {
            return 0;
        }
        let laid = self.road.take(steps);
        self.ahead.extend(laid);
        let front: Vec<f64> = std::iter::once(self.knot.0)
            .chain((0..steps).map(|_| self.ahead.pop_front().expect("laid ahead")))
            .collect();
        let u: Vec<Vec<f64>> = if self.half.is_some() {
            let behind: Vec<f64> = self.behind.iter().copied().chain(front[1..].iter().copied()).collect();
            let keep = self.delay() + 1;
            self.behind = behind[behind.len() - keep..].iter().copied().collect();
            front.iter().zip(&behind[..=steps]).map(|(f, r)| vec![*f, *r]).collect()
        } else {
            front.iter().map(|f| vec![*f]).collect()
        };
        let (phi, g0, g1) = self.update();
        let (ns, w) = (self.z.len(), u[0].len());
        let mut ts = Vec::with_capacity(steps);
        let mut ys = Vec::with_capacity(steps * COLUMNS.len());
        let mut channels = Vec::with_capacity(steps);
        let weight = self.weights().0;
        for k in 1..=steps {
            let next: Vec<f64> = (0..ns)
                .map(|i| {
                    (0..ns).map(|j| phi.at(i, j) * self.z[j]).sum::<f64>()
                        + (0..w)
                            .map(|e| g0.at(i, e) * u[k - 1][e] + g1.at(i, e) * u[k][e])
                            .sum::<f64>()
                })
                .collect();
            self.z = next;
            let zu: Vec<f64> = self.z.iter().chain(&u[k]).copied().collect();
            let out: Vec<f64> = self
                .rows
                .iter()
                .map(|r| r.iter().zip(&zu).map(|(a, b)| a * b).sum())
                .collect();
            let mut q = [0.0; 4];
            if self.half.is_none() {
                q[0] = self.z[0];
                q[2] = self.z[1];
            } else {
                q.copy_from_slice(&self.z[..4]);
            }
            ts.push(self.t + self.h * k as f64);
            ys.push(u[k][0]);
            ys.push(u[k][w - 1]);
            ys.extend_from_slice(&out);
            ys.extend_from_slice(&q);
            let ch = [out[0], out[1], out[3]];
            for (s, c) in self.sums.iter_mut().zip(ch) {
                *s += c * c;
            }
            if out[3] < -weight {
                self.lifted += 1;
            }
            channels.push(ch.to_vec());
        }
        self.steps += steps;
        self.buffer.extend(channels);
        self.welch.add(&self.buffer);
        let drop = self.welch.next_start;
        if drop > 0 {
            self.buffer.drain(..drop);
            self.welch.next_start = 0;
        }
        self.record.extend(&ts, &ys);
        self.knot = (u[steps][0], u[steps][w - 1]);
        self.t = *ts.last().expect("a step");
        self.distance += steps as f64 * DS;
        steps
    }

    // ------------------------------------------------------------- what's drawn

    /// The road's height under the front wheel and the rear now (m).
    pub fn under(&self) -> (f64, f64) {
        self.knot
    }

    /// The road laid ahead of the front wheel (m), a knot every `DS`, nearest first.
    pub fn ahead(&self) -> Vec<f64> {
        self.ahead.iter().copied().collect()
    }

    pub fn fs(&self) -> f64 {
        1.0 / self.h
    }

    /// Each channel's RMS since the last change (`CHANNELS`); zeros before a step.
    pub fn rms(&self) -> [f64; 3] {
        if self.steps == 0 {
            return [0.0; 3];
        }
        self.sums.map(|s| (s / self.steps as f64).sqrt())
    }

    /// The share of the time since the last change the front tire's dynamic load was below minus its static load.
    pub fn lift(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.lifted as f64 / self.steps as f64
        }
    }

    /// Welch blocks averaged since the last change.
    pub fn blocks(&self) -> usize {
        self.welch.count
    }

    /// A Welch block's length (s).
    pub fn block_seconds(&self) -> f64 {
        self.welch.block as f64 * self.h
    }

    /// Seconds counted since the last change.
    pub fn counted(&self) -> f64 {
        self.steps as f64 * self.h
    }

    /// Each channel's PSD by Welch since the last change; None before a whole block.
    pub fn spectra(&self) -> Option<Spectra> {
        let s = self.welch.spectra(self.fs())?;
        let psd = s.g.iter().map(|g| [g[0].re, g[4].re, g[8].re]).collect();
        Some(Spectra {
            f: s.freqs,
            psd,
            blocks: s.blocks,
        })
    }

    /// |H|² of each channel per unit road height under the front wheel at f ([channel][line]): (iω − A) x = B solved
    /// as a real system of twice the size; the half car's rear input the wheelbase's delay behind, e^{−iωL/v}.
    pub fn transfer_squared(&self, f: &[f64]) -> [Vec<f64>; 3] {
        let ns = self.a.rows;
        let wn = self.b.cols;
        let picks = [0, 1, 3];
        let mut out = [vec![], vec![], vec![]];
        for f in f {
            let w = std::f64::consts::TAU * f;
            // [[−A, −ωI], [ωI, −A]] [xr; xi] = [B; 0], a column an input
            let mut big = Mat::zeros(2 * ns, 2 * ns);
            for i in 0..ns {
                for j in 0..ns {
                    big.set(i, j, -self.a.at(i, j));
                    big.set(ns + i, ns + j, -self.a.at(i, j));
                }
                big.set(i, ns + i, -w);
                big.set(ns + i, i, w);
            }
            let mut rhs = Mat::zeros(2 * ns, wn);
            for i in 0..ns {
                for e in 0..wn {
                    rhs.set(i, e, self.b.at(i, e));
                }
            }
            let x = solve(big, rhs);
            // each input's channel response, re and im: C x + D
            let column = |e: usize, c: usize| -> (f64, f64) {
                let r = &self.rows[c];
                let re: f64 = (0..ns).map(|i| r[i] * x.at(i, e)).sum::<f64>() + r[ns + e];
                let im: f64 = (0..ns).map(|i| r[i] * x.at(ns + i, e)).sum();
                (re, im)
            };
            for (slot, c) in picks.iter().enumerate() {
                let (mut re, mut im) = column(0, *c);
                if let Some(h) = self.half {
                    let (r2, i2) = column(1, *c);
                    let phase = -w * h.wheelbase() / self.speed;
                    let (cs, sn) = (phase.cos(), phase.sin());
                    re += r2 * cs - i2 * sn;
                    im += r2 * sn + i2 * cs;
                }
                out[slot].push(re * re + im * im);
            }
        }
        out
    }

    /// Each channel's exact PSD ([channel][line]): |H|² times the road's PSD as it's laid.
    pub fn prediction(&self, f: &[f64]) -> Result<[Vec<f64>; 3]> {
        let road = road_psd(&self.grade, self.speed, f)?;
        let h = self.transfer_squared(f);
        Ok(h.map(|h| h.iter().zip(&road).map(|(h, r)| h * r).collect()))
    }
}

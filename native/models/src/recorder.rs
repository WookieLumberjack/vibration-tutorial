//! The build-the-plot recorder: the reader builds a frequency response from a live run. `view_models/recorder.py`,
//! which this mirrors (its docstring has the rules).
//!
//! Dwell at one frequency until the swing is steady and a point lands: the response's amplitude and phase over the
//! drive's (`measure`, two estimates over the last `PERIODS` periods each, steady when they agree within
//! `TOLERANCE`). A `Sweep` steps the drive through `sweep_frequencies`, dwelling at each until its point lands. The
//! `Recorder` keeps the points, each with the key of the system it was measured on, so a point from before a
//! change stays, drawn faded.

use faer::c64;

use crate::oscillator::geomspace;
use crate::signals::phasor;

pub const PERIODS: f64 = 3.0; // whole periods in each estimate
pub const TOLERANCE: f64 = 0.005; // the two estimates' relative difference that counts as steady
pub const SAME_FREQ: f64 = 1e-6; // relative: a frequency already measured

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measurement {
    pub freq_hz: f64,
    pub response: c64, // the output over the input (X/F: a receptance)
    pub steady: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point<K> {
    pub freq_hz: f64,
    pub response: c64,
    pub key: K, // the system it was measured on
}

/// The response over the input at `freq_hz` from the last `PERIODS` periods after `since`, steady or not, or None
/// with too little run since then, or no input. `t` sorted.
pub fn measure(t: &[f64], out: &[f64], inp: &[f64], freq_hz: f64, since: f64) -> Option<Measurement> {
    if freq_hz <= 0.0 || t.len() < 8 {
        return None;
    }
    let end = t[t.len() - 1];
    let span = PERIODS / freq_hz;
    if end - 2.0 * span < since.max(t[0]) {
        return None;
    }
    let mut estimates = [c64::new(0.0, 0.0); 2];
    for (e, start) in estimates.iter_mut().zip([end - span, end - 2.0 * span]) {
        let i0 = t.partition_point(|v| *v < start);
        let i1 = t.partition_point(|v| *v < start + span);
        if (i1 - i0) < (8.0 * PERIODS) as usize {
            return None;
        }
        let f = phasor(&t[i0..i1], &inp[i0..i1], freq_hz).0;
        if f.norm() == 0.0 {
            return None;
        }
        *e = phasor(&t[i0..i1], &out[i0..i1], freq_hz).0 / f;
    }
    let [now, before] = estimates;
    Some(Measurement {
        freq_hz,
        response: now,
        steady: (now - before).norm() <= TOLERANCE * now.norm(),
    })
}

/// About `points` frequencies from `lo` to `hi` × `natural_hz`, log-spaced; with 9 or more, five of them packed
/// round the resonance, within its half-power band (at least ±5 %), where they fall in the range.
pub fn sweep_frequencies(natural_hz: f64, damping_ratio: f64, points: usize, lo: f64, hi: f64) -> Vec<f64> {
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    if points < 9 {
        return geomspace(lo * natural_hz, hi * natural_hz, points.max(2));
    }
    let wide = geomspace(lo * natural_hz, hi * natural_hz, points - 4);
    let band = damping_ratio.max(0.05);
    let (first, last) = (wide[0], wide[wide.len() - 1]);
    let mut freqs = wide.clone();
    freqs.extend(
        [-1.0, -0.5, 0.0, 0.5, 1.0]
            .iter()
            .map(|s| natural_hz * (1.0 + band * s))
            .filter(|f| *f > first && *f < last),
    );
    freqs.sort_by(f64::total_cmp);
    let mut keep = vec![freqs[0]];
    for w in freqs.windows(2) {
        if w[1] - w[0] > 0.02 * w[1] {
            keep.push(w[1]);
        }
    }
    keep
}

/// The points measured so far.
#[derive(Clone, Debug)]
pub struct Recorder<K> {
    pub points: Vec<Point<K>>,
}

impl<K> Default for Recorder<K> {
    fn default() -> Self {
        Self { points: Vec::new() }
    }
}

fn same(a: f64, b: f64) -> bool {
    (a - b).abs() <= SAME_FREQ * b
}

impl<K: Clone + PartialEq> Recorder<K> {
    /// Land a steady measurement's point on system `key`, in place of one at its frequency: the point, or None if
    /// it isn't steady.
    pub fn land(&mut self, m: &Measurement, key: &K) -> Option<Point<K>> {
        if !m.steady {
            return None;
        }
        self.points.retain(|p| !(p.key == *key && same(p.freq_hz, m.freq_hz)));
        let point = Point {
            freq_hz: m.freq_hz,
            response: m.response,
            key: key.clone(),
        };
        self.points.push(point.clone());
        Some(point)
    }

    pub fn has(&self, freq_hz: f64, key: &K) -> bool {
        self.points.iter().any(|p| p.key == *key && same(p.freq_hz, freq_hz))
    }

    /// The points on system `key`, by frequency.
    pub fn current(&self, key: &K) -> Vec<Point<K>> {
        self.sorted(|p| p.key == *key)
    }

    /// The points from before a change, by frequency.
    pub fn earlier(&self, key: &K) -> Vec<Point<K>> {
        self.sorted(|p| p.key != *key)
    }

    fn sorted(&self, keep: impl Fn(&Point<K>) -> bool) -> Vec<Point<K>> {
        let mut out: Vec<Point<K>> = self.points.iter().filter(|p| keep(p)).cloned().collect();
        out.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz)); // stable, as Python's sorted
        out
    }

    pub fn clear(&mut self) {
        self.points.clear();
    }
}

/// A stepped sweep: the drive dwells at each frequency until its point lands, then moves on.
#[derive(Clone, Debug, PartialEq)]
pub struct Sweep {
    pub freqs: Vec<f64>,
    pub index: usize,
}

impl Sweep {
    pub fn new(freqs: Vec<f64>) -> Self {
        Self { freqs, index: 0 }
    }

    /// Where the drive should be now, or None once the sweep is done.
    pub fn frequency(&self) -> Option<f64> {
        self.freqs.get(self.index).copied()
    }

    /// This frequency's point landed: the next frequency, or None when done.
    pub fn landed(&mut self) -> Option<f64> {
        self.index += 1;
        self.frequency()
    }

    pub fn done(&self) -> bool {
        self.index >= self.freqs.len()
    }
}

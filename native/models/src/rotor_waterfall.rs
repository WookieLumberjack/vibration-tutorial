//! Full spectra of the rotor's whirl taken block by block as it runs, `core/rotor_waterfall.py`'s `Waterfall`, and
//! `core/rotor_stability.py`'s `whirl_spectrum`: the Fourier transform of x + iy, forward whirl at positive
//! frequencies, backward at negative.
//!
//! Not ported: each block's free whirl frequencies (`natural`), which Rotor stability doesn't draw, and the
//! stations past the disk.

use std::f64::consts::PI;

use faer::c64;

/// Hz, the resampling rate.
const RATE: f64 = 4000.0;
/// Each block starts this share of a block before the last one ends.
const OVERLAP: f64 = 0.5;
/// The oldest blocks are dropped past this.
const MAX_BLOCKS: usize = 400;

/// The discrete Fourier transform in place (NumPy's `fft`, unnormalized): radix 2 a power of two long, directly
/// otherwise (a ring's spectrum, cut short).
pub fn fft(a: &mut [c64]) {
    let n = a.len();
    if !n.is_power_of_two() {
        let x = a.to_vec();
        for (k, out) in a.iter_mut().enumerate() {
            // The twiddle's angle reduced to a turn first: exact as k j grows.
            *out = x
                .iter()
                .enumerate()
                .map(|(j, v)| v * c64::from_polar(1.0, -2.0 * PI * ((k * j) % n) as f64 / n as f64))
                .sum();
        }
        return;
    }
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let step = -2.0 * PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let w = c64::from_polar(1.0, step * k as f64);
                let (u, v) = (a[start + k], a[start + k + len / 2] * w);
                a[start + k] = u + v;
                a[start + k + len / 2] = u - v;
            }
        }
        len <<= 1;
    }
}

/// NumPy's `hanning(n)`.
pub fn hanning(n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![1.0];
    }
    (0..n)
        .map(|k| 0.5 - 0.5 * (2.0 * PI * k as f64 / (n - 1) as f64).cos())
        .collect()
}

/// `fftshift(fftfreq(n, d))`: the frequencies of an n-point transform, most negative first.
pub fn shifted_frequencies(n: usize, d: f64) -> Vec<f64> {
    let half = n.div_ceil(2);
    let f = |k: usize| if k < half { k as f64 } else { k as f64 - n as f64 } / (n as f64 * d);
    (0..n).map(|i| f((i + half) % n)).collect()
}

/// The full spectrum of whirls z = x + iy sampled dt apart (`whirl_spectrum`): (frequency in Hz, amplitude in m),
/// the mean taken out first, a Hann window scaled so a circular whirl of radius R shows R at its frequency.
pub fn whirl_spectrum(z: &[c64], dt: f64) -> (Vec<f64>, Vec<f64>) {
    let n = z.len();
    let w = hanning(n);
    let mean = z.iter().sum::<c64>() / n as f64;
    let sum: f64 = w.iter().sum();
    let mut a: Vec<c64> = z.iter().zip(&w).map(|(v, w)| (v - mean) * *w).collect();
    fft(&mut a);
    let half = n.div_ceil(2);
    let amps = (0..n).map(|i| a[(i + half) % n].norm() / sum).collect();
    (shifted_frequencies(n, dt), amps)
}

/// y at x by straight lines between (xp, fp), held past the ends (`np.interp`).
pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[n - 1] {
        return fp[n - 1];
    }
    let i = xp.partition_point(|v| *v <= x);
    let (x0, x1) = (xp[i - 1], xp[i]);
    if x1 == x0 {
        fp[i]
    } else {
        fp[i - 1] + (fp[i] - fp[i - 1]) * (x - x0) / (x1 - x0)
    }
}

/// The full spectrum over one block of time at the disk (`SpectrumBlock`).
#[derive(Debug, Clone)]
pub struct SpectrumBlock {
    /// s, the block's middle.
    pub t: f64,
    /// rad/s, the mean speed over it.
    pub omega: f64,
    /// rad/s, the speed at its end less that at its start.
    pub rise: f64,
    /// m, kept as f32 as the Python keeps them.
    pub amps: Vec<f32>,
}

/// The disk's full spectra, one per block, overlapping (`Waterfall`).
#[derive(Debug, Clone)]
pub struct Waterfall {
    pub block: f64,
    hop: f64,
    points: usize,
    keep: Vec<bool>,
    /// Hz, the frequencies kept (|f| ≤ f_max).
    pub freqs: Vec<f64>,
    pub blocks: Vec<SpectrumBlock>,
    t: Vec<f64>,
    z: Vec<c64>,
    w: Vec<f64>,
    next: Option<f64>,
}

impl Waterfall {
    pub fn new(block: f64, f_max: f64) -> Self {
        let points = 1usize << ((block * RATE).log2().ceil() as u32).max(6);
        let all = shifted_frequencies(points, block / points as f64);
        let keep: Vec<bool> = all.iter().map(|f| f.abs() <= f_max).collect();
        let freqs = all.iter().zip(&keep).filter(|(_, k)| **k).map(|(f, _)| *f).collect();
        Self {
            block,
            hop: block * (1.0 - OVERLAP),
            points,
            keep,
            freqs,
            blocks: Vec::new(),
            t: Vec::new(),
            z: Vec::new(),
            w: Vec::new(),
            next: None,
        }
    }

    pub fn clear(&mut self) {
        self.blocks.clear();
        (self.t, self.z, self.w) = (Vec::new(), Vec::new(), Vec::new());
        self.next = None;
    }

    /// Add samples (times, whirls x + iy, speeds); the blocks completed.
    pub fn feed(&mut self, t: &[f64], z: &[c64], omega: &[f64]) -> usize {
        if t.is_empty() {
            return 0;
        }
        let mut next = *self.next.get_or_insert(t[0]);
        self.t.extend(t);
        self.z.extend(z);
        self.w.extend(omega);
        let mut done = 0;
        while *self.t.last().expect("fed") >= next + self.block {
            let b = self.transform(next);
            self.blocks.push(b);
            next += self.hop;
            done += 1;
        }
        self.next = Some(next);
        if self.blocks.len() > MAX_BLOCKS {
            self.blocks.drain(..self.blocks.len() - MAX_BLOCKS);
        }
        let keep = self.t.partition_point(|v| *v < next).saturating_sub(1);
        self.t.drain(..keep);
        self.z.drain(..keep);
        self.w.drain(..keep);
        done
    }

    fn transform(&self, start: f64) -> SpectrumBlock {
        let n = self.points;
        let dt = self.block / n as f64;
        let even: Vec<f64> = (0..n).map(|k| start + dt * k as f64).collect();
        let (re, im): (Vec<f64>, Vec<f64>) = self.z.iter().map(|c| (c.re, c.im)).unzip();
        let z: Vec<c64> = even
            .iter()
            .map(|&x| c64::new(interp(x, &self.t, &re), interp(x, &self.t, &im)))
            .collect();
        let (_, amps) = whirl_spectrum(&z, dt);
        let w: Vec<f64> = even.iter().map(|&x| interp(x, &self.t, &self.w)).collect();
        let end = interp(start + self.block, &self.t, &self.w);
        SpectrumBlock {
            t: start + 0.5 * self.block,
            omega: w.iter().sum::<f64>() / n as f64,
            rise: end - w[0],
            amps: amps
                .iter()
                .zip(&self.keep)
                .filter(|(_, k)| **k)
                .map(|(a, _)| *a as f32)
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A circular forward whirl of radius 2 at a bin's frequency shows 2 there and nothing backward.
    #[test]
    fn a_forward_circle_shows_its_radius_at_plus_f() {
        let (n, dt, f) = (256, 1e-3, 125.0);
        let z: Vec<c64> = (0..n)
            .map(|k| c64::from_polar(2.0, 2.0 * PI * f * k as f64 * dt))
            .collect();
        let (hz, a) = whirl_spectrum(&z, dt);
        let at = |x: f64| a[hz.iter().position(|v| (v - x).abs() < 1e-9).unwrap()];
        assert!((at(f) - 2.0).abs() < 0.02, "{}", at(f));
        // NumPy's Hann window is symmetric, not periodic: a little leaks, far below the line
        assert!(at(-f) < 1e-3 * at(f), "{}", at(-f));
    }
}

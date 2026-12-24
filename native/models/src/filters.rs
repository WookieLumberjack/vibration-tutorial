//! What Machinery diagnostics takes from SciPy and NumPy to filter and transform its casing's record: Butterworth
//! sections (`butter_sos`, `scipy.signal.butter(..., output="sos")`), filtering by them forward
//! (`sosfilt`, its state carried) and forward and back (`sosfiltfilt`), a recursive filter with its state
//! (`lfilter`), the analytic signal's envelope (`hilbert`), the discrete Fourier transform of any length (`dft`,
//! Bluestein's on the power-of-two one) and its real inverse (`irfft`), the not-a-knot cubic spline
//! (`CubicSpline`), the kurtosis and NumPy's `interp`.
//!
//! The sections take the poles in conjugate pairs, ordered by their real parts rather than as SciPy's `zpk2sos`
//! orders them: the same filter, so its output agrees to round-off, which is what the golden fixtures check.

use std::f64::consts::PI;

use faer::c64;

use crate::rotor_waterfall::fft;

/// A second-order section [b0, b1, b2, 1, a1, a2].
pub type Section = [f64; 6];

/// The Butterworth filter's digital poles and zeros and its gain (`iirfilter` by the bilinear transform): order
/// `order`, `band` Hz (one edge for a low-pass, two for a band-pass) at sample rate `fs`.
fn butter_zpk(order: usize, band: &[f64], fs: f64) -> (Vec<c64>, Vec<c64>, f64) {
    let n = order as i64;
    // the analog prototype's poles, -e^{iπm/(2N)}, m = -N + 1, …, N - 1 by 2
    let proto: Vec<c64> = (0..order)
        .map(|i| -c64::from_polar(1.0, PI * (-n + 1 + 2 * i as i64) as f64 / (2.0 * order as f64)))
        .collect();
    // prewarped for the bilinear transform at fs = 2 (SciPy's, the band normalized to Nyquist)
    let warp = |f: f64| 4.0 * (PI * (2.0 * f / fs) / 2.0).tan();
    let (zeros, poles, gain) = if band.len() == 1 {
        let wo = warp(band[0]);
        (
            Vec::new(),
            proto.iter().map(|p| p * wo).collect::<Vec<_>>(),
            wo.powi(order as i32),
        )
    } else {
        let (w0, w1) = (warp(band[0]), warp(band[1]));
        let (bw, wo) = (w1 - w0, (w0 * w1).sqrt());
        let lp: Vec<c64> = proto.iter().map(|p| p * (bw / 2.0)).collect();
        let root = |p: &c64| (p * p - wo * wo).sqrt();
        let mut poles: Vec<c64> = lp.iter().map(|p| p + root(p)).collect();
        poles.extend(lp.iter().map(|p| p - root(p)));
        (vec![c64::new(0.0, 0.0); order], poles, bw.powi(order as i32))
    };
    let fs2 = 4.0;
    let z: Vec<c64> = zeros.iter().map(|z| (fs2 + z) / (fs2 - z)).collect();
    let p: Vec<c64> = poles.iter().map(|p| (fs2 + p) / (fs2 - p)).collect();
    let num: c64 = zeros.iter().map(|z| fs2 - z).product();
    let den: c64 = poles.iter().map(|p| fs2 - p).product();
    let mut z = z;
    z.extend(std::iter::repeat_n(c64::new(-1.0, 0.0), poles.len() - zeros.len()));
    (z, p, gain * (num / den).re)
}

/// The Butterworth filter as second-order sections (`butter(order, band, btype, fs=fs, output="sos")`): a
/// low-pass with one edge in `band`, a band-pass with two. Its order (for a band-pass, twice `order`) is even.
pub fn butter_sos(order: usize, band: &[f64], fs: f64) -> Vec<Section> {
    let (_, p, k) = butter_zpk(order, band, fs);
    // poles as conjugate pairs (each with Im ≥ 0); a low-pass's zeros all at -1, a band-pass's half at +1 and
    // half at -1, a section one of each (as `zpk2sos` pairs them)
    let (z1, z2) = if band.len() == 1 { (-1.0, -1.0) } else { (1.0, -1.0) };
    let mut upper: Vec<c64> = p.iter().copied().filter(|p| p.im > 0.0).collect();
    upper.sort_by(|a, b| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im)));
    assert_eq!(2 * upper.len(), p.len(), "an even order: the poles pair as conjugates");
    let mut sections: Vec<Section> = upper
        .iter()
        .map(|q| [1.0, -(z1 + z2), z1 * z2, 1.0, -2.0 * q.re, q.norm_sqr()])
        .collect();
    for c in &mut sections[0][..3] {
        *c *= k;
    }
    sections
}

/// z for w = sn(z, m), w complex (SciPy's `_arc_jac_sn`, by the descending Landen transformation).
fn arc_jac_sn(w: c64, m: f64) -> c64 {
    let complement = |k: c64| ((1.0 - k) * (1.0 + k)).sqrt();
    let k = m.sqrt();
    if k == 1.0 {
        return w.atanh();
    }
    let mut ks = vec![k];
    while *ks.last().expect("one at least") != 0.0 && ks.len() <= 11 {
        let kp = complement(c64::new(*ks.last().expect("one at least"), 0.0)).re;
        ks.push((1.0 - kp) / (1.0 + kp));
    }
    let capk: f64 = ks[1..].iter().map(|k| 1.0 + k).product::<f64>() * PI / 2.0;
    let mut wn = w;
    for pair in ks.windows(2) {
        wn = 2.0 * wn / ((1.0 + pair[1]) * (1.0 + complement(pair[0] * wn)));
    }
    capk * 2.0 / PI * wn.asin()
}

/// m for N K(m)/K'(m) = K(m₁)/K'(m₁), the elliptic filter's degree equation (SciPy's `_ellipdeg`, by nomes).
fn ellipdeg(n: usize, m1: f64) -> f64 {
    use crate::numeric::{ellipk, ellipkm1};
    let q1 = (-PI * ellipkm1(m1) / ellipk(m1)).exp();
    let q = q1.powf(1.0 / n as f64);
    let num: f64 = (0..=7).map(|j| q.powi(j * (j + 1))).sum();
    let den = 1.0 + 2.0 * (1..=8).map(|j| q.powi(j * j)).sum::<f64>();
    16.0 * q * (num / den).powi(4)
}

/// The elliptic (Cauer) low-pass as second-order sections (`ellip(order, rp, rs, edge, fs=fs, output="sos")`): `rp`
/// dB of ripple in the passband up to `edge` Hz, `rs` dB down past it; an even `order`. Its analog prototype is
/// SciPy's `ellipap`, taken to `edge` and to the sample rate `fs` by the bilinear transform; each section a pair of
/// conjugate poles with the zeros nearest them, so the filter is SciPy's to round-off.
pub fn ellip_sos(order: usize, rp: f64, rs: f64, edge: f64, fs: f64) -> Vec<Section> {
    use crate::numeric::{ellipj, ellipk};
    assert!(order >= 2 && order.is_multiple_of(2), "an even order");
    let ln10 = 10f64.ln();
    let eps_sq = (0.1 * rp * ln10).exp_m1();
    let ck1_sq = eps_sq / (0.1 * rs * ln10).exp_m1();
    let m = ellipdeg(order, ck1_sq);
    let capk = ellipk(m);
    let n = order as f64;
    let (mut zeros, mut poles) = (Vec::new(), Vec::new());
    let r = arc_jac_sn(c64::new(0.0, 1.0 / eps_sq.sqrt()), ck1_sq).im;
    let v0 = capk * r / (n * ellipk(ck1_sq));
    let (sv, cv, dv, _) = ellipj(v0, 1.0 - m);
    for j in (1..order).step_by(2) {
        let (s, c, d, _) = ellipj(j as f64 * capk / n, m);
        zeros.push(c64::new(0.0, 1.0 / (m.sqrt() * s)));
        poles.push(-(c64::new(c * d * sv * cv, s * dv)) / (1.0 - (d * sv).powi(2)));
    }
    let conj = |v: &[c64]| v.iter().map(|z| z.conj()).collect::<Vec<_>>();
    let (zs, ps) = (
        [zeros.clone(), conj(&zeros)].concat(),
        [poles.clone(), conj(&poles)].concat(),
    );
    let gain =
        (ps.iter().map(|p| -p).product::<c64>() / zs.iter().map(|z| -z).product::<c64>()).re / (1.0 + eps_sq).sqrt();
    // to the edge, prewarped, then the bilinear transform at fs = 2 (SciPy's, the edge normalized to Nyquist)
    let wo = 4.0 * (PI * (2.0 * edge / fs) / 2.0).tan();
    let fs2 = 4.0;
    let digital = |v: c64| (fs2 + v * wo) / (fs2 - v * wo);
    let k =
        gain * (zs.iter().map(|z| fs2 - z * wo).product::<c64>() / ps.iter().map(|p| fs2 - p * wo).product::<c64>()).re;
    let (zd, pd): (Vec<c64>, Vec<c64>) = (
        zeros.iter().map(|&z| digital(z)).collect(),
        poles.iter().map(|&p| digital(p)).collect(),
    );
    // each upper pole with the upper zero nearest it, the poles farthest from the unit circle first
    let mut order_p: Vec<usize> = (0..pd.len()).collect();
    order_p.sort_by(|&a, &b| (1.0 - pd[b].norm()).total_cmp(&(1.0 - pd[a].norm())));
    let mut free: Vec<c64> = zd.iter().map(|z| if z.im < 0.0 { z.conj() } else { *z }).collect();
    let mut sections: Vec<Section> = order_p
        .iter()
        .map(|&i| {
            let q = if pd[i].im < 0.0 { pd[i].conj() } else { pd[i] };
            let near = (0..free.len())
                .min_by(|&a, &b| (free[a] - q).norm().total_cmp(&(free[b] - q).norm()))
                .expect("a zero a pole");
            let z = free.remove(near);
            [1.0, -2.0 * z.re, z.norm_sqr(), 1.0, -2.0 * q.re, q.norm_sqr()]
        })
        .collect();
    for c in &mut sections[0][..3] {
        *c *= k;
    }
    sections
}

/// The sections run forward over x from the states `zi` (two a section, direct form II transposed, as
/// `sosfilt`): the output, and the states after.
pub fn sosfilt(sos: &[Section], x: &[f64], zi: &[[f64; 2]]) -> (Vec<f64>, Vec<[f64; 2]>) {
    let mut z = zi.to_vec();
    let y = x
        .iter()
        .map(|&v| {
            let mut v = v;
            for (s, z) in sos.iter().zip(z.iter_mut()) {
                let y = s[0] * v + z[0];
                z[0] = s[1] * v - s[4] * y + z[1];
                z[1] = s[2] * v - s[5] * y;
                v = y;
            }
            v
        })
        .collect();
    (y, z)
}

/// The states each section holds in its steady state under a unit step (`sosfilt_zi`).
pub fn sosfilt_zi(sos: &[Section]) -> Vec<[f64; 2]> {
    let mut scale = 1.0;
    sos.iter()
        .map(|s| {
            let (b, a) = ([s[0], s[1], s[2]], [s[4], s[5]]);
            let zi = lfilter_zi(&b, &a);
            let out = [scale * zi[0], scale * zi[1]];
            scale *= (b[0] + b[1] + b[2]) / (1.0 + a[0] + a[1]);
            out
        })
        .collect()
}

/// A second-order filter's steady-state states under a unit step (`lfilter_zi`, a[0] = 1, a = [a1, a2]).
fn lfilter_zi(b: &[f64; 3], a: &[f64; 2]) -> [f64; 2] {
    // (I - companion(a)ᵀ) zi = b[1:] - a[1:] b[0]
    let (r0, r1) = (b[1] - a[0] * b[0], b[2] - a[1] * b[0]);
    let (m00, m01, m10, m11) = (1.0 + a[0], -1.0, a[1], 1.0);
    let det = m00 * m11 - m01 * m10;
    [(r0 * m11 - m01 * r1) / det, (m00 * r1 - m10 * r0) / det]
}

/// The sections run forward and back over x (`sosfiltfilt`, its odd extension 3 × (2 sections + 1) long, each
/// pass started in the steady state of its first sample): no phase shift, the magnitude squared.
pub fn sosfiltfilt(sos: &[Section], x: &[f64]) -> Vec<f64> {
    let zeros_b = sos.iter().filter(|s| s[2] == 0.0).count();
    let zeros_a = sos.iter().filter(|s| s[5] == 0.0).count();
    let edge = 3 * (2 * sos.len() + 1 - zeros_b.min(zeros_a));
    assert!(x.len() > edge, "sosfiltfilt: the record is longer than its padding");
    let n = x.len();
    let mut ext = Vec::with_capacity(n + 2 * edge);
    ext.extend((1..=edge).rev().map(|i| 2.0 * x[0] - x[i]));
    ext.extend_from_slice(x);
    ext.extend((1..=edge).map(|i| 2.0 * x[n - 1] - x[n - 1 - i]));
    let zi = sosfilt_zi(sos);
    let start = |v: f64| zi.iter().map(|z| [z[0] * v, z[1] * v]).collect::<Vec<_>>();
    let (y, _) = sosfilt(sos, &ext, &start(ext[0]));
    let back: Vec<f64> = y.iter().rev().copied().collect();
    let (y, _) = sosfilt(sos, &back, &start(back[0]));
    y.iter().rev().skip(edge).take(n).copied().collect()
}

/// A recursive filter of order two at most over x from the states `zi` (`lfilter(b, a, x, zi=zi)`, a[0] = 1):
/// the output and the states after.
pub fn lfilter(b: &[f64], a: &[f64], x: &[f64], zi: [f64; 2]) -> (Vec<f64>, [f64; 2]) {
    let pad = |c: &[f64]| [0, 1, 2].map(|i| c.get(i).copied().unwrap_or(0.0));
    let (b, a) = (pad(b), pad(a));
    let sos = [[b[0], b[1], b[2], 1.0, a[1], a[2]]];
    let (y, z) = sosfilt(&sos, x, &[zi]);
    (y, z[0])
}

/// The discrete Fourier transform of any length in place (NumPy's `fft`): the power-of-two one directly, any other
/// length by Bluestein's chirp on it.
pub fn dft(a: &mut [c64]) {
    let n = a.len();
    if n.is_power_of_two() || n < 2 {
        fft(a);
        return;
    }
    let m = (2 * n - 1).next_power_of_two();
    // w_k = e^{-iπk²/n}, k² reduced mod 2n: exact as k grows
    let chirp: Vec<c64> = (0..n)
        .map(|k| c64::from_polar(1.0, -PI * ((k * k) % (2 * n)) as f64 / n as f64))
        .collect();
    let mut u = vec![c64::new(0.0, 0.0); m];
    for k in 0..n {
        u[k] = a[k] * chirp[k];
    }
    let mut v = vec![c64::new(0.0, 0.0); m];
    v[0] = chirp[0].conj();
    for k in 1..n {
        v[k] = chirp[k].conj();
        v[m - k] = chirp[k].conj();
    }
    fft(&mut u);
    fft(&mut v);
    for (x, y) in u.iter_mut().zip(&v) {
        *x = (*x * y).conj();
    }
    fft(&mut u); // the inverse, by conjugating on either side
    for k in 0..n {
        a[k] = u[k].conj() / m as f64 * chirp[k];
    }
}

/// The inverse transform (NumPy's `ifft`).
pub fn idft(a: &mut [c64]) {
    let n = a.len() as f64;
    a.iter_mut().for_each(|x| *x = x.conj());
    dft(a);
    a.iter_mut().for_each(|x| *x = x.conj() / n);
}

/// The real inverse of a one-sided spectrum to n samples (NumPy's `irfft(x, n)`).
pub fn irfft(x: &[c64], n: usize) -> Vec<f64> {
    let half = n / 2 + 1;
    let mut a = vec![c64::new(0.0, 0.0); n];
    let m = half.min(x.len());
    a[..m].copy_from_slice(&x[..m]);
    a[0].im = 0.0;
    if n.is_multiple_of(2) && half <= x.len() {
        a[n / 2].im = 0.0;
    }
    for k in 1..n.div_ceil(2) {
        a[n - k] = a[k].conj();
    }
    idft(&mut a);
    a.iter().map(|c| c.re).collect()
}

/// |the analytic signal| of x (`np.abs(scipy.signal.hilbert(x))`): its envelope.
pub fn hilbert_envelope(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut a: Vec<c64> = x.iter().map(|&v| c64::new(v, 0.0)).collect();
    dft(&mut a);
    for (k, v) in a.iter_mut().enumerate() {
        let h = if k == 0 || (n.is_multiple_of(2) && k == n / 2) {
            1.0
        } else if k < n.div_ceil(2) {
            2.0
        } else {
            0.0
        };
        *v *= h;
    }
    idft(&mut a);
    a.iter().map(|c| c.norm()).collect()
}

/// The kurtosis (`scipy.stats.kurtosis(x, fisher=False)`): 3 for Gaussian noise, 1.5 for a sine.
pub fn kurtosis(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let (m2, m4) = x.iter().fold((0.0, 0.0), |(a, b), v| {
        let d = (v - mean) * (v - mean);
        (a + d, b + d * d)
    });
    let (m2, m4) = (m2 / n, m4 / n);
    m4 / (m2 * m2)
}

/// NumPy's `interp` at each of `at` (xp increasing; the ends held past them).
pub fn interp(at: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    at.iter().map(|&x| crate::rotor_waterfall::interp(x, xp, fp)).collect()
}

/// The not-a-knot cubic spline through (x, y) (`scipy.interpolate.CubicSpline`'s default), by its second
/// derivatives at the knots.
pub struct CubicSpline {
    x: Vec<f64>,
    y: Vec<f64>,
    m: Vec<f64>,
}

impl CubicSpline {
    pub fn new(x: &[f64], y: &[f64]) -> Self {
        let n = x.len();
        assert!(n >= 4, "a not-a-knot spline needs four points");
        let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        let d: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / h[i]).collect();
        // the interior rows h_{i-1} M_{i-1} + 2(h_{i-1} + h_i) M_i + h_i M_{i+1} = 6 (d_i - d_{i-1}), i = 1 … n-2,
        // with M_0 and M_{n-1} eliminated by not-a-knot (the third derivative continuous at x_1 and x_{n-2})
        let k = n - 2;
        let (mut lo, mut di, mut up, mut r) = (vec![0.0; k], vec![0.0; k], vec![0.0; k], vec![0.0; k]);
        for j in 0..k {
            let i = j + 1;
            lo[j] = h[i - 1];
            di[j] = 2.0 * (h[i - 1] + h[i]);
            up[j] = h[i];
            r[j] = 6.0 * (d[i] - d[i - 1]);
        }
        // M_0 = ((h0 + h1) M_1 - h0 M_2) / h1
        let (h0, h1) = (h[0], h[1]);
        di[0] += lo[0] * (h0 + h1) / h1;
        up[0] -= lo[0] * h0 / h1;
        // M_{n-1} = ((h_{n-3} + h_{n-2}) M_{n-2} - h_{n-2} M_{n-3}) / h_{n-3}
        let (ha, hb) = (h[n - 3], h[n - 2]);
        di[k - 1] += up[k - 1] * (ha + hb) / ha;
        if k >= 2 {
            lo[k - 1] -= up[k - 1] * hb / ha;
        }
        // Thomas
        for j in 1..k {
            let f = lo[j] / di[j - 1];
            di[j] -= f * up[j - 1];
            r[j] -= f * r[j - 1];
        }
        let mut inner = vec![0.0; k];
        inner[k - 1] = r[k - 1] / di[k - 1];
        for j in (0..k - 1).rev() {
            inner[j] = (r[j] - up[j] * inner[j + 1]) / di[j];
        }
        let mut m = vec![0.0; n];
        m[1..n - 1].copy_from_slice(&inner);
        m[0] = ((h0 + h1) * m[1] - h0 * m[2]) / h1;
        m[n - 1] = ((ha + hb) * m[n - 2] - hb * m[n - 3]) / ha;
        Self {
            x: x.to_vec(),
            y: y.to_vec(),
            m,
        }
    }

    /// The spline's value at t (its end pieces carried on past the ends).
    pub fn at(&self, t: f64) -> f64 {
        let n = self.x.len();
        let i = crate::numeric::searchsorted(&self.x, t).clamp(1, n - 1) - 1;
        let h = self.x[i + 1] - self.x[i];
        let (a, b) = (self.x[i + 1] - t, t - self.x[i]);
        (self.m[i] * a * a * a + self.m[i + 1] * b * b * b) / (6.0 * h)
            + (self.y[i] / h - self.m[i] * h / 6.0) * a
            + (self.y[i + 1] / h - self.m[i + 1] * h / 6.0) * b
    }
}

//! The Single oscillator's response over the s-plane (`js/response-map.js` draws it): |H(s)|k, the size of
//! 1/(ms² + cs + k) times k, in units of ω_n, so only ζ matters. Its two peaks are the poles; along s = iΩ it is
//! the frequency response; a circle of radius √2·ζω_n round the upper pole cuts that axis near the half-power
//! points, which is why the half-power band is twice the pole's distance from the axis, 2ζω_n. Everything the
//! drawing needs is worked out here, by `vib-models`' `Oscillator`.

use faer::c64;
use vib_models::oscillator::{Oscillator, TWO_PI};
use wasm_bindgen::prelude::*;

/// The shading's range, log₁₀ |H|k, and its number of bands (each band a contour level).
pub const LOG_LO: f64 = -1.0;
pub const LOG_HI: f64 = 2.5;

/// The oscillator at damping ratio ζ, scaled so ω_n = 1 and k = 1: |H| is |H|k, s is s/ω_n.
#[wasm_bindgen]
pub struct ResponseMap {
    oscillator: Oscillator,
}

#[wasm_bindgen]
impl ResponseMap {
    /// ζ from 0 up; an unphysical ζ (negative, not a number) is taken as zero.
    #[wasm_bindgen(constructor)]
    pub fn new(zeta: f64) -> ResponseMap {
        let zeta = if zeta.is_finite() { zeta.max(0.0) } else { 0.0 };
        let oscillator = Oscillator::from_modal(1.0, 1.0 / TWO_PI, zeta).expect("a unit oscillator");
        ResponseMap { oscillator }
    }

    pub fn zeta(&self) -> f64 {
        self.oscillator.zeta()
    }

    /// |H|k at s = σ + iω.
    pub fn gain(&self, sigma: f64, w: f64) -> f64 {
        self.oscillator.transfer(c64::new(sigma, w)).norm()
    }

    /// The map's shading: a `columns` × `rows` grid over σ from `s0` to `s1` and ω from `wmax` down to −`wmax`
    /// (row by row, the top first, each cell sampled at its middle), each cell the band its log₁₀ |H|k falls in,
    /// 0 to `bands` − 1, the range `LOG_LO` to `LOG_HI`.
    pub fn levels(&self, s0: f64, s1: f64, wmax: f64, columns: usize, rows: usize, bands: u8) -> Vec<u8> {
        let mut out = Vec::with_capacity(columns * rows);
        let top = f64::from(bands.max(1) - 1);
        for j in 0..rows {
            let w = wmax - (j as f64 + 0.5) / rows as f64 * 2.0 * wmax;
            for i in 0..columns {
                let s = s0 + (i as f64 + 0.5) / columns as f64 * (s1 - s0);
                let v = self.gain(s, w).log10().clamp(LOG_LO, LOG_HI);
                let t = (v - LOG_LO) / (LOG_HI - LOG_LO);
                out.push((t * f64::from(bands)).floor().min(top) as u8);
            }
        }
        out
    }

    /// |H|k along s = iω at `points` frequencies from −`wmax` to `wmax`: the frequency response.
    pub fn slice(&self, wmax: f64, points: usize) -> Vec<f64> {
        let n = points.max(2) - 1;
        (0..=n)
            .map(|j| self.gain(0.0, -wmax + j as f64 / n as f64 * 2.0 * wmax))
            .collect()
    }

    /// The two poles, [σ₁, ω₁, σ₂, ω₂], the upper (or the slower, when both are real) first.
    pub fn poles(&self) -> Vec<f64> {
        self.oscillator.poles().iter().flat_map(|p| [p.re, p.im]).collect()
    }

    /// The half-power frequencies [ω₁, ω₂] (ω/ω_n), exact; empty without a peak to fall from.
    pub fn half_power(&self) -> Vec<f64> {
        let f_n = self.oscillator.natural_hz();
        self.oscillator
            .half_power_hz()
            .map_or(Vec::new(), |(lo, hi)| vec![lo / f_n, hi / f_n])
    }

    /// The circle round the upper pole that cuts s = iω at the half-power points (to first order in ζ): radius
    /// √2 times the pole's distance from the axis, √2·ζ. Zero when there is no half-power band to show.
    pub fn circle_radius(&self) -> f64 {
        if self.half_power().is_empty() {
            0.0
        } else {
            std::f64::consts::SQRT_2 * self.zeta()
        }
    }

    /// The peak |H|k, 1/(2ζ√(1 − ζ²)); zero when there's none (ζ ≥ 1/√2).
    pub fn peak(&self) -> f64 {
        self.oscillator
            .peak_hz()
            .map_or(0.0, |f| self.gain(0.0, f / self.oscillator.natural_hz()))
    }

    /// ζ as the slider shows it.
    pub fn zeta_text(&self) -> String {
        let z = self.zeta();
        if z < 0.1 { format!("{z:.3}") } else { format!("{z:.2}") }
    }

    /// The line under the map: the poles, the peak, and the band against 2ζ.
    pub fn readout(&self) -> String {
        let z = self.zeta();
        let p = self.oscillator.poles();
        let minus = |v: f64| format!("{v:.3}").replace('-', "−");
        let poles = if z < 1.0 {
            format!("Poles at {} ± {:.3}i", minus(p[0].re), p[0].im.abs())
        } else {
            format!("Poles on the real axis, at {} and {}", minus(p[0].re), minus(p[1].re))
        };
        let peak = match self.peak() {
            0.0 => "no peak".to_string(),
            h => format!("peak |H|k = {h:.1}"),
        };
        let band = match self.half_power()[..] {
            [lo, hi] => format!(
                "; half-power band {:.3} ωₙ, against 2ζ = {:.3}: twice the pole's distance from the axis",
                hi - lo,
                2.0 * z
            ),
            _ => String::new(),
        };
        format!("{poles} (× ωₙ); {peak}{band}.")
    }
}

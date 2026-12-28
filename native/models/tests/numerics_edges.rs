//! The hand-written numerics at their edges, against published values (#950 B4): what SciPy's golden fixtures
//! don't reach (an erf tail, a Bessel function at its zeros, K(m) as m → 1, brentq without a bracket), and the
//! filters and Welch's method, which had no tests of their own, against what their theory says exactly.
//!
//! The values are Abramowitz and Stegun's tables (A&S, 1964: 7.1 erf, 9.1 and 9.5 Bessel functions and their
//! zeros, 9.8 I_n, 17.1 K(m)) and DLMF (§7.2, §10.21, §19.12), each checked against SciPy to its last digit.

#![allow(clippy::excessive_precision)] // the tables' digits, as printed

use std::f64::consts::{FRAC_PI_2, PI};

use vib_models::filters::{Section, butter_sos, ellip_sos};
use vib_models::numeric::{bessel_i, bessel_ie, bessel_j, brentq, ellipk, ellipkm1, erf, erfc};
use vib_models::oma::cross_spectra;

fn rel(found: f64, want: f64, rtol: f64, what: &str) {
    assert!(
        (found - want).abs() <= rtol * want.abs(),
        "{what}: {found:e} against {want:e}"
    );
}

#[test]
fn erf_and_its_tail_hold_to_the_tables() {
    // A&S Table 7.1; erfc's tail (A&S 7.1.23, DLMF 7.12.1) where 1 − erf would have no digits left
    for (x, want) in [
        (0.5, 0.5204998778130465),
        (1.0, 0.8427007929497149),
        (2.0, 0.9953222650189527),
    ] {
        rel(erf(x), want, 4e-16, &format!("erf({x})"));
        rel(erf(-x), -want, 4e-16, &format!("erf(-{x}), odd"));
    }
    for (x, want) in [
        (2.5, 4.069520174449590e-4),
        (3.0, 2.209049699858544e-5),
        (5.0, 1.537459794428035e-12),
        (10.0, 2.088487583762545e-45),
    ] {
        rel(erfc(x), want, 1e-14, &format!("erfc({x})"));
    }
    rel(
        erfc(26.0),
        5.663192408856145e-296,
        1e-13,
        "erfc(26), the last normal decades",
    );
    assert_eq!(
        (erf(30.0), erfc(30.0)),
        (1.0, 0.0),
        "erfc(30), 2.6e-393, underflows to zero"
    );
    // across the switch from the series to the continued fraction at 2.5, the slope is erfc's, −(2/√π) e^{−x²}
    let h = 1e-5; // round-off (1 − erf just below 2.5) over 2h about 1e-8 of the slope, truncation h² less
    let slope = (erfc(2.5 + h) - erfc(2.5 - h)) / (2.0 * h);
    rel(
        slope,
        -std::f64::consts::FRAC_2_SQRT_PI * (-6.25f64).exp(),
        1e-7,
        "erfc's slope across 2.5",
    );
    assert!(erf(f64::NAN).is_nan());
}

#[test]
fn bessel_functions_vanish_at_their_tabulated_zeros() {
    // DLMF Table 10.21.1 (A&S Table 9.5)
    for (n, zero) in [
        (0, 2.404825557695773),
        (0, 5.520078110286311),
        (1, 3.831705970207512),
        (1, 7.015586669815619),
        (2, 5.135622301840683),
    ] {
        let at = bessel_j(n, zero);
        assert!(at.abs() < 3e-15, "J{n}({zero}) = {at:e}, at its zero");
    }
    // a step off the first zero, J₀ goes as −J₁(j₀,₁) × the step (J₀′ = −J₁)
    let (j01, slope) = (2.404825557695773, 0.5191474972894669);
    rel(bessel_j(0, j01 + 1e-4), -slope * 1e-4, 1e-4, "J0 past its zero");
    rel(bessel_j(0, j01 - 1e-4), slope * 1e-4, 1e-4, "J0 before its zero");
    rel(bessel_j(1, j01), slope, 1e-15, "J1 at J0's zero");
    // A&S Table 9.1 (and 9.4 for n = 5); J₀(50) past where its series would cancel
    for (n, x, want) in [
        (0, 1.0, 0.7651976865579666),
        (1, 1.0, 0.4400505857449335),
        (0, 10.0, -0.2459357644513483),
        (1, 10.0, 0.04347274616886144),
        (5, 10.0, -0.2340615281867936),
        (0, 50.0, 0.05581232766925181),
    ] {
        rel(bessel_j(n, x), want, 2e-14, &format!("J{n}({x})"));
    }
    // A&S Table 9.8: I_n and e^{−x} I_n
    rel(bessel_i(0, 1.0), 1.266065877752008, 1e-15, "I0(1)");
    rel(bessel_i(1, 1.0), 0.5651591039924851, 1e-15, "I1(1)");
    rel(bessel_i(0, 10.0), 2815.716628466254, 1e-14, "I0(10)");
    rel(bessel_ie(0, 10.0), 0.1278333371634286, 1e-14, "e^-10 I0(10)");
}

#[test]
fn k_of_m_holds_to_the_table_and_its_logarithm_as_m_goes_to_one() {
    // A&S Table 17.1
    assert_eq!(ellipk(0.0), FRAC_PI_2);
    for (m, want) in [
        (0.5, 1.854074677301372),
        (0.9, 2.578092113348173),
        (0.99, 3.695637362989875),
    ] {
        rel(ellipk(m), want, 1e-15, &format!("K({m})"));
    }
    // DLMF 19.12.1: K(1 − p) = ln(4/√p) + (p/4)(ln(4/√p) − 1) + O(p² ln p), which ellipkm1 keeps for a tiny p
    for p in [1e-8f64, 1e-12, 1e-16, 1e-30] {
        let l = (4.0 / p.sqrt()).ln();
        rel(ellipkm1(p), l + p / 4.0 * (l - 1.0), 1e-15, &format!("K(1 - {p:e})"));
    }
    rel(
        ellipk(1.0 - 1e-6),
        ellipkm1(1e-6),
        1e-9,
        "the two ways agree where 1 − m still has digits",
    );
    assert_eq!(ellipk(1.0), f64::INFINITY);
    assert!(ellipk(1.5).is_nan() && ellipkm1(-1.0).is_nan());
}

#[test]
fn brentq_finds_a_bracketed_root_and_says_when_there_is_none() {
    // Newton's own example, x³ − 2x − 5 = 0 (Wallis 1685)
    let root = brentq(|x| x * x * x - 2.0 * x - 5.0, 2.0, 3.0).unwrap();
    assert!((root - 2.0945514815423265).abs() < 4e-12, "{root}");
    assert_eq!(brentq(|x| x * x + 1.0, -1.0, 1.0), None, "no sign change, no root");
    assert_eq!(
        brentq(|x| x * x - 1.0, -2.0, 2.0),
        None,
        "an even number of roots is no bracket"
    );
    assert_eq!(brentq(|x| x - 1.0, 1.0, 3.0), Some(1.0), "a root at an end");
    let flat = brentq(|x: f64| (x - 0.3).powi(3), 0.0, 1.0).unwrap(); // a triple root: slow, still found
    assert!((flat - 0.3).abs() < 1e-4, "{flat}");
    let step = brentq(|x| if x < 0.7 { -1.0 } else { 1.0 }, 0.0, 1.0).unwrap(); // a jump: bisected down to it
    assert!((step - 0.7).abs() < 1e-11, "{step}");
}

/// |H(e^{iω})| of the sections at `f` Hz, sampled at `fs`.
fn gain(sos: &[Section], f: f64, fs: f64) -> f64 {
    let w = 2.0 * PI * f / fs;
    let z1 = faer::c64::from_polar(1.0, -w);
    let z2 = z1 * z1;
    sos.iter()
        .map(|s| ((s[0] + s[1] * z1 + s[2] * z2) / (s[3] + s[4] * z1 + s[5] * z2)).norm())
        .product()
}

#[test]
fn a_butterworth_is_3_db_down_at_its_edges_and_flat_at_its_middle() {
    let fs = 1000.0;
    for order in [2, 4, 6] {
        let sos = butter_sos(order, &[100.0], fs);
        assert_eq!(sos.len(), order / 2);
        rel(gain(&sos, 0.0, fs), 1.0, 1e-13, "low-pass at 0 Hz");
        rel(
            gain(&sos, 100.0, fs),
            0.5f64.sqrt(),
            1e-13,
            "low-pass at its edge, −3.01 dB",
        );
        assert!(gain(&sos, fs / 2.0, fs) < 1e-13, "its zeros at Nyquist");
        let mut last = 2.0; // and it falls monotonically: maximally flat, no ripple
        for k in 0..=50 {
            let g = gain(&sos, k as f64 * 10.0, fs);
            assert!(g <= last + 1e-15, "order {order} rises at {} Hz", k * 10);
            last = g;
        }
        let band = butter_sos(order / 2, &[50.0, 200.0], fs);
        for edge in [50.0, 200.0] {
            rel(gain(&band, edge, fs), 0.5f64.sqrt(), 1e-12, "band-pass at an edge");
        }
        // the middle, where the bilinear transform's warped edges have their geometric mean
        let warp = |f: f64| (PI * f / fs).tan();
        let middle = (warp(50.0) * warp(200.0)).sqrt().atan() * fs / PI;
        rel(gain(&band, middle, fs), 1.0, 1e-12, "band-pass at its middle");
    }
}

#[test]
fn an_elliptic_low_pass_ripples_between_its_bounds_and_meets_its_stopband() {
    let (fs, edge) = (1000.0, 50.0);
    for (order, rp, rs) in [(2, 0.5, 30.0), (4, 1.0, 40.0), (6, 0.1, 60.0)] {
        let sos = ellip_sos(order, rp, rs, edge, fs);
        let floor = 10f64.powf(-rp / 20.0);
        // an even order starts at the passband's floor, rises to 1 between and ends at the floor at its edge
        rel(gain(&sos, 0.0, fs), floor, 1e-10, "at 0 Hz");
        rel(gain(&sos, edge, fs), floor, 1e-10, "at its edge");
        let pass: Vec<f64> = (0..=500).map(|k| gain(&sos, edge * k as f64 / 500.0, fs)).collect();
        let top = pass.iter().cloned().fold(0.0, f64::max);
        assert!(
            pass.iter().all(|&g| g >= floor - 1e-10 && g <= 1.0 + 1e-10),
            "order {order}: inside its ripple"
        );
        assert!(top > 1.0 - 1e-4, "order {order}: the ripple reaches 1 ({top})");
        // the stopband: from where the gain first comes down to its bound, never above it, and reaching it
        // (equiripple), whatever the order's transition
        let stop = 10f64.powf(-rs / 20.0);
        let tail: Vec<f64> = (0..=20_000)
            .map(|k| gain(&sos, edge + (fs / 2.0 - edge) * k as f64 / 20_000.0, fs))
            .collect();
        let start = tail.iter().position(|&g| g <= stop * (1.0 + 1e-9)).expect("a stopband");
        let worst = tail[start..].iter().cloned().fold(0.0, f64::max);
        assert!(
            worst <= stop * (1.0 + 1e-9),
            "order {order}: {worst:e} in its stopband, against {stop:e}"
        );
        assert!(
            worst >= stop * (1.0 - 1e-3),
            "order {order}: its stopband ripple reaches {stop:e} ({worst:e})"
        );
    }
}

/// A deterministic uniform stream on (−1, 1): a 64-bit LCG's top bits.
fn uniform(n: usize, mut s: u64) -> Vec<f64> {
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect()
}

#[test]
fn welch_gives_a_tones_power_and_white_noises_level() {
    let (fs, block) = (512.0, 256);
    let df = fs / block as f64;
    // a tone on a line: its power A²/2, all of it, in the lines around it (Parseval, with the Hann window's own
    // sum of squares in the scaling)
    let (a, f0) = (2.0, 40.0 * df);
    let tone: Vec<Vec<f64>> = (0..block * 20)
        .map(|n| vec![a * (2.0 * PI * f0 * n as f64 / fs).cos()])
        .collect();
    let s = cross_spectra(&tone, fs, block, 0.5);
    let power: f64 = (0..s.freqs.len()).map(|l| s.at(l, 0, 0).re).sum::<f64>() * df;
    rel(power, a * a / 2.0, 1e-12, "the tone's power");
    let peak = (0..s.freqs.len())
        .max_by(|&i, &j| s.at(i, 0, 0).re.total_cmp(&s.at(j, 0, 0).re))
        .unwrap();
    rel(s.freqs[peak], f0, 1e-12, "at its frequency");
    // uniform noise on (−1, 1): variance 1/3, so a one-sided level 2σ²/fs on average across the lines
    let noise: Vec<Vec<f64>> = uniform(block * 400, 7).into_iter().map(|x| vec![x]).collect();
    let s = cross_spectra(&noise, fs, block, 0.5);
    let lines = 1..s.freqs.len() - 1; // not 0 Hz (each block's mean is taken off) or Nyquist
    let mean = lines.clone().map(|l| s.at(l, 0, 0).re).sum::<f64>() / lines.len() as f64;
    rel(mean, 2.0 / 3.0 / fs, 0.02, "white noise's level");
    assert_eq!(s.blocks, 799, "half-overlapping blocks");
}

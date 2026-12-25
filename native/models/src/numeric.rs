//! The few NumPy and SciPy routines the views use, as they compute them: `np.gradient` (second order inside,
//! first at the ends, on uneven spacing), `np.trapezoid`, SciPy's `PchipInterpolator` (`core/sdof.monotone`),
//! `np.searchsorted`'s left side, SciPy's root finders and its bounded scalar minimizer (`fminbound`), and the error
//! function and its complement (`erf`, `erfc`), the complete elliptic integral of the first kind (`ellipk`), NumPy's
//! Gauss–Legendre nodes (`leggauss`), a cubic's roots as `np.roots` gives them (`cubic_roots`) and the gamma function
//! (`gamma`, `math.gamma`), and a symmetric or Hermitian matrix's eigendecomposition (`self_adjoint_eigen`), faer's
//! own with one setting fixed, which every model calls rather than faer's default.

/// dy/dx at each sample, as `np.gradient(y, x)`: central differences weighted for uneven spacing inside, one-sided
/// at the ends. Fewer than two samples: zeros.
pub fn gradient(y: &[f64], x: &[f64]) -> Vec<f64> {
    let n = y.len();
    if n < 2 {
        return vec![0.0; n];
    }
    let mut out = vec![0.0; n];
    out[0] = (y[1] - y[0]) / (x[1] - x[0]);
    out[n - 1] = (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2]);
    for i in 1..n - 1 {
        let (h1, h2) = (x[i] - x[i - 1], x[i + 1] - x[i]);
        let a = -h2 / (h1 * (h1 + h2));
        let b = (h2 - h1) / (h1 * h2);
        let c = h1 / (h2 * (h1 + h2));
        out[i] = a * y[i - 1] + b * y[i] + c * y[i + 1];
    }
    out
}

/// ∫y dx by the trapezoid rule, as `np.trapezoid(y, x)`.
pub fn trapezoid(y: &[f64], x: &[f64]) -> f64 {
    y.windows(2)
        .zip(x.windows(2))
        .map(|(y, x)| (x[1] - x[0]) * (y[0] + y[1]) / 2.0)
        .sum()
}

/// Γ(x) for x > 0, as `math.gamma`: Lanczos' approximation (g = 7, nine terms), within about 1e-15 relative; below
/// ½ by the reflection formula.
pub fn gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return std::f64::consts::PI / ((std::f64::consts::PI * x).sin() * gamma(1.0 - x));
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + G + 0.5;
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    (2.0 * std::f64::consts::PI).sqrt() * t.powf(x + 0.5) * (-t).exp() * a
}

/// The index of the first `t` not less than `v` in sorted `t` (`np.searchsorted`, side "left").
pub fn searchsorted(t: &[f64], v: f64) -> usize {
    t.partition_point(|s| *s < v)
}

/// y through the points (x increasing) at `at`, by SciPy's monotone cubic (PCHIP): it never overshoots a point.
/// Past the ends it extrapolates the end pieces, as SciPy does.
pub fn monotone(x: &[f64], y: &[f64], at: &[f64]) -> Vec<f64> {
    let n = x.len();
    assert!(n >= 2 && y.len() == n, "PCHIP needs two points at least");
    let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let m: Vec<f64> = (0..n - 1).map(|k| (y[k + 1] - y[k]) / h[k]).collect();
    let mut d = vec![0.0; n];
    if n == 2 {
        d = vec![m[0], m[0]];
    } else {
        for k in 1..n - 1 {
            let (m0, m1) = (m[k - 1], m[k]);
            if m0 == 0.0 || m1 == 0.0 || m0.signum() != m1.signum() {
                d[k] = 0.0;
            } else {
                let (w1, w2) = (2.0 * h[k] + h[k - 1], h[k] + 2.0 * h[k - 1]);
                d[k] = (w1 + w2) / (w1 / m0 + w2 / m1);
            }
        }
        d[0] = edge(h[0], h[1], m[0], m[1]);
        d[n - 1] = edge(h[n - 2], h[n - 3], m[n - 2], m[n - 3]);
    }
    at.iter()
        .map(|&v| {
            let k = searchsorted(x, v).clamp(1, n - 1) - 1; // x[k] ≤ v < x[k+1], the end pieces beyond
            let (hk, t) = (h[k], v - x[k]);
            let s = t / hk;
            let (h00, h10) = (2.0 * s.powi(3) - 3.0 * s * s + 1.0, s.powi(3) - 2.0 * s * s + s);
            let (h01, h11) = (-2.0 * s.powi(3) + 3.0 * s * s, s.powi(3) - s * s);
            h00 * y[k] + h10 * hk * d[k] + h01 * y[k + 1] + h11 * hk * d[k + 1]
        })
        .collect()
}

/// An end's slope (SciPy's `PchipInterpolator._edge_case`): the three-point estimate, kept monotone.
fn edge(h0: f64, h1: f64, m0: f64, m1: f64) -> f64 {
    let d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if sign(d) != sign(m0) {
        0.0
    } else if sign(m0) != sign(m1) && d.abs() > 3.0 * m0.abs() {
        3.0 * m0
    } else {
        d
    }
}

/// `np.sign`: −1, 0 or 1.
fn sign(v: f64) -> i8 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

/// A root of `f` between `a` and `b`, where its signs differ (`scipy.optimize.brentq`, ported from its C with
/// its defaults: xtol 2e-12, rtol 4ε, 100 iterations). None if the signs don't differ.
pub fn brentq(f: impl Fn(f64) -> f64, a: f64, b: f64) -> Option<f64> {
    const XTOL: f64 = 2e-12;
    const RTOL: f64 = 4.0 * f64::EPSILON;
    let (mut xpre, mut xcur) = (a, b);
    let (mut xblk, mut fblk, mut spre, mut scur) = (0.0, 0.0, 0.0, 0.0);
    let (mut fpre, mut fcur) = (f(xpre), f(xcur));
    if fpre == 0.0 {
        return Some(xpre);
    }
    if fcur == 0.0 {
        return Some(xcur);
    }
    if fpre.is_sign_negative() == fcur.is_sign_negative() {
        return None;
    }
    for _ in 0..100 {
        if fpre != 0.0 && fcur != 0.0 && fpre.is_sign_negative() != fcur.is_sign_negative() {
            xblk = xpre;
            fblk = fpre;
            spre = xcur - xpre;
            scur = spre;
        }
        if fblk.abs() < fcur.abs() {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }
        let delta = (XTOL + RTOL * xcur.abs()) / 2.0;
        let sbis = (xblk - xcur) / 2.0;
        if fcur == 0.0 || sbis.abs() < delta {
            return Some(xcur);
        }
        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                -fcur * (xcur - xpre) / (fcur - fpre) // interpolate
            } else {
                let dpre = (fpre - fcur) / (xpre - xcur); // extrapolate
                let dblk = (fblk - fcur) / (xblk - xcur);
                -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            };
            if 2.0 * stry.abs() < spre.abs().min(3.0 * sbis.abs() - delta) {
                spre = scur; // good short step
                scur = stry;
            } else {
                spre = sbis; // bisect
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        xcur += if scur.abs() > delta {
            scur
        } else if sbis > 0.0 {
            delta
        } else {
            -delta
        };
        fcur = f(xcur);
    }
    Some(xcur)
}

/// The root of f in [a, b] (f(a) and f(b) of opposite signs) by Brent's method, SciPy's `brentq` line for line:
/// to within xtol + rtol |x|, at most 100 iterations.
pub fn brent(f: impl Fn(f64) -> f64, a: f64, b: f64, xtol: f64, rtol: f64) -> f64 {
    let (mut xpre, mut xcur) = (a, b);
    let (mut fpre, mut fcur) = (f(xpre), f(xcur));
    let (mut xblk, mut fblk, mut spre, mut scur) = (0.0, 0.0, 0.0, 0.0);
    if fpre == 0.0 {
        return xpre;
    }
    if fcur == 0.0 {
        return xcur;
    }
    for _ in 0..100 {
        if fpre != 0.0 && fcur != 0.0 && fpre.signum() != fcur.signum() {
            xblk = xpre;
            fblk = fpre;
            spre = xcur - xpre;
            scur = spre;
        }
        if fblk.abs() < fcur.abs() {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }
        let delta = (xtol + rtol * xcur.abs()) / 2.0;
        let sbis = (xblk - xcur) / 2.0;
        if fcur == 0.0 || sbis.abs() < delta {
            return xcur;
        }
        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            };
            if 2.0 * stry.abs() < spre.abs().min(3.0 * sbis.abs() - delta) {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        if scur.abs() > delta {
            xcur += scur;
        } else {
            xcur += if sbis > 0.0 { delta } else { -delta };
        }
        fcur = f(xcur);
    }
    xcur
}

/// (x, f(x)) at f's least in [a, b], as SciPy's `minimize_scalar(method="bounded")` (`_minimize_scalar_bounded`,
/// line for line: golden sections and parabolas, to xatol 1e-5, at most 500 evaluations).
pub fn fminbound(f: impl Fn(f64) -> f64, a: f64, b: f64) -> (f64, f64) {
    const XATOL: f64 = 1e-5;
    const MAXFUN: usize = 500;
    let sqrt_eps = 2.2e-16f64.sqrt();
    let golden_mean = 0.5 * (3.0 - 5.0f64.sqrt());
    let (mut a, mut b) = (a, b);
    let mut fulc = a + golden_mean * (b - a);
    let (mut nfc, mut xf) = (fulc, fulc);
    let (mut rat, mut e) = (0.0f64, 0.0f64);
    let mut fx = f(xf);
    let mut num = 1;
    let (mut ffulc, mut fnfc) = (fx, fx);
    let mut xm = 0.5 * (a + b);
    let mut tol1 = sqrt_eps * xf.abs() + XATOL / 3.0;
    let mut tol2 = 2.0 * tol1;
    let sign = |v: f64| {
        if v > 0.0 {
            1.0
        } else if v < 0.0 {
            -1.0
        } else {
            0.0
        }
    };
    while (xf - xm).abs() > tol2 - 0.5 * (b - a) {
        let mut golden = true;
        if e.abs() > tol1 {
            golden = false;
            let mut r = (xf - nfc) * (fx - ffulc);
            let mut q = (xf - fulc) * (fx - fnfc);
            let mut p = (xf - fulc) * q - (xf - nfc) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            r = e;
            e = rat;
            if p.abs() < (0.5 * q * r).abs() && p > q * (a - xf) && p < q * (b - xf) {
                rat = p / q;
                let x = xf + rat;
                if (x - a) < tol2 || (b - x) < tol2 {
                    let si = sign(xm - xf) + if xm - xf == 0.0 { 1.0 } else { 0.0 };
                    rat = tol1 * si;
                }
            } else {
                golden = true;
            }
        }
        if golden {
            e = if xf >= xm { a - xf } else { b - xf };
            rat = golden_mean * e;
        }
        let si = sign(rat) + if rat == 0.0 { 1.0 } else { 0.0 };
        let x = xf + si * rat.abs().max(tol1);
        let fu = f(x);
        num += 1;
        if fu <= fx {
            if x >= xf {
                a = xf;
            } else {
                b = xf;
            }
            (fulc, ffulc) = (nfc, fnfc);
            (nfc, fnfc) = (xf, fx);
            (xf, fx) = (x, fu);
        } else {
            if x < xf {
                a = x;
            } else {
                b = x;
            }
            if fu <= fnfc || nfc == xf {
                (fulc, ffulc) = (nfc, fnfc);
                (nfc, fnfc) = (x, fu);
            } else if fu <= ffulc || fulc == xf || fulc == nfc {
                (fulc, ffulc) = (x, fu);
            }
        }
        xm = 0.5 * (a + b);
        tol1 = sqrt_eps * xf.abs() + XATOL / 3.0;
        tol2 = 2.0 * tol1;
        if num >= MAXFUN {
            break;
        }
    }
    (xf, fx)
}

/// Σ_k (±1)^k (x/2)^{2k+n} / (k! (k+n)!), the power series of J_n (`sign` −1) or I_n (+1), summed until a term
/// no longer counts; and the sum of its terms' sizes, I_n(x), which bounds its round-off.
fn bessel_series(n: u32, x: f64, sign: f64) -> (f64, f64) {
    let half = x / 2.0;
    let mut term = (1..=n).fold(1.0, |t, j| t * half / j as f64); // (x/2)^n / n!
    let (mut sum, mut size) = (term, term.abs());
    for k in 1..1000 {
        term *= sign * half * half / (k as f64 * (k + n) as f64);
        sum += term;
        size += term.abs();
        if term.abs() <= 1e-17 * size {
            break;
        }
    }
    (sum, size)
}

/// J_n(x), the Bessel function of the first kind of integer order (`scipy.special.jv` for integer n). Its power
/// series rounds off by about ε I_n(x), the trapezoid rule on (1/2π) ∫₀^{2π} cos(nτ − x sin τ) dτ (exact for a
/// periodic integrand once its points pass 2(x + n)) by about ε: so the series while I_n(x) ≤ 1, where J_n is
/// small (below its first zero, too small for the trapezoid's round-off), the trapezoid past it.
pub fn bessel_j(n: u32, x: f64) -> f64 {
    let (sum, size) = bessel_series(n, x, -1.0);
    if size <= 1.0 {
        return sum;
    }
    let m = (2.0 * (x.abs() + n as f64) + 48.0).ceil() as usize;
    let step = std::f64::consts::TAU / m as f64;
    (0..m)
        .map(|j| {
            let t = j as f64 * step;
            (n as f64 * t - x * t.sin()).cos()
        })
        .sum::<f64>()
        / m as f64
}

/// I_n(x), the modified Bessel function of integer order (`scipy.special.iv`), x ≥ 0: its power series, every term
/// positive.
pub fn bessel_i(n: u32, x: f64) -> f64 {
    bessel_series(n, x, 1.0).0
}

/// e^{−x} I_n(x) (`scipy.special.ive`).
pub fn bessel_ie(n: u32, x: f64) -> f64 {
    bessel_i(n, x) * (-x).exp()
}

/// The error function (`scipy.special.erf`): its positive-term series below |x| = 2.5, 1 − `erfc` past it.
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.abs() >= 2.5 {
        return x.signum() * (1.0 - erfc_tail(x.abs()));
    }
    // erf x = 2/√π e^{−x²} Σ 2ⁿ x^{2n+1} / (1·3·…·(2n+1)): every term positive, no cancellation
    let (mut term, mut sum) = (x, x);
    let mut n = 0.0;
    while term.abs() > 1e-17 * sum.abs() {
        n += 1.0;
        term *= 2.0 * x * x / (2.0 * n + 1.0);
        sum += term;
    }
    std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp() * sum
}

/// The complementary error function, 1 − erf x (`math.erfc`), kept accurate in its tail.
pub fn erfc(x: f64) -> f64 {
    if x >= 2.5 { erfc_tail(x) } else { 1.0 - erf(x) }
}

/// erfc x for x ≥ 2.5 by its continued fraction, e^{−x²}/√π · 1/(x + ½/(x + 1/(x + 3⁄2/(x + …)))), by Lentz's method.
fn erfc_tail(x: f64) -> f64 {
    let tiny = 1e-300;
    let mut f = x;
    let (mut c, mut d) = (x, 0.0);
    for k in 1..500 {
        let a = 0.5 * k as f64;
        d = x + a * d;
        d = if d.abs() < tiny { tiny } else { d };
        c = x + a / c;
        c = if c.abs() < tiny { tiny } else { c };
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-16 {
            break;
        }
    }
    (-x * x).exp() / (std::f64::consts::PI.sqrt() * f)
}

/// K(m), the complete elliptic integral of the first kind in SciPy's parameter m (`scipy.special.ellipk`): π/2 over
/// the arithmetic–geometric mean of 1 and √(1 − m). Infinite at m = 1; NaN past it.
pub fn ellipk(m: f64) -> f64 {
    if m.is_nan() || m > 1.0 {
        return f64::NAN;
    }
    if m == 1.0 {
        return f64::INFINITY;
    }
    let (mut a, mut b) = (1.0f64, (1.0 - m).sqrt());
    for _ in 0..64 {
        if (a - b).abs() <= 1e-16 * a {
            break;
        }
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
    }
    std::f64::consts::FRAC_PI_2 / a
}

/// K(1 − p), the complete elliptic integral of the first kind near m = 1 (`scipy.special.ellipkm1`): π/2 over the
/// arithmetic–geometric mean of 1 and √p, which keeps a tiny p's digits that 1 − p would lose.
pub fn ellipkm1(p: f64) -> f64 {
    if p.is_nan() || p < 0.0 {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::INFINITY;
    }
    let (mut a, mut b) = (1.0f64, p.sqrt());
    for _ in 0..64 {
        if (a - b).abs() <= 1e-16 * a {
            break;
        }
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
    }
    std::f64::consts::FRAC_PI_2 / a
}

/// The Jacobian elliptic functions sn, cn, dn and the amplitude φ of u in the parameter m (`scipy.special.ellipj`,
/// Cephes' `ellpj`): the descending arithmetic–geometric mean, then back by its recurrence; a series near m = 0
/// and m = 1. NaN outside 0 ≤ m ≤ 1.
pub fn ellipj(u: f64, m: f64) -> (f64, f64, f64, f64) {
    const MACHEP: f64 = 1.110_223_024_625_156_5e-16;
    if !(0.0..=1.0).contains(&m) {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    if m < 1e-9 {
        let (t, b) = (u.sin(), u.cos());
        let ai = 0.25 * m * (u - t * b);
        return (t - ai * b, b + ai * t, 1.0 - 0.5 * m * t * t, u - ai);
    }
    if m >= 0.999_999_999_9 {
        let mut ai = 0.25 * (1.0 - m);
        let (b, t) = (u.cosh(), u.tanh());
        let phi = 1.0 / b;
        let twon = b * u.sinh();
        let sn = t + ai * (twon - u) / (b * b);
        let ph = 2.0 * u.exp().atan() - std::f64::consts::FRAC_PI_2 + ai * (twon - u) / b;
        ai *= t * phi;
        return (sn, phi - ai * (twon - u), phi + ai * (twon + u), ph);
    }
    let (mut a, mut c) = ([0.0f64; 9], [0.0f64; 9]);
    a[0] = 1.0;
    let mut b = (1.0 - m).sqrt();
    c[0] = m.sqrt();
    let mut twon = 1.0;
    let mut i = 0;
    while (c[i] / a[i]).abs() > MACHEP && i < 8 {
        let ai = a[i];
        i += 1;
        c[i] = (ai - b) / 2.0;
        let t = (ai * b).sqrt();
        a[i] = (ai + b) / 2.0;
        b = t;
        twon *= 2.0;
    }
    let mut phi = twon * a[i] * u;
    let mut last = phi;
    while i > 0 {
        let t = c[i] * phi.sin() / a[i];
        last = phi;
        phi = (t.asin() + phi) / 2.0;
        i -= 1;
    }
    let (sn, cn) = (phi.sin(), phi.cos());
    let fix = cn / (phi - last).cos();
    let dn = if fix.abs() < 0.1 {
        (1.0 - m * sn * sn).sqrt()
    } else {
        fix
    };
    (sn, cn, dn, phi)
}

/// The n-point Gauss–Legendre rule on [−1, 1], as `np.polynomial.legendre.leggauss(n)`: its nodes ascending and
/// their weights (each node by Newton's method on Pₙ from Chebyshev's guess).
pub fn leggauss(n: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut x, mut w) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n.div_ceil(2) {
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            // Pₙ(z) and Pₙ'(z) by the three-term recurrence
            let (mut p0, mut p1) = (1.0, z);
            for k in 2..=n {
                let k = k as f64;
                (p0, p1) = (p1, ((2.0 * k - 1.0) * z * p1 - (k - 1.0) * p0) / k);
            }
            let pn = if n == 0 { 1.0 } else { p1 };
            let pm = if n <= 1 { 1.0 } else { p0 };
            dp = n as f64 * (z * pn - pm) / (z * z - 1.0);
            let step = pn / dp;
            z -= step;
            if step.abs() < 1e-16 {
                break;
            }
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        w[i] = 2.0 / ((1.0 - z * z) * dp * dp);
        w[n - 1 - i] = w[i];
    }
    (x, w)
}

/// The roots of c₃u³ + c₂u² + c₁u + c₀ as (real, imaginary) parts, as `np.roots` gives them: leading zero
/// coefficients dropped (a quadratic or a line), each real root polished by Newton's method on the cubic.
pub fn cubic_roots(c3: f64, c2: f64, c1: f64, c0: f64) -> Vec<(f64, f64)> {
    let quadratic = |a: f64, b: f64, c: f64| -> Vec<(f64, f64)> {
        if a == 0.0 {
            return if b == 0.0 { vec![] } else { vec![(-c / b, 0.0)] };
        }
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let q = -0.5 * (b + b.signum() * disc.sqrt()); // no cancellation
            if q == 0.0 {
                return vec![(0.0, 0.0), (0.0, 0.0)];
            }
            vec![(q / a, 0.0), (c / q, 0.0)]
        } else {
            let (re, im) = (-b / (2.0 * a), (-disc).sqrt() / (2.0 * a).abs());
            vec![(re, im), (re, -im)]
        }
    };
    if c3 == 0.0 {
        return quadratic(c2, c1, c0);
    }
    let (a, b, c) = (c2 / c3, c1 / c3, c0 / c3);
    let f = |u: f64| ((u + a) * u + b) * u + c;
    let df = |u: f64| (3.0 * u + 2.0 * a) * u + b;
    // one real root: bracketed by Cauchy's bound, bisected, then polished
    let bound = 1.0 + a.abs().max(b.abs()).max(c.abs());
    let (mut lo, mut hi) = (-bound, bound);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
        if hi - lo <= 1e-15 * bound {
            break;
        }
    }
    let polish = |mut u: f64| {
        for _ in 0..8 {
            let d = df(u);
            if d == 0.0 {
                break;
            }
            let step = f(u) / d;
            if !step.is_finite() || step == 0.0 {
                break;
            }
            u -= step;
        }
        u
    };
    let r = polish(0.5 * (lo + hi));
    // the quadratic left, u² + (a + r)u + (b + (a + r)r), with its real roots polished on the cubic
    let (p, q) = (a + r, b + (a + r) * r);
    let mut roots = vec![(r, 0.0)];
    for (re, im) in quadratic(1.0, p, q) {
        roots.push(if im == 0.0 { (polish(re), 0.0) } else { (re, im) });
    }
    roots
}

/// A self-adjoint matrix's eigenvalues (ascending, in `s`) and eigenvectors (a column each, in `u`).
pub struct SelfAdjointEigen<T> {
    s: faer::diag::Diag<T>,
    u: faer::Mat<T>,
}

// `S` and `U`, as faer's own decompositions name them, so a call site reads the same whichever it holds.
#[allow(non_snake_case)]
impl<T> SelfAdjointEigen<T> {
    /// The eigenvalues, ascending (complex for a Hermitian matrix, with zero imaginary parts).
    pub fn S(&self) -> faer::diag::DiagRef<'_, T> {
        self.s.as_ref()
    }

    /// The eigenvectors, a column each.
    pub fn U(&self) -> faer::MatRef<'_, T> {
        self.u.as_ref()
    }
}

/// The eigendecomposition of a symmetric or Hermitian matrix, read from its lower triangle: faer's own
/// `self_adjoint_evd`, held to its tridiagonal QR algorithm at every size (`recursion_threshold` at its maximum).
/// faer's default, `self_adjoint_eigen`, is the same QR algorithm below 128 rows but switches to faer's divide and
/// conquer from there, which gets a stiff mesh's low modes wrong by far more than round-off: a 192-element mixed
/// beam's second mode 2 × 10⁻³ low, where the QR algorithm and the Python's LAPACK `eigh` agree within 10⁻⁶ (#796,
/// #689 item 23). It costs 13–22 % more time from 192 to 600 rows, and nothing below 128. Every model calls this,
/// never faer's default; `tests/eigen.rs` holds them to it.
pub fn self_adjoint_eigen<T: faer::traits::ComplexField>(
    a: faer::MatRef<'_, T>,
) -> Result<SelfAdjointEigen<T>, faer::linalg::evd::EvdError> {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::evd::{ComputeEigenvectors, SelfAdjointEvdParams, self_adjoint_evd, self_adjoint_evd_scratch};
    use faer::{Auto, Par, Spec};
    assert_eq!(a.nrows(), a.ncols(), "a square matrix");
    let n = a.nrows();
    let params: Spec<SelfAdjointEvdParams, T> = SelfAdjointEvdParams {
        recursion_threshold: usize::MAX, // always the QR algorithm
        ..<SelfAdjointEvdParams as Auto<T>>::auto()
    }
    .into();
    let mut s = faer::diag::Diag::<T>::zeros(n);
    let mut u = faer::Mat::<T>::zeros(n, n);
    let mut buffer = MemBuffer::new(self_adjoint_evd_scratch::<T>(
        n,
        ComputeEigenvectors::Yes,
        Par::Seq,
        params,
    ));
    self_adjoint_evd(
        a,
        s.as_mut(),
        Some(u.as_mut()),
        Par::Seq,
        MemStack::new(&mut buffer),
        params,
    )?;
    Ok(SelfAdjointEigen { s, u })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gradient_of_a_quadratic_is_exact_inside() {
        let x = [0.0, 0.5, 1.5, 3.0];
        let y: Vec<f64> = x.iter().map(|x| x * x).collect();
        let g = gradient(&y, &x);
        assert!((g[1] - 1.0).abs() < 1e-12 && (g[2] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn pchip_goes_through_its_points_and_never_overshoots() {
        let x = [0.0, 1.0, 2.0, 3.0];
        let y = [0.0, 1.0, 1.0, 5.0];
        let at: Vec<f64> = (0..=30).map(|i| i as f64 * 0.1).collect();
        let v = monotone(&x, &y, &at);
        assert!((v[10] - 1.0).abs() < 1e-12 && (v[30] - 5.0).abs() < 1e-12);
        assert!(v[11..20].iter().all(|v| (*v - 1.0).abs() < 1e-12)); // flat between equal points
    }
}

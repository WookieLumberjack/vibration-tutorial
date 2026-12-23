//! The one RK4 step and an adaptive quadrature: `core/ode.py`'s `rk4_step_floats`, which every stepped model uses
//! (a model with books to keep, a damper's work, steps them as extra components of its state), and SciPy's
//! `integrate.quad` as `core/pendulum.py`'s exact period calls it (QUADPACK's 21-point Gauss–Kronrod rule, the
//! subinterval with the largest error halved until the whole is within tolerance).

/// One classical Runge–Kutta step of y' = f(y) on a state of `N` components.
pub fn rk4_step<const N: usize>(f: impl Fn(&[f64; N]) -> [f64; N], y: &[f64; N], h: f64) -> [f64; N] {
    let (half, sixth) = (0.5 * h, h / 6.0);
    let along = |k: &[f64; N], by: f64| std::array::from_fn(|i| y[i] + by * k[i]);
    let k1 = f(y);
    let k2 = f(&along(&k1, half));
    let k3 = f(&along(&k2, half));
    let k4 = f(&along(&k3, h));
    std::array::from_fn(|i| y[i] + sixth * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
}

// QUADPACK's qk21: the Kronrod nodes (the odd ones the 10-point Gauss rule's) and weights.
const XGK: [f64; 11] = [
    0.995_657_163_025_808_1,
    0.973_906_528_517_171_7,
    0.930_157_491_355_708_2,
    0.865_063_366_688_984_5,
    0.780_817_726_586_416_9,
    0.679_409_568_299_024_4,
    0.562_757_134_668_604_7,
    0.433_395_394_129_247_2,
    0.294_392_862_701_460_2,
    0.148_874_338_981_631_2,
    0.0,
];
const WGK: [f64; 11] = [
    0.011_694_638_867_371_874,
    0.032_558_162_307_964_73,
    0.054_755_896_574_352,
    0.075_039_674_810_919_95,
    0.093_125_454_583_697_6,
    0.109_387_158_802_297_64,
    0.123_491_976_262_065_85,
    0.134_709_217_311_473_33,
    0.142_775_938_577_060_08,
    0.147_739_104_901_338_49,
    0.149_445_554_002_916_9,
];
const WG: [f64; 5] = [
    0.066_671_344_308_688_14,
    0.149_451_349_150_580_6,
    0.219_086_362_515_982_04,
    0.269_266_719_309_996_35,
    0.295_524_224_714_752_9,
];

/// The 21-point Kronrod estimate over [a, b] and its difference from the 10-point Gauss one.
fn kronrod(f: &impl Fn(f64) -> f64, a: f64, b: f64) -> (f64, f64) {
    let (centre, half) = (0.5 * (a + b), 0.5 * (b - a));
    let mid = f(centre);
    let (mut k, mut g) = (WGK[10] * mid, 0.0);
    for (j, x) in XGK[..10].iter().enumerate() {
        let pair = f(centre - half * x) + f(centre + half * x);
        k += WGK[j] * pair;
        if j % 2 == 1 {
            g += WG[j / 2] * pair;
        }
    }
    (k * half, (k - g).abs() * half)
}

/// ∫ₐᵇ f to a relative `epsrel` (or an absolute 1.49e-8, SciPy's default), in at most `limit` subintervals.
pub fn quad(f: impl Fn(f64) -> f64, a: f64, b: f64, epsrel: f64, limit: usize) -> f64 {
    let (value, error) = kronrod(&f, a, b);
    let mut pieces = vec![(a, b, value, error)];
    loop {
        let total: f64 = pieces.iter().map(|p| p.2).sum();
        let err: f64 = pieces.iter().map(|p| p.3).sum();
        if err <= (1.49e-8f64).max(epsrel * total.abs()) || pieces.len() >= limit {
            return total;
        }
        let worst = (0..pieces.len())
            .max_by(|&i, &j| pieces[i].3.total_cmp(&pieces[j].3))
            .expect("a piece");
        let (lo, hi, _, _) = pieces.swap_remove(worst);
        let mid = 0.5 * (lo + hi);
        for (x, y) in [(lo, mid), (mid, hi)] {
            let (v, e) = kronrod(&f, x, y);
            pieces.push((x, y, v, e));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rk4_is_fourth_order_and_quad_exact_on_smooth_integrands() {
        // y' = y from 1: e after 10 steps of 0.1, to RK4's h⁴
        let mut y = [1.0];
        for _ in 0..10 {
            y = rk4_step(|y| [y[0]], &y, 0.1);
        }
        assert!((y[0] - 1f64.exp()).abs() < 3e-6);
        let v = quad(f64::sin, 0.0, std::f64::consts::PI, 1e-12, 200);
        assert!((v - 2.0).abs() < 1e-13);
        let v = quad(|x| 1.0 / x.sqrt(), 1e-12, 1.0, 1e-10, 200); // a near-singular one, by halving
        assert!((v - 2.0).abs() < 1e-5);
    }
}

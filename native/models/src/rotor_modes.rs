//! The rotor's whirl, `core/rotor_modes.py` and `core/rotor_stability.py` for the port's rotors: the modes at a
//! speed (an asymmetric shaft's Floquet modes in axes turning with it, exact on isotropic supports), the Campbell
//! diagram with its criticals, the steady 1X response, the least damped mode and the onset of instability. The
//! presets Rotor stability, the Jeffcott rotor page and Bearings offer (`core/rotor_presets.py`) are here too.

use std::f64::consts::PI;

use faer::{Mat, Side, c64};
use vib_kernels::linalg::{Mat as KMat, balanced};

use crate::Result;
use crate::fluid_bearing::JournalBearing;
use crate::magnetic_bearing::MagneticBearing;
use crate::rotor_system::{Bearing, N_DOF, RotorSystem, STEEL, Stator, merge, plane_part};

/// A root with |Im λ| below this times |Re λ| is taken as not oscillating (`OVERDAMPED`).
const OVERDAMPED: f64 = 0.05;
/// A damping ratio below this is growing, not round-off (`UNSTABLE`).
pub const UNSTABLE: f64 = -1e-9;

/// The rotor's damped modes at one speed, in order of frequency, one per conjugate pair (`WhirlModes`).
#[derive(Debug, Clone)]
pub struct WhirlModes {
    pub omega: f64,
    pub freq_hz: Vec<f64>,
    pub zeta: Vec<f64>,
    /// > 0 forward, < 0 backward.
    pub whirl: Vec<f64>,
    /// Each mode's displacement shape (n_dof), its largest station entry 1 (a shaft mode that barely moves
    /// them: its largest).
    pub shapes: Vec<Vec<c64>>,
    /// 1/s, the fastest growth of a root that doesn't oscillate (> 0: it diverges).
    pub drift: f64,
}

/// The whirl ratio of a shape: +1 a circular forward whirl, -1 backward, 0 a line, weighted by kinetic energy.
pub fn whirl_ratio(system: &RotorSystem, q: &[c64]) -> f64 {
    whirl_ratio_with(&system.plane_mass(), q)
}

/// v^H mp w over one plane's parts.
fn form(mp: &Mat<f64>, v: &[c64], w: &[c64]) -> c64 {
    let p = mp.nrows();
    (0..p)
        .map(|i| (0..p).map(|j| v[i].conj() * w[j] * mp[(i, j)]).sum::<c64>())
        .sum()
}

/// `whirl_ratio` with one plane's mass matrix given.
fn whirl_ratio_with(mp: &Mat<f64>, q: &[c64]) -> f64 {
    let (x, y) = (plane_part(q, 0), plane_part(q, 1));
    let num = 2.0 * form(mp, &y, &x).im;
    let den = (form(mp, &x, &x) + form(mp, &y, &y)).re;
    if den > 0.0 { num / den } else { 0.0 }
}

/// The least Im λ of a mode that oscillates (smaller is round-off on a real eigenvalue).
fn oscillating(lam: &[c64]) -> f64 {
    let big = lam.iter().map(|l| l.norm()).fold(1.0, f64::max);
    if lam.is_empty() { 0.0 } else { 1e-9 * big }
}

/// (which oscillate with Im λ > 0, the fastest growth of those that don't).
fn oscillation(lam: &[c64]) -> (Vec<bool>, f64) {
    let least = oscillating(lam);
    let mut drift = f64::NEG_INFINITY;
    let keep = lam
        .iter()
        .map(|l| {
            let limit = least.max(OVERDAMPED * l.re.abs());
            if l.im.abs() <= limit {
                drift = drift.max(l.re);
            }
            l.im > limit
        })
        .collect();
    (keep, drift)
}

fn eigen(a: &Mat<f64>, what: &str) -> Result<(Vec<c64>, Mat<c64>)> {
    let e = a.eigen().map_err(|e| format!("{what}: {e:?}"))?;
    let s = e.S();
    let lam = (0..a.nrows()).map(|i| s[i]).collect();
    Ok((lam, e.U().to_owned()))
}

/// `eigen`, balanced first as LAPACK's `geev` is (`linalg::balanced`): on magnets, whose controller rows are scaled
/// far from the rest, the solver unbalanced splits a repeated pair by 1e-7 (the plain rotors keep `eigen`, which
/// their numbers were checked on).
fn eigen_balanced(a: &Mat<f64>, what: &str) -> Result<(Vec<c64>, Mat<c64>)> {
    let n = a.nrows();
    let mut k = KMat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            k.set(i, j, a[(i, j)]);
        }
    }
    let (b, d) = balanced(&k);
    let b = Mat::<f64>::from_fn(n, n, |i, j| b.at(i, j));
    let e = b.eigen().map_err(|e| format!("{what}: {e:?}"))?;
    let s = e.S();
    let lam = (0..n).map(|i| s[i]).collect();
    let u = e.U();
    Ok((lam, Mat::from_fn(n, n, |i, j| u[(i, j)] * d[i])))
}

/// J (n_dof square): turns every plane pair x toward y, J [x; y] = [-y; x].
pub fn turn(n: usize) -> Mat<f64> {
    let p = n / 2;
    let zero = Mat::zeros(p, p);
    let eye = Mat::<f64>::identity(p, p);
    RotorSystem::blocks(&zero, &zero, Some(&(faer::Scale(-1.0) * &eye)), Some(&eye))
}

/// A_r(Ω) (2n square) in coordinates turning with the shaft, constant on isotropic supports
/// (`rotating_state_matrix`).
pub fn rotating_state_matrix(system: &RotorSystem, omega: f64) -> Mat<f64> {
    let (m, _, g, _) = system.matrices();
    let c = system.damping(omega);
    let n = m.nrows();
    let j = turn(n);
    let w = faer::Scale(omega);
    let w2 = faer::Scale(omega * omega);
    let kr = system.stiffness_at(omega, 0.0) - w2 * &m + w * (&c * &j) + w2 * (&g * &j);
    let cr = &c + w * &g + faer::Scale(2.0 * omega) * (&m * &j);
    let minv = system.mass_inverse();
    let (mk, mc) = (&minv * &kr, &minv * &cr);
    Mat::from_fn(2 * n, 2 * n, |i, k| match (i < n, k < n) {
        (true, true) => 0.0,
        (true, false) => f64::from(u8::from(k - n == i)),
        (false, true) => -mk[(i - n, k)],
        (false, false) => -mc[(i - n, k - n)],
    })
}

/// An asymmetric shaft's modes on isotropic supports, exactly (`_rotating_modes`): (λ, shapes), Im λ > 0.
fn rotating_modes(system: &RotorSystem, omega: f64) -> Result<(Vec<c64>, Vec<Vec<c64>>)> {
    let (mu, vec) = eigen(&rotating_state_matrix(system, omega), "the rotating frame's modes")?;
    let least = oscillating(&mu);
    let mp = system.plane_mass();
    let n = 2 * mp.nrows();
    let i1 = c64::new(0.0, 1.0);
    let (mut lam, mut shapes) = (Vec::new(), Vec::new());
    for (k, &m) in mu.iter().enumerate() {
        if m.im < -least {
            continue;
        }
        let q: Vec<c64> = (0..n).map(|i| vec[(i, k)]).collect();
        let (x, y) = (plane_part(&q, 0), plane_part(&q, 1));
        let a: Vec<c64> = x.iter().zip(&y).map(|(x, y)| x + i1 * y).collect();
        let b: Vec<c64> = x.iter().zip(&y).map(|(x, y)| x - i1 * y).collect();
        let forward = form(&mp, &a, &a).re >= form(&mp, &b, &b).re;
        let mut l = m + if forward { i1 } else { -i1 } * omega;
        let mut shape: Vec<c64> = if forward {
            merge(&a, &a.iter().map(|v| -i1 * v).collect::<Vec<_>>())
        } else {
            merge(&b, &b.iter().map(|v| i1 * v).collect::<Vec<_>>())
        };
        if l.im < 0.0 {
            l = l.conj();
            shape.iter_mut().for_each(|v| *v = v.conj());
        }
        lam.push(l);
        shapes.push(shape);
    }
    let least = oscillating(&lam);
    let keep: Vec<bool> = lam.iter().map(|l| l.im > least).collect();
    let lam = lam
        .into_iter()
        .zip(&keep)
        .filter(|(_, k)| **k)
        .map(|(x, _)| x)
        .collect();
    let shapes = shapes
        .into_iter()
        .zip(&keep)
        .filter(|(_, k)| **k)
        .map(|(x, _)| x)
        .collect();
    Ok((lam, shapes))
}

/// Within each group of repeated eigenvalues, the purely forward and backward shapes (`_circularize`): the
/// combinations that extremize the whirl ratio, backward first.
fn circularize(system: &RotorSystem, lam: &[c64], shapes: &mut [Vec<c64>]) -> Result<()> {
    let mp = system.plane_mass();
    let mut i = 0;
    while i < lam.len() {
        let mut j = i + 1;
        while j < lam.len() && (lam[j] - lam[i]).norm() <= 1e-7 * lam[i].norm() {
            j += 1;
        }
        let g = j - i;
        if g > 1 {
            let parts: Vec<(Vec<c64>, Vec<c64>)> = shapes[i..j]
                .iter()
                .map(|s| (plane_part(s, 0), plane_part(s, 1)))
                .collect();
            // v^H H v and v^H D v, H = [0 i mp; -i mp 0], D = [mp 0; 0 mp], on the group's span.
            let forms = |hermit: bool| {
                Mat::<c64>::from_fn(g, g, |p, q| {
                    let ((xp, yp), (xq, yq)) = (&parts[p], &parts[q]);
                    if hermit {
                        c64::new(0.0, 1.0) * (form(&mp, xp, yq) - form(&mp, yp, xq))
                    } else {
                        form(&mp, xp, xq) + form(&mp, yp, yq)
                    }
                })
            };
            let (h, d) = (forms(true), forms(false));
            // Whitened by D's eigenvectors, the generalized problem is an ordinary Hermitian one.
            let de = d
                .self_adjoint_eigen(Side::Lower)
                .map_err(|e| format!("circular whirls: {e:?}"))?;
            let w = Mat::<c64>::from_fn(g, g, |p, q| de.U()[(p, q)] / de.S()[q].re.sqrt());
            let c = w.adjoint() * &h * &w;
            let ce = c
                .self_adjoint_eigen(Side::Lower)
                .map_err(|e| format!("circular whirls: {e:?}"))?;
            let coef = &w * ce.U();
            let old: Vec<Vec<c64>> = shapes[i..j].to_vec();
            for k in 0..g {
                shapes[i + k] = (0..old[0].len())
                    .map(|r| (0..g).map(|p| old[p][r] * coef[(p, k)]).sum())
                    .collect();
            }
        }
        i = j;
    }
    Ok(())
}

/// The oscillatory modes at speed Ω, lowest first (`whirl_modes`); an asymmetric shaft's are Floquet modes,
/// each named by its harmonic carrying the most kinetic energy.
pub fn whirl_modes(system: &RotorSystem, omega: f64) -> Result<WhirlModes> {
    let mut drift = f64::NEG_INFINITY;
    let (mut lam, mut shapes);
    if system.periodic() {
        if !system.rotating_frame() {
            return Err("the port's Floquet modes are the asymmetric shaft's on isotropic supports".into());
        }
        (lam, shapes) = rotating_modes(system, omega)?;
    } else {
        let a = system.state_matrix(omega);
        let (l, vec) = if system.magnets() {
            eigen_balanced(&a, "the whirl modes")?
        } else {
            eigen(&a, "the whirl modes")?
        };
        let (keep, d) = oscillation(&l);
        drift = d;
        lam = Vec::new();
        shapes = Vec::new();
        for (k, &kept) in keep.iter().enumerate() {
            if kept {
                lam.push(l[k]);
                shapes.push((0..system.n_dof()).map(|r| vec[(r, k)]).collect::<Vec<_>>());
            }
        }
    }
    let mut order: Vec<usize> = (0..lam.len()).collect();
    order.sort_by(|&a, &b| lam[a].im.total_cmp(&lam[b].im));
    let lam: Vec<c64> = order.iter().map(|&k| lam[k]).collect();
    let mut shapes: Vec<Vec<c64>> = order.iter().map(|&k| shapes[k].clone()).collect();
    if !system.periodic() {
        circularize(system, &lam, &mut shapes)?;
    }
    let largest = |v: &[c64]| {
        // The first largest entry, as NumPy's argmax.
        v.iter()
            .copied()
            .fold(c64::new(0.0, 0.0), |b, v| if v.norm() > b.norm() { v } else { b })
    };
    for s in &mut shapes {
        // By a station's largest entry (a shaft mode may barely move them: then by its largest).
        let all = largest(s);
        let stations = largest(&s[..N_DOF]);
        let big = if stations.norm() > 1e-6 * all.norm() {
            stations
        } else {
            all
        };
        s.iter_mut().for_each(|v| *v /= big);
    }
    Ok(WhirlModes {
        omega,
        freq_hz: lam.iter().map(|l| l.im / (2.0 * PI)).collect(),
        zeta: lam.iter().map(|l| -l.re / l.norm()).collect(),
        whirl: shapes.iter().map(|s| whirl_ratio(system, s)).collect(),
        shapes,
        drift,
    })
}

/// Damped natural frequencies against spin speed, and the critical speeds (`Campbell`).
#[derive(Debug, Clone)]
pub struct Campbell {
    pub omega: Vec<f64>,
    /// [speed][branch], NaN past the modes found.
    pub freq_hz: Vec<Vec<f64>>,
    pub zeta: Vec<Vec<f64>>,
    pub whirl: Vec<Vec<f64>>,
    /// (speed in rad/s, whirl ratio, ζ) where a branch meets 1X.
    pub criticals: Vec<(f64, f64, f64)>,
}

/// The speed swept 0..omega_max, and where each branch crosses 1X (`campbell`); an asymmetric shaft's
/// criticals are its two axes' round shafts'.
pub fn campbell(system: &RotorSystem, omega_max: f64, n_speeds: usize, n_modes: usize) -> Result<Campbell> {
    let omegas: Vec<f64> = (0..n_speeds)
        .map(|i| omega_max * i as f64 / (n_speeds - 1) as f64)
        .collect();
    let mut freq = vec![vec![f64::NAN; n_modes]; n_speeds];
    let mut zeta = vec![vec![f64::NAN; n_modes]; n_speeds];
    let mut whirl = vec![vec![0.0; n_modes]; n_speeds];
    for (i, &w) in omegas.iter().enumerate() {
        let m = whirl_modes(system, w)?;
        for k in 0..n_modes.min(m.freq_hz.len()) {
            freq[i][k] = m.freq_hz[k];
            zeta[i][k] = m.zeta[k];
            whirl[i][k] = m.whirl[k];
        }
    }
    let mut criticals = Vec::new();
    if system.periodic() {
        for stiff in [false, true] {
            criticals.extend(campbell(&system.axis_system(stiff), omega_max, n_speeds, n_modes)?.criticals);
        }
    } else {
        for j in 0..n_modes {
            for i in 0..n_speeds - 1 {
                let g0 = 2.0 * PI * freq[i][j] - omegas[i];
                let g1 = 2.0 * PI * freq[i + 1][j] - omegas[i + 1];
                if g0.is_finite() && g1.is_finite() && g0 > 0.0 && 0.0 >= g1 {
                    let guess = omegas[i] + (omegas[i + 1] - omegas[i]) * g0 / (g0 - g1);
                    let wc = refine_critical(system, j, guess, omegas[i], omegas[i + 1])?;
                    let m = whirl_modes(system, wc)?;
                    if j < m.whirl.len() {
                        criticals.push((wc, m.whirl[j], m.zeta[j]));
                    }
                }
            }
        }
    }
    criticals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Ok(Campbell {
        omega: omegas,
        freq_hz: freq,
        zeta,
        whirl,
        criticals,
    })
}

/// A few secant steps on 2π f_branch(Ω) = Ω, kept within [lo, hi] (`_refine_critical`).
fn refine_critical(system: &RotorSystem, branch: usize, guess: f64, lo: f64, hi: f64) -> Result<f64> {
    let gap = |w: f64| -> Result<f64> {
        let f = whirl_modes(system, w)?.freq_hz;
        Ok(if branch < f.len() { 2.0 * PI * f[branch] - w } else { -w })
    };
    let (mut x0, mut x1) = (lo, hi);
    let (mut g0, mut g1) = (gap(x0)?, gap(x1)?);
    for _ in 0..30 {
        if g1 == g0 {
            break;
        }
        let x2 = (x1 - g1 * (x1 - x0) / (g1 - g0)).clamp(lo, hi);
        (x0, g0) = (x1, g1);
        x1 = x2;
        g1 = gap(x2)?;
        if (x1 - x0).abs() <= 1e-10 * x1.abs().max(1.0) {
            break;
        }
    }
    Ok(if (lo..=hi).contains(&x1) { x1 } else { guess })
}

/// F (n_dof): the 1X load at speed Ω is Re(F e^{iφ}) (`_rotating_force`): f_x + i f_y = P e^{iφ}, so f_x =
/// Re(P e^{iφ}) and f_y = Re(-iP e^{iφ}).
pub fn rotating_force(system: &RotorSystem, omega: f64) -> Vec<c64> {
    let load = system.rotating_load(omega, 0.0);
    let turned: Vec<c64> = load.iter().map(|p| c64::new(0.0, -1.0) * p).collect();
    merge(&load, &turned)
}

/// The steady 1X response at constant speeds, Q (n_dof) each, q(t) = Re(Q e^{iΩt}) with the mark along +x at
/// t = 0 (`synchronous_response`): the unbalance, the disk's skew and the weights together, magnets' push added
/// (`dynamic_solve`). A round shaft's; the
/// port's turning shafts (an asymmetric one) take harmonic balance, which it leaves out.
pub fn synchronous_response(system: &RotorSystem, omegas: &[f64]) -> Result<Vec<Vec<c64>>> {
    if system.periodic() {
        return Err("the port's steady 1X response is a round shaft's".into());
    }
    let (m, _, g, _) = system.matrices();
    let n = m.nrows();
    omegas
        .iter()
        .map(|&w| {
            let k = system.stiffness(w);
            let c = system.damping(w);
            let z = Mat::<c64>::from_fn(n, n, |i, j| {
                c64::new(k[(i, j)] - w * w * m[(i, j)], w * (c[(i, j)] + w * g[(i, j)]))
            });
            let f = rotating_force(system, w);
            Ok(system.dynamic_solve(&z, &f, c64::new(0.0, w)))
        })
        .collect()
}

/// Where the rotor first goes unstable as it speeds up (`Onset`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Onset {
    /// rad/s; 0 if it is unstable at rest.
    pub omega: f64,
    pub freq_hz: f64,
    pub whirl: f64,
    /// Where it is stable again (rad/s), infinite if not below the top speed.
    pub end: f64,
}

/// (ζ, frequency in Hz, whirl ratio) of the least damped mode at speed Ω (`least_damped`).
pub fn least_damped(system: &RotorSystem, omega: f64) -> Result<(f64, f64, f64)> {
    let m = whirl_modes(system, omega)?;
    if m.drift > 0.0 {
        return Ok((-1.0, 0.0, 0.0));
    }
    let Some(i) = (0..m.zeta.len()).min_by(|&a, &b| m.zeta[a].total_cmp(&m.zeta[b])) else {
        return Ok((f64::INFINITY, 0.0, 0.0));
    };
    Ok((m.zeta[i], m.freq_hz[i], m.whirl[i]))
}

/// The lowest speed in 0..omega_max where a mode's damping goes negative, and where it is stable again, swept on
/// `n_speeds` speeds and bisected to 1e-3 rad/s (`stability_onset`, 121 speeds by default).
pub fn stability_onset(system: &RotorSystem, omega_max: f64, n_speeds: usize) -> Result<Option<Onset>> {
    let unstable = |w: f64| -> Result<bool> { Ok(least_damped(system, w)?.0 < UNSTABLE) };
    let omegas: Vec<f64> = (0..n_speeds)
        .map(|i| omega_max * i as f64 / (n_speeds - 1) as f64)
        .collect();
    let (zeta0, f0, r0) = least_damped(system, 0.0)?;
    let (start, f, r) = if zeta0 < UNSTABLE {
        (0.0, f0, r0)
    } else {
        let mut hit = None;
        for (i, &w) in omegas.iter().enumerate().skip(1) {
            if unstable(w)? {
                hit = Some(i);
                break;
            }
        }
        let Some(i) = hit else { return Ok(None) };
        let start = bisect(&unstable, omegas[i - 1], omegas[i])?;
        let (_, f, r) = least_damped(system, start)?;
        (start, f, r)
    };
    let mut end = f64::INFINITY;
    for (i, &w) in omegas.iter().enumerate() {
        if w > start && !unstable(w)? {
            end = bisect(&|w| unstable(w).map(|u| !u), omegas[i - 1].max(start), w)?;
            break;
        }
    }
    Ok(Some(Onset {
        omega: start,
        freq_hz: f,
        whirl: r,
        end,
    }))
}

/// The speed (to 1e-3 rad/s) in [lo, hi] where `changed` turns true: false at lo, true at hi.
fn bisect(changed: &dyn Fn(f64) -> Result<bool>, mut lo: f64, mut hi: f64) -> Result<f64> {
    while hi - lo > 1e-3 {
        let mid = 0.5 * (lo + hi);
        if changed(mid)? {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(hi)
}

/// A ready-made rotor: its name, the speeds its plots show and the speed it runs at (`RotorPreset`).
#[derive(Debug, Clone, PartialEq)]
pub struct RotorPreset {
    pub name: &'static str,
    pub system: RotorSystem,
    pub top_rpm: f64,
    pub target_rpm: f64,
}

pub const CLASSIC: &str = "Classic Jeffcott rotor";
pub const SWIRL: &str = "Oil swirl λ = ½ (oil whip)";
pub const OIL_WHIRL: &str = "Oil whirl (vertical rotor)";
pub const ASYMMETRIC: &str = "Two-pole rotor (asymmetric shaft)";
pub const PARTIAL_RUB: &str = "Partial rub (½X)";
pub const FULL_RUB: &str = "Full rub (a tight seal)";
pub const OFF_CENTER: &str = "Off-center disk";
pub const OVERHUNG: &str = "Overhung rotor";
pub const ANISOTROPIC: &str = "Anisotropic supports";
pub const LONG: &str = "Long shaft, with its mass";
pub const JOURNAL: &str = "Journal bearings (oil whip)";
pub const MAGNETIC: &str = "Magnetic bearings (midspan)";

/// The presets Rotor stability offers, in its order (`stability_trials.PRESETS`).
pub fn stability_presets() -> [RotorPreset; 6] {
    let base = RotorSystem::default();
    let swirl = Bearing {
        swirl: 0.5,
        ..Default::default()
    };
    let journal = Bearing {
        film: Some(JournalBearing::default()),
        ..Default::default()
    };
    [
        RotorPreset {
            name: CLASSIC,
            system: base.clone(),
            top_rpm: 10_000.0,
            target_rpm: 1000.0,
        },
        RotorPreset {
            name: SWIRL,
            system: RotorSystem {
                bearing_a: swirl,
                bearing_b: swirl,
                ..base.clone()
            },
            top_rpm: 10_000.0,
            target_rpm: 2500.0,
        },
        RotorPreset {
            name: OIL_WHIRL,
            system: RotorSystem {
                bearing_a: journal,
                bearing_b: journal,
                nonlinear_films: true,
                ..base.clone()
            },
            top_rpm: 10_000.0,
            target_rpm: 3500.0,
        },
        RotorPreset {
            name: ASYMMETRIC,
            system: RotorSystem {
                asymmetry: 0.15,
                gravity: 9.81,
                unbalance: 5e-6,
                ..base.clone()
            },
            top_rpm: 3000.0,
            target_rpm: 785.0,
        },
        RotorPreset {
            name: PARTIAL_RUB,
            system: RotorSystem {
                unbalance: 10e-6,
                gravity: 9.81,
                stator: Some(Stator {
                    clearance: 385e-6,
                    ..Default::default()
                }),
                ..base.clone()
            },
            top_rpm: 10_000.0,
            target_rpm: 4400.0,
        },
        RotorPreset {
            name: FULL_RUB,
            system: RotorSystem {
                stator: Some(Stator {
                    clearance: 30e-6,
                    friction: 0.3,
                    ..Default::default()
                }),
                ..base.clone()
            },
            top_rpm: 10_000.0,
            target_rpm: 2000.0,
        },
    ]
}

/// The presets the Jeffcott rotor page offers, in its order (`jeffcott_trials.PRESETS`): the overhung rotor a
/// 3 kg disk of radius 150 mm 100 mm past bearing B, on stiffer supports; the long shaft a 2 kg disk of radius
/// 80 mm on a 1 m steel shaft of 20 mm, on stiff supports.
pub fn jeffcott_presets() -> [RotorPreset; 5] {
    let base = RotorSystem::default();
    let anisotropic = Bearing {
        kx: 2e4,
        ky: 8e4,
        ..Default::default()
    };
    let (m, r) = (3.0, 0.15);
    let overhung = Bearing {
        kx: 2e5,
        ky: 2e5,
        cx: 400.0,
        cy: 400.0,
        ..Default::default()
    };
    let (m2, r2) = (2.0, 0.08);
    let long = Bearing {
        kx: 1e6,
        ky: 1e6,
        cx: 200.0,
        cy: 200.0,
        mass: 0.5,
        ..Default::default()
    };
    [
        RotorPreset {
            name: CLASSIC,
            system: base.clone(),
            top_rpm: 10_000.0,
            target_rpm: 1000.0,
        },
        RotorPreset {
            name: OFF_CENTER,
            system: RotorSystem {
                position: 0.3,
                ..base.clone()
            },
            top_rpm: 10_000.0,
            target_rpm: 1000.0,
        },
        RotorPreset {
            name: ANISOTROPIC,
            system: RotorSystem {
                bearing_a: anisotropic,
                bearing_b: anisotropic,
                ..base.clone()
            },
            top_rpm: 5000.0,
            target_rpm: 1500.0,
        },
        RotorPreset {
            name: OVERHUNG,
            system: RotorSystem {
                position: 1.2,
                disc_mass: m,
                ip: m * r * r / 2.0,
                id: m * r * r / 4.0,
                bearing_a: overhung,
                bearing_b: overhung,
                unbalance: 60e-6,
                ..base.clone()
            },
            top_rpm: 5000.0,
            target_rpm: 1000.0,
        },
        RotorPreset {
            name: LONG,
            system: RotorSystem {
                length: 1.0,
                diameter: 0.02,
                position: 0.3,
                disc_mass: m2,
                ip: m2 * r2 * r2 / 2.0,
                id: m2 * r2 * r2 / 4.0,
                bearing_a: long,
                bearing_b: long,
                density: STEEL,
                ..base
            },
            top_rpm: 10_000.0,
            target_rpm: 2500.0,
        },
    ]
}

/// The rotors the Bearings page offers (`bearings_trials.PRESETS`): the Jeffcott rotor horizontal in plain journal
/// bearings, their films' whole force, and floating in active magnetic bearings (`MAGNETIC_PRESET`).
pub fn bearings_presets() -> [RotorPreset; 2] {
    let journal = Bearing {
        film: Some(JournalBearing::default()),
        ..Default::default()
    };
    let magnet = Bearing {
        magnet: Some(MagneticBearing::default()),
        ..Default::default()
    };
    let base = RotorSystem::default();
    [
        RotorPreset {
            name: JOURNAL,
            system: RotorSystem {
                bearing_a: journal,
                bearing_b: journal,
                gravity: 9.81,
                nonlinear_films: true,
                ..base.clone()
            },
            top_rpm: 10_000.0,
            target_rpm: 2500.0,
        },
        RotorPreset {
            name: MAGNETIC,
            system: RotorSystem {
                bearing_a: magnet,
                bearing_b: magnet,
                gravity: 9.81,
                ..base
            },
            top_rpm: 10_000.0,
            target_rpm: 3000.0,
        },
    ]
}

/// The preset of that name, the Jeffcott page's, Rotor stability's or Bearings' (the classic rotor if there's none).
pub fn preset(name: &str) -> RotorPreset {
    let all: Vec<RotorPreset> = jeffcott_presets()
        .into_iter()
        .chain(stability_presets())
        .chain(bearings_presets())
        .collect();
    all.iter().find(|p| p.name == name).unwrap_or(&all[0]).clone()
}

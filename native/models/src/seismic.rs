//! Seismic response-spectrum analysis of the chain as a shear building. The Python's `core/seismic.py`, checked
//! against it by `tests/golden/seismic.json`.
//!
//! The chain is a building: m1 the first floor on the ground through k1, each spring a story's shear stiffness.
//! `design_sa` is an elastic design spectrum in the European code's shape; `modal` gives each mode's period,
//! participation, effective mass and peak floor displacements, story drifts and shears from it; `combine` adds the
//! modes' peaks by ABS, SRSS, NRL or CQC (Der Kiureghian's correlation). `accelerogram` synthesizes a ground motion
//! whose spectrum matches the design one (`records`: seven, at 1 g, scaled by the PGA); `on_bearings` stands a
//! building on a slab on bearings.
//!
//! A mode's sign is LAPACK's in the Python and `normal_modes`' here: φ and Γ may differ in sign, everything the page
//! shows (Γ²φ, the peaks) doesn't. The records' phases are the app's generator's (`practice::Rng`), as the Python's
//! are (`core/xoshiro.py`).

use crate::Result;
use crate::chain::ChainSystem;
use crate::modal::normal_modes;
use crate::oscillator::TWO_PI;
use crate::practice::Rng;
use crate::presets::{modal_mass, with_absorber};
use crate::random_vibration::G;
use crate::shock::{Pulse, Record, srs};
use vib_kernels::linalg::Mat;

/// Ground types (Type 1 spectrum): the name, S, T_B, T_C, T_D (s).
pub const GROUND: [(&str, [f64; 4]); 5] = [
    ("A (rock)", [1.0, 0.15, 0.4, 2.0]),
    ("B (dense sand, stiff clay)", [1.2, 0.15, 0.5, 2.0]),
    ("C (medium-dense soil)", [1.15, 0.20, 0.6, 2.0]),
    ("D (loose soil)", [1.35, 0.20, 0.8, 2.0]),
    ("E (soft layer on rock)", [1.4, 0.15, 0.5, 2.0]),
];

pub const SYNTH_FREQS: usize = 72;
pub const SYNTH_BAND: (f64, f64) = (0.2, 25.0);
pub const SYNTH_ROUNDS: usize = 15;
pub const RECORD_FS: f64 = 100.0;
pub const RISE: f64 = 2.0;
pub const STRONG: f64 = 10.0;
pub const DECAY: f64 = 0.4;
pub const RECORD_LENGTH: f64 = 22.0;
pub const RECORDS: usize = 7;

fn eig_first(system: &ChainSystem) -> Result<f64> {
    let (m, _, k) = system.matrices();
    let (w2, _) = normal_modes(&k, &m, None, false)?;
    Ok(w2[0].max(0.0).sqrt())
}

/// A uniform shear building: `storeys` floors of `mass` kg on stories of `stiffness` N/m, its dampers in proportion
/// to the springs so mode 1 has ζ₁.
pub fn building(storeys: usize, mass: f64, stiffness: f64, zeta1: f64) -> Result<ChainSystem> {
    let w = eig_first(&ChainSystem::uniform(storeys, mass, stiffness, 0.0)?)?;
    ChainSystem::uniform(storeys, mass, stiffness, 2.0 * zeta1 * stiffness / w)
}

/// A light appendage (a rooftop tank) on the top floor, `ratio` of mode 1's modal mass there, tuned to mode 1 and
/// undamped.
pub fn with_tank(system: &ChainSystem, ratio: f64) -> Result<ChainSystem> {
    let lin = system.linear();
    let f1 = eig_first(&lin)? / TWO_PI;
    with_absorber(system, ratio * modal_mass(&lin, 0, lin.n() - 1)?, f1, 0.0)
}

/// The building on a `slab` (kg) on bearings of `stiffness` (N/m) at `zeta` of the whole building on them.
pub fn on_bearings(system: &ChainSystem, slab: f64, stiffness: f64, zeta: f64) -> Result<ChainSystem> {
    let total = system.masses().iter().sum::<f64>() + slab;
    let c = 2.0 * zeta * (stiffness * total).sqrt();
    let pre = |v: f64, rest: &[f64]| -> Vec<f64> { [v].into_iter().chain(rest.iter().copied()).collect() };
    ChainSystem::new(
        pre(slab, system.masses()),
        pre(stiffness, system.stiffness()),
        pre(c, system.damping()),
        vec![0.0; system.n() + 1],
        1.0,
    )
}

/// The design spectrum (`Design`): peak ground acceleration a_g (in g), ground type (an index of GROUND), ζ.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Design {
    pub pga_g: f64,
    pub ground: usize,
    pub zeta: f64,
}

impl Default for Design {
    fn default() -> Self {
        Design {
            pga_g: 0.3,
            ground: 2,
            zeta: 0.05,
        }
    }
}

impl Design {
    /// The damping correction √(10/(5 + ζ%)), at least 0.55.
    pub fn eta(&self) -> f64 {
        0.55f64.max((10.0 / (5.0 + 100.0 * self.zeta)).sqrt())
    }

    pub fn corners(&self) -> [f64; 4] {
        GROUND[self.ground].1
    }
}

/// S_a(T) in m/s²: a_g S [1 + T/T_B (2.5η − 1)] up to T_B, a_g S 2.5η to T_C, × T_C/T to T_D, × T_C T_D/T².
pub fn design_sa(design: &Design, t: f64) -> f64 {
    let [s, tb, tc, td] = design.corners();
    let ag = design.pga_g * G * s;
    let plateau = 2.5 * design.eta();
    let sa = if t < tb {
        1.0 + t / tb * (plateau - 1.0)
    } else if t <= tc {
        plateau
    } else if t <= td {
        plateau * tc / t
    } else {
        plateau * tc * td / (t * t)
    };
    ag * sa
}

/// Mode by mode (`Modal`): f (Hz), T (s), φ (mass-normalized, a column a mode), Γ, effective mass, S_a, and the
/// peaks: floor displacements (floors × modes), story drifts, story shears, base shear.
#[derive(Clone)]
pub struct Modal {
    pub f: Vec<f64>,
    pub period: Vec<f64>,
    pub phi: Mat,
    pub gamma: Vec<f64>,
    pub effective_mass: Vec<f64>,
    pub sa: Vec<f64>,
    pub displacement: Vec<Vec<f64>>, // [floor][mode]
    pub drift: Vec<Vec<f64>>,
    pub shear: Vec<Vec<f64>>,
    pub base_shear: Vec<f64>,
    pub total_mass: f64,
}

impl Modal {
    pub fn mass_share(&self) -> Vec<f64> {
        self.effective_mass.iter().map(|m| m / self.total_mass).collect()
    }
}

pub fn modal(system: &ChainSystem, design: &Design) -> Result<Modal> {
    let lin = system.linear();
    let (m, _, k) = lin.matrices();
    let (w2, phi) = normal_modes(&k, &m, None, false)?;
    let n = lin.n();
    let masses = lin.masses();
    let w: Vec<f64> = w2.iter().map(|v| v.max(0.0).sqrt()).collect();
    let gamma: Vec<f64> = (0..n).map(|j| (0..n).map(|i| phi.at(i, j) * masses[i]).sum()).collect();
    let meff: Vec<f64> = gamma.iter().map(|g| g * g).collect();
    let period: Vec<f64> = w.iter().map(|w| TWO_PI / w).collect();
    let sa: Vec<f64> = period.iter().map(|t| design_sa(design, *t)).collect();
    let d: Vec<f64> = (0..n).map(|j| gamma[j] * sa[j] / w2[j]).collect();
    let u: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| phi.at(i, j) * d[j]).collect()).collect();
    let drift: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| u[i][j] - if i > 0 { u[i - 1][j] } else { 0.0 })
                .collect()
        })
        .collect();
    let forces: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| masses[i] * phi.at(i, j) * gamma[j] * sa[j]).collect())
        .collect();
    let mut shear = vec![vec![0.0; n]; n];
    for j in 0..n {
        let mut sum = 0.0;
        for i in (0..n).rev() {
            sum += forces[i][j];
            shear[i][j] = sum;
        }
    }
    Ok(Modal {
        f: w.iter().map(|w| w / TWO_PI).collect(),
        period,
        phi,
        gamma,
        effective_mass: meff,
        sa,
        base_shear: shear[0].clone(),
        displacement: u,
        drift,
        shear,
        total_mass: masses.iter().sum(),
    })
}

/// A modal combination rule (`Rule`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rule {
    Abs,
    Srss,
    Nrl,
    Cqc,
}

pub const RULES: [Rule; 4] = [Rule::Abs, Rule::Srss, Rule::Nrl, Rule::Cqc];

impl Rule {
    pub fn name(self) -> &'static str {
        match self {
            Rule::Abs => "ABS",
            Rule::Srss => "SRSS",
            Rule::Nrl => "NRL",
            Rule::Cqc => "CQC",
        }
    }

    pub fn from_name(name: &str) -> Option<Rule> {
        RULES.into_iter().find(|r| r.name() == name)
    }
}

/// Der Kiureghian's ρ_ij for white noise, every mode at damping ζ (`zeta[i]`).
pub fn correlation(f: &[f64], zeta: &[f64]) -> Vec<Vec<f64>> {
    (0..f.len())
        .map(|i| {
            (0..f.len())
                .map(|j| {
                    let (zi, zj) = (zeta[i], zeta[j]);
                    let r = f[j] / f[i];
                    let num = 8.0 * (zi * zj).sqrt() * (zi + r * zj) * r.powf(1.5);
                    let den =
                        (1.0 - r * r).powi(2) + 4.0 * zi * zj * r * (1.0 + r * r) + 4.0 * (zi * zi + zj * zj) * r * r;
                    num / den
                })
                .collect()
        })
        .collect()
}

/// Each output's (rows) combined peak from the modes' (columns).
pub fn combine(peaks: &[Vec<f64>], rule: Rule, rho: Option<&[Vec<f64>]>) -> Result<Vec<f64>> {
    peaks
        .iter()
        .map(|row| {
            let sq: f64 = row.iter().map(|p| p * p).sum();
            Ok(match rule {
                Rule::Abs => row.iter().map(|p| p.abs()).sum(),
                Rule::Srss => sq.sqrt(),
                Rule::Nrl => {
                    let top = row.iter().fold(0.0f64, |m, p| m.max(p.abs()));
                    top + (sq - top * top).max(0.0).sqrt()
                }
                Rule::Cqc => {
                    let rho = rho.ok_or("CQC needs the modes' correlation")?;
                    let mut s = 0.0;
                    for (i, pi) in row.iter().enumerate() {
                        for (j, pj) in row.iter().enumerate() {
                            s += pi * rho[i][j] * pj;
                        }
                    }
                    s.max(0.0).sqrt()
                }
            })
        })
        .collect()
}

// ------------------------------------------------------------- a ground motion to the spectrum
/// A ground motion (`Accelerogram`): a (m/s²) at RECORD_FS; the components' frequencies and its S_a there.
#[derive(Clone, Debug, PartialEq)]
pub struct Accelerogram {
    pub t: Vec<f64>,
    pub a: Vec<f64>,
    pub fs: f64,
    pub f: Vec<f64>,
    pub spectrum: Vec<f64>,
}

impl Accelerogram {
    pub fn record(&self) -> Record {
        Record::new(Pulse::default(), self.fs, self.a.clone(), None)
    }
}

pub fn envelope(t: f64) -> f64 {
    if t < RISE {
        (t / RISE).powi(2)
    } else if t <= STRONG {
        1.0
    } else {
        (-DECAY * (t - STRONG)).exp()
    }
}

/// `np.geomspace(lo, hi, n)`.
pub fn geomspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    let (a, b) = (lo.log10(), hi.log10());
    (0..n)
        .map(|i| {
            if i == 0 {
                lo
            } else if i == n - 1 {
                hi
            } else {
                10f64.powf(a + (b - a) * i as f64 / (n - 1) as f64)
            }
        })
        .collect()
}

/// A ground motion whose ζ-damped spectrum matches the design spectrum: SYNTH_FREQS sines at random phases under a
/// rise–strong–decay envelope, each sine's amplitude scaled round after round by the target over the spectrum at
/// its frequency.
pub fn accelerogram(design: &Design, seed: u64) -> Result<Accelerogram> {
    let mut rng = Rng::new(seed);
    let fs = RECORD_FS;
    let count = (RECORD_LENGTH * fs) as usize;
    let t: Vec<f64> = (0..count).map(|i| i as f64 / fs).collect();
    let f = geomspace(SYNTH_BAND.0, SYNTH_BAND.1, SYNTH_FREQS);
    let phase: Vec<f64> = (0..f.len()).map(|_| TWO_PI * rng.uniform()).collect();
    let target: Vec<f64> = f.iter().map(|f| design_sa(design, 1.0 / f)).collect();
    let mut amp: Vec<f64> = target.iter().map(|t| 0.2 * t).collect();
    let env: Vec<f64> = t.iter().map(|t| envelope(*t)).collect();
    let waves: Vec<Vec<f64>> = (0..f.len())
        .map(|i| t.iter().map(|tt| (TWO_PI * f[i] * tt + phase[i]).sin()).collect())
        .collect();
    let mut best: Option<(f64, Vec<f64>, Vec<f64>)> = None;
    for _ in 0..SYNTH_ROUNDS {
        let a: Vec<f64> = (0..count)
            .map(|k| env[k] * amp.iter().zip(&waves).map(|(c, w)| c * w[k]).sum::<f64>())
            .collect();
        let sa = srs(&Record::new(Pulse::default(), fs, a.clone(), None), &f, design.zeta)?.maximax();
        let worst = sa
            .iter()
            .zip(&target)
            .fold(0.0f64, |m, (s, t)| m.max((s / t).ln().abs()));
        if best.as_ref().is_none_or(|b| worst < b.0) {
            best = Some((worst, a, sa.clone()));
        }
        for ((c, t), s) in amp.iter_mut().zip(&target).zip(&sa) {
            *c *= (t / s).powf(0.8);
        }
    }
    let (_, a, sa) = best.ok_or("no synthesis round")?;
    Ok(Accelerogram {
        t,
        a,
        fs,
        f,
        spectrum: sa,
    })
}

/// `count` ground motions to the design spectrum (seeds 1 … count), made at a_g = 1 g and scaled: the synthesis is
/// linear in a_g. A caller keeps them while only the building changes (they depend on the spectrum alone).
pub fn records(design: &Design, count: usize) -> Result<Vec<Accelerogram>> {
    let unit = Design { pga_g: 1.0, ..*design };
    let s = design.pga_g;
    (1..=count as u64)
        .map(|seed| {
            let g = accelerogram(&unit, seed)?;
            Ok(Accelerogram {
                a: g.a.iter().map(|v| v * s).collect(),
                spectrum: g.spectrum.iter().map(|v| v * s).collect(),
                ..g
            })
        })
        .collect()
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Rule, Rule::from_name);

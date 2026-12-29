//! Variability's state, `view_models/variability.py`'s `VariabilityState`, `resolve`, `ring`, `deltas`, `drive`,
//! `live`, `configure`, `rolled` and `with_blade`: Defaults, the trials and the problems share the state. The chain
//! the Scatter tab scatters (empty: the one the page follows) and its scatter (each property's coefficient of
//! variation, how many chains); the ring (blades, coupling, mistuning, the pattern's seed, or a pattern set by hand),
//! the engine-order drive (its order, its frequency, or a sweep through the band), the picked blade, the mode the Ring
//! modes tab draws, the run's speed and the tab. `resolve` puts its counts within the ring and turns its relative
//! settings (the frequency left to the engine order's tuned resonance) into numbers. The trials themselves, their
//! notes and predictions are the export's (`native/data/variability_page.json`).

use crate::chain::ChainSystem;
use crate::live_ring::{Drive, LiveRing};
use crate::variability::{Ring, Scatter, forced, sweep_grid};
use crate::{Result, variability};

pub const TAB_SCATTER: usize = 0;
pub const TAB_MODES: usize = 1;
pub const TAB_FORCED: usize = 2;
pub const TAB_THEORY: usize = 3;
pub const SPEEDS: [f64; 5] = [0.3, 1.0, 3.0, 10.0, 30.0];
pub const FORCE: f64 = 1.0; // N on each blade
pub const SWEEP_RATE: f64 = 0.01; // Hz/s: slow beside the half-power band over a time constant
pub const MAX_BLADES: usize = 48;

/// The page's state, and a trial (see the module).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct VariabilityState {
    pub name: String,
    pub note: String,
    pub masses: Vec<f64>, // the chain; empty: the one the page follows
    pub springs: Vec<f64>,
    pub dampers: Vec<f64>,
    pub mass: f64, // the chain's scatter, CoV %
    pub stiffness: f64,
    pub damping: f64,
    pub count: usize, // chains drawn
    pub blades: usize,
    pub coupling: f64,     // k_c / k, %
    pub mistuning: f64,    // the blades' k, CoV %
    pub seed: u64,         // the pattern's
    pub pattern: Vec<f64>, // each blade's k change, %, set by hand (empty: drawn at `mistuning`, `seed`)
    pub engine_order: i64,
    pub hz: Option<f64>, // the drive's; None: the engine order's tuned resonance
    pub sweep: bool,     // sweep through the band at SWEEP_RATE instead of dwelling at `hz`
    pub blade: usize,    // the picked blade, from 0
    pub mode: usize,     // the Ring modes tab's, from 1
    pub tab: usize,
    pub speed: f64,
}

impl Default for VariabilityState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            masses: vec![],
            springs: vec![],
            dampers: vec![],
            mass: 0.0,
            stiffness: 5.0,
            damping: 0.0,
            count: 200,
            blades: 12,
            coupling: 5.0,
            mistuning: 0.0,
            seed: 1,
            pattern: vec![],
            engine_order: 3,
            hz: None,
            sweep: false,
            blade: 0,
            mode: 1,
            tab: TAB_SCATTER,
            speed: 3.0,
        }
    }
}

impl VariabilityState {
    /// The state's chain, or None if it leaves it to the page.
    pub fn chain(&self) -> Option<ChainSystem> {
        if self.masses.is_empty() {
            return None;
        }
        let n = self.masses.len();
        ChainSystem::new(
            self.masses.clone(),
            self.springs.clone(),
            self.dampers.clone(),
            vec![0.0; n],
            1.0,
        )
        .ok()
    }

    /// The state with `system`'s masses, springs and dampers.
    pub fn with_system(&self, system: &ChainSystem) -> Self {
        Self {
            masses: system.masses().to_vec(),
            springs: system.stiffness().to_vec(),
            dampers: system.damping().to_vec(),
            ..self.clone()
        }
    }

    /// The resolved state's drive frequency (Hz).
    pub fn freq(&self) -> f64 {
        self.hz.expect("resolved")
    }
}

/// Python's `round(x, 3)`: to three places, the decimal that's nearest the binary value.
fn round3(x: f64) -> f64 {
    format!("{x:.3}").parse().expect("a number")
}

pub fn ring(s: &VariabilityState) -> Ring {
    Ring {
        blades: s.blades,
        coupling: s.coupling / 100.0,
        mistuning: s.mistuning / 100.0,
        seed: s.seed,
        ..Ring::default()
    }
}

/// Each blade's stiffness factor − 1: the hand-set pattern, or the one drawn at the mistuning.
pub fn deltas(s: &VariabilityState) -> Vec<f64> {
    if s.pattern.len() == s.blades {
        return s.pattern.iter().map(|v| v / 100.0).collect();
    }
    ring(s).deltas()
}

/// The tuned ring's resonance an engine order drives: its nodal-diameter-E mode, f√(1 + 4(k_c/k) sin²(πE/N)).
pub fn engine_hz(r: &Ring, engine_order: i64) -> f64 {
    let s = (std::f64::consts::PI * engine_order as f64 / r.blades as f64).sin();
    r.blade_hz() * (1.0 + 4.0 * r.coupling * s * s).sqrt()
}

/// The state within its ring: the counts clamped, a pattern of the wrong length dropped, the frequency in Hz.
pub fn resolve(s: &VariabilityState) -> VariabilityState {
    let blades = s.blades.clamp(2, MAX_BLADES);
    let mut out = VariabilityState {
        blades,
        engine_order: s.engine_order.clamp(0, (blades / 2) as i64),
        blade: s.blade.min(blades - 1),
        mode: s.mode.clamp(1, blades),
        pattern: if s.pattern.len() == blades {
            s.pattern.clone()
        } else {
            vec![]
        },
        ..s.clone()
    };
    if out.hz.is_none() {
        out.hz = Some(round3(engine_hz(&ring(&out), out.engine_order)));
    }
    out
}

/// Where a sweep starts and stops: the tuned band, widened for the mistuning (the Forced tab's).
pub fn sweep_span(r: &Ring) -> (f64, f64) {
    let f = sweep_grid(r, 2);
    (f[0], f[1])
}

pub fn drive(s: &VariabilityState) -> Drive {
    let r = ring(s);
    let (lo, hi) = sweep_span(&r);
    let hz = s.hz.unwrap_or_else(|| engine_hz(&r, s.engine_order));
    if s.sweep {
        return Drive {
            engine_order: s.engine_order,
            freq: lo,
            force: FORCE,
            sweep: SWEEP_RATE,
            to: hi,
        };
    }
    Drive {
        engine_order: s.engine_order,
        freq: hz,
        force: FORCE,
        sweep: 0.0,
        to: 0.0,
    }
}

pub fn live(s: &VariabilityState) -> Result<LiveRing> {
    LiveRing::new(ring(s), drive(s), Some(&deltas(s)))
}

/// The settings as the ring runs: its coupling and pattern, then the drive (a sweep already going goes on).
pub fn configure(run: &mut LiveRing, s: &VariabilityState) -> Result<()> {
    run.set_ring(ring(s), Some(&deltas(s)))?;
    let (target, now) = (drive(s), run.drive);
    if target.sweep > 0.0 && now.sweep > 0.0 && (target.engine_order, target.force) == (now.engine_order, now.force) {
        run.drive = Drive { to: target.to, ..now }; // the band widened or narrowed with the mistuning: on to its new end
        return Ok(());
    }
    run.set_drive(target);
    Ok(())
}

/// Another pattern at the same mistuning.
pub fn rolled(s: &VariabilityState) -> VariabilityState {
    VariabilityState {
        seed: s.seed + 1,
        pattern: vec![],
        ..s.clone()
    }
}

/// Blade j's stiffness change set (%): the pattern, by hand from now.
pub fn with_blade(s: &VariabilityState, j: usize, change: f64) -> VariabilityState {
    let n = s.blades;
    let mut pattern: Vec<f64> = deltas(s).iter().map(|d| 100.0 * d).collect();
    pattern[j % n] = change;
    VariabilityState {
        pattern,
        blade: j % n,
        ..s.clone()
    }
}

/// A pattern's scatter, %: the RMS of its stiffness changes.
pub fn pattern_cov(d: &[f64]) -> f64 {
    100.0 * (d.iter().map(|v| v * v).sum::<f64>() / d.len() as f64).sqrt()
}

/// The tuned ring's steady amplitude at `hz` (every blade alike), m/N.
pub fn tuned_amplitude(r: &Ring, engine_order: i64, hz: f64) -> f64 {
    forced(r, engine_order, &[hz], &vec![0.0; r.blades])[0][0]
}

/// The tuned ring's steady peak over a sweep's span, m/N.
pub fn tuned_peak(r: &Ring, engine_order: i64) -> f64 {
    let ring = Ring {
        seed: 1,
        mass: 1.0,
        stiffness: 1e4,
        ..*r
    };
    let x = forced(
        &ring,
        engine_order,
        &sweep_grid(&ring, variability::SWEEP),
        &vec![0.0; r.blades],
    );
    x.iter().flatten().fold(f64::NEG_INFINITY, |a, v| a.max(*v))
}

pub fn scatter(s: &VariabilityState) -> Scatter {
    Scatter {
        mass: s.mass / 100.0,
        stiffness: s.stiffness / 100.0,
        damping: s.damping / 100.0,
    }
}

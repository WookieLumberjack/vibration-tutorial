//! The Simulation & modal analysis page's state: `view_models/simulation.py`'s `SimTrial` and the functions that turn
//! it into the chain and the force and back (`chain`, `force_settings`, `preset`, `setup`, `state_of`). The trials'
//! own states, with their names, notes and predictions, are in `native/data/sim_page.json`.

use crate::Result;
use crate::chain::ChainSystem;
use crate::forcing::{ForceKind, ForceSettings};
use crate::presets::{Preset, presets};

/// The strip chart's coordinates, as `SimTrial::coords`.
pub const COORDS: [&str; 4] = ["Physical", "Modal", "Energy", "Element forces"];
pub const COORD_PHYSICAL: usize = 0;
pub const COORD_MODAL: usize = 1;
pub const COORD_ENERGY: usize = 2;
pub const COORD_FORCES: usize = 3;
/// The run's speeds, as `SimTrial::speed`.
pub const SPEEDS: [f64; 6] = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0];

/// The page's state (`simulation.SimTrial`): the chain element by element (or a preset's), the force or ground
/// motion, and how the page shows it.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct SimTrial {
    pub name: String,
    pub note: String,
    pub masses: Vec<f64>, // the chain, element by element; empty: the uniform one of `n`
    pub springs: Vec<f64>,
    pub dampers: Vec<f64>,
    pub preset: String, // a preset's name (or the start of it)
    pub n: usize,
    pub damping: Vec<(usize, f64)>, // (element, c) changed on the chain
    pub friction: f64,              // N on every mass
    pub state_space: bool,
    #[cfg_attr(feature = "serde", serde(deserialize_with = "coords_index"))]
    pub coords: usize, // `COORDS`
    pub by_mode: bool,
    pub speed: f64,
    pub window: f64, // s of plot
    pub release: Option<usize>,
    pub amplitude: f64, // mm, a release's
    pub animate: bool,
    pub tune: usize, // the mode to tune the harmonic force to (1-based), 0 to leave it
    pub kind: Option<ForceKind>,
    pub sweep: Option<(f64, f64, f64)>, // a chirp's start, end (Hz) and time (s)
    pub base: Option<(f64, f64)>,       // ground motion: amplitude (mm) and frequency (Hz)
    pub apply: bool,
    pub frf_tab: bool,
    pub damping_tab: bool,
    pub swept: usize, // the Damping tab's damper (0-based)
    pub curves: bool,
    pub target: Option<usize>,
    pub freq_hz: Option<f64>,
    pub force: Option<f64>, // N
}

impl Default for SimTrial {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            masses: Vec::new(),
            springs: Vec::new(),
            dampers: Vec::new(),
            preset: String::new(),
            n: 4,
            damping: Vec::new(),
            friction: 0.0,
            state_space: false,
            coords: COORD_PHYSICAL,
            by_mode: false,
            speed: 1.0,
            window: 10.0,
            release: None,
            amplitude: 20.0,
            animate: false,
            tune: 0,
            kind: None,
            sweep: None,
            base: None,
            apply: false,
            frf_tab: false,
            damping_tab: false,
            swept: 0,
            curves: false,
            target: None,
            freq_hz: None,
            force: None,
        }
    }
}

impl SimTrial {
    /// The state with `system` as its chain (`ChainFields.with_system`).
    pub fn with_system(&self, system: &ChainSystem) -> Self {
        Self {
            masses: system.masses().to_vec(),
            springs: system.stiffness().to_vec(),
            dampers: system.damping().to_vec(),
            ..self.clone()
        }
    }
}

/// A force kind's name in the Python (`ForceKind[...]`).
pub fn kind_key(kind: ForceKind) -> &'static str {
    match kind {
        ForceKind::Step => "STEP",
        ForceKind::Harmonic => "HARMONIC",
        ForceKind::Pulse => "PULSE",
        ForceKind::Chirp => "CHIRP",
    }
}

pub fn kind_from_key(key: &str) -> Option<ForceKind> {
    Some(match key {
        "STEP" => ForceKind::Step,
        "HARMONIC" => ForceKind::Harmonic,
        "PULSE" => ForceKind::Pulse,
        "CHIRP" => ForceKind::Chirp,
        _ => return None,
    })
}

/// The chain a trial (not a preset) sets up: the uniform one of `n` masses, or its own elements, then its dampers
/// changed and its friction (`simulation.chain`).
pub fn chain(t: &SimTrial) -> Result<ChainSystem> {
    let n = if t.masses.is_empty() { t.n } else { t.masses.len() };
    let pick = |given: &[f64], default: f64| -> Vec<f64> {
        if given.is_empty() {
            vec![default; n]
        } else {
            given.to_vec()
        }
    };
    let mut damping = pick(&t.dampers, 2.0);
    for &(i, c) in &t.damping {
        damping[i] = c;
    }
    ChainSystem::new(
        pick(&t.masses, 1.0),
        pick(&t.springs, 400.0),
        damping,
        vec![t.friction; n],
        1.0,
    )
}

/// The force (or ground motion) a trial sets up on a chain of `n` masses (`simulation.force_settings`).
pub fn force_settings(t: &SimTrial, n: usize) -> ForceSettings {
    let mut s = ForceSettings {
        target: t.target.unwrap_or(n - 1),
        ..ForceSettings::default()
    };
    if let Some(f) = t.freq_hz {
        s.freq_hz = f;
    }
    if let Some(a) = t.force {
        s.amplitude = a;
    }
    if let Some(k) = t.kind {
        s.kind = k;
    }
    if let Some((start, end, time)) = t.sweep {
        s.sweep_start_hz = start;
        s.sweep_end_hz = end;
        s.sweep_time = time;
    }
    if let Some((mm, hz)) = t.base {
        s.base = true;
        s.base_amplitude = mm * 1e-3;
        s.freq_hz = hz;
    }
    s
}

/// The preset a trial loads (by its name or the start of it), or None (`simulation.preset`).
pub fn preset(t: &SimTrial) -> Result<Option<Preset>> {
    if t.preset.is_empty() {
        return Ok(None);
    }
    Ok(presets()?.into_iter().find(|p| p.name.starts_with(&t.preset)))
}

/// The chain and the force a trial sets up: its preset's, or its own (`simulation.setup`).
pub fn setup(t: &SimTrial) -> Result<(ChainSystem, ForceSettings)> {
    if let Some(p) = preset(t)? {
        return Ok((p.system, p.force));
    }
    let system = chain(t)?;
    let n = system.n();
    Ok((system, force_settings(t, n)))
}

/// The page's state: its chain and force, on `shown` (how the page shows it) (`simulation.state_of`).
pub fn state_of(system: &ChainSystem, s: &ForceSettings, shown: &SimTrial) -> SimTrial {
    SimTrial {
        name: String::new(),
        note: String::new(),
        n: system.n(),
        friction: system.friction().iter().fold(f64::NEG_INFINITY, |m, &f| m.max(f)),
        kind: Some(s.kind),
        sweep: (s.kind == ForceKind::Chirp).then_some((s.sweep_start_hz, s.sweep_end_hz, s.sweep_time)),
        base: s.base.then_some((1e3 * s.base_amplitude, s.freq_hz)),
        target: Some(s.target),
        freq_hz: Some(s.freq_hz),
        force: Some(s.amplitude),
        ..shown.with_system(system)
    }
}

/// A trial's coordinates, which the export writes by name (`COORDS`): its place in the list, 0 if it isn't one.
#[cfg(feature = "serde")]
fn coords_index<'de, D: serde::Deserializer<'de>>(d: D) -> core::result::Result<usize, D::Error> {
    let name = <Option<String> as serde::Deserialize>::deserialize(d)?;
    Ok(COORDS.iter().position(|c| name.as_deref() == Some(*c)).unwrap_or(0))
}

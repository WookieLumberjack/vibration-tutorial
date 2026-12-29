//! The Rotor builder page's state, `view_models/rotor_builder.py`'s `BuilderState` (its trials, problems and
//! Defaults share it), and the trials' rotors, `course/rotor_builder_trials.py`'s: the problems set them up too.
//! The trials themselves, their notes and predictions are the export's (`native/data/rotor_builder_page.json`).
//!
//! Working on it: the rotors mirror the Python's, checked through `tests/golden/rotor_builder_model.json` (every
//! one's mesh, matrices and modes) and `builder_views.json` (the page's panels on each trial).

use crate::fluid_bearing::JournalBearing;
use crate::frame::STEEL;
use crate::magnetic_bearing::MagneticBearing;
use crate::rotor_builder::{
    Bearing, BearingKind, DISC_LIBRARY, Pedestal, RPM, Rotor, Seal, Section, Selection, assemble, modes, pinned_ends,
    uniform,
};

pub const TAB_CAMPBELL: usize = 0;
pub const TAB_RESPONSE: usize = 1;
pub const TAB_ASSEMBLY: usize = 2;
pub const TABS: [&str; 3] = ["Campbell", "Response", "Assembly"];

/// The matrix the Assembly tab shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Matrix {
    K,
    M,
    C,
    G,
}

crate::plain_by_name!(Matrix, |n: &str| MATRICES.into_iter().find(|m| m.name() == n));

pub const MATRICES: [Matrix; 4] = [Matrix::K, Matrix::M, Matrix::C, Matrix::G];

impl Matrix {
    /// Its name in the box.
    pub fn value(self) -> &'static str {
        match self {
            Matrix::K => "Stiffness K(Ω)",
            Matrix::M => "Mass M",
            Matrix::C => "Damping C(Ω)",
            Matrix::G => "Gyroscopic G",
        }
    }

    /// Its symbol (the Python's enum key).
    pub fn name(self) -> &'static str {
        match self {
            Matrix::K => "K",
            Matrix::M => "M",
            Matrix::C => "C",
            Matrix::G => "G",
        }
    }
}

/// How a trial (or Defaults) sets the rotor going.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    /// Still; Start runs it up to the speed.
    Rest,
    RunUp,
    /// Turning at the speed from the start, its unbalance setting it whirling.
    Speed,
    /// At speed, whirling in the mode picked.
    Mode,
}

crate::plain_by_name!(Start, |n: &str| STARTS.into_iter().find(|s| s.name() == n));

pub const STARTS: [Start; 4] = [Start::Rest, Start::RunUp, Start::Speed, Start::Mode];

impl Start {
    pub fn value(self) -> &'static str {
        match self {
            Start::Rest => "At rest, waiting",
            Start::RunUp => "Run up from rest",
            Start::Speed => "At speed",
            Start::Mode => "In the mode picked",
        }
    }

    /// The Python's enum key.
    pub fn name(self) -> &'static str {
        match self {
            Start::Rest => "REST",
            Start::RunUp => "RUN_UP",
            Start::Speed => "SPEED",
            Start::Mode => "MODE",
        }
    }
}

/// The page's state (`BuilderState`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct BuilderState {
    pub name: String,
    pub note: String,
    #[cfg_attr(feature = "serde", serde(deserialize_with = "crate::plain::ignored"))] // read by the page (`trial`)
    pub rotor: Rotor,
    /// rpm: the speed it runs at, or heads for.
    pub rpm: f64,
    /// rpm/s.
    pub ramp: f64,
    pub start: Start,
    /// The mode picked (from 0).
    pub mode: usize,
    pub tab: usize,
    /// The part tinted on the Assembly tab, its free body drawn.
    #[cfg_attr(feature = "serde", serde(deserialize_with = "crate::plain::ignored"))] // read by the page (`trial`)
    pub picked: Option<Selection>,
    pub matrix: Matrix,
    /// m: parts and cuts snap to it.
    pub grid: f64,
    /// rpm: the sweeps' top speed.
    pub top_rpm: f64,
    /// The node the Response tab plots (None: the first disk's).
    pub probe: Option<usize>,
}

impl Default for BuilderState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            rotor: Rotor::default(),
            rpm: 0.0,
            ramp: 500.0,
            start: Start::Mode,
            mode: 0,
            tab: TAB_CAMPBELL,
            picked: None,
            matrix: Matrix::K,
            grid: 0.05,
            top_rpm: 12000.0,
            probe: None,
        }
    }
}

// ------------------------------------------------------------------ the trials' rotors

fn rotor(sections: Vec<Section>) -> Rotor {
    Rotor {
        sections,
        ..Rotor::default()
    }
}

fn shaft(length: f64, diameter: f64) -> Vec<Section> {
    uniform(length, diameter, 4, 3, STEEL)
}

/// The steel shaft 1 m × 50 mm, nearly pinned.
pub fn uniform_shaft() -> Rotor {
    pinned_ends(&rotor(shaft(1.0, 0.05)), 1e12)
}

/// Half a meter × 100 mm, nearly pinned.
pub fn stubby() -> Rotor {
    pinned_ends(&rotor(shaft(0.5, 0.1)), 1e12)
}

/// The pinned shaft with a 300 × 40 mm steel disk a quarter along.
pub fn quarter_disc() -> Rotor {
    Rotor {
        discs: vec![DISC_LIBRARY[1].at(0.25)],
        ..uniform_shaft()
    }
}

/// The shaft without bearings.
pub fn free() -> Rotor {
    rotor(shaft(1.0, 0.05))
}

/// 20 MN/m bearings, lightly damped.
pub fn springs() -> Bearing {
    Bearing {
        z: 0.0,
        kxx: 2e7,
        kyy: 2e7,
        cxx: 500.0,
        cyy: 500.0,
        ..Bearing::default()
    }
}

fn at(b: Bearing, z: f64) -> Bearing {
    Bearing { z, ..b }
}

/// A titanium fan overhung on a 60 mm steel shaft.
pub fn overhung() -> Rotor {
    Rotor {
        sections: vec![
            Section::new(0.6, 0.06, 0.0, STEEL, 6),
            Section::new(0.2, 0.06, 0.0, STEEL, 2),
        ],
        discs: vec![DISC_LIBRARY[4].at(0.8)],
        bearings: vec![springs(), at(springs(), 0.6)],
        ..Rotor::default()
    }
}

/// A stepped rotor with two impellers and an overhung coupling hub.
pub fn compressor() -> Rotor {
    let bearing = |z| Bearing {
        z,
        kxx: 5e7,
        kyy: 5e7,
        cxx: 5e3,
        cyy: 5e3,
        ..Bearing::default()
    };
    Rotor {
        sections: vec![
            Section::new(0.15, 0.06, 0.0, STEEL, 2),
            Section::new(0.1, 0.08, 0.0, STEEL, 2),
            Section::new(0.4, 0.1, 0.04, STEEL, 4),
            Section::new(0.1, 0.08, 0.0, STEEL, 2),
            Section::new(0.15, 0.06, 0.0, STEEL, 2),
        ],
        discs: vec![
            DISC_LIBRARY[3].at(0.35),
            DISC_LIBRARY[3].at(0.55),
            DISC_LIBRARY[5].at(0.9),
        ],
        bearings: vec![bearing(0.2), bearing(0.7)],
        ..Rotor::default()
    }
}

pub const FILM: JournalBearing = JournalBearing {
    length: 0.03,
    diameter: 0.05,
    clearance: 50e-6,
    viscosity: 0.02,
    load: 0.0,
};

/// The shaft with a midspan disk in plain journal bearings.
pub fn films() -> Rotor {
    let film = |z| Bearing {
        z,
        kind: BearingKind::Film,
        film: FILM,
        ..Bearing::default()
    };
    Rotor {
        discs: vec![DISC_LIBRARY[1].at(0.5)],
        bearings: vec![film(0.0), film(1.0)],
        ..rotor(shaft(1.0, 0.05))
    }
}

pub fn magnet() -> MagneticBearing {
    MagneticBearing {
        gap: 0.5e-3,
        bias: 2.0,
        area: 6e-4,
        turns: 150,
        kp: 2e4,
        ki: 2e5,
        kd: 20.0,
        ..MagneticBearing::default()
    }
}

/// And in active magnetic bearings, with a little internal damping.
pub fn magnets() -> Rotor {
    let m = |z| Bearing {
        z,
        kind: BearingKind::Magnet,
        magnet: magnet(),
        ..Bearing::default()
    };
    Rotor {
        discs: vec![DISC_LIBRARY[1].at(0.5)],
        bearings: vec![m(0.0), m(1.0)],
        internal: 1e-6,
        ..rotor(shaft(1.0, 0.05))
    }
}

/// Stiff bearings and an annular seal a quarter along.
pub fn sealed() -> Rotor {
    Rotor {
        discs: vec![DISC_LIBRARY[1].at(0.5)],
        bearings: vec![springs(), at(springs(), 1.0)],
        seals: vec![Seal {
            z: 0.25,
            k: 2e6,
            c: 2e3,
            swirl: 0.5,
            mass: 0.0,
        }],
        ..free()
    }
}

/// `springs` damped 10 kN·s/m.
pub fn damped() -> Bearing {
    Bearing {
        cxx: 1e4,
        cyy: 1e4,
        ..springs()
    }
}

pub const HEAVY_PEDESTAL: Pedestal = Pedestal {
    mx: 150.0,
    my: 150.0,
    kx: 2.5e7,
    ky: 1.2e8,
    cx: 1e3,
    cy: 1e3,
};

/// The disk at 0.3 m on damped bearings in heavy pedestals.
pub fn on_pedestals() -> Rotor {
    Rotor {
        discs: vec![DISC_LIBRARY[1].at(0.3)],
        bearings: [0.0, 1.0]
            .iter()
            .map(|z| Bearing {
                pedestal: Some(HEAVY_PEDESTAL),
                ..at(damped(), *z)
            })
            .collect(),
        ..free()
    }
}

/// The midspan disk on damped bearings, the shaft's internal damping 100 µs.
pub fn internal() -> Rotor {
    Rotor {
        discs: vec![DISC_LIBRARY[1].at(0.5)],
        bearings: vec![damped(), at(damped(), 1.0)],
        internal: 1e-4,
        ..uniform_shaft()
    }
}

/// kg·m: the opening disk's unbalance.
pub const OPENING_UNBALANCE: f64 = 180e-6;
pub const OPENING_PEDESTAL: Pedestal = Pedestal {
    mx: 60.0,
    my: 60.0,
    kx: 1e7,
    ky: 4e7,
    cx: 2e3,
    cy: 2e3,
};

/// The page opens on this: the uniform shaft with a 300 mm disk at midspan, on damped bearings in pedestals.
pub fn opening_rotor() -> Rotor {
    let mut disc = DISC_LIBRARY[1].at(0.5);
    disc.unbalance = OPENING_UNBALANCE;
    Rotor {
        discs: vec![disc],
        bearings: [0.0, 1.0]
            .iter()
            .map(|z| Bearing {
                pedestal: Some(OPENING_PEDESTAL),
                ..at(damped(), *z)
            })
            .collect(),
        ..uniform_shaft()
    }
}

/// The page's opening state (and Defaults'): heading for 6000 rpm, at rest.
pub fn opening() -> BuilderState {
    BuilderState {
        rotor: opening_rotor(),
        rpm: 6000.0,
        start: Start::Rest,
        tab: TAB_RESPONSE,
        picked: Some(("disc", 0)),
        ..BuilderState::default()
    }
}

/// (f in Hz, ζ) of the rotor's slowest mode at `rpm` (its slowest forward or backward one if asked).
pub fn first_mode(rotor: &Rotor, rpm: f64, forward: Option<bool>) -> crate::Result<(f64, f64)> {
    let m = modes(&assemble(rotor)?, rpm * RPM, None)?;
    // NumPy's argmax of a mask: the first true, else 0
    let i = (0..m.hz.len())
        .position(|i| forward.is_none_or(|f| (m.whirl[i] > 0.0) == f))
        .unwrap_or(0);
    Ok((m.hz[i], m.zeta[i]))
}

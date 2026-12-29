//! Rigid body on mounts' state, `view_models/mounts.py`'s `MountsTrial`: Defaults, the trials and the problems share
//! it. The trials themselves, their notes and predictions are the export's (`native/data/mounts_page.json`); the page
//! keeps a trial's prediction beside its state.

use crate::rigid_mounts::{Body, Drive, Excitation, Layout, Sweep};

pub const TAB_FREQUENCIES: usize = 0;
pub const TAB_CENTRE: usize = 1;
pub const TAB_FORCE: usize = 2;
pub const TAB_THEORY: usize = 3;
pub const ORDER: u32 = 2; // the firing torque's order: a four-stroke four-cylinder fires twice a turn

/// How a trial sets it going: at its speed from rest, or run up from standstill over `ramp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    Run,
    RunUp,
}

crate::plain_by_index!(Start, [Start::Run, Start::RunUp]);

/// What the Frequencies tab plots the modes against.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Against {
    Drop,
    Tilt,
    Offset,
    Shear,
    Speed,
}

crate::plain_by_name!(Against, Against::from_name);

impl Against {
    pub const ALL: [Against; 5] = [
        Against::Drop,
        Against::Tilt,
        Against::Offset,
        Against::Shear,
        Against::Speed,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Against::Drop => "The mounts' depth below the center of mass",
            Against::Tilt => "The mounts' tilt",
            Against::Offset => "The center of mass ahead of the mounts' middle",
            Against::Shear => "Shear over axial stiffness",
            Against::Speed => "The disc's speed",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Against::Drop => "DROP",
            Against::Tilt => "TILT",
            Against::Offset => "OFFSET",
            Against::Shear => "SHEAR",
            Against::Speed => "SPEED",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|a| a.name() == name)
    }

    /// Its display scale (the field's units a display unit), its display unit and the range drawn (`AXES`).
    pub fn axis(self) -> (f64, &'static str, (f64, f64)) {
        match self {
            Against::Drop => (1e-3, "mm", (-50.0, 150.0)),
            Against::Tilt => (1.0, "°", (0.0, 45.0)),
            Against::Offset => (1e-3, "mm", (-150.0, 150.0)),
            Against::Shear => (1.0, "", (0.05, 1.0)),
            Against::Speed => (1.0, "rpm", (0.0, 6000.0)),
        }
    }

    /// The core's sweep for it (none for the speed).
    pub fn sweep(self) -> Option<Sweep> {
        match self {
            Against::Drop => Some(Sweep::Drop),
            Against::Tilt => Some(Sweep::Tilt),
            Against::Offset => Some(Sweep::Offset),
            Against::Shear => Some(Sweep::Shear),
            Against::Speed => None,
        }
    }
}

/// The page's state: the box (its mass and size, and where its center of mass sits over the mounts' middle), its
/// four mounts, the disc it carries, what the Frequencies tab plots against, the curves and theory drawn, the tab, and
/// how a trial sets it going (`start`, or a mode it lets the box go in, `release`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct MountsTrial {
    pub name: String,
    pub note: String,
    pub mass: f64, // kg
    pub length: f64,
    pub width: f64,
    pub height: f64,
    pub offset: f64,      // m, the center of mass ahead of the mounts' middle
    pub span: f64,        // m, half the mounts' spacing fore and aft
    pub track: f64,       // m, half their spacing sideways
    pub drop: f64,        // m, how far below the center of mass they act
    pub tilt: f64,        // degrees, each leaning toward the middle
    pub stiffness: f64,   // N/m, along each mount's axis
    pub shear_ratio: f64, // across over along
    pub zeta: f64,        // the mounts' damping: a pure bounce's ratio
    pub excitation: Excitation,
    pub rpm: f64,
    pub unbalance: f64, // kg·m
    pub torque: f64,    // N·m
    pub at_x: f64,      // m, the disc's center from the center of mass
    pub at_z: f64,
    pub crank: f64,        // degrees, the disc's axis up from x
    pub spin_inertia: f64, // kg·m², the disc's
    pub ramp: f64,         // s: a run up's or down's time
    pub against: Against,
    pub curves: bool,
    pub theory: bool,
    pub tab: usize,
    pub start: Option<Start>,
    pub release: Option<usize>,
}

impl Default for MountsTrial {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            mass: 20.0,
            length: 0.6,
            width: 0.5,
            height: 0.6,
            offset: 0.0,
            span: 0.25,
            track: 0.12,
            drop: 0.0,
            tilt: 0.0,
            stiffness: 50e3,
            shear_ratio: 0.25,
            zeta: 0.05,
            excitation: Excitation::Unbalance,
            rpm: 1500.0,
            unbalance: 0.002,
            torque: 10.0,
            at_x: 0.1,
            at_z: 0.1,
            crank: 0.0,
            spin_inertia: 0.1,
            ramp: 6.0,
            against: Against::Drop,
            curves: false,
            theory: false,
            tab: TAB_FREQUENCIES,
            start: None,
            release: None,
        }
    }
}

impl MountsTrial {
    /// The box and its mounts (`layout`).
    pub fn layout(&self) -> Layout {
        Layout {
            body: Body {
                mass: self.mass,
                length: self.length,
                width: self.width,
                height: self.height,
            },
            span: self.span,
            track: self.track,
            drop: self.drop,
            offset: self.offset,
            tilt: self.tilt.to_radians(),
            stiffness: self.stiffness,
            shear_ratio: self.shear_ratio,
            zeta: self.zeta,
        }
    }

    /// The disc and its load (`drive`).
    pub fn drive(&self) -> Drive {
        Drive {
            kind: self.excitation,
            rpm: self.rpm,
            unbalance: self.unbalance,
            at: [self.at_x, 0.0, self.at_z],
            torque: self.torque,
            order: ORDER,
            crank: self.crank.to_radians(),
            spin_inertia: self.spin_inertia,
        }
    }

    /// The tilt (degrees) that focuses these mounts on the center of mass (NaN: none can).
    pub fn focus_tilt(&self) -> f64 {
        self.layout().focus_tilt().to_degrees()
    }

    /// The quantity the Frequencies tab plots against, in its display units (`value`).
    pub fn value(&self) -> f64 {
        let scale = self.against.axis().0;
        self.field(self.against) / scale
    }

    fn field(&self, against: Against) -> f64 {
        match against {
            Against::Drop => self.drop,
            Against::Tilt => self.tilt,
            Against::Offset => self.offset,
            Against::Shear => self.shear_ratio,
            Against::Speed => self.rpm,
        }
    }

    /// The state with the quantity the tab plots against at `x` (display units) (`with_value`).
    pub fn with_value(&self, x: f64) -> MountsTrial {
        let v = x * self.against.axis().0;
        let mut out = self.clone();
        match self.against {
            Against::Drop => out.drop = v,
            Against::Tilt => out.tilt = v,
            Against::Offset => out.offset = v,
            Against::Shear => out.shear_ratio = v,
            Against::Speed => out.rpm = v,
        }
        out
    }

    /// What a point belongs to: the box and its mounts (and the disc, where it spins), all but the quantity the tab
    /// plots against (`key`): the quantity plotted against, then the fields' bits in the Python's order.
    pub fn key(&self) -> (Against, Vec<u64>) {
        let mine = match self.against {
            Against::Speed => "rpm",
            Against::Drop => "drop",
            Against::Tilt => "tilt",
            Against::Offset => "offset",
            Against::Shear => "shear_ratio",
        };
        let mut fields: Vec<(&str, f64)> = vec![
            ("mass", self.mass),
            ("length", self.length),
            ("width", self.width),
            ("height", self.height),
            ("offset", self.offset),
            ("span", self.span),
            ("track", self.track),
            ("drop", self.drop),
            ("tilt", self.tilt),
            ("stiffness", self.stiffness),
            ("shear_ratio", self.shear_ratio),
        ];
        if self.spin_inertia > 0.0 {
            fields.extend([
                ("rpm", self.rpm),
                ("spin_inertia", self.spin_inertia),
                ("crank", self.crank),
            ]);
        }
        let bits = fields
            .into_iter()
            .filter(|(name, _)| *name != mine)
            .map(|(_, v)| (v + 0.0).to_bits())
            .collect();
        (self.against, bits)
    }
}

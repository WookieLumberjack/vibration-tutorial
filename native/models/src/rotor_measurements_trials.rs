//! Rotor measurements' state, `view_models/rotor_measurements.py`'s `MeasureState`: Defaults, the trials and the
//! problems share it. The system (a single mode's f_n, ζ and drive, or the Rotor builder's rotor), a trial's rotor and
//! top speed (None: the Rotor builder's), how it's measured (the probes' layout, their angles and distance, the bow,
//! the runout, the noise, the ramps, the band filter's settling time: `RUN_FIELDS`, each change a new run), and how
//! it's looked at (the tracker, the legs, the sensors checked and the one picked, compensation, integration, the
//! weighting, the fit's method, forcing and band, the tab, the playback). `setup` turns it into the run's `Setup`,
//! `live` into the run. The trials themselves, their notes and predictions are the export's
//! (`native/data/rotor_measurements_page.json`).

use crate::Result;
use crate::live_measurement::{LiveMeasurement, Setup};
use crate::rotor_builder::Rotor;
use crate::rotor_fits::{Method, Weight};
use crate::rotor_measurements::{self as rm, Bow, Runout};
use crate::rotor_swept_fit::Forcing;

pub const TAB_BODE: usize = 0;
pub const TAB_FIT: usize = 1;
pub const TAB_MAC: usize = 2;
pub const TAB_THEORY: usize = 3;
pub const PLAYBACK: [f64; 6] = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0];
pub const REAL_TIME: usize = 2;
/// 1/s: a velocity transducer's noise (m/s) per probe's (m), the page's one noise box.
pub const VELOCITY_NOISE: f64 = 80.0;
/// A single mode's run goes to this many times its critical speed.
pub const SINGLE_TOP: f64 = 2.0;
/// The settings a run is measured under: changing one starts the run again.
pub const RUN_FIELDS: [&str; 15] = [
    "system",
    "fn",
    "zeta",
    "drive",
    "layout",
    "angles",
    "distance",
    "bow",
    "bow_angle",
    "runout",
    "scratch",
    "noise",
    "accel",
    "decel",
    "settling",
];

/// An enum's members, their labels and the Python's names.
macro_rules! keyed {
    ($name:ident { $($member:ident => $key:literal, $label:literal),+ $(,)? }) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name {
            $($member),+
        }

        impl $name {
            pub const ALL: &'static [$name] = &[$($name::$member),+];

            pub fn name(self) -> &'static str {
                match self {
                    $($name::$member => $label),+
                }
            }

            /// The Python's member name.
            pub fn key(self) -> &'static str {
                match self {
                    $($name::$member => $key),+
                }
            }

            pub fn from_key(key: &str) -> Option<$name> {
                Self::ALL.iter().copied().find(|m| m.key() == key)
            }
        }
    };
}

keyed!(System {
    Single => "SINGLE", "Single mode",
    Rotor => "ROTOR", "Rotor",
});
keyed!(Drive {
    Unbalance => "UNBALANCE", "Unbalance (Ω²)",
    Constant => "CONSTANT", "Constant force",
});
keyed!(Layout {
    Diagonal => "DIAGONAL", "45°L and 45°R",
    Xy => "XY", "Vertical and horizontal",
    Custom => "CUSTOM", "Custom angles",
});
keyed!(Tracking {
    Dft => "DFT", "One-revolution DFT",
    Band => "BAND", "Band filter",
});
keyed!(Legs {
    Both => "BOTH", "Run-up and coast-down",
    Up => "UP", "Run-up",
    Down => "DOWN", "Coast-down",
});

/// The page's state (see the module). Lengths as the boxes show them: µm, mm.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct MeasureState {
    pub name: String,
    pub note: String,
    pub system: System,
    /// rpm: a single mode's undamped natural frequency.
    #[cfg_attr(feature = "serde", serde(rename = "fn"))] // the Python's name, a Rust keyword
    pub fn_: f64,
    /// %: its damping.
    pub zeta: f64,
    pub drive: Drive,
    /// A trial's rotor, loaded into the Rotor builder (None: the builder's, as it is).
    #[cfg_attr(feature = "serde", serde(deserialize_with = "crate::plain::ignored"))] // read by the page (`trial`)
    pub rotor: Option<Rotor>,
    /// Its top speed (None: the speed the builder heads for).
    pub top_rpm: Option<f64>,
    pub layout: Layout,
    /// Custom: each bearing's pair (degrees from top, + right).
    pub angles: Vec<(f64, f64)>,
    /// mm inboard of the bearing (negative: outboard).
    pub distance: f64,
    /// µm at midspan.
    pub bow: f64,
    /// Degrees from the heavy spot.
    pub bow_angle: f64,
    /// µm.
    pub runout: f64,
    /// µm.
    pub scratch: f64,
    /// µm RMS on the probes (the transducers' VELOCITY_NOISE times it, in m/s).
    pub noise: f64,
    /// rpm/s.
    pub accel: f64,
    /// rpm/s.
    pub decel: f64,
    /// s: the band filter's.
    pub settling: f64,
    pub tracking: Tracking,
    pub legs: Legs,
    /// The sensors checked (into `rm::sensors`): what Bode, polar and the fit use.
    pub checked: Vec<usize>,
    /// The one last checked or clicked: its bearing in the end view, the waves and the readout.
    pub sensor: usize,
    pub compensate: bool,
    /// The pedestals' velocities as displacements.
    pub integrate: bool,
    pub weight: Weight,
    pub method: Method,
    /// What the swept fit says drives each mode.
    pub forcing: Forcing,
    /// rpm (band_hi 0: round the run's peaks).
    pub band_lo: f64,
    pub band_hi: f64,
    pub tab: usize,
    pub playback: usize,
}

impl Default for MeasureState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            system: System::Rotor,
            fn_: 3000.0,
            zeta: 2.0,
            drive: Drive::Unbalance,
            rotor: None,
            top_rpm: None,
            layout: Layout::Diagonal,
            angles: vec![],
            distance: 40.0,
            bow: 0.0,
            bow_angle: 0.0,
            runout: 0.0,
            scratch: 0.0,
            noise: 0.25,
            accel: 500.0,
            decel: 250.0,
            settling: 1.0,
            tracking: Tracking::Dft,
            legs: Legs::Both,
            checked: vec![0, 1],
            sensor: 0,
            compensate: false,
            integrate: true,
            weight: Weight::None,
            method: Method::Lscf,
            forcing: Forcing::Unbalance,
            band_lo: 0.0,
            band_hi: 0.0,
            tab: TAB_BODE,
            playback: REAL_TIME,
        }
    }
}

impl MeasureState {
    /// The page as it opens: one mode first, the fundamentals (`gui/rotor_measurements.OPENING_STATE`).
    pub fn opening() -> Self {
        Self {
            system: System::Single,
            ..Self::default()
        }
    }
}

/// Each bearing's probe pair: the layout's, or the custom angles (DIAGONAL where none is given).
pub fn angles(state: &MeasureState, rotor: &Rotor) -> Vec<(f64, f64)> {
    let n = rotor.bearings.len();
    match state.layout {
        Layout::Custom => (0..n)
            .map(|i| state.angles.get(i).copied().unwrap_or(rm::DIAGONAL))
            .collect(),
        Layout::Xy => vec![rm::XY; n],
        Layout::Diagonal => vec![rm::DIAGONAL; n],
    }
}

/// The sensors' names as the probes are laid out (each bearing's two by their angles, then each pedestal's).
pub fn sensor_names(state: &MeasureState, rotor: &Rotor) -> Vec<String> {
    if rotor.bearings.is_empty() {
        return vec![];
    }
    let s = setup(state, rotor);
    rm::sensors(rotor, &s.angles, s.distance)
        .iter()
        .map(|x| x.label())
        .collect()
}

/// A single mode (`rm::one_mode`): `fn_` rpm, ζ `zeta` %, driven by its unbalance or by a constant force.
pub fn single_rotor(fn_: f64, zeta: f64, drive: Drive) -> Rotor {
    rm::one_mode(fn_, zeta / 100.0, drive == Drive::Unbalance)
}

/// The rotor the run measures: the single mode's, or the Rotor builder's.
pub fn run_rotor(state: &MeasureState, builders: &Rotor) -> Rotor {
    if state.system == System::Single {
        single_rotor(state.fn_, state.zeta, state.drive)
    } else {
        builders.clone()
    }
}

/// Its top speed: SINGLE_TOP times a single mode's critical, or the Rotor builder's.
pub fn run_top(state: &MeasureState, builders: f64) -> f64 {
    if state.system == System::Single {
        SINGLE_TOP * state.fn_
    } else {
        builders
    }
}

/// The run's setup, in SI. A single mode's probes are vertical and horizontal, at the bearing, and it has no bow
/// (a constant force drives it instead, if asked).
pub fn setup(state: &MeasureState, rotor: &Rotor) -> Setup {
    let mut state = state.clone();
    let mut push = 0.0;
    if state.system == System::Single {
        if state.drive == Drive::Constant {
            push = rm::push_size(rotor, state.zeta / 100.0);
        }
        state.layout = Layout::Xy;
        state.distance = 0.0;
        state.bow = 0.0;
    }
    Setup {
        angles: angles(&state, rotor),
        distance: state.distance * 1e-3,
        bow: Bow {
            size: state.bow * 1e-6,
            angle: state.bow_angle.to_radians(),
        },
        push,
        runout: Runout {
            size: state.runout * 1e-6,
            angle: 0.0,
            scratch: state.scratch * 1e-6,
        },
        probe_noise: state.noise * 1e-6,
        velocity_noise: state.noise * 1e-6 * VELOCITY_NOISE,
        settling: state.settling,
        accel: state.accel,
        decel: state.decel,
        seed: 0,
    }
}

/// The run, at slow roll, waiting (None: the rotor can't be measured here).
pub fn live(state: &MeasureState, rotor: &Rotor, top_rpm: f64) -> Result<Option<LiveMeasurement>> {
    let c = rm::compatibility(rotor, top_rpm);
    if !c.ok() {
        return Ok(None);
    }
    LiveMeasurement::new(rotor.clone(), top_rpm, c.slow_roll, setup(state, rotor)).map(Some)
}

// The trials' plain form (`plain`).
crate::plain_by_name!(System, System::from_key);
crate::plain_by_name!(Drive, Drive::from_key);
crate::plain_by_name!(Layout, Layout::from_key);
crate::plain_by_name!(Tracking, Tracking::from_key);
crate::plain_by_name!(Legs, Legs::from_key);

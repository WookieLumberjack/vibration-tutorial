//! The Machinery diagnostics page's state, `course/diagnostics_trials.py`'s `DiagnosticsTrial`: Defaults, the
//! trials and the problems share it. The machine (`live_machine::LiveMachine`) as the page's controls set it (the
//! speed it heads for, the pinion's teeth, a gear fault, a bearing defect, a shaft fault, the noise), the run-up the
//! Run up button starts (to `run_to` over `run_s`; `run` starts one as the setup loads, once the machine reaches
//! `rpm`), the envelope's band, the tab, the Gear & bearing tab's view and the playback; with fields no control
//! shows, which a problem may set: the casing's resonance (a knock finds it) and its low mode. The trials
//! themselves, their notes and predictions are the export's (`native/data/diagnostics_page.json`).

use crate::diagnostics::{BearingFault, Casing, GearFault};
use crate::live_machine::ShaftFault;

pub const TAB_RUNUP: usize = 0;
pub const TAB_GEAR: usize = 1;
pub const TAB_SHAFT: usize = 2;
pub const TAB_THEORY: usize = 3;
pub const VIEW_WHOLE: usize = 0;
pub const VIEW_MESH: usize = 1;
pub const VIEW_CEPSTRUM: usize = 2;
pub const VIEWS: [&str; 3] = ["Whole spectrum", "Round the mesh", "Cepstrum"];
pub const PLAYBACK: [f64; 4] = [0.1, 0.25, 0.5, 1.0];
pub const REAL_TIME: usize = 3;
/// rpm/s: the speed box's ramp.
pub const RAMP: f64 = 1000.0;
/// m: the disk's whirl past which the run trips, as a machine's protection would stop it.
pub const TRIP: f64 = 0.5e-3;

/// The page's state, and a trial (see the module).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct DiagnosticsTrial {
    pub name: String,
    pub note: String,
    /// The speed it heads for (rpm).
    pub rpm: f64,
    pub teeth: u32,
    pub gear: GearFault,
    pub bearing: BearingFault,
    pub shaft: ShaftFault,
    /// m/s² RMS.
    pub noise: f64,
    /// rpm: the run-up's end.
    pub run_to: f64,
    /// s it takes.
    pub run_s: f64,
    /// A run-up started as the setup loads, from `rpm`.
    pub run: bool,
    /// Hz: the envelope's band.
    pub low: f64,
    pub high: f64,
    /// Hz: the casing's resonance, which the impacts and a knock ring (no control: knock to find it).
    pub resonance: f64,
    /// Hz: the casing's low mode, which the shaft's 1X and 2X drive in a run-up.
    pub mode: f64,
    pub tab: usize,
    pub view: usize,
    pub playback: usize,
}

impl Default for DiagnosticsTrial {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            rpm: 1797.0,
            teeth: 27,
            gear: GearFault::None,
            bearing: BearingFault::None,
            shaft: ShaftFault::None,
            noise: 0.2,
            run_to: 4200.0,
            run_s: 20.0,
            run: false,
            low: 2550.0,
            high: 3450.0,
            resonance: 3000.0,
            mode: 40.0,
            tab: TAB_GEAR,
            view: VIEW_WHOLE,
            playback: REAL_TIME,
        }
    }
}

impl DiagnosticsTrial {
    pub fn casing(&self) -> Casing {
        Casing {
            teeth: self.teeth,
            gear: self.gear,
            bearing_fault: self.bearing,
            noise: self.noise,
            resonance: self.resonance,
            mode: self.mode,
            ..Casing::default()
        }
    }

    /// The envelope's band (Hz), its ends in order and at least 1 Hz apart.
    pub fn band(&self) -> (f64, f64) {
        let (low, high) = if self.low <= self.high {
            (self.low, self.high)
        } else {
            (self.high, self.low)
        };
        (low, high.max(low + 1.0))
    }
}

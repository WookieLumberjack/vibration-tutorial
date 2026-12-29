//! The Vibro-acoustics page's state, `view_models/acoustics.py`'s `AcousticsState`, and what it makes: the panel and
//! the drive (`panel`, `drive`), the run (`live`), a change applied as it runs by the run's rules (`configure`). Its
//! trials are the export's (`native/data/acoustics_page.json`); a trial's prediction is the trial box's, so the
//! state has no `predict`.

use crate::live_acoustics::{Drive, Kind, LiveAcoustics, MATERIALS, Panel, Point};
use crate::radiation::third_octaves;

pub const TAB_RADIATION: usize = 0;
pub const TAB_TRANSMISSION: usize = 1;
pub const TAB_SEA: usize = 2;
pub const TAB_THEORY: usize = 3;
pub const SPEEDS: [f64; 9] = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]; // × two drive periods a second
pub const F_LOW: f64 = 50.0; // Hz: the tabs' axes
pub const F_TOP: f64 = 10_000.0;
pub const CURVE_POINTS: usize = 160;
pub const ENVELOPE_SAMPLES: usize = 16; // a drive period's, for its amplitude
pub const ENVELOPE_KEPT: usize = 4000;
pub const TRACE_SETTLES: f64 = 1.4; // the trace's span, in settling times
pub const SHAKER_FORCE: f64 = 1.0; // N
pub const SOUND_PRESSURE: f64 = 1.0; // Pa: the incident wave's amplitude

/// A sweep's frequencies (Hz): the third octaves from 100 Hz to 8 kHz.
pub fn sweep() -> Vec<f64> {
    third_octaves(100.0, 8000.0)
}

/// The materials' names, in the boxes' order.
pub fn material_names() -> Vec<&'static str> {
    MATERIALS.iter().map(|(n, _)| *n).collect()
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct AcousticsState {
    pub name: String,
    pub note: String,
    pub kind: Kind,
    pub freq: f64, // Hz
    pub at_x: f64, // the shaker's point, as fractions of a and b
    pub at_y: f64,
    pub angle: f64,     // degrees from the normal: the sound's
    pub sweep: bool,    // stepping through `sweep()`, a point at each
    pub thickness: f64, // mm
    pub material: String,
    pub loss: f64, // η
    pub tab: usize,
    pub speed: f64, // × two drive periods a second
}

impl Default for AcousticsState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            kind: Kind::Shaker,
            freq: 500.0,
            at_x: 0.35,
            at_y: 0.33,
            angle: 0.0,
            sweep: false,
            thickness: 3.0,
            material: "Steel".into(),
            loss: 0.01,
            tab: TAB_RADIATION,
            speed: 100.0,
        }
    }
}

pub fn panel(s: &AcousticsState) -> Panel {
    Panel {
        thickness: s.thickness / 1000.0,
        material: s.material.clone(),
        loss: s.loss,
        ..Panel::default()
    }
}

pub fn drive(s: &AcousticsState) -> Drive {
    Drive {
        kind: s.kind,
        freq_hz: s.freq,
        force: SHAKER_FORCE,
        at: (s.at_x, s.at_y),
        pressure: SOUND_PRESSURE,
        angle: s.angle,
    }
}

pub fn live(s: &AcousticsState) -> LiveAcoustics {
    LiveAcoustics::new(panel(s), drive(s))
}

/// The run changed to `s` as it runs, by its rules: what differs, and only that.
pub fn configure(run: &mut LiveAcoustics, s: &AcousticsState) {
    run.set_panel(panel(s));
    run.set_drive(drive(s));
}

pub fn critical(run: &LiveAcoustics) -> f64 {
    crate::radiation::critical_frequency(&run.plate, &crate::radiation::AIR)
}

/// The point landed under what's set now, at the drive's frequency (None until it lands).
pub fn landed_now(run: &LiveAcoustics) -> Option<&Point> {
    if !run.landed {
        return None;
    }
    let key = run.key();
    let f = run.drive.freq_hz;
    run.recorder
        .points
        .iter()
        .rfind(|p| p.key == key && (p.freq_hz - f).abs() <= 1e-6 * p.freq_hz.abs().max(f.abs()))
}

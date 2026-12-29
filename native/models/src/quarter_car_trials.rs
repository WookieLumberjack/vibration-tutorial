//! The Quarter-car page's state (`view_models/quarter_car.py`'s `CarState`, which its trials, `practice_state()` and
//! `load_setup` all use): the road (its ISO class and the car's speed), the car, whether it's the half car (its
//! dynamic index and rear spring), the PSD tab's output and whether its theory is drawn, the tab, the run's speed and
//! a trial's bump. `car` and `half` are the cars it makes, `live` the run, and `configure` changes the run as it
//! drives, by its rules.
//!
//! Working on it: `tests/quarter_car_views.rs` checks it against the Python's golden fixture (`quarter_car_views`);
//! the trials themselves are the export's (`native/data/quarter_car_page.json`), predictions included.

use crate::Result;
use crate::live_car::LiveCar;
use crate::quarter_car::{Car, HalfCar, Road};

pub const TAB_PSD: usize = 0;
pub const TAB_TRADE: usize = 1;
pub const TAB_HALF: usize = 2;
pub const TAB_THEORY: usize = 3;
pub const SPEEDS: [f64; 7] = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]; // the run's, × real time
pub const BODY: usize = 0; // the channels (`live_car::CHANNELS`)
pub const TRAVEL: usize = 1;
pub const TYRE: usize = 2;

/// The page's state, and a trial (see the module).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct CarState {
    pub name: String,
    pub note: String,
    pub grade: String,
    pub kmh: f64,
    pub sprung: f64,   // kg: a quarter of the body (half of the half car's)
    pub unsprung: f64, // kg
    pub spring: f64,   // kN/m (the half car's front)
    pub damper: f64,   // N·s/m (each of the half car's)
    pub tyre: f64,     // kN/m
    pub half: bool,
    pub index: f64,     // the half car's dynamic index r²/ab
    pub rear: f64,      // the half car's rear spring over its front
    pub channel: usize, // the PSD tab's output
    pub theory: bool,   // the exact PSD drawn over the drive's
    pub tab: usize,
    pub speed: f64, // the run's, × real time
    pub bump: f64,  // m: a trial's bump, laid once it starts (0: none)
}

impl Default for CarState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            grade: "C".into(),
            kmh: 72.0,
            sprung: 300.0,
            unsprung: 40.0,
            spring: 20.0,
            damper: 1500.0,
            tyre: 200.0,
            half: false,
            index: 1.0,
            rear: 1.2,
            channel: BODY,
            theory: false,
            tab: TAB_PSD,
            speed: 1.0,
            bump: 0.0,
        }
    }
}

pub fn car(s: &CarState) -> Car {
    Car {
        sprung: s.sprung,
        unsprung: s.unsprung,
        spring: 1e3 * s.spring,
        damper: s.damper,
        tyre: 1e3 * s.tyre,
    }
}

/// The half car, if it's on.
pub fn half(s: &CarState) -> Option<HalfCar> {
    s.half.then(|| half_car(s))
}

/// The half car the state makes: its body twice the quarter's, its front corner the quarter car's.
pub fn half_car(s: &CarState) -> HalfCar {
    HalfCar {
        mass: 2.0 * s.sprung,
        index: s.index,
        spring_f: 1e3 * s.spring,
        spring_r: 1e3 * s.spring * s.rear,
        damper_f: s.damper,
        damper_r: s.damper,
        wheel: s.unsprung,
        tyre: 1e3 * s.tyre,
        ..HalfCar::default()
    }
}

pub fn road(s: &CarState) -> Road {
    Road {
        grade: s.grade.clone(),
        speed: s.kmh / 3.6,
    }
}

pub fn live(s: &CarState) -> Result<LiveCar> {
    LiveCar::new(car(s), s.kmh / 3.6, &s.grade, half(s), 1)
}

/// The run changed to `s` as it drives, by its rules: what differs, and only that.
pub fn configure(run: &mut LiveCar, s: &CarState) -> Result<()> {
    run.set_speed(s.kmh / 3.6);
    run.set_grade(&s.grade)?;
    let h = half(s);
    if h.is_none() != run.half.is_none() {
        run.car = car(s);
        run.set_body(h)?;
    } else if let Some(h) = h {
        run.set_half(h)?;
    } else {
        run.set_car(car(s));
    }
    Ok(())
}

/// The car's undamped frequencies (Hz).
pub fn modes(run: &LiveCar) -> Result<Vec<f64>> {
    match run.half {
        Some(h) => h.modes(),
        None => {
            let (a, b) = run.car.modes();
            Ok(vec![a, b])
        }
    }
}

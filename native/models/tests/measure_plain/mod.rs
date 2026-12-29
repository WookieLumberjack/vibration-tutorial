//! What the Rotor measurements tests share: the page's state from its plain form (`tests/golden.py`'s `plain`).

#![allow(dead_code)] // each test uses its own share

use serde_json::Value;
use vib_models::rotor_fits::{Method, Weight};
use vib_models::rotor_measurements_trials::{Drive, Layout, Legs, MeasureState, System, Tracking};
use vib_models::rotor_swept_fit::Forcing;

use crate::builder_plain::{flat, number, rotor};

pub fn text(v: &Value) -> &str {
    v.as_str().unwrap_or_else(|| panic!("not text: {v}"))
}

pub fn state(s: &Value) -> MeasureState {
    MeasureState {
        name: text(&s["name"]).into(),
        note: s["note"].as_str().unwrap_or_default().into(), // a fixture leaves a trial's note out (#950 decision 12)
        system: System::from_key(text(&s["system"])).unwrap(),
        fn_: number(&s["fn"]),
        zeta: number(&s["zeta"]),
        drive: Drive::from_key(text(&s["drive"])).unwrap(),
        rotor: (!s["rotor"].is_null()).then(|| rotor(&s["rotor"])),
        top_rpm: (!s["top_rpm"].is_null()).then(|| number(&s["top_rpm"])),
        layout: Layout::from_key(text(&s["layout"])).unwrap(),
        angles: s["angles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| (number(&a[0]), number(&a[1])))
            .collect(),
        distance: number(&s["distance"]),
        bow: number(&s["bow"]),
        bow_angle: number(&s["bow_angle"]),
        runout: number(&s["runout"]),
        scratch: number(&s["scratch"]),
        noise: number(&s["noise"]),
        accel: number(&s["accel"]),
        decel: number(&s["decel"]),
        settling: number(&s["settling"]),
        tracking: Tracking::from_key(text(&s["tracking"])).unwrap(),
        legs: Legs::from_key(text(&s["legs"])).unwrap(),
        checked: flat(&s["checked"]).iter().map(|x| *x as usize).collect(),
        sensor: number(&s["sensor"]) as usize,
        compensate: s["compensate"].as_bool().unwrap(),
        integrate: s["integrate"].as_bool().unwrap(),
        weight: Weight::ALL.into_iter().find(|w| w.key() == text(&s["weight"])).unwrap(),
        method: Method::from_key(text(&s["method"])).unwrap(),
        forcing: Forcing::ALL
            .into_iter()
            .find(|f| f.key() == text(&s["forcing"]))
            .unwrap(),
        band_lo: number(&s["band_lo"]),
        band_hi: number(&s["band_hi"]),
        tab: number(&s["tab"]) as usize,
        playback: number(&s["playback"]) as usize,
    }
}

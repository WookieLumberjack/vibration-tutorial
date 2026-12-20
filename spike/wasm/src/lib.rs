//! The Single oscillator for the TypeScript page (#689 item 13): a thin binding over `spike_core`, as
//! `native/src/lib.rs` is over the kernels. Each frame the page takes only the samples stepped since the last
//! (`take`), so what crosses into JavaScript is a few dozen numbers a frame, not the record.

use spike_core::oscillator::{self as osc, Drive, Oscillator, Params};
use wasm_bindgen::prelude::*;

/// What `take` gives a sample: t, x (mm), f (N), stored, added + work − dissipated, dissipated (mJ).
pub const TAKEN: usize = 6;

#[wasm_bindgen]
pub struct Live {
    osc: Oscillator,
    given: f64, // the time of the last sample `take` gave
}

#[wasm_bindgen]
impl Live {
    #[wasm_bindgen(constructor)]
    pub fn new(mass: f64, stiffness: f64, damping: f64) -> Live {
        Live {
            osc: Oscillator::new(
                Params {
                    mass,
                    stiffness,
                    damping,
                },
                4096,
            ),
            given: f64::NEG_INFINITY,
        }
    }

    /// Step on by about `seconds` (nothing while held): the samples stepped.
    pub fn advance(&mut self, seconds: f64) -> usize {
        self.osc.advance(seconds)
    }

    /// The samples since the last call, `TAKEN` numbers each, row after row.
    pub fn take(&mut self) -> Vec<f64> {
        let r = &self.osc.record;
        let first = r.t.partition_point(|&t| t <= self.given);
        let mut out = Vec::with_capacity((r.len() - first) * TAKEN);
        for i in first..r.len() {
            let row = &r.rows[i];
            out.extend_from_slice(&[
                r.t[i],
                1e3 * row[osc::X],
                row[osc::F],
                1e3 * (row[osc::KINETIC] + row[osc::POTENTIAL]),
                1e3 * (row[osc::ADDED] + row[osc::WORK] - row[osc::DISSIPATED]),
                1e3 * row[osc::DISSIPATED],
            ]);
        }
        if let Some(&t) = r.t.back() {
            self.given = t;
        }
        out
    }

    pub fn hold(&mut self, x: f64) {
        self.osc.hold(x);
    }

    pub fn let_go(&mut self) {
        self.osc.let_go();
    }

    pub fn set_params(&mut self, mass: f64, stiffness: f64, damping: f64) {
        self.osc.set_params(Params {
            mass,
            stiffness,
            damping,
        });
    }

    pub fn set_drive(&mut self, on: bool, amplitude: f64, freq_hz: f64) {
        self.osc.set_drive(Drive { on, amplitude, freq_hz });
    }

    /// Back to t = 0 at rest, the parameters and the drive kept; the page clears its own plots.
    pub fn reset(&mut self) {
        self.osc.reset();
        self.given = f64::NEG_INFINITY;
    }

    #[wasm_bindgen(getter)]
    pub fn t(&self) -> f64 {
        self.osc.t
    }
    #[wasm_bindgen(getter)]
    pub fn x(&self) -> f64 {
        self.osc.x
    }
    #[wasm_bindgen(getter)]
    pub fn v(&self) -> f64 {
        self.osc.v
    }
    #[wasm_bindgen(getter)]
    pub fn held(&self) -> bool {
        self.osc.held.is_some()
    }
    #[wasm_bindgen(getter)]
    pub fn force_now(&self) -> f64 {
        self.osc.force_now()
    }
    #[wasm_bindgen(getter)]
    pub fn natural_hz(&self) -> f64 {
        self.osc.params.natural_hz()
    }
    #[wasm_bindgen(getter)]
    pub fn zeta(&self) -> f64 {
        self.osc.params.zeta()
    }
    /// The energy books now (mJ): stored, added, work in, dissipated.
    pub fn books(&self) -> Vec<f64> {
        let b = &self.osc.books;
        vec![
            1e3 * (self.osc.kinetic() + self.osc.potential()),
            1e3 * b.added,
            1e3 * b.work,
            1e3 * b.dissipated,
        ]
    }
    /// When the system was changed (s).
    pub fn edits(&self) -> Vec<f64> {
        self.osc.edits.clone()
    }
}

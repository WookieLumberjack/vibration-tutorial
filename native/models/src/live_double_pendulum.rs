//! The double pendulum live: `view_models/live_double_pendulum.py`, which this mirrors (its docstring has the
//! rules). Deriving the equations' second body, stepped as it swings (`double_pendulum::rk4`) beside two others
//! from the same start: the **ghost**, the small-swing equations stepped exactly (`linear_system`), and the
//! **twin**, the whole equations from `TWIN` rad further over on the lower rod (`apart`: how far it has drifted).
//!
//! A change while it swings keeps the angles and the generalized momenta ∂T/∂θ̇ (the run's, the twin's, the
//! ghost's by its own M), the speeds following, the stored energy's jump booked as `changes`; `hold(θ₁, θ₂)` then
//! `let_go` is a pluck (its work `released`); `advance` steps on (nothing while held).

use std::collections::HashMap;
use std::f64::consts::PI;

use vib_kernels::linalg::{Mat, expm};

use crate::double_pendulum::{Angles, DoublePendulum, TWIN, linear_system, matrices, momenta, rk4, speeds, step_size};
use crate::live_mass::Record;
use crate::live_run::{EnergyRow, EnergyView, balance};
use crate::stepping::{MAX_STEPS, StepClock, Stepper};

pub const N_COLUMNS: usize = 13;
pub const COLUMNS: [&str; N_COLUMNS] = [
    "th1",
    "th2",
    "w1",
    "w2",
    "ghost1",
    "ghost2",
    "twin1",
    "twin2",
    "kinetic",
    "potential",
    "dissipated",
    "released",
    "changes",
];
pub const CAPACITY: usize = 200_000;
const MARK_GAP: f64 = 0.25; // s: changes closer than this (a grip's drag) share one mark (`live_run.MARK_GAP`)

/// A column's index by name.
pub fn col(name: &str) -> usize {
    COLUMNS
        .iter()
        .position(|c| *c == name)
        .unwrap_or_else(|| panic!("no column {name}"))
}

/// Stored: T + V − V at rest.
pub fn energy(p: &DoublePendulum, z: &[f64; 4]) -> f64 {
    let (kinetic, potential) = p.energies(z[0], z[1], z[2], z[3]);
    kinetic + potential - p.energies(0.0, 0.0, 0.0, 0.0).1
}

/// An angle's difference within ±π, as its size.
pub fn wrapped(d: f64) -> f64 {
    let r = (d + PI).rem_euclid(2.0 * PI) - PI;
    r.abs()
}

pub struct LiveDoublePendulum {
    pub pendulum: DoublePendulum,
    pub record: Record<N_COLUMNS>,
    pub clock: StepClock,
    pub t: f64,
    pub z: [f64; 4],
    pub ghost: [f64; 4],
    pub twin: [f64; 4],
    pub held: Option<(f64, f64)>,
    pub changed_at: f64,
    pub edits: Vec<f64>,
    pub dissipated: f64,
    pub released: f64,
    pub changes: f64,
    maps: HashMap<u64, Mat>,
}

impl LiveDoublePendulum {
    pub fn new(pendulum: DoublePendulum, capacity: usize) -> Self {
        Self {
            pendulum,
            record: Record::new(capacity),
            clock: StepClock::default(),
            t: 0.0,
            z: [0.0; 4],
            ghost: [0.0; 4],
            twin: [0.0; 4],
            held: None,
            changed_at: 0.0,
            edits: Vec::new(),
            dissipated: 0.0,
            released: 0.0,
            changes: 0.0,
            maps: HashMap::new(),
        }
    }

    pub fn stored(&self) -> f64 {
        energy(&self.pendulum, &self.z)
    }

    /// How far the twin has drifted from the run (rad, both angles' gaps added, each within ±π).
    pub fn apart(&self) -> f64 {
        wrapped(self.z[0] - self.twin[0]) + wrapped(self.z[1] - self.twin[1])
    }

    fn phi(&mut self, h: f64) -> Mat {
        let p = self.pendulum;
        self.maps
            .entry(h.to_bits())
            .or_insert_with(|| {
                let a = linear_system(&p);
                let mut ah = a.clone();
                for v in ah.data.iter_mut() {
                    *v *= h;
                }
                expm(&ah)
            })
            .clone()
    }

    /// A change's mark now: a drag's run of changes, each within MARK_GAP of the last, is one mark.
    fn mark_change(&mut self) {
        self.changed_at = self.changed_at.max(self.t);
        match self.edits.last_mut() {
            Some(last) if self.t - *last < MARK_GAP => *last = self.t,
            _ => self.edits.push(self.t),
        }
    }

    /// A live change: the angles and the momenta ∂T/∂θ̇ kept, the energy's jump booked.
    pub fn set_pendulum(&mut self, p: DoublePendulum) {
        let old = self.pendulum;
        if p == old {
            return;
        }
        let before = self.stored();
        for z in [&mut self.z, &mut self.twin] {
            let m = momenta(&old, z[0], z[1], z[2], z[3]);
            (z[2], z[3]) = speeds(&p, z[0], z[1], m);
        }
        let (mo, mn) = (matrices(&old, Angles::Absolute).m, matrices(&p, Angles::Absolute).m);
        let g = [self.ghost[2], self.ghost[3]];
        let b = [mo[0][0] * g[0] + mo[0][1] * g[1], mo[1][0] * g[0] + mo[1][1] * g[1]];
        let det = mn[0][0] * mn[1][1] - mn[0][1] * mn[1][0];
        self.ghost[2] = (mn[1][1] * b[0] - mn[0][1] * b[1]) / det;
        self.ghost[3] = (mn[0][0] * b[1] - mn[1][0] * b[0]) / det;
        self.pendulum = p;
        self.maps.clear();
        self.changes += self.stored() - before;
        self.mark_change();
    }

    /// A hand holds the rods still at (θ₁, θ₂); the ghost there too, the twin TWIN further over.
    pub fn hold(&mut self, th1: f64, th2: f64) {
        let before = self.stored();
        self.held = Some((th1, th2));
        self.z = [th1, th2, 0.0, 0.0];
        self.ghost = self.z;
        self.twin = [th1, th2 + TWIN, 0.0, 0.0];
        self.released += self.stored() - before;
    }

    pub fn let_go(&mut self) {
        self.held = None;
        self.changed_at = self.t;
    }

    /// Back to t = 0 hanging still, the record and books cleared, the pendulum as it is.
    pub fn reset(&mut self) {
        self.record.clear();
        self.changed_at = 0.0;
        self.edits.clear();
        self.clock.reset();
        self.t = 0.0;
        self.z = [0.0; 4];
        self.ghost = [0.0; 4];
        self.twin = [0.0; 4];
        self.held = None;
        self.dissipated = 0.0;
        self.released = 0.0;
        self.changes = 0.0;
    }

    /// Step on by about `duration` s (nothing while held): the number of samples recorded.
    pub fn advance(&mut self, duration: f64) -> usize {
        if self.held.is_some() || duration <= 0.0 {
            return 0;
        }
        let p = self.pendulum;
        let h = step_size(&p);
        let n = self.clock.steps(duration, h, MAX_STEPS);
        if n == 0 {
            return 0;
        }
        let whole = rk4(&p, self.z, h, n);
        let twin = rk4(&p, self.twin, h, n);
        let phi = self.phi(h);
        let rest = p.energies(0.0, 0.0, 0.0, 0.0).1;
        let mut ghost = self.ghost;
        for i in 0..n {
            let mut next = [0.0; 4];
            phi.mul_add(&ghost, &mut next);
            ghost = next;
            let r = whole[i];
            let (kinetic, potential) = p.energies(r[0], r[1], r[2], r[3]);
            let row = [
                r[0],
                r[1],
                r[2],
                r[3],
                ghost[0],
                ghost[1],
                twin[i][0],
                twin[i][1],
                kinetic,
                potential - rest,
                self.dissipated + r[4],
                self.released,
                self.changes,
            ];
            self.record.push(self.t + h * (i + 1) as f64, row);
        }
        self.t += h * n as f64;
        let (w, tw) = (whole[n - 1], twin[n - 1]);
        self.z = [w[0], w[1], w[2], w[3]];
        self.twin = [tw[0], tw[1], tw[2], tw[3]];
        self.ghost = ghost;
        self.dissipated += w[4];
        n
    }
}

impl Stepper for LiveDoublePendulum {
    fn t(&self) -> f64 {
        self.t
    }

    fn advance(&mut self, duration: f64) -> usize {
        LiveDoublePendulum::advance(self, duration)
    }
}

/// The energy balance over the record and the ledger at its end, or None if empty.
pub fn energy_view(t: &[f64], rows: &[[f64; N_COLUMNS]]) -> Option<EnergyView> {
    let end = rows.last()?;
    let column = |name: &str| rows.iter().map(|r| r[col(name)]).collect::<Vec<f64>>();
    let stored: Vec<f64> = rows.iter().map(|r| r[col("kinetic")] + r[col("potential")]).collect();
    let last = stored[stored.len() - 1];
    let ledger = vec![
        EnergyRow::new("Put in by your hand", end[col("released")], "muted"),
        EnergyRow::new("Changing the pendulum", end[col("changes")], "energy.added"),
        EnergyRow::new(
            "Taken out by the joints' dampers",
            -end[col("dissipated")],
            "energy.dissipated",
        ),
        EnergyRow::new("Stored now", last, "energy.stored"),
    ];
    Some(balance(
        t.to_vec(),
        stored,
        column("released"),
        column("dissipated"),
        column("changes"),
        ledger,
        "what your hand put in, less what the dampers took out, with the changes' own work",
    ))
}

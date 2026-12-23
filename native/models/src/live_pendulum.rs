//! One live pendulum: `view_models/live_pendulum.py`, which this mirrors. The Pendulums page's body, stepped as it
//! swings (`pendulum::rk4`: the whole equation and its linearized ghost) and changed as it swings, each change a
//! physical event:
//!
//! - **The inertia changes, the angular momentum Jθ' is kept** (m, L, the rod's pivot, the kind): the speed jumps.
//! - **The moments change, the angle and speed are kept** (kₜ, g): the stored energy jumps by V'(θ) − V(θ).
//! - **The damping** changes c with no jump.
//!
//! Each change's work is booked as `changes`, its time in `edits`; the ghost changes by the same rule. A hand
//! `hold`s it at θ (the clock stops; what the hand puts in is `released`) and `let_go`es: a pluck. The record keeps
//! each sample's θ, θ', the ghost's θ, the energies and the ledger, so `energy_view` closes through every change.

use crate::live_mass::Record;
use crate::live_run::{EnergyRow, EnergyView, balance};
use crate::pendulum::{Pendulum, rk4, step_size};
use crate::stepping::{MAX_STEPS, StepClock};

pub const N_COLUMNS: usize = 8;
pub const COLUMNS: [&str; N_COLUMNS] = [
    "theta",
    "omega",
    "ghost",
    "kinetic",
    "potential",
    "dissipated",
    "released",
    "changes",
];
const MARK_GAP: f64 = 0.25; // s: changes closer than this (a grip's drag) share one mark (`live_run.MARK_GAP`)

/// A column's index by name.
pub fn col(name: &str) -> usize {
    COLUMNS
        .iter()
        .position(|c| *c == name)
        .unwrap_or_else(|| panic!("no column {name}"))
}

/// Stored: ½Jθ'² + V(θ).
pub fn energy(p: &Pendulum, theta: f64, omega: f64) -> f64 {
    0.5 * p.inertia() * omega * omega + p.potential(theta)
}

#[derive(Clone, Debug)]
pub struct LivePendulum {
    pub pendulum: Pendulum,
    pub record: Record<N_COLUMNS>,
    pub clock: StepClock,
    pub t: f64,
    pub theta: f64,
    pub omega: f64,
    pub ghost: f64, // the linearized swing's
    pub ghost_omega: f64,
    pub held: Option<f64>,
    pub changed_at: f64,
    pub edits: Vec<f64>,
    pub dissipated: f64,
    pub released: f64,
    pub changes: f64,
}

impl LivePendulum {
    pub fn new(pendulum: Pendulum, capacity: usize) -> Self {
        Self {
            pendulum,
            record: Record::new(capacity),
            clock: StepClock::default(),
            t: 0.0,
            theta: 0.0,
            omega: 0.0,
            ghost: 0.0,
            ghost_omega: 0.0,
            held: None,
            changed_at: 0.0,
            edits: Vec::new(),
            dissipated: 0.0,
            released: 0.0,
            changes: 0.0,
        }
    }

    pub fn stored(&self) -> f64 {
        energy(&self.pendulum, self.theta, self.omega)
    }

    /// θ'' now (0 while a hand holds it).
    pub fn acceleration(&self) -> f64 {
        if self.held.is_some() {
            return 0.0;
        }
        let p = &self.pendulum;
        -(p.damping() * self.omega + p.moment(self.theta)) / p.inertia()
    }

    /// A change's mark now: a drag's run of changes, each within MARK_GAP of the last, is one mark.
    fn mark_change(&mut self) {
        self.changed_at = self.changed_at.max(self.t);
        match self.edits.last_mut() {
            Some(last) if self.t - *last < MARK_GAP => *last = self.t,
            _ => self.edits.push(self.t),
        }
    }

    /// A live change: Jθ' kept, the angle kept, the work booked.
    pub fn set_pendulum(&mut self, p: Pendulum) {
        let old = self.pendulum;
        if p == old {
            return;
        }
        let before = self.stored();
        let ratio = old.inertia() / p.inertia();
        self.omega *= ratio;
        self.ghost_omega *= ratio;
        self.pendulum = p;
        self.changes += self.stored() - before;
        self.mark_change();
    }

    /// A hand holds the pendulum still at θ; the ghost is set there too.
    pub fn hold(&mut self, theta: f64) {
        let before = self.stored();
        self.held = Some(theta);
        self.theta = theta;
        self.ghost = theta;
        self.omega = 0.0;
        self.ghost_omega = 0.0;
        self.released += self.stored() - before;
    }

    pub fn let_go(&mut self) {
        self.held = None;
        self.changed_at = self.t;
    }

    /// Back to t = 0 hanging (or standing) still, the record and the books cleared, the pendulum as it is.
    pub fn reset(&mut self) {
        self.record.clear();
        self.changed_at = 0.0;
        self.edits.clear();
        self.clock.reset();
        self.t = 0.0;
        self.theta = 0.0;
        self.omega = 0.0;
        self.ghost = 0.0;
        self.ghost_omega = 0.0;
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
        let y = rk4(&p, [self.theta, self.omega, self.ghost, self.ghost_omega], h, n);
        for (i, r) in y.iter().enumerate() {
            let (th, om) = (r[0], r[1]);
            let row = [
                th,
                om,
                r[2],
                0.5 * p.inertia() * om * om,
                p.potential(th),
                self.dissipated + r[4],
                self.released,
                self.changes,
            ];
            self.record.push(self.t + h * (i + 1) as f64, row);
        }
        let last = y[n - 1];
        self.t += h * n as f64; // the last sample's time, as the Python's ts[-1]
        (self.theta, self.omega, self.ghost, self.ghost_omega) = (last[0], last[1], last[2], last[3]);
        self.dissipated += last[4];
        n
    }

    /// The samples after the last change (or let-go): (t, θ), as the period recorder reads them.
    pub fn since_change(&self) -> (Vec<f64>, Vec<f64>) {
        let from = self.record.t.partition_point(|t| *t <= self.changed_at); // after it, not at it
        (
            self.record.t.range(from..).copied().collect(),
            self.record.column(col("theta"), from),
        )
    }
}

/// The energy balance over the record and the ledger at its end, or None if empty: the Energy tab's.
pub fn energy_view(record: &Record<N_COLUMNS>) -> Option<EnergyView> {
    let end = record.rows.back()?;
    let column = |name: &str| record.column(col(name), 0);
    let (kinetic, potential) = (column("kinetic"), column("potential"));
    let stored: Vec<f64> = kinetic.iter().zip(&potential).map(|(k, v)| k + v).collect();
    let last = stored[stored.len() - 1];
    let rows = vec![
        EnergyRow::new("Put in by your hand", end[col("released")], "muted"),
        EnergyRow::new("Changing the pendulum", end[col("changes")], "energy.added"),
        EnergyRow::new("Taken out by the damper", -end[col("dissipated")], "energy.dissipated"),
        EnergyRow::new("Stored now", last, "energy.stored"),
    ];
    Some(balance(
        record.t.iter().copied().collect(),
        stored,
        column("released"),
        column("dissipated"),
        column("changes"),
        rows,
        "what your hand put in, less what the damper took out, with the changes' own work",
    ))
}

/// The ghost's angle to draw, or None once it has run away (an unstable pendulum's linearization).
pub fn ghost_angle(ghost: f64) -> Option<f64> {
    (ghost.is_finite() && ghost.abs() < 4.0 * std::f64::consts::PI).then_some(ghost)
}

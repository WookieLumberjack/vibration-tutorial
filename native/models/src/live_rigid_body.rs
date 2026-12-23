//! The rigid body live: `view_models/live_rigid_body.py`, which this mirrors (its docstring has the rules). 3D rigid
//! body's body, tumbling as it runs (`rigid_body::Tumbler`), changed and kicked as it runs, each a physical event with
//! its energy booked:
//!
//! - `start(axis, rate, nudge, pose)`: let go spinning about a principal axis, nudged toward the next, turned by
//!   Euler's z-x-z `pose` (degrees); the clock starts again.
//! - `set_body`: the body changed as it turns, L and the orientation kept; the energy's jump booked (`changes`).
//! - `kick(impulse, held)`: a torque impulse over `KICK_TIME`; L jumps by it and the energy by the torque's work.
//! - `advance`: step on, the samples (thinned between kicks) into `record`.
//!
//! `energy_view` shows the balance closing through every kick and change.

use crate::live_mass::Record;
use crate::live_run::{EnergyRow, EnergyView, balance};
use crate::rigid_body::{Body, MAX_STEPS_PER_ADVANCE, Torque, Tumbler};
use crate::rotation::{self as rot, M3, Q, V3, matrix, mul, transpose};
use crate::stepping::Stepper;

pub const KICK_TIME: f64 = 0.05; // s a kick's impulse is spread over
pub const N_COLUMNS: usize = 13;
pub const COLUMNS: [&str; N_COLUMNS] = [
    "q0", "q1", "q2", "q3", "L1", "L2", "L3", "tau1", "tau2", "tau3", "kinetic", "work", "changes",
];
pub const CAPACITY: usize = 200_000;
const MARK_GAP: f64 = 0.25; // s: changes closer than this share one mark (`live_run.MARK_GAP`)

/// A column's index by name.
pub fn col(name: &str) -> usize {
    COLUMNS
        .iter()
        .position(|c| *c == name)
        .unwrap_or_else(|| panic!("no column {name}"))
}

/// ω in the body's axes at the start: `rate` about principal axis `axis`, tipped `nudge_deg` toward the next.
pub fn start_rate(body: &Body, axis: usize, rate: f64, nudge_deg: f64) -> V3 {
    let (_, p) = body.principal();
    let (s, c) = nudge_deg.to_radians().sin_cos();
    std::array::from_fn(|i| rate * (c * p[i][axis] + s * p[i][(axis + 1) % 3]))
}

pub struct LiveRigidBody {
    pub body: Body,
    pub record: Record<N_COLUMNS>,
    pub sim: Tumbler,
    pub changes: f64,
    pub edits: Vec<f64>,
    pub changed_at: f64,
    pub start_q: Q,
}

impl LiveRigidBody {
    pub fn new(body: Body, capacity: usize) -> Self {
        let mut live = Self {
            body,
            record: Record::new(capacity),
            sim: Tumbler::new(body, [0.0; 3], [1.0, 0.0, 0.0, 0.0]),
            changes: 0.0,
            edits: Vec::new(),
            changed_at: 0.0,
            start_q: [1.0, 0.0, 0.0, 0.0],
        };
        live.sample();
        live
    }

    pub fn t(&self) -> f64 {
        self.sim.t
    }

    pub fn q(&self) -> Q {
        self.sim.q
    }

    /// The angular momentum about G, in space.
    pub fn l(&self) -> V3 {
        self.sim.l
    }

    /// The body's axes in space, as columns.
    pub fn b(&self) -> M3 {
        matrix(&self.sim.q)
    }

    /// ω in space.
    pub fn omega(&self) -> V3 {
        mul(&self.b(), &self.sim.body_rate())
    }

    /// The torque acting now, in space.
    pub fn torque(&self) -> V3 {
        let sim = &self.sim;
        if sim.held == Torque::None || sim.t >= sim.torque_until {
            return [0.0; 3];
        }
        match sim.held {
            Torque::Body => mul(&self.b(), &sim.torque),
            _ => sim.torque,
        }
    }

    pub fn kinetic(&self) -> f64 {
        self.sim.energy()
    }

    /// The state now as the record's next row (a start, a change).
    fn sample(&mut self) {
        let (q, l, tau) = (self.q(), self.l(), self.torque());
        let row = [
            q[0],
            q[1],
            q[2],
            q[3],
            l[0],
            l[1],
            l[2],
            tau[0],
            tau[1],
            tau[2],
            self.kinetic(),
            self.sim.work,
            self.changes,
        ];
        self.record.push(self.t(), row);
    }

    /// A change's mark now: a drag's run of changes, each within MARK_GAP of the last, is one mark.
    fn mark(&mut self) {
        let t = self.t();
        match self.edits.last_mut() {
            Some(last) if t - *last < MARK_GAP => *last = t,
            _ => self.edits.push(t),
        }
    }

    /// Let it go from the start (see the module): the record and the books start again.
    pub fn start(&mut self, axis: usize, rate: f64, nudge: f64, pose: [f64; 3]) {
        let omega = start_rate(&self.body, axis, rate, nudge);
        let p = pose.map(f64::to_radians);
        self.start_q = rot::quaternion(&rot::from_euler(p[0], p[1], p[2]));
        self.sim = Tumbler::new(self.body, omega, self.start_q);
        self.record.clear();
        self.changed_at = 0.0;
        self.edits.clear();
        self.changes = 0.0;
        self.sample();
    }

    /// A live change of the body: L and the orientation kept, the energy's jump booked.
    pub fn set_body(&mut self, body: Body) {
        if body == self.body {
            return;
        }
        self.body = body;
        self.changes += self.sim.set_body(body);
        self.mark();
        self.sample();
    }

    /// A torque impulse (N·m·s, in the axes it's `held` in) over KICK_TIME from now.
    pub fn kick(&mut self, impulse: V3, held: Torque) {
        if impulse.iter().all(|v| *v == 0.0) || held == Torque::None {
            return;
        }
        self.sim.held = held;
        self.sim.torque = impulse.map(|j| j / KICK_TIME);
        self.sim.kick(KICK_TIME);
        self.mark();
    }

    /// Step on by about `duration` s (at most `max_steps`): the number of samples recorded.
    pub fn advance_most(&mut self, duration: f64, max_steps: usize) -> usize {
        if duration <= 0.0 {
            return 0;
        }
        let s = self.sim.advance(duration, max_steps, true);
        let i_inv = rot::inv(&self.body.inertia());
        for k in 0..s.t.len() {
            let body_l = mul(&transpose(&matrix(&s.q[k])), &s.momentum[k]);
            let kinetic = 0.5 * rot::dot(&body_l, &mul(&i_inv, &body_l));
            let (q, l, tau) = (s.q[k], s.momentum[k], s.torque[k]);
            let row = [
                q[0],
                q[1],
                q[2],
                q[3],
                l[0],
                l[1],
                l[2],
                tau[0],
                tau[1],
                tau[2],
                kinetic,
                s.work[k],
                self.changes,
            ];
            self.record.push(s.t[k], row);
        }
        s.t.len()
    }

    /// s of the time last asked for that the step budget left out.
    pub fn dropped(&self) -> f64 {
        self.sim.dropped
    }

    pub fn last_steps(&self) -> usize {
        self.sim.last_steps
    }
}

impl Stepper for LiveRigidBody {
    fn t(&self) -> f64 {
        self.sim.t
    }

    fn advance(&mut self, duration: f64) -> usize {
        self.advance_most(duration, MAX_STEPS_PER_ADVANCE)
    }
}

/// The energy balance over the record: the kinetic energy against what the kicks did and what the changes did.
pub fn energy_view(t: &[f64], rows: &[[f64; N_COLUMNS]]) -> Option<EnergyView> {
    let first = rows.first()?;
    let c = col;
    let stored: Vec<f64> = rows.iter().map(|r| r[c("kinetic")]).collect();
    let put_in: Vec<f64> = rows.iter().map(|r| r[c("work")] - first[c("work")]).collect();
    let changes: Vec<f64> = rows.iter().map(|r| r[c("changes")] - first[c("changes")]).collect();
    let taken_out = vec![0.0; stored.len()];
    let start = stored[0];
    let last = |v: &[f64]| v[v.len() - 1];
    let rows_ = vec![
        EnergyRow::new("At the start", start, "muted"),
        EnergyRow::new("Put in by the kicks", last(&put_in), "force"),
        EnergyRow::new("Changing the body", last(&changes), "energy.added"),
        EnergyRow::new("Stored now (½ω·L)", last(&stored), "energy.stored"),
    ];
    let story = "what it started with, plus what the kicks did and the changes' own terms";
    let total: Vec<f64> = put_in.iter().map(|p| start + p).collect();
    Some(balance(t.to_vec(), stored, total, taken_out, changes, rows_, story))
}

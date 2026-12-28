//! The motor on a drive train's first disk and the load on its last (`core/torsional_startup.py`).
//!
//! An induction motor's torque follows Kloss's curve, T = 2 T_b s s_b / (s² + s_b²), from the slip s = 1 − Ω/Ω_s,
//! plus a switch-on transient at the line frequency dying over its time constant. A synchronous motor starts on its
//! cage (Kloss's average torque) with its salient poles' T_p sin 2δ, δ = ω_e t − p θ, and below `field_slip` its
//! field's T_f sin δ. A drive is an induction motor on a variable-frequency supply (`torsional_run`). The load rises
//! as the square of its speed. The start-up's own stepper (`StartUpSimulator`) stays Python: the page runs the train
//! live on `torsional_run`'s, which shares this motor.

use crate::torsional::{DriveTrain, TWO_PI, positive};

pub const MODE_CAP: f64 = 500.0; // Hz: modes up to this are resolved by the step
pub const NEWTON_ITERATIONS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotorKind {
    Induction,
    Synchronous,
    Drive, // an induction motor on a variable-frequency supply (`torsional_run`)
}

crate::plain_by_name!(MotorKind, MotorKind::from_name);

impl MotorKind {
    /// The enum's member name, as `core/plain.py` writes it.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "INDUCTION" => Some(MotorKind::Induction),
            "SYNCHRONOUS" => Some(MotorKind::Synchronous),
            "DRIVE" => Some(MotorKind::Drive),
            _ => None,
        }
    }

    /// Its value, what the page shows.
    pub fn label(self) -> &'static str {
        match self {
            MotorKind::Induction => "Induction",
            MotorKind::Synchronous => "Synchronous",
            MotorKind::Drive => "Drive",
        }
    }
}

/// The motor on the train's first disk (see the module). Torques in N·m.
#[derive(Clone, Debug, PartialEq)]
pub struct Motor {
    pub kind: MotorKind,
    pub line_hz: f64,
    pub pole_pairs: u32,
    pub breakdown: f64,      // the cage's peak torque T_b (Kloss)
    pub breakdown_slip: f64, // where it peaks, s_b
    pub transient: f64,      // induction: the switch-on torque's amplitude T_t
    pub time_constant: f64,  // s, its decay
    pub pulsating: f64,      // synchronous: the salient poles' T_p, at 2× slip
    pub field: f64,          // synchronous: the field's pull-out torque T_f
    pub field_slip: f64,     // the slip below which the field is on
}

impl Default for Motor {
    fn default() -> Self {
        Motor {
            kind: MotorKind::Induction,
            line_hz: 50.0,
            pole_pairs: 2,
            breakdown: 1000.0,
            breakdown_slip: 0.2,
            transient: 0.0,
            time_constant: 0.05,
            pulsating: 0.0,
            field: 0.0,
            field_slip: 0.05,
        }
    }
}

impl Motor {
    /// The motor, checked as `Motor.__post_init__` does.
    pub fn checked(self) -> crate::Result<Self> {
        if !positive(self.line_hz) || self.pole_pairs < 1 {
            return Err("the motor needs a line frequency and poles".into());
        }
        if !positive(self.breakdown) || !(positive(self.breakdown_slip) && self.breakdown_slip <= 1.0) {
            return Err("the motor's breakdown torque must be positive, at a slip between 0 and 1".into());
        }
        if self.transient.min(self.pulsating).min(self.field) < 0.0 || !positive(self.time_constant) {
            return Err("the motor's torques can't be negative".into());
        }
        Ok(self)
    }

    /// rad/s of the shaft.
    pub fn sync_speed(&self) -> f64 {
        TWO_PI * self.line_hz / self.pole_pairs as f64
    }

    pub fn sync_rpm(&self) -> f64 {
        60.0 * self.line_hz / self.pole_pairs as f64
    }

    /// Kloss's torque at a slip, and its slope dT/ds.
    pub fn cage(&self, slip: f64) -> (f64, f64) {
        let sb = self.breakdown_slip;
        let d = slip * slip + sb * sb;
        (
            2.0 * self.breakdown * slip * sb / d,
            2.0 * self.breakdown * sb * (sb * sb - slip * slip) / (d * d),
        )
    }

    /// The air-gap torque at time t, shaft angle and speed: (T, dT/dθ, dT/dΩ); about `sync_speed` (rad/s, a drive's
    /// ramped one) if given, its slip a share of `slip_base` if given and of the synchronous speed if not.
    pub fn torque(
        &self,
        t: f64,
        angle: f64,
        speed: f64,
        field_on: bool,
        sync_speed: Option<f64>,
        slip_base: Option<f64>,
    ) -> (f64, f64, f64) {
        let ws = sync_speed.unwrap_or_else(|| self.sync_speed());
        let base = slip_base.unwrap_or(ws);
        let (tc, slope) = self.cage((ws - speed) / base);
        let d_speed = -slope / base;
        if self.kind != MotorKind::Synchronous {
            let we = TWO_PI * self.line_hz;
            return (
                tc + self.transient * (-t / self.time_constant).exp() * (we * t).sin(),
                0.0,
                d_speed,
            );
        }
        let p = self.pole_pairs as f64;
        let delta = TWO_PI * self.line_hz * t - p * angle;
        let tf = if field_on { self.field } else { 0.0 };
        let (s2, c2) = ((2.0 * delta).sin(), (2.0 * delta).cos());
        let poles = self.pulsating * s2 + tf * delta.sin();
        let d_angle = -p * (2.0 * self.pulsating * c2 + tf * delta.cos());
        (tc + poles, d_angle, d_speed)
    }

    /// The frequency the motor's torque pulses at, at a slip: the synchronous 2 s f_e; the induction motor's
    /// switch-on transient at the line frequency.
    pub fn pulsation_hz(&self, slip: f64) -> f64 {
        if self.kind == MotorKind::Synchronous {
            2.0 * slip * self.line_hz
        } else {
            self.line_hz
        }
    }
}

/// A motor on the first disk, a load on the last (N·m on its own shaft with the motor at its synchronous speed,
/// ∝ speed²), and how long to run (s).
#[derive(Clone, Debug, PartialEq)]
pub struct StartUp {
    pub motor: Motor,
    pub load: f64,
    pub duration: f64,
}

/// The torque the train takes at the motor's shaft running steadily at `speed` (rad/s): the load and the disks'
/// dampers to ground, each referred by its speed ratio (`drag`, its start-up's motor and load given).
pub fn drag(train: &DriveTrain, motor: &Motor, load: f64, speed: f64) -> f64 {
    let s = train.speeds();
    let r = speed / motor.sync_speed();
    let mut total = load * (r * r) * s[s.len() - 1];
    for (i, d) in train.discs.iter().enumerate() {
        total += d.damping * speed * (s[i] * s[i]);
    }
    total
}

/// The fan's start, direct on line (`FAN_START`).
pub fn fan_start() -> StartUp {
    StartUp {
        motor: Motor {
            breakdown: 1600.0,
            transient: 1500.0,
            time_constant: 0.04,
            ..Motor::default()
        },
        load: 300.0,
        duration: 4.0,
    }
}

/// The compressor's synchronous start (`COMPRESSOR_START`).
pub fn compressor_start() -> StartUp {
    StartUp {
        motor: Motor {
            kind: MotorKind::Synchronous,
            breakdown: 6000.0,
            pulsating: 2000.0,
            field: 10000.0,
            ..Motor::default()
        },
        load: 600.0,
        duration: 3.0,
    }
}

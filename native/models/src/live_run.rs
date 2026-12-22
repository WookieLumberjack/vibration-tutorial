//! What every live model shares: its energy books. `view_models/live_run.py`'s `EnergyRow`, `EnergyView` and
//! `balance`, which this mirrors: the stored energy against what was put in, taken out, and the live changes' own
//! terms (each jump booked, never smoothed), a row each for the ledger, and the sentence saying how closely it
//! closes.

use crate::text::{fmt_with, number};

#[derive(Clone, Debug, PartialEq)]
pub struct EnergyRow {
    pub name: String,
    pub value: f64,   // J
    pub role: String, // its color, a theme role's name
}

impl EnergyRow {
    pub fn new(name: &str, value: f64, role: &str) -> Self {
        Self {
            name: name.into(),
            value,
            role: role.into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EnergyView {
    pub t: Vec<f64>,
    pub stored: Vec<f64>,    // kinetic + potential
    pub put_in: Vec<f64>,    // the drive's work and the hand's
    pub taken_out: Vec<f64>, // by the dampers and friction
    pub changes: Vec<f64>,   // the live changes' net: spring work − capture loss − carried off
    pub rows: Vec<EnergyRow>,
    pub residual: f64, // what the balance misses by (J): rounding
    pub text: String,
}

/// The books: put in + changes − taken out against stored, at the end, and the sentence "Stored now …: `story`. It
/// closes to …", the residual also as a share of the largest row.
pub fn balance(
    t: Vec<f64>,
    stored: Vec<f64>,
    put_in: Vec<f64>,
    taken_out: Vec<f64>,
    changes: Vec<f64>,
    rows: Vec<EnergyRow>,
    story: &str,
) -> EnergyView {
    let last = |v: &[f64]| v[v.len() - 1];
    let residual = last(&put_in) + last(&changes) - last(&taken_out) - last(&stored);
    let scale = rows.iter().map(|r| r.value.abs()).fold(0.0, f64::max);
    let mut text = format!(
        "Stored now {}: {story}. It closes to {}",
        fmt_with(last(&stored), "J", 3, "k", "n", false),
        fmt_with(residual.abs(), "J", 2, "k", "p", false)
    );
    if scale > 0.0 {
        text += &format!(" ({} of the largest term).", number(residual.abs() / scale, 2));
    } else {
        text += ".";
    }
    EnergyView {
        t,
        stored,
        put_in,
        taken_out,
        changes,
        rows,
        residual,
        text,
    }
}

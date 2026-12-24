//! The steady 1X vectors at the rotor's stations and how a probe reads them, `core/rotor_sweep.py`'s
//! `station_positions`, `steady_vectors`, `probe` and the phase it shows (`phase_degrees`, `lag_degrees`).
//!
//! A 1X vector V is complex: a probe reads Re(V e^{iφ}), φ the keyphasor mark's angle. |V| is the amplitude, arg V
//! its phase counted as a lead (the page's), -arg V the lag. For the orbit, x + iy = F e^{iφ} + B e^{-iφ}: F the
//! forward whirl, B the backward, |F| + |B| the major semi-axis.
//!
//! Not ported yet: the tracking filter (`RevolutionTracker`), which comes with the Jeffcott page's live run, and
//! the 2X and 3X a turning shaft's weight drives.

use std::f64::consts::PI;

use faer::c64;

use crate::Result;
use crate::rotor_modes::synchronous_response;
use crate::rotor_system::RotorSystem;

pub const STATIONS: [&str; 4] = ["Bearing A", "Disk", "Midspan", "Bearing B"];
/// The probe directions; "orbit" is the major axis.
pub const DIRECTIONS: [&str; 3] = ["x", "y", "orbit"];

/// The stations' axial positions (m): bearing A, the disk, midspan, bearing B.
pub fn station_positions(system: &RotorSystem) -> [f64; 4] {
    [0.0, system.a(), 0.5 * system.length, system.length]
}

/// The steady 1X vectors at each station, (x, y) = Re(V e^{iφ}), at each speed (`steady_vectors`, order 1, of
/// a round shaft).
pub fn steady_vectors(system: &RotorSystem, omegas: &[f64]) -> Result<Vec<[(c64, c64); 4]>> {
    let z = station_positions(system);
    Ok(synchronous_response(system, omegas)?
        .iter()
        .map(|q| {
            let d = system.deflection_c(q, &z);
            [d[0], d[1], d[2], d[3]]
        })
        .collect())
}

/// One complex number per 1X vector: its amplitude and phase in `direction` (x, y or the orbit's major axis).
pub fn probe(vectors: &[(c64, c64)], direction: &str) -> Vec<c64> {
    let i = c64::new(0.0, 1.0);
    vectors
        .iter()
        .map(|&(x, y)| match direction {
            "x" => x,
            "y" => y,
            "orbit" => {
                let f = (x + i * y) * 0.5;
                let b = (x.conj() + i * y.conj()) * 0.5;
                c64::from_polar(f.norm() + b.norm(), f.arg())
            }
            other => panic!("a probe reads x, y or the orbit, not {other}"),
        })
        .collect()
}

/// NumPy's round, half to even.
fn round_even(x: f64) -> f64 {
    x.round_ties_even()
}

/// NumPy's unwrap of angles (rad): each jump past π taken back by whole turns.
fn unwrap(p: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(p.len());
    let mut shift = 0.0;
    for (k, &v) in p.iter().enumerate() {
        if k > 0 {
            let d = v - p[k - 1];
            let mut dd = (d + PI).rem_euclid(2.0 * PI) - PI;
            if dd == -PI && d > 0.0 {
                dd = PI;
            }
            if d.abs() >= PI {
                shift += dd - d;
            }
        }
        out.push(v + shift);
    }
    out
}

/// The phase lag (degrees) of complex values: unwrapped along them, the first in [-90, 270), or each on the
/// branch nearest `near` (`lag_degrees`).
pub fn lag_degrees(values: &[c64], near: Option<&[f64]>) -> Vec<f64> {
    let lag: Vec<f64> = values.iter().map(|v| -v.arg().to_degrees()).collect();
    if let Some(near) = near {
        return lag
            .iter()
            .zip(near)
            .map(|(l, n)| l + 360.0 * round_even((n - l) / 360.0))
            .collect();
    }
    let radians: Vec<f64> = lag.iter().map(|l| l.to_radians()).collect();
    let mut out: Vec<f64> = unwrap(&radians).iter().map(|r| r.to_degrees()).collect();
    if let Some(&first) = out.first() {
        let turn = 360.0 * ((-90.0 - first) / 360.0).ceil();
        out.iter_mut().for_each(|v| *v += turn);
    }
    out
}

/// The phase (degrees, a lead: arg V) as the page shows it, minus `lag_degrees`: unwrapped, the first in
/// (-270, 90] (`phase_degrees`).
pub fn phase_degrees(values: &[c64], near: Option<&[f64]>) -> Vec<f64> {
    let near: Option<Vec<f64>> = near.map(|n| n.iter().map(|v| -v).collect());
    lag_degrees(values, near.as_deref()).iter().map(|v| -v).collect()
}

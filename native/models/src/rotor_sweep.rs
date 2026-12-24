//! The steady 1X vectors at the rotor's stations and how a probe reads them, `core/rotor_sweep.py`'s
//! `station_positions`, `steady_vectors`, `probe` and the phase it shows (`phase_degrees`, `lag_degrees`).
//!
//! A 1X vector V is complex: a probe reads Re(V e^{iφ}), φ the keyphasor mark's angle. |V| is the amplitude, arg V
//! its phase counted as a lead (the page's), -arg V the lag. For the orbit, x + iy = F e^{iφ} + B e^{-iφ}: F the
//! forward whirl, B the backward, |F| + |B| the major semi-axis.
//!
//! The tracking filter is here too (`RevolutionTracker` into a `TrackedSweep`): a revolution's 1X, 2X and 3X
//! vectors at each station, a revolution a point. Not ported: the steady 2X and 3X a turning shaft's weight drives,
//! and the staged runs (`StagedRun`, `RunUpCoastDown`), which the live pages don't use.

use std::f64::consts::PI;

use faer::c64;

use crate::Result;
use crate::rotor_modes::synchronous_response;
use crate::rotor_system::RotorSystem;
use crate::rotor_waterfall::interp;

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

/// One leg of a run, a row per revolution (`TrackedSweep`): the speed at its middle (rad/s), each station's 1X,
/// 2X and 3X vectors ([x, y] each), and its peaks (max |x|, max |y|, the largest radius).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TrackedSweep {
    /// rpm/s.
    pub rate: f64,
    pub up: bool,
    pub speed: Vec<f64>,
    pub vectors: Vec<Vec<[c64; 2]>>,
    pub peaks: Vec<Vec<[f64; 3]>>,
    pub vectors2: Vec<Vec<[c64; 2]>>,
    pub vectors3: Vec<Vec<[c64; 2]>>,
}

impl TrackedSweep {
    pub fn new(rate: f64, up: bool) -> Self {
        Self {
            rate,
            up,
            ..Default::default()
        }
    }

    pub fn len(&self) -> usize {
        self.speed.len()
    }

    pub fn is_empty(&self) -> bool {
        self.speed.is_empty()
    }

    /// (speed rad/s, the 1X (2X, 3X) reading, the revolution's peak) at one station, in one direction.
    pub fn trace(&self, station: usize, direction: &str, order: usize) -> (Vec<f64>, Vec<c64>, Vec<f64>) {
        let vectors = match order {
            1 => &self.vectors,
            2 => &self.vectors2,
            _ => &self.vectors3,
        };
        let at: Vec<(c64, c64)> = vectors.iter().map(|v| (v[station][0], v[station][1])).collect();
        let column = DIRECTIONS
            .iter()
            .position(|d| *d == direction)
            .expect("x, y or the orbit");
        (
            self.speed.clone(),
            probe(&at, direction),
            self.peaks.iter().map(|p| p[station][column]).collect(),
        )
    }

    /// (the largest 1X amplitude, the speed it came at in rad/s); (0, NaN) if empty.
    pub fn peak(&self, station: usize, direction: &str) -> (f64, f64) {
        let (w, v, _) = self.trace(station, direction, 1);
        // NumPy's argmax: the first largest.
        let best = (0..v.len()).fold(None, |b: Option<usize>, i| match b {
            Some(j) if v[j].norm() >= v[i].norm() => Some(j),
            _ => Some(i),
        });
        best.map_or((0.0, f64::NAN), |i| (v[i].norm(), w[i]))
    }
}

/// The 1X vector and peak displacement over each full revolution of samples fed in order, at any number of
/// stations (`RevolutionTracker`): a revolution runs from φ = 2πk to 2π(k + 1), the part before the first mark
/// skipped; the DFT integrates over φ by the trapezoidal rule, from the last sample before the revolution to the
/// first after it.
#[derive(Debug, Clone, Default)]
pub struct RevolutionTracker {
    phase: Vec<f64>,
    omega: Vec<f64>,
    xy: Vec<Vec<[f64; 2]>>,
    first: Option<i64>,
}

impl RevolutionTracker {
    /// Add samples (phase, Ω, each station's [x, y]) into `sweep`; how many revolutions completed.
    pub fn feed(&mut self, sweep: &mut TrackedSweep, phase: &[f64], omega: &[f64], xy: &[Vec<[f64; 2]>]) -> usize {
        if phase.is_empty() {
            return 0;
        }
        let tau = 2.0 * PI;
        let first = *self.first.get_or_insert_with(|| {
            let f = (phase[0] / tau).floor() as i64 + 1;
            if phase[0] == tau * (f - 1) as f64 { f - 1 } else { f }
        });
        self.phase.extend(phase);
        self.omega.extend(omega);
        self.xy.extend(xy.iter().cloned());
        let turn: Vec<i64> = self.phase.iter().map(|p| (p / tau).floor() as i64).collect();
        let (mut done, mut k) = (0, first);
        // a revolution is done once a sample past it has come
        while let Some(start) = turn.iter().position(|&t| t == k) {
            let Some(hi) = turn.iter().position(|&t| t > k) else {
                break;
            };
            let lo = start.saturating_sub(1);
            let inside: Vec<usize> = (start..hi).filter(|&i| turn[i] == k).collect();
            self.record(sweep, lo, hi, &inside, tau * (k as f64 + 0.5));
            done += 1;
            k += 1;
        }
        self.first = Some(k);
        // The last sample before revolution k, and on.
        let keep = turn.partition_point(|&t| t < k).saturating_sub(1);
        self.phase.drain(..keep);
        self.omega.drain(..keep);
        self.xy.drain(..keep);
        done
    }

    fn record(&self, sweep: &mut TrackedSweep, lo: usize, hi: usize, inside: &[usize], middle: f64) {
        let ph = &self.phase[lo..=hi];
        let xy = &self.xy[lo..=hi];
        let span = ph[ph.len() - 1] - ph[0];
        let stations = xy[0].len();
        let dft = |order: f64| -> Vec<[c64; 2]> {
            (0..stations)
                .map(|s| {
                    std::array::from_fn(|a| {
                        let f = |i: usize| c64::from_polar(xy[i][s][a], -order * ph[i]);
                        let sum: c64 = (0..ph.len() - 1)
                            .map(|i| (f(i + 1) + f(i)) * (0.5 * (ph[i + 1] - ph[i])))
                            .sum();
                        sum * (2.0 / span)
                    })
                })
                .collect()
        };
        let peak: Vec<[f64; 3]> = (0..stations)
            .map(|s| {
                let big = |g: &dyn Fn(&[f64; 2]) -> f64| inside.iter().map(|&i| g(&self.xy[i][s])).fold(0.0, f64::max);
                [big(&|p| p[0].abs()), big(&|p| p[1].abs()), big(&|p| p[0].hypot(p[1]))]
            })
            .collect();
        sweep.speed.push(interp(middle, ph, &self.omega[lo..=hi]));
        sweep.vectors.push(dft(1.0));
        sweep.vectors2.push(dft(2.0));
        sweep.vectors3.push(dft(3.0));
        sweep.peaks.push(peak);
    }
}

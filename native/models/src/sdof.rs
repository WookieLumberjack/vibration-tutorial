//! The Single oscillator's state and what it makes of it: the first part of `view_models/sdof.py`, which this
//! mirrors (its docstring has the laws' matching), and what its panels show: `info` (under the boxes), `frf_view`
//! (the Frequency response built from the recorder's points, with the theory once asked for), `poles_view` and
//! `pole_drag` (the Poles tab), `phase_plane`. The damping laws' own panels are `damping`'s.
//!
//! The state is an `SdofTrial`: the oscillator's m, k and its viscous damper c, the damper's law matched to c at
//! f_n (`matched`), the drive, the sweep and what the page shows. The live mass is built from it (`params`,
//! `drive`): under the hysteretic law, c = ηk/Ω at the frequency it runs at (`hysteretic_c`); friction
//! F_f = πcω_nX/4; the Zener element k₀ and its arm. Under another law than viscous, a viscous ghost runs beside
//! it (`viscous`, `ghosted`).

use faer::c64;

use crate::Result;
use crate::damping_models::{Matched, Model};
use crate::live_mass::{Drive, DriveKind, Params};
use crate::numeric::monotone;
use crate::oscillator::{Oscillator, TWO_PI};
use crate::plot::Curve;
use crate::recorder::Point;
use crate::text::{fmt, fmt_with, number as sig};

pub const TAB_ENERGY: usize = 0;
pub const TAB_FRF: usize = 1;
pub const TAB_LOOP: usize = 2;
pub const TAB_POLES: usize = 3;
pub const RAYS: [f64; 4] = [0.05, 0.2, 0.5, 0.8]; // the damping ratios' rays on the pole plot
pub const POLE_SNAP: f64 = 0.02; // a pole dragged this close to the real axis (of the plot's height) lands on it
pub const JOIN_STEPS: usize = 24; // the smooth curve's points between two measured ones

/// A law's short name (`sdof.SHORT`).
pub fn short(model: Model) -> &'static str {
    match model {
        Model::Viscous => "Viscous",
        Model::Hysteretic => "Hysteretic",
        Model::Coulomb => "Coulomb",
        Model::Zener => "Zener",
    }
}

/// The page's state (`SdofTrial`), its prediction kept by the page beside it.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct SdofTrial {
    pub name: String,
    pub note: String,
    pub mass: f64,
    pub stiffness: f64,
    pub damping: f64, // the viscous damper c, which the other laws are matched to
    pub model: Model,
    pub friction_mm: f64, // friction is matched at this amplitude X
    pub relax: f64,       // the Zener element's loss peak, × f_n
    pub ghost: bool,      // under another law, the viscous mass beside it
    pub x0_mm: f64,       // plucked from here and let go (0: starts at rest)
    pub drive: bool,
    pub kind: DriveKind,
    pub amplitude: f64, // N, or the unbalance mₑe in kg·m
    pub freq_hz: f64,
    pub tune: bool, // drive at f_n
    pub sweep: bool,
    pub sweep_from: f64, // its range, × f_n
    pub sweep_to: f64,
    pub sweep_points: usize,
    pub damping_only: bool, // the loop's force: the damping alone, or with the spring
    pub tab: usize,
}

impl Default for SdofTrial {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            mass: 1.0,
            stiffness: 400.0,
            damping: 2.0,
            model: Model::Viscous,
            friction_mm: 10.0,
            relax: 1.0,
            ghost: true,
            x0_mm: 0.0,
            drive: false,
            kind: DriveKind::Force,
            amplitude: 1.0,
            freq_hz: 3.0,
            tune: false,
            sweep: false,
            sweep_from: 0.33,
            sweep_to: 3.0,
            sweep_points: 15,
            damping_only: true,
            tab: TAB_ENERGY,
        }
    }
}

/// The system the recorder's points belong to: the law and what it's matched with (not the hysteretic stand-in's
/// c, which follows the drive's frequency).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Key {
    pub model: Model,
    pub mass: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub friction_mm: f64,
    pub relax: f64,
}

impl SdofTrial {
    /// The oscillator with its viscous damper c: the page's under that law, the ghost's under the others.
    pub fn viscous(&self) -> Params {
        Params {
            mass: self.mass,
            stiffness: self.stiffness,
            damping: self.damping,
            ..Params::default()
        }
    }

    /// The viscous oscillator: its f_n, ζ and poles are the page's, whatever the law.
    pub fn oscillator(&self) -> Result<Oscillator> {
        Oscillator::new(self.mass, self.stiffness, self.damping)
    }

    pub fn zeta(&self) -> f64 {
        self.damping / (2.0 * (self.stiffness * self.mass).sqrt())
    }

    /// The four laws matched to c at f_n (no damper: matched to a vanishing one).
    pub fn matched(&self) -> Result<Matched> {
        Matched::new(
            self.mass,
            self.stiffness,
            self.zeta().max(1e-9),
            1e-3 * self.friction_mm,
            self.relax,
        )
    }

    /// The drive's frequency: f_n (to 6 decimals) for a tuned trial.
    pub fn drive_freq(&self) -> f64 {
        if self.tune {
            let f = (self.stiffness / self.mass).sqrt() / TWO_PI;
            round_half_even(f * 1e6) / 1e6
        } else {
            self.freq_hz
        }
    }

    /// The live mass under law `model` (the state's own if None), matched as the module says.
    pub fn params(&self, model: Option<Model>) -> Result<Params> {
        let model = model.unwrap_or(self.model);
        if model == Model::Viscous || self.damping <= 0.0 {
            return Ok(self.viscous());
        }
        let m = self.matched()?;
        let p = Params {
            mass: self.mass,
            stiffness: self.stiffness,
            damping: 0.0,
            ..Params::default()
        };
        Ok(match model {
            Model::Hysteretic => Params {
                damping: hysteretic_c(&m, self.drive.then(|| self.drive_freq())),
                ..p
            },
            Model::Coulomb => Params {
                friction: m.friction(),
                ..p
            },
            Model::Zener | Model::Viscous => {
                let (k0, k1, tau) = m.zener()?;
                Params {
                    stiffness: k0,
                    arm_stiffness: k1,
                    arm_damping: k1 * tau,
                    ..p
                }
            }
        })
    }

    /// Whether the viscous ghost runs beside it: asked for, under another law.
    pub fn ghosted(&self) -> bool {
        self.ghost && self.model != Model::Viscous
    }

    pub fn key(&self) -> Key {
        Key {
            model: self.model,
            mass: self.mass,
            stiffness: self.stiffness,
            damping: self.damping,
            friction_mm: self.friction_mm,
            relax: self.relax,
        }
    }

    pub fn drive(&self) -> Drive {
        Drive {
            on: self.drive,
            kind: self.kind,
            amplitude: self.amplitude,
            freq_hz: self.drive_freq(),
        }
    }

    /// The drive's force amplitude at its frequency: F, or mₑeΩ² for the unbalance.
    pub fn force_amplitude(&self) -> f64 {
        self.drive().force()
    }
}

impl SdofTrial {
    /// Under the oscillator's boxes: its f_n and ζ, then what its damping law is now.
    pub fn info(&self) -> Result<String> {
        let o = self.oscillator()?;
        let z = o.zeta();
        let mut parts = vec![format!(
            "f<sub>n</sub> = {} Hz, ζ = {} (c<sub>c</sub> = {} N·s/m).",
            sig(o.natural_hz(), 4),
            sig(z, 4),
            sig(o.critical(), 4)
        )];
        if self.model != Model::Viscous && self.damping > 0.0 {
            parts.push(self.law()?);
            return Ok(parts.join(" "));
        }
        if 0.0 < z && z < 1.0 {
            parts.push(format!(
                "f<sub>d</sub> = {} Hz, τ = {} s, δ = {}, Q = {}.",
                sig(o.damped_hz(), 4),
                sig(o.time_constant(), 3),
                sig(o.log_decrement(), 3),
                sig(1.0 / (2.0 * z), 3)
            ));
        } else if z == 0.0 {
            parts.push("Undamped: it rings for ever.".into());
        } else {
            let what = if (z - 1.0).abs() < 1e-6 {
                "Critically damped"
            } else {
                "Overdamped"
            };
            parts.push(format!(
                "{what}: no oscillation; slowest time constant {} s.",
                sig(o.time_constant(), 3)
            ));
        }
        Ok(parts.join(" "))
    }

    /// What the damping law is, matched to c at f_n.
    fn law(&self) -> Result<String> {
        let m = self.matched()?;
        Ok(match self.model {
            Model::Hysteretic => {
                let c = hysteretic_c(&m, self.drive.then(|| self.drive_freq()));
                let at = if self.drive {
                    format!("the drive's {} Hz", sig(self.drive_freq(), 3))
                } else {
                    "f<sub>n</sub>, free".into()
                };
                format!(
                    "Loss factor η = 2ζ = {}; in time, its stand-in c = ηk/Ω = {} N·s/m at {at}.",
                    sig(m.eta(), 3),
                    sig(c, 4)
                )
            }
            Model::Coulomb => format!(
                "Friction F<sub>f</sub> = πcω<sub>n</sub>X/4 = {}, matched at X = {} mm; it sticks within F<sub>f</sub>/k = {}.",
                fmt(m.friction(), "N"),
                sig(self.friction_mm, 3),
                fmt_with(m.friction() / m.stiffness(), "m", 3, "", "n", false)
            ),
            _ => {
                let (k0, k1, tau) = m.zener()?;
                format!(
                    "k₀ = {} N/m beside an arm k₁ = {} N/m in series with c₁ = {} N·s/m (τ<sub>r</sub> = {}): its loss peaks at {} f<sub>n</sub>.",
                    sig(k0, 4),
                    sig(k1, 4),
                    sig(k1 * tau, 4),
                    fmt(tau, "s"),
                    sig(self.relax, 3)
                )
            }
        })
    }
}

// ------------------------------------------------------------------ the frequency response, built by hand

#[derive(Clone, Debug, PartialEq)]
pub struct FrfView {
    pub points: Curve,  // amplification against frequency: the points landed on this system
    pub lags: Curve,    // their lag (°)
    pub earlier: Curve, // those from before a change, faded
    pub earlier_lags: Curve,
    pub theory: Curve, // the theory's curves (empty unless asked for)
    pub theory_lag: Curve,
    pub band: Option<(f64, f64)>, // the half-power band, with the theory
    pub natural_hz: f64,
    pub drive: Curve, // where the drive is now, from the theory (empty while it's off)
    pub drive_lag: Curve,
    pub nyquist: Curve, // the points as Re H, Im H (m/N)
    pub nyquist_theory: Curve,
    pub amplification: String, // the left axis's name
    pub note: String,
    pub ghost: Curve,  // the viscous ghost's amplification, dashed, under another law (with the theory)
    pub joined: Curve, // a smooth curve through the points, in frequency order
    pub joined_lag: Curve,
    pub joined_nyquist: Curve,
    pub x_span: (f64, f64), // Hz: the sweep's range, and any point or the drive outside it
    pub y_span: (f64, f64), // the amplification axis
}

/// |X|k/F for a force; m|X|/mₑe for an unbalance (X = H mₑeΩ²).
fn amplification(p: &Params, kind: DriveKind, f: f64, h: c64) -> f64 {
    match kind {
        DriveKind::Unbalance => p.mass * h.norm() * (TWO_PI * f).powi(2),
        DriveKind::Force => p.stiffness * h.norm(),
    }
}

/// The lag (°, 0–360) of a response.
fn lag(h: c64) -> f64 {
    (-h.im.atan2(h.re).to_degrees()).rem_euclid(360.0)
}

fn curves(p: &Params, kind: DriveKind, points: &[Point<Key>]) -> (Curve, Curve) {
    let f: Vec<f64> = points.iter().map(|q| q.freq_hz).collect();
    let amp = points
        .iter()
        .map(|q| amplification(p, kind, q.freq_hz, q.response))
        .collect();
    let lags = points.iter().map(|q| lag(q.response)).collect();
    (Curve::new(f.clone(), amp), Curve::new(f, lags))
}

/// Smooth curves through the points in frequency order (amplification, lag, Nyquist), by a monotone cubic against
/// log f, the amplification's on its log too. Fewer than two frequencies, or one twice: none.
fn joined(points: &[Point<Key>], p: &Params, kind: DriveKind) -> (Curve, Curve, Curve) {
    let mut by_f = points.to_vec();
    by_f.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));
    let distinct = by_f.windows(2).all(|w| w[0].freq_hz != w[1].freq_hz);
    if by_f.len() < 2 || !distinct {
        return (Curve::empty(), Curve::empty(), Curve::empty());
    }
    let u: Vec<f64> = by_f.iter().map(|q| q.freq_hz.ln()).collect();
    let mut fine_u = Vec::new();
    for w in u.windows(2) {
        let step = (w[1] - w[0]) / JOIN_STEPS as f64;
        fine_u.extend((0..JOIN_STEPS).map(|i| w[0] + i as f64 * step));
    }
    fine_u.push(u[u.len() - 1]);
    let fine_f: Vec<f64> = fine_u.iter().map(|u| u.exp()).collect();
    let col = |g: &dyn Fn(&Point<Key>) -> f64| by_f.iter().map(g).collect::<Vec<f64>>();
    let amp = monotone(
        &u,
        &col(&|q| amplification(p, kind, q.freq_hz, q.response).ln()),
        &fine_u,
    );
    let lags = monotone(&u, &col(&|q| lag(q.response)), &fine_u);
    let re = monotone(&u, &col(&|q| q.response.re), &fine_u);
    let im = monotone(&u, &col(&|q| q.response.im), &fine_u);
    (
        Curve::new(fine_f.clone(), amp.iter().map(|a| a.exp()).collect()),
        Curve::new(fine_f, lags),
        Curve::new(re, im),
    )
}

impl SdofTrial {
    /// The law's H at `freqs` (friction's by its describing function, at the drive's force there: magnitude only).
    fn model_receptance(&self, freqs: &[f64]) -> Result<Vec<c64>> {
        let m = self.matched()?;
        if self.model != Model::Coulomb {
            return m.receptance(self.model, freqs, 1.0);
        }
        freqs
            .iter()
            .map(|&f| {
                let at = SdofTrial {
                    freq_hz: f,
                    tune: false,
                    ..self.clone()
                };
                Ok(m.receptance(Model::Coulomb, &[f], at.force_amplitude().max(1e-12))?[0])
            })
            .collect()
    }

    /// The Frequency response tab: the points landed on this system and before a change, and the theory if asked.
    pub fn frf_view(&self, current: &[Point<Key>], earlier: &[Point<Key>], theory: bool) -> Result<FrfView> {
        let (p, d, o) = (self.viscous(), self.drive(), self.oscillator()?);
        let law = self.model != Model::Viscous && self.damping > 0.0;
        let (points, lags) = curves(&p, d.kind, current);
        let (earlier_points, earlier_lags) = curves(&p, d.kind, earlier);
        let (joined, joined_lag, joined_nyquist) = joined(current, &p, d.kind);
        let nyquist = Curve::new(
            current.iter().map(|q| q.response.re).collect(),
            current.iter().map(|q| q.response.im).collect(),
        );
        let fn_ = o.natural_hz();
        let (a, b) = (self.sweep_from * fn_, self.sweep_to * fn_);
        let (mut f_lo, mut f_hi) = (a.min(b), a.max(b));
        let mut seen: Vec<f64> = current.iter().chain(earlier).map(|q| q.freq_hz).collect();
        if d.on {
            seen.push(self.drive_freq());
        }
        for f in seen {
            f_lo = f_lo.min(f);
            f_hi = f_hi.max(f);
        }
        let (f_lo, f_hi) = (f_lo / 1.15, f_hi * 1.15);
        let span_f = o.frequency_grid(f_lo / fn_, f_hi / fn_, 1200);
        let viscous_h = o.receptance(&span_f);
        let y: Vec<f64> = span_f
            .iter()
            .zip(&viscous_h)
            .map(|(f, h)| amplification(&p, d.kind, *f, *h))
            .chain(points.y.iter().copied())
            .chain(earlier_points.y.iter().copied())
            .filter(|v| *v > 0.0 && v.is_finite())
            .collect();
        let y_lo = y.iter().copied().fold(f64::INFINITY, f64::min);
        let y_hi = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let y_span = (y_lo / 1.3, y_hi * 1.3);
        let (mut curve, mut theory_lag, mut nyq, mut band, mut ghost) =
            (Curve::empty(), Curve::empty(), Curve::empty(), None, Curve::empty());
        if theory {
            let h = if law {
                self.model_receptance(&span_f)?
            } else {
                viscous_h.clone()
            };
            let amp = |h: &[c64]| {
                span_f
                    .iter()
                    .zip(h)
                    .map(|(f, h)| amplification(&p, d.kind, *f, *h))
                    .collect()
            };
            curve = Curve::new(span_f.clone(), amp(&h));
            if self.model != Model::Coulomb {
                // friction's describing function has no phase
                theory_lag = Curve::new(span_f.clone(), h.iter().map(|h| lag(*h)).collect());
                nyq = Curve::new(h.iter().map(|h| h.re).collect(), h.iter().map(|h| h.im).collect());
            }
            band = if d.kind == DriveKind::Force && !law {
                o.half_power_hz()
            } else {
                None
            };
            if law {
                ghost = Curve::new(span_f.clone(), amp(&viscous_h));
            }
        }
        let (mut drive_point, mut drive_lag) = (Curve::empty(), Curve::empty());
        if d.on && !law {
            let hd = o.receptance(&[d.freq_hz])[0];
            drive_point = Curve::point(d.freq_hz, amplification(&p, d.kind, d.freq_hz, hd));
            drive_lag = Curve::point(d.freq_hz, lag(hd));
        }
        let name = match d.kind {
            DriveKind::Unbalance => "Amplification m|X|/mₑe",
            DriveKind::Force => "Amplification |X|k/F",
        };
        let n = current.len();
        let mut note = if n == 0 {
            "Nothing measured yet. Switch the drive on and let it run: once the swing is steady, a point lands here \
             at the drive's frequency. Change the frequency and wait again, or press Sweep."
                .to_string()
        } else {
            let what = if law {
                format!(" with {} damping", short(self.model).to_lowercase())
            } else {
                " on this oscillator".into()
            };
            let mut note = format!("{n} point{} measured{what}", if n != 1 { "s" } else { "" });
            if earlier.is_empty() {
                note += ".";
            } else {
                note += &format!(", {} faded from before a change.", earlier.len());
            }
            if let Some((lo, hi)) = band {
                note += &format!(
                    " Half-power band {}–{} Hz: ζ ≈ Δf/2f<sub>n</sub> = {}.",
                    sig(lo, 3),
                    sig(hi, 3),
                    sig((hi - lo) / (hi + lo), 3)
                );
            }
            note
        };
        if law && theory {
            note += " The dashed curve is the viscous ghost's.";
            if self.model == Model::Coulomb {
                note += " Friction's curve is its describing function's: none where it would stick, unbounded at \
                         f<sub>n</sub>, and no phase.";
            }
        }
        Ok(FrfView {
            points,
            lags,
            earlier: earlier_points,
            earlier_lags,
            theory: curve,
            theory_lag,
            band,
            natural_hz: fn_,
            drive: drive_point,
            drive_lag,
            nyquist,
            nyquist_theory: nyq,
            amplification: name.into(),
            note,
            ghost,
            joined,
            joined_lag,
            joined_nyquist,
            x_span: (f_lo, f_hi),
            y_span,
        })
    }
}

// ------------------------------------------------------------------ the poles

#[derive(Clone, Debug, PartialEq)]
pub struct PolesView {
    pub poles: Curve,
    pub rays: Vec<Curve>, // ζ = RAYS from the origin, out to the arc
    pub arc: Curve,       // |s| = ω_n
    pub note: String,
}

/// The viscous oscillator's poles (under another `law`, the matched damper's, said so in the note).
pub fn poles_view(p: &Params, law: Model) -> Result<PolesView> {
    let o = Oscillator::new(p.mass, p.stiffness, p.damping)?;
    let s = o.poles();
    let wn = o.omega_n();
    let reach = 1.1 * wn.max(s[0].norm().max(s[1].norm()));
    let rays = RAYS
        .iter()
        .map(|z| Curve::new(vec![0.0, -reach * z], vec![0.0, reach * (1.0 - z * z).sqrt()]))
        .collect();
    let angle = crate::damping_models::linspace(std::f64::consts::FRAC_PI_2, 1.5 * std::f64::consts::PI, 91);
    let arc = Curve::new(
        angle.iter().map(|a| wn * a.cos()).collect(),
        angle.iter().map(|a| wn * a.sin()).collect(),
    );
    let mut note = if o.zeta() < 1.0 {
        format!(
            "s = −{} ± {}i s⁻¹: the pair sits ω<sub>n</sub> = {} rad/s from the origin, at sin⁻¹ζ = {}° from the \
             imaginary axis.",
            sig(-s[0].re, 3),
            sig(s[0].im.abs(), 3),
            sig(wn, 3),
            sig(o.zeta().asin().to_degrees(), 3)
        )
    } else {
        format!(
            "Two real poles, at {} and {} s⁻¹: two decays, no oscillation.",
            sig(s[0].re, 3),
            sig(s[1].re, 3)
        )
    };
    if law != Model::Viscous {
        note = format!(
            "These are the poles of the viscous damper c that the {} law is matched to: its own motion isn't a pair \
             of poles like these (the phase plane below shows what it does). Dragging them still sets k and c. {note}",
            short(law).to_lowercase()
        );
    }
    Ok(PolesView {
        poles: Curve::new(s.iter().map(|p| p.re).collect(), s.iter().map(|p| p.im).collect()),
        rays,
        arc,
        note,
    })
}

/// k and c for the poles σ ± iw, the mass kept.
pub fn pole_pair(mass: f64, sigma: f64, w: f64) -> (f64, f64) {
    (mass * (sigma * sigma + w * w), -2.0 * sigma * mass)
}

/// k and c for a pole dragged to x + iy: `held` is the other pole as the drag began, `spans` the plot's (width,
/// height), which set how near the axis snaps. Off the axis the pair goes there; near it, a real pole, the other
/// staying put (critical damping where two meet).
pub fn pole_drag(p: &Params, x: f64, y: f64, held: c64, spans: (f64, f64)) -> (f64, f64) {
    let (width, height) = spans;
    let x = x.min(0.0);
    if y.abs() > POLE_SNAP * height {
        return pole_pair(p.mass, x, y.abs());
    }
    let tiny = 1e-3 * width;
    let x = x.min(-tiny);
    let other = if held.im.abs() <= POLE_SNAP * height {
        held.re
    } else {
        x
    };
    let other = other.min(-tiny);
    (p.mass * x * other, -p.mass * (x + other))
}

/// The live path in the phase plane: velocity over ω_n against displacement.
pub fn phase_plane(x: &[f64], v: &[f64], omega_n: f64) -> Curve {
    Curve::new(x.to_vec(), v.iter().map(|v| v / omega_n).collect())
}

/// The hysteretic loss's stand-in in time: c = ηk/Ω at the frequency it runs at (f_n free).
pub fn hysteretic_c(m: &Matched, freq_hz: Option<f64>) -> f64 {
    let omega = match freq_hz {
        Some(f) if f != 0.0 => TWO_PI * f,
        _ => m.omega_n(),
    };
    m.eta() * m.stiffness() / omega
}

/// Python's round(): to the nearest whole number, a half to the even one.
fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        r
    }
}

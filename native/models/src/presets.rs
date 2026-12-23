//! Ready-made chains for class: a plain chain, vibration absorbers and tuned mass dampers: `core/presets.py`, which
//! this mirrors (its docstring has the absorber's tuning). An absorber is one more mass on the end of the chain,
//! joined to the last mass by its own spring and damper.

use std::f64::consts::PI;

use crate::Result;
use crate::chain::ChainSystem;
use crate::forcing::ForceSettings;
use crate::modal::modal_analysis;
use crate::text::number as sig;

/// Den Hartog's optimum absorber of mass ratio μ on an undamped SDOF: (f_a / f_primary, ζ_a), ζ_a = c_a/2m_aω_primary.
pub fn den_hartog(mu: f64) -> (f64, f64) {
    (1.0 / (1.0 + mu), (3.0 * mu / (8.0 * (1.0 + mu).powi(3))).sqrt())
}

/// The effective mass (kg) of undamped mode `mode` (0-based) at mass `dof`: 1/φ_dof².
pub fn modal_mass(system: &ChainSystem, mode: usize, dof: usize) -> Result<f64> {
    let phi = &modal_analysis(system)?.modes[mode].shape_mass_normalized;
    Ok(1.0 / (phi[dof] * phi[dof]))
}

/// The primary chain with an absorber of `mass` kg on its last mass, on its own (the last mass held) at `freq_hz`
/// with damping ratio `zeta`.
pub fn with_absorber(primary: &ChainSystem, mass: f64, freq_hz: f64, zeta: f64) -> Result<ChainSystem> {
    let omega = 2.0 * PI * freq_hz;
    let push = |a: &[f64], v: f64| -> Vec<f64> { a.iter().copied().chain([v]).collect() };
    ChainSystem::new(
        push(primary.masses(), mass),
        push(primary.stiffness(), mass * omega * omega),
        push(primary.damping(), 2.0 * zeta * mass * omega),
        vec![0.0; primary.n() + 1], // as the Python: an absorber's chain has no friction
        1.0,
    )
}

/// The primary with a Den Hartog-tuned damper on its last mass, μ times mode `mode`'s modal mass there.
pub fn tuned_mass_damper(primary: &ChainSystem, mu: f64, mode: usize) -> Result<ChainSystem> {
    let m_eff = modal_mass(primary, mode, primary.n() - 1)?;
    let (ratio, zeta) = den_hartog(mu);
    let fn_hz = modal_analysis(primary)?.modes[mode].fn_hz();
    with_absorber(primary, mu * m_eff, ratio * fn_hz, zeta / ratio)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Preset {
    pub name: &'static str,
    pub summary: String, // shown under the parameters once loaded (HTML)
    pub system: ChainSystem,
    pub force: ForceSettings,
    pub absorber: bool, // the last mass is an absorber: compare with the chain without it
}

fn percent(x: f64) -> String {
    format!("{:.0}%", 100.0 * x)
}

/// The four presets (`presets.presets`).
pub fn presets() -> Result<Vec<Preset>> {
    let chain = |m: f64, k: f64, c: f64| ChainSystem::new(vec![m], vec![k], vec![c], vec![0.0], 1.0);
    let uniform = ChainSystem::uniform(4, 1.0, 400.0, 2.0)?;

    let sdof = chain(1.0, 400.0, 1.0)?;
    let f1 = modal_analysis(&sdof)?.modes[0].fn_hz();
    let absorber = with_absorber(&sdof, 0.1, f1, 0.0)?;

    let tmd_mu = 0.05;
    let tmd_primary = chain(1.0, 400.0, 0.5)?;
    let tmd = tuned_mass_damper(&tmd_primary, tmd_mu, 0)?;
    let (tmd_ratio, tmd_zeta) = den_hartog(tmd_mu);
    let f_tmd = modal_analysis(&tmd_primary)?.modes[0].fn_hz();

    let building = uniform.clone();
    let b_mu = 0.05;
    let b_fn = modal_analysis(&building)?.modes[0].fn_hz();
    let b_meff = modal_mass(&building, 0, building.n() - 1)?;
    let building_tmd = tuned_mass_damper(&building, b_mu, 0)?;
    let (b_ratio, b_zeta) = den_hartog(b_mu);

    Ok(vec![
        Preset {
            name: "Uniform chain (4 masses)",
            summary: "The default chain: four equal masses, springs and dampers. Force at m4.".into(),
            system: uniform,
            force: ForceSettings {
                target: 3,
                ..ForceSettings::default()
            },
            absorber: false,
        },
        Preset {
            name: "Vibration absorber (undamped)",
            summary: format!(
                "m1 on k1 is the machine ({f} Hz). m2 is an absorber, a tenth of its mass, tuned to the same {f} Hz \
                 with no damper. Driven at that frequency, m1 stands still: the absorber's spring pushes back with \
                 exactly the applied force.",
                f = sig(f1, 3)
            ),
            system: absorber,
            force: ForceSettings {
                target: 0,
                freq_hz: f1,
                ..ForceSettings::default()
            },
            absorber: true,
        },
        Preset {
            name: "Tuned mass damper (Den Hartog)",
            summary: format!(
                "m1 on k1 is the structure ({} Hz). m2 is a damper of {} of its mass, tuned to {:.3} f₁ with ζ = \
                 c₂/2m₂ω₁ = {:.3} (Den Hartog's optimum). The resonance splits into two low, flat peaks. Force at m1 \
                 at the old resonance.",
                sig(f_tmd, 3),
                percent(tmd_mu),
                tmd_ratio,
                tmd_zeta
            ),
            system: tmd,
            force: ForceSettings {
                target: 0,
                freq_hz: f_tmd,
                ..ForceSettings::default()
            },
            absorber: true,
        },
        Preset {
            name: "TMD on a 4-story building",
            summary: format!(
                "The default chain as a building on shaking ground, with a damper on the roof (m5): {} of mode 1's \
                 modal mass there ({} kg), tuned to {:.3} × {} Hz with ζ = {:.3} (relative to {} Hz). The ground \
                 shakes at mode 1.",
                percent(b_mu),
                sig(b_meff, 3),
                b_ratio,
                sig(b_fn, 3),
                b_zeta,
                sig(b_fn, 3)
            ),
            system: building_tmd,
            force: ForceSettings {
                target: 3,
                freq_hz: b_fn,
                base: true,
                base_amplitude: 0.005,
                ..ForceSettings::default()
            },
            absorber: true,
        },
    ])
}

/// The chain with its last mass (an absorber) taken off, or None for a single mass.
pub fn without_absorber(system: &ChainSystem) -> Result<Option<ChainSystem>> {
    if system.n() > 1 {
        system.resized(system.n() - 1).map(Some)
    } else {
        Ok(None)
    }
}

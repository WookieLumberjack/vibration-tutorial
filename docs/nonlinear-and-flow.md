← [Environments](environments.md) · [Contents](../README.md#contents) · [Control](control.md) →

# Nonlinear and flow

Nonlinear springs, a structure in a fluid, and vibration that feeds itself.

The pages in the order the app's tabs take them.

- [Duffing & Mathieu](#duffing--mathieu): a nonlinear spring: jumps, chaos, and parametric resonance
- [Fluid–structure](#fluidstructure): a cylinder ringing in water, open or in a pipe, and a tank's sloshing, held or damping a structure, live
- [Self-excited vibration](#self-excited-vibration): negative damping and limit cycles, live: stick-slip on a belt, galloping, vortex-induced vibration and flutter

## Duffing & Mathieu

The **Duffing & Mathieu** page runs one mass on a spring with a cubic term live,
m x″ + c x′ + k(1 + μ cos φ) x + k<sub>3</sub> x³ = F cos φ, that hardens (k<sub>3</sub> > 0) or
softens (k<sub>3</sub> < 0) as it stretches. One switch picks what acts on it: nothing (pluck it),
a force on the mass, or a pump that makes the stiffness itself pulse (parametric excitation, the
Mathieu equation), with a little noise for an unstable rest to grow from. It builds on Pendulums'
backbone and harmonic balance.

- **The mass, live**: drawn on its spring beside its free body (the spring's kx and k<sub>3</sub>x³
  apart, the pump's force, the damper's, the drive's). Pluck it, drag its grips, or change m, k,
  k<sub>3</sub> and c in the boxes as it runs: the motion carries on, its momentum kept, each change
  marked on the displacement plot.
- **Response, built by hand**: hold a frequency and, once the swing settles, its point lands; both
  branches at one frequency are kept. A sweep up, down or both lands each drive cycle by direction,
  so its jumps show, and a pluck lands its swings on the backbone as it dies away. *Show the
  theory* draws harmonic balance's curves over them: stable, unstable, the backbone and the folds'
  jumps.
- **Phase plane**: the path since the last change, the Poincaré section (a dot a drive cycle) and
  the steady swing's harmonics, ½X to 5X: a cubic spring's response has 3X in it.
- **Ince–Strutt**: pumped from rest, each pump setting lands a point once rest has grown or stayed,
  with the growth rate fitted to the half harmonic; *Show the theory* draws Floquet's chart behind
  them. Click the chart to pump there.
- **Things to try**: the hardening and softening springs swept, two stable states at 4 Hz, a pluck
  on the backbone, a pluck over a softening spring's hilltop, pumping a linear spring (it grows
  without bound) and a hardening one (it settles), and Ueda's chaos.
- **Notes**: harmonic balance, the backbone (and plucking it out), the jump and its stability, sweep rate and
  critical slowing down, how good one harmonic is, other force laws by their describing functions (a gap,
  Coulomb friction), telling a nonlinear structure from a linear one (level, sweeps both ways, harmonics,
  reciprocity), chaos, parametric excitation, Floquet theory and the Ince–Strutt chart.

![Duffing & Mathieu page, hardening spring (k = 400 N/m, k3 = 10^5 N/m³, c = 1 N·s/m, F = 2 N) swept from 1.91 to 6.05 Hz and back at 120 s a leg, each drive cycle landed by direction over harmonic balance: two stable amplitudes between the folds at 3.64 and 4.45 Hz; the sweep up rides the upper branch to 71 mm and drops at 4.67 Hz, the sweep down follows the lower branch and jumps up at 3.57 Hz](images/duffing_jump.png)

A hardening spring's resonance leans toward higher frequencies, because a bigger swing is a
stiffer one. Sweeping up, the mass rides the upper branch past the linear resonance (3.18 Hz) to
its fold at 4.45 Hz, then drops to the lower branch. Sweeping down, it follows the lower branch to
the other fold, at 3.64 Hz, and jumps up. Near a fold the steady state is barely stable, so a
sweep overruns it before the mass leaves: here it drops at 4.67 Hz and jumps up at 3.57 Hz.

![The hardening spring with no force, its stiffness pulsing ±30 % at 6.37 Hz, twice its natural frequency, from rest: the swing grows at half the pump's frequency and settles at 27.4 mm, and its point lands on the Ince–Strutt chart inside the first tongue, rest having grown as e^(0.0497 ωn t), over Floquet's chart at ζ = 2.5 %](images/duffing_pump.png)

Pump the spring's stiffness instead of pushing the mass and rest itself turns unstable near twice
the natural frequency: the mass swings at half the pump's frequency. On a linear spring the swing
grows for ever (as e<sup>0.05ω<sub>n</sub>t</sup> with μ = 0.3 and ζ = 2.5 %, which the
simulation and the Floquet multipliers agree on), and damping needs a pump deeper than 4ζ to
start it. A hardening spring's swing detunes itself out of the tongue and settles, here at
27.4 mm.

## Fluid–structure

Duffing's mass on a spring, put in water, running live. One switch picks what runs. **A cylinder on a spring**
(a meter of a steel rod, seen end on) rings in water or air, open or inside a pipe; the potential flow it drives
is drawn round it, fading as it slows, and its free body shows the water's push, −m<sub>a</sub>ẍ, always against
its acceleration. Each pluck lands a point on the *Added mass* tab, the added mass worked back from the ring
(m<sub>a</sub> = k/ω² − m): a cylinder carries the water it displaces, C<sub>a</sub> = 1, in air too, though
there it's 1/6500 of the steel; a light body loses more of its frequency; and in a pipe the water squeezing
through the gap multiplies it (Fritz's (R<sub>o</sub>² + R²)/(R<sub>o</sub>² − R²), 20.5 for a 2.5 mm gap).
Change the fluid or the gap as it rings and the momentum of the rod and its water is kept.

![Fluid–structure page: a steel cylinder ringing in open water, the flow round it drawn mid-swing; right, the added-mass coefficient landed by three plucks against the cylinder's radius over the pipe's (1 in open water, 20.5 in a pipe 1.05 times its radius, on Fritz's curve), and each ring's frequency over its dry one against the densities' ratio (0.942 for steel, 0.577 for a body half as dense as water)](images/fluid_structure.png)

**A tank, held still**, sloshes when its surface is tapped (drag the water at the far wall): the *Sloshing* tab
lands each tap's frequency against the depth, ω² = gκ tanh κd, the shallow water's √(gd)/2L and the deep
water's √(gπ/L)/2π, which the depth stops changing. **The tank on a structure** is a tuned liquid damper: its
first sloshing mass on the structure's spring. Drive it and hold a frequency until the swing settles, and the
*Damper* tab lands the structure's swing over its static deflection, building its response by hand; the theory
adds the structure without its water and Den Hartog's best peak. The notes go further than the page: a plate's
modes in water (the AVMI factor, and Lamb's clamped disk), the spring–mass analog's masses, how finely the depth
tunes a damper, and several tanks on one structure.

![Fluid–structure page, a tuned liquid damper: a tank 2 m by 2 m filled to 0.4 m on a 20 t structure at 0.5 Hz, its surface sloshing, driven at 0.5 Hz; right, the structure's swing over its static deflection landed at 0.44, 0.5 and 0.55 Hz (4.88 at 0.5 Hz), on the response with the tank sloshing, against 50.0 without its water](images/liquid_damper.png)

## Self-excited vibration

Fluid–structure's cylinder on a spring, now in a flow that feeds it, running live; one switch picks what runs, each
drawing on a steady source. **A block on a moving belt**, its friction falling as it slips faster: moving with the
belt it is pushed harder, so the fall is a negative damping, and the swing grows until the block sticks to the belt
and slips back (stick-slip; in the phase plane the stuck part rides the belt's speed). **A square section in
wind** gallops past Den Hartog's onset, with two steady swings over a band of speeds. **A cylinder in a current**
sheds vortices, and near its own frequency its motion takes the wake over: lock-in, wider for a light cylinder.
**A wing section** in steady lift: its plunge and pitch frequencies close in as the airspeed grows, and nearly met
one's damping crosses zero, flutter, held to a limit cycle by its stiffening pitch spring; move its center of mass
onto the elastic axis and it no longer flutters. Tap the body (drag it a little off rest and let go) and the
*Onset* tab lands its ζ and frequency against the speed (the wing's two modes both); let it settle and the
*Amplitude* tab lands its steady swing; the *Phase plane* tab draws its path, with what the source fed it and the
damper took over the last cycle. The speed, m, k and c change as it runs, by the boxes or the grips on the body,
the belt's arrow and the flow's. Van der Pol's oscillator, the Hopf point, relaxation oscillations and
quasi-steady flutter are in the notes.

![Self-excited vibration page, a wing section tapped at six airspeeds: on the Onset tab each ring's two modes landed over the theory's, their frequencies closing in from 2.93 and 6.71 Hz at rest to 3.58 and 4.74 Hz at 20 m/s, one's damping crossing zero at 20.7 m/s, the flutter speed](images/self_excited.png)

![Self-excited vibration page, a square section galloping as the wind is stepped up and back down: on the Amplitude tab each steady swing landed over the averaged ones, the lower swing lost past 7 m/s and the upper kept on the way back down to 5 m/s](images/galloping.png)

---

← [Environments](environments.md) · [Contents](../README.md#contents) · [Control](control.md) →

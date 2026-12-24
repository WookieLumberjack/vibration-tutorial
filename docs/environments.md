← [Testing](testing.md) · [Contents](../README.md#contents) · [Nonlinear and flow](nonlinear-and-flow.md) →

# Environments

What a structure meets in service: shocks, roads, fatigue and sound.

The pages in the order the app's tabs take them.

- [Shock and earthquakes](#shock-and-earthquakes): a pulse or an earthquake fired on a shaking table under a row of oscillators and a building
- [Quarter-car](#quarter-car): a car driven live over an ISO 8608 road: comfort, grip and travel, the PSDs built by driving, and half a car
- [Fatigue](#fatigue): a bracket shaken at random, its stress counted by rainflow as it runs: S–N curves, Miner's rule, narrow-band and Dirlik estimates
- [Vibro-acoustics & SEA](#vibro-acoustics--sea): a panel's sound, built live by dwelling: radiation efficiency, coincidence, the mass law and SEA's loss factors

## Shock and earthquakes

The **Shock and earthquakes** page fires a short base motion on a shaking table and runs it live. On
the table stand a row of twelve single-degree-of-freedom oscillators, Q = 10 by custom, their
frequencies spread over the shot's band, and the Simulation page's chain stood up as a building. Each
oscillator's largest absolute acceleration is a dot on the shock response spectrum (SRS), hollow while a
later swing could still pass it and solid once it can't: what a component with that natural frequency
mounted there would see.

- **The shot**: a classical pulse (half-sine, haversine, terminal- and initial-peak sawtooth,
  trapezoid, square), its peak and duration (the duration set from the building), or an earthquake
  matched to a code's design spectrum. *Fire* puts it on the table whenever you like.
- **Handling it**: the row's Q, where the row stands (the table, or a floor: a component mounted
  there), the building's floors, and the building on bearings, all as it runs. A floor's handle,
  dragged sideways, changes its story's stiffness, and the motion carries on.
- **The body**: the table drawn riding with the shot, the building swaying on it and the reeds bent by
  their springs' forces; the picked oscillator's free body (its spring and its damper), its trace
  against the table's, and the spectrum built live.
- **Spectrum** tab: the shot's whole spectrum under the dots, its primary and residual parts on
  request, the pulse's peak and the 2π f Δv line dashed, and four-way paper.
- **Building** tab: each mode an oscillator at its own frequency and damping, driven by Γ times the
  table, so the SRS gives its peak; the story shears combined by ABS, SRSS, NRL or CQC, against the
  run's.
- **Design** tab: a code's spectrum for the ground type, a<sub>g</sub> and the design's damping, the
  mean of the records matched to it, and the building's modes on it, with its base shear and drift by
  CQC.
- **Challenges**: the page's specs (a shock test's pulse, dampers for a base shear, bearings that cut
  the shear without moving too far), checked live as you tune it.
- **Things to try**: a half-sine, a terminal-peak sawtooth, light damping, a component on the last
  mass, the modes combined, soft soil, a soft story and base isolation.

![Shock and earthquakes page: a 10 g, 100 ms half-sine fired under twelve oscillators from 1 to 100 Hz on the default chain. Every peak is in: the hardest hit, at 8.11 Hz, took 16.5 g, 1.65 × the table's peak; the 5.34 Hz oscillator, picked, took 15.1 g while the pulse lasted. On the Spectrum tab the dots sit on the whole Q = 10 spectrum, which peaks at 16.5 g at 8.22 Hz between the dashed 2π f Δv line (Δv = 6.24 m/s) and the table's 10 g](images/shock_spectrum.png)

A 10 g half-sine lasting 100 ms, 0.6 of the default chain's fastest period, puts the building's modes on
the rising side of the spectrum. The spectrum peaks at 1.65 × the pulse, for an oscillator whose period
is a little longer than the pulse.

![Shock and earthquakes page, Building tab: five 10 t stories on a 10 t slab on bearings of 300 kN/m at 15 % damping, under an earthquake record matched to the ground C spectrum at 0.3 g. Mode 1, the whole building on its bearings at 0.34 Hz, carries 99.8 % of the mass; from the spectrum by SRSS the base shear is 55.4 kN, against the run's 55.3 kN](images/shock_isolation.png)

On bearings the whole building moves as one, at a period of 2.94 s, past the spectrum's plateau: the
story above the bearings carries 56 kN, against 223 kN with the building fixed to the ground.

## Quarter-car

The **Quarter-car** page drives a car over a rough road, live. The road is laid as the car goes, to an
ISO 8608 class, so its PSD in space becomes a PSD in time at the car's speed; the car is stepped exactly
over it. The body's acceleration (comfort), the suspension's travel and the tire's dynamic load (grip)
are counted as it drives, and their RMS values settle toward the exact ones.

- **The road**: its class (A to H, each four times the last's PSD), the speed, and a bump laid ahead.
- **The car**: the body, the wheel, the spring, the damper and the tire, all changed as it drives,
  in the boxes or by grips on the body, the wheel, the spring and the damper. *Half car* swaps in half
  a car, the body bouncing and pitching over two wheels 2.6 m apart, the rear wheel on the front's road
  a moment later.
- **The body**: the car drawn driving (the road going by under the tire, the wheel on its tire, the
  body on its suspension), the body's free body (the spring's and the damper's forces, and their sum),
  and a trace of the road, the wheel and the body.
- **PSDs** tab: an output's PSD built as the car drives, by Welch's method since the last change, with
  the exact |H|² G<sub>z</sub> on request.
- **Trade-off** tab: comfort against grip over dampers, a curve per spring, this car on its curve and
  the drive's own values beside it.
- **Half car** tab: how much of the road reaches the body's bounce and its pitch, the wheelbase's delay
  making some frequencies pure pitch and others pure bounce, and the body's two modes against each end's
  own frequency (the same at a dynamic index of 1).
- **Challenge**: a damper for both comfort and grip.

![Quarter-car page: a quarter of a family car after a minute at 72 km/h on a class C road; the body's PSD built from 10 blocks over the exact one, humps at 1.24 Hz (bounce) and 11.8 Hz (wheel hop); the drive's RMS 1.46 m/s² at the body against the exact 1.48, 10.2 mm of travel, the tire's load ±24.5 % of its static 3.33 kN](images/quarter_car.png)

## Fatigue

The **Fatigue** page shakes a bracket at its base with random acceleration, live, and counts the stress
at its root by rainflow as it runs. The bracket carries a payload on a mount; the root's stress has a
peak at each of their modes. Miner's rule adds up the damage the counted cycles do on the detail's S–N
curve, and it grows toward the spectral estimates from the stress PSD: Dirlik's and the narrow-band
(Rayleigh) formula.

- **The shaking**: its level (g²/Hz), flat from 10 to 250 Hz.
- **The bracket**: its mass, the payload, the root's and the mount's stiffness and the damping, all
  changed as it runs, in the boxes or by grips on every mass, spring and damper. A change starts the
  count again.
- **The body**: the bracket and its payload drawn shaking (the root's spring outlined), the bracket's
  free body (the root's spring and damper, the mount's pull, and their sum), and the root's stress.
- **Rainflow** tab: the three-point count as it runs, the last reversals read, those still open on the
  stack ringed, each cycle drawn as it's counted (slow the run to watch).
- **Ranges** tab: the counted ranges' density against Rayleigh's and Dirlik's, and each weighted by
  the damage it does: where the damage comes from.
- **Damage** tab: the S–N curve (its slope and its range at two million cycles), the counted cycles
  against it, and Miner's sum as it grows against the two estimates' straight lines.

![Fatigue page: the bracket after 60 s; 4680 cycles counted, a life of 6.16 hours at that rate, against Dirlik's 6.01 hours and the narrow band's 5.36](images/fatigue.png)

## Vibro-acoustics & SEA

How a vibrating panel makes sound, and how much sound gets through it. The panel is Continuous systems'
simply supported plate, 600 × 400 mm, set in a wall between two rooms and run live by its modes, driven by a
shaker at a point or by sound from the room behind at an angle. At each drive frequency a point lands once the
start-up has died away: the panel's mean-square velocity, the sound power it sends into the room, its
**radiation efficiency** σ = W/ρcS⟨v²⟩, the radiation's own loss factor and, under sound, the transmission loss.

- **The drive**: a shaker or sound, its frequency, the shaker's point (drag the + on the panel), the sound's
  angle, and *Sweep*, which steps through the third octaves from 100 Hz to 8 kHz, a point at each.
- **The panel**: its thickness, material (steel, aluminum, glass) and loss factor, changed as it runs: the
  motion carries on and the measurement starts again.
- **The body**: the panel from the room, its deflection in color; a slice across its middle out into the
  room, the panel's section moving and the sound that landed with the last point; the forces on the whole
  panel (the drive, the edges' hold, the damping, M times its mean acceleration); the measured velocity
  settling after each change.
- **Radiation** tab: the landed σ against Maidanik's band average and the infinite plate's
  1/√(1 − f<sub>c</sub>/f), and the bending and sound wavenumbers crossing at the **critical frequency**
  f<sub>c</sub> = (c²/2π)√(ρh/D), 3.99 kHz for 3 mm of steel.
- **Transmission** tab: the landed TL against the mass law at normal incidence, the infinite panel at the
  sound's angle (its coincidence dip at f<sub>c</sub>/sin²θ) and field incidence.
- **SEA** tab: the radiation's loss factor against ρcσ/ωm″ and the panel's own η, and the shaker's power in
  and the sound out against SEA's band averages, the infinite plate's F²/16√(Dρh) and its share
  η<sub>rad</sub>/(η + η<sub>rad</sub>).
- **Things to try**: a shaker sweep, a corner mode, above coincidence, sound as a small leak, the mass law,
  coincidence at an angle, a glass pane, damping at coincidence. **Challenges**: the critical frequency,
  the mass law, a window's glass for a TL and its dip, coupling loss factors and reciprocity.

![Vibro-acoustics & SEA page: a 3 mm steel panel shaken and stepped through the third octaves, live; center, the panel's deflection with the shaker, the sound in a slice across its middle, the forces on it and its velocity settling; right, the radiation efficiencies landed so far against Maidanik's band average, and the wavenumbers crossing at the critical frequency, 3.99 kHz](images/vibroacoustics.png)

---

← [Testing](testing.md) · [Contents](../README.md#contents) · [Nonlinear and flow](nonlinear-and-flow.md) →

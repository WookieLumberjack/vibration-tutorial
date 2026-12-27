[Contents](../README.md#contents)

# Code layout

- `core/model.py`: assembles $M$, $C$, $K$ and the state-space matrices, and the force in each element.
- `core/modal.py`: classical modes (`scipy.linalg.eigh`), all 2N state-space eigenpairs
  (`scipy.linalg.eig`), the MAC pairing, the modal-coordinate map, and the frequency response.
- `core/frf_matrix.py`: the full receptance matrix and its modal (pole–residue) terms.
- `core/describing.py`: the describing-function (harmonic balance) response with Coulomb
  friction: each friction force's first harmonic, solved per frequency for the sliding and
  stuck masses.
- `core/simulator.py`: the exact first-order-hold time stepper (piecewise, with stick-slip friction) and its exact energy ledger.
- `core/presets.py`: the preset chains, vibration absorbers and Den Hartog's tuning.
- `core/energy.py`: kinetic, potential and stored energy, and the energy in each mode.
- `core/measurement.py`: the virtual modal test: excitation signals, a fast exact response
  (the FOH update diagonalized into one first-order filter per eigenvalue, or the simulator's
  stick-slip stepping with friction), anti-alias
  filtering and sampling, noise, windows, and the H1/H2 and coherence estimates.
- `core/oma.py`: operational modal analysis: the cross-spectral matrix (the reference the live
  record's Welch is held to), frequency domain decomposition and enhanced FDD's bell and
  autocorrelation fit, covariance-driven stochastic subspace identification, the harmonic test
  (filtered kurtosis), and a hammer test through the virtual modal test's chain (Model
  updating's measurement). The record itself is made live, by `view_models/live_oma.py`.
- `core/random_vibration.py`: random vibration: band-limited force or base-acceleration PSDs,
  the response's PSD H G Hᴴ and cumulative RMS, Miles' equation mode by mode, a record synthesized
  to the PSD and stepped by the exact FOH update, and Welch's estimate.
- `core/noise.py`: band-limited random inputs stepped live: white knots linear between, a
  Butterworth filter carried as states, and the chain driven by them on its masses or its base
  (Random vibration's, OMA's and Fatigue's runs; next Quarter-car's road and the shock table).
- `core/complex_modes.py`: non-proportional damping: the proportional approximation's poles against the
  exact ones, and a damper's or spring's root locus (the Simulation page's Damping tab).
- `core/model_updating.py`: model updating and correlation: the model as the structure with errors,
  the test (the virtual modal test's or the exact modes with noise) at chosen sensors, the MAC and
  its pairs, frequency errors, the auto-MAC and COMAC; frequency sensitivities in closed form, and
  Gauss–Newton updating of masses, springs and dampers with regularization.
- `core/force_id.py`: force identification: G from the FOH update's Markov parameters (displacement or
  acceleration sensors), its SVD, the plain inverse, truncated SVD and Tikhonov, the L-curve's corner and the
  discrepancy principle.
- `core/test_planning.py`: sensor placement by effective independence (and weighted by the driving-point
  residue), its Fisher information, noise and auto-MAC; operational deflection shapes and each mode's
  share of them.
- `core/shock.py`: shock response spectra: the classical pulses, measured records and syntheses to a
  target (damped sines or wavelets), the oscillators stepped by the exact first-order-hold update
  (primary, residual, positive and negative peaks), and the chain on a shaken base, its peaks from the
  SRS mode by mode (ABS, SRSS, NRL) against the exact response.
- `core/identification.py`: modal parameter extraction from a measured FRF column: peak
  picking, circle fit, LSCF with its stabilization diagram, LSFD (with complex modes, or real ones), matching to
  the exact modes (MAC), and how complex a shape is (MPC, MPD).
- `core/substructure.py`: component mode synthesis (Craig–Bampton, Rubin, MacNeal), mode
  comparison (frequency error, MAC) and the reduced-model FRF.
- `core/modal_coupling.py`: two subsystems reduced to one oscillator each and joined as a 2-DOF
  model (effective, residual and tip modal masses), its comparison with the chain, the
  drive-point FRFs, and the frequency and mass-ratio sweeps.
- `core/cms_response.py`: the full chain and a reduced model stepped side by side under the
  same force (MacNeal's massless boundary condensed statically).
- `core/back_expansion.py`: recovery of the interior DOFs from the coupled solution (by T,
  from the boundary alone, and by re-solving each interior with the boundary motion imposed,
  stepped in the same exact update) and of the spring forces.
- `core/frame.py`: a plane frame or truss of bars, Euler–Bernoulli or Timoshenko beams, springs,
  dampers and point masses: each element's local matrices and T, assembly, supports, unused and massless
  DOFs (condensed), mechanisms, the modes and their strain-energy split, and presets.
- `core/frame_response.py`: the frame's forced response two ways, the conventional real modes (ΦᵀCΦ's
  diagonal) and the state space (a damper on a massless DOF kept as a first-order state): Rayleigh damping,
  the complex modes paired with the undamped ones, FRFs, and the exact response to a harmonic force, an
  impulse or a step from rest.
- `core/rotor.py`: the Jeffcott rotor's model: shaft (beam elements: massless and condensed to the
  stations, or with mass and reduced to the stations and its fixed-interface modes), disk,
  bearings and the gyroscopic matrix, the 1X loads (unbalance, the disk's skew, the shaft's bow), an
  asymmetric shaft's turning stiffness, a cracked shaft (`Crack`: a hinge at the crack, breathing open
  under the weight), oil films linearized about each journal's equilibrium, and magnetic bearings with
  their controllers' states in the state vector.
- `core/rotor_modes.py`: its whirl: the modes at a speed (an asymmetric or cracked shaft's Floquet modes,
  in axes turning with the shaft or by Hill's method), the Campbell diagram and critical speeds, and the
  steady states: the 1X response, harmonic balance (`harmonic_response`, `gravity_response`), and every
  harmonic together (`steady_harmonics`, 1X–3X).
- `core/rotor_simulator.py`: its time response: an exact FOH stepper that follows a speed ramp, with the
  turning stiffness as a mid-step kick, the films stepped with their whole force (`nonlinear_films`), the
  stator ring's rub and the thermal bow.
- `core/fluid_bearing.py`: the plain journal bearing by short-bearing (Ocvirk) theory: its
  equilibrium, the eight stiffness and damping coefficients in closed form, and the film's whole
  force, in closed form (`force`) and by quadrature (`film_force`) to check it.
- `core/magnetic_bearing.py`: the active magnetic bearing: the magnets' negative stiffness and
  current gain, the PID with a filtered derivative behind a first-order amplifier, its transfer
  function (`gain`) and its state space.
- `core/rotor_sweep.py`: run-up and coast-down: the steady-state 1X (and gravity's 2X) vectors at each station,
  once-per-revolution tracking of the 1X and 2X vectors and peak (`RevolutionTracker`), and
  `RunUpCoastDown`, which drives the stepper through a sweep and records each leg.
- `core/rotor_balance.py`: single- and two-plane balancing: influence coefficient and matrix,
  correction weights, and `SteadyMeasurement`, which runs the stepper at a speed, lets it settle and averages the
  1X vector over some revolutions.
- `core/rotor_presets.py`: the rotor page's presets, each a `RotorSystem` with a speed range
  and a note.
- `core/rotor_stability.py`: the least damped mode, the onset speed of instability (swept,
  then bisected, with the end of the band if it ends), the log decrement, the full spectrum of
  an orbit, and `AsymmetryChart`, the growth rate against asymmetry and speed, filled in a few
  cells at a time.
- `core/rotor_waterfall.py`: `Waterfall`, full spectra of the orbits taken block by block as
  samples are fed in, each with the free whirl frequencies at its speed, and the latest run-up
  or coast-down among them.
- `core/duffing.py`: the Duffing oscillator: harmonic balance's response curve (traced by
  amplitude, unstable branch included) with its folds and backbone, the pumped spring's
  half-harmonic response and first tongue, the Floquet growth rate over the Ince–Strutt chart, the
  swept drive, an exact FOH stepper with the cubic's and the pump's forces found by Newton each
  step, each drive cycle's first and half harmonics, and the page's presets.
- `core/added_mass.py`: added mass: a sphere's and a cylinder's in open fluid and inside a
  concentric wall, their potential flow, and a baffled plate's modal added mass (its AVMI factor)
  from the wavenumber integral of its mode shape.
- `core/sloshing.py`: sloshing in a rectangular tank: its modes' frequencies and flow, the
  spring–mass analog's rigid and sloshing masses, and a tuned liquid damper on a structure (its
  response with the sloshing masses eliminated, Den Hartog's tuning, the peak against depth).
- `core/torsional.py`: torsional drive trains: disks, shafts and gear meshes (with transmission
  error), the modes and their twist, the train referred to one shaft and with rigid gears, the
  orders and torsional critical speeds, the steady forced response, and the page's presets.
- `core/torsional_startup.py`: a motor starting the train: the induction motor's curve and
  switch-on transient, the synchronous motor's 2× slip pulsation and field, a load rising as speed
  squared, the exact FOH stepper with the two torques found by Newton each step, the steady running
  torques, and the start-up presets.
- `core/continuum.py`: a string, a bar or an Euler–Bernoulli beam: the exact modes (the beam's from
  its ends' frequency equation), meshes of N elements with lumped, consistent or mixed mass, their
  dispersion (in closed form, or a node's Bloch wave), each mode's error and its convergence with
  N.
- `core/continuum_bodies.py`: the Continuous systems page's live bodies, each exact at any instant:
  the continuum by its modes (a thick beam's frequencies Timoshenko's; a plate's), or d'Alembert's
  waves where a matched end or a joint leaves no modes; the mesh by its own modes, or its state's with
  a dashpot; a shaken or pushed end; and the wavenumber read off a driven pattern.
- `core/continuum_waves.py`: a pulse on the continuum (a digital waveguide carrying d'Alembert's
  waves, with the ends, a dashpot and a step scattering them in closed form, or a beam's exact
  modes) and on the mesh (stepped by its exact matrix exponential): the reference the live bodies
  are checked against.
- `core/pendulum.py`: pendulums (simple, a rod, a torsion disk, inverted): the exact period by
  quadrature, Duffing's estimate, the swing by `solve_ivp`, the phase plane's orbits, and a rod's
  best pivot.
- `core/periodic.py`: periodic forces as Fourier series in closed form, each harmonic's response, and
  the exact periodic steady state from one FOH-stepped period.
- `core/double_pendulum.py`: a double pendulum: its whole equations (Lagrange's), small-swing M and K in
  the rods' angles or the elbow's bend, the free-body rows and how to mix them, the modes, a release
  stepped whole beside the linear model, and two releases drifting apart.
- `core/beams_plates.py`: a simply supported beam by Euler–Bernoulli, Rayleigh, shear and Timoshenko
  theory, wave speeds, rectangular and circular plates' modes and shapes, and mode counts.
- `core/integration.py`: central difference, Newmark, HHT-α, RK4, explicit Euler and the exact update
  on one or two masses, and each scheme's amplification matrix (spectral radius, period error,
  numerical damping).
- `core/fatigue.py`: a stress PSD of one or two peaks, any PSD's spectral moments, rainflow counting (ASTM
  E1049; `Rainflow` as a record arrives), Basquin and Miner, and the narrow-band and Dirlik estimates.
- `core/quarter_car.py`: a quarter-car on an ISO 8608 road: the transfer functions, the outputs' PSDs
  and RMS, the comfort–grip trade-off, and a drive stepped exactly.
- `core/rigid_mounts.py`: a box on mounts with six degrees of freedom: K = Σ Tᵀ K<sub>m</sub> T, the
  modes and their kinetic-energy split, the elastic center (overall and each plane's), the focal tilt, and
  the forced response to an unbalance or a torque (each mount's force, modal forces, the torque roll axis).
- `core/seismic.py`: a design spectrum, the building's modal masses and peaks, ABS/SRSS/NRL/CQC, and
  synthesized records stepped mode by mode.
- `core/radiation.py`: a baffled panel's sound: the critical frequency, each mode's radiation efficiency
  (Wallace's integral), their band average against Maidanik's, the point-driven panel's input and radiated
  power, and the infinite plate's transmission loss (mass law, coincidence dip).
- `core/sea.py`: statistical energy analysis: two coupled oscillators' exact power flow against Lyon's β, a
  right-angle corner's bending-wave transmission and coupling loss factor, and two plates and a room solved band
  by band.
- `core/variability.py`: Monte Carlo on the chain with lognormal scatter and the first-order estimate,
  and a mistuned bladed ring's modes, localization and forced response.
- `core/xoshiro.py`: the egui app's random generator (xoshiro256**), for draws both apps must make alike
  (Variability's scattered chains and mistuning patterns; Shock's transient, noise, synthesis delays and earthquake
  records; the Quarter-car's laid road; the random knots `view_models/live_random.py` shakes Random vibration's and
  Fatigue's chains with).
- `core/self_excited.py`: van der Pol, galloping, a wake oscillator and two-mode flutter: their
  stability, limit cycles by averaging, and time responses.
- `core/active_control.py`: velocity feedback on the chain (the closed loop with lags), the modal
  estimate, tracked damping, a tuned mass damper to compare, and skyhook isolation.
- `core/diagnostics.py`: a gearbox's vibration (mesh, gear and bearing faults), stepped live with the shaft
  (`CasingStepper`), order tracking by angular resampling, envelope analysis and the cepstrum.
- `core/rotor_measurements.py`: a rotor measured as a machine is: proximity probes at its bearings (any angle,
  any distance from the bearing) and pedestal velocity transducers, a bow and the shaft's runout, the
  one-revolution DFT and a band tracking filter, and whether a rotor can be run up and measured.
- `core/rotor_fits.py`: a run-up's 1X vectors fitted over speed: half-power, phase slope, circle fit and
  complex-numerator LSCF on one sensor or all, compared with the exact criticals; complex MAC against speed.
- `core/rotor_swept_fit.py`: the swept fit: each critical modeled as an oscillator driven as the run drove it
  (the leg's ramp, its tracker, the 2X image), its speed and damping searched, its coefficients solved linearly.
- `course/`: the course's content without Qt: its order and links (`links.py`), symbols (`notation.py`),
  reading (`references.py`) and color themes (`style.py`); each page's trials, problems and notes
  (`*_trials.py`) and its notes' figures (`*_figures.py`); the notes gathered and exported (`notes_pages.py`,
  `notes_export.py`). It imports `core/` and `view_models/` but never Qt or `gui/`
  (`tests/test_qt_free.py`), so a second front end (a web one) imports the same package.
- `gui/`: the PySide6 and pyqtgraph interface. It runs on a ~60 fps timer that advances
  the simulator by wall-clock time × speed. `course/style.py` holds the color themes; every
  widget reads its colors from the current one (`colors.mass[i]`, `colors.force`) and
  redraws in a new one through its `apply_theme()`. Log axes use `gui/axes.py`, which labels
  only as many ticks as fit. What the reader drags on a plot is `gui/drag.py`'s: a `DragLine` (a value,
  with a grip) a `DragDot` (a point sliding along a curve) or a `DragPoint` (a point dragged anywhere, a pole), each a signal the page binds to its box.
  A mode shape swings on a plot by `gui/mode_swing.py`'s `ModeSwing` (Re(ψ e<sup>iθ</sup>) and its moving
  nodes, on its own frame loop): Modal coupling.
  A page runs its body live: the
  Single oscillator's mass (`view_models/live_mass.py`, the chain's `Simulator` with one
  mass or `core/arm_mass.py`'s Zener arm), Vibration isolation's machine on its mounts
  (`view_models/live_isolation.py`, drawn with its grips by `gui/isolation_view.py`), drawn with its grips (`gui/live_body.py`) and its forces beside it on the mass held still
  (`gui/free_body_view.py`), with the
  parts they share (`gui/live_parts.py`: the energy tab, the damping laws' loop tab, the change marks, the run's controls). A page's practice specs can sit on
  the page as challenges, checked live as its controls move (`gui/challenge.py`'s `ChallengeBox`).
- `view_models/`: what a page shows, worked out without Qt (its curves, markers, ranges and readout
  texts, from its settings), so its readouts are tested as printed and its plots could be drawn
  elsewhere; the page's widget only binds them. Every page has one;
  `tests/test_view_models.py` and each page's own tests check them.
- The Theory notes are HTML files in `theory/`, read by `course/links.py`'s `load_notes`. Their display
  equations are written in LaTeX and typeset by [ziamath](https://github.com/cdelker/ziamath)
  (`course/maths.py`); the app's text is set in the bundled IBM Plex Sans and inline math in the bundled STIX Two Text font (`fonts/`, both under the SIL Open
  Font License). Each page's table of symbols and the glossary come from one list, `course/notation.py`, and
  its *Further reading* from `course/references.py`. The figures are SVG drawn in the theme's colors
  (`course/figures.py`), and `gui/notes_view.py`'s browser draws the equations and figures.

To measure the frame rate on your own display, start the app with `VIB_FRAME_STATS=1`
(e.g. `VIB_FRAME_STATS=1 uv run python -m vib_tutorial`): an overlay in the corner shows the running
page's frames per second, the time each frame spends computing and painting (median and 95th
percentile) against the display's refresh, the share of late frames, and the simulation's speed
against real time. `VIB_FRAME_STATS=frames.csv` also logs every frame to that file, with
what was on screen (page, sub-tab, rotor preset, window size, display scale and refresh rate)
and what you clicked, typed or picked in between. `uv run python scripts/frame_report.py
frames.csv` then summarizes it by view and input: frames per second, computing and drawing
time for each.

`scripts/egui_screenshots.py` regenerates the images in `docs/images` from the egui app, each in
the state its caption describes, drawn headless through wgpu (`native/app/examples/screenshots.rs`
sets each up): `uv run python scripts/egui_screenshots.py`, or name the shots to retake, e.g.
`... chirp pluck`.

The `core` package has no Qt dependency, so you can use it from scripts or notebooks. Two whole
studies are in [`examples/`](../examples): a tuned mass damper's effect against its mass, and a
rotor's critical speeds as its bearings stiffen. The tour below, and the examples, run in the tests
(`tests/test_examples.py`), so they keep up with the code:

```python
from vib_tutorial.core import ChainSystem, modal_analysis

chain = ChainSystem([1.0] * 4, [400.0] * 4, [15.0, 2.0, 2.0, 2.0])
res = modal_analysis(chain)
[(m.fn_hz, m.zeta_modal, m.damped.zeta) for m in res.modes]  # classical, N modes
[(m.eigenvalue, m.shape) for m in res.complex_modes]  # state-space, 2N modes

import numpy as np
from vib_tutorial.core import Simulator, modal_coordinate_map

sim = Simulator(chain)
sim.set_displacement(0.01 * res.modes[2].shape)  # release classical mode 3
t, x, v, f = sim.advance(2.0)  # per-step samples
z = np.hstack([x, v])
q = z @ modal_coordinate_map(chain, res)  # classical, (steps, N), m
eta = z @ modal_coordinate_map(chain, res, complex_modes=True)  # one per pair, m

from vib_tutorial.core import modal_energies

E = modal_energies(chain, res, x, v)  # (steps, N), J; rows sum to T + V
sim.energy_added + sim.work - sim.dissipated - sim.stored_energy  # ~1e-15 J: exact balance
added, work, dissipated, friction = sim.ledger.T  # the same ledger at each step of the last advance

from vib_tutorial.core import ForceController, ForceKind, ForceSettings, element_forces, pluck_shape, transmissibility

spring, damper = element_forces(chain, x, v)  # (steps, N) tension, N
sim.set_displacement(pluck_shape(chain, 1, 0.02))  # hold m2 at 20 mm, then let go

shake = ForceController(
    ForceSettings(kind=ForceKind.CHIRP, sweep_start_hz=0.5, sweep_end_hz=8.0, base=True, base_amplitude=0.005)
)  # 5 mm ground sweep
sim = Simulator(chain, shake)
shake.switch_on()
t, x, v, xg = sim.advance(2.0)  # xg: the ground motion, m
transmissibility(chain, np.array([0.5, 2.0]))  # X / X_g, (freqs, N)

from vib_tutorial.core.presets import den_hartog, tuned_mass_damper, with_absorber

tmd = tuned_mass_damper(ChainSystem.uniform(4), mu=0.05)  # 5-mass chain, damper on m4 tuned to mode 1
den_hartog(0.05)  # (f_a / f_1, zeta_a on f_1) = (0.952, 0.127)

from vib_tutorial.core import compare_modes, craig_bampton

s = ChainSystem.uniform(8)
cb = craig_bampton(s, interfaces=[3], n_kept=[1, 1])  # cut at m4, 1 mode each
[(c.fn_true, c.fn_red, c.mac) for c in compare_modes(cb, modal_analysis(s))]

from vib_tutorial.core import compare_coupled, coupled_model
from vib_tutorial.core.modal_coupling import coupled_frf, sweep

pair = coupled_model(chain, split=2)  # A = m1-m2, B = m3-m4, mode 1 of each
[(c.fn, c.fn_full, c.error) for c in compare_coupled(pair, res)]  # 2-DOF vs chain
coupled_frf(pair, np.array([1.0, 2.0]), "free")  # x4 / F4 of the 2-DOF model
sweep(pair, "mass").two_dof  # (points, 2) Hz as mu is swept

from vib_tutorial.core import free_interface
from vib_tutorial.core.cms_response import CMSResponse

rubin = free_interface(s, interfaces=[3], n_kept=[1, 1])  # B keeps its rigid-body mode
macneal = free_interface(s, [3], [1, 1], residual_mass=False)  # massless residual: 2 modes

step = ForceController(ForceSettings(kind=ForceKind.STEP, amplitude=10.0))
both = CMSResponse(cb, step)  # full and reduced, same force at the tip
step.switch_on()
t, x_full, x_cb, f = both.advance(2.0)  # (steps, N) each; x_cb = T r

from vib_tutorial.core import Acquisition, Excitation, FrfEstimator, MeasurementSettings, Processing, Window

acq = Acquisition(
    chain, MeasurementSettings(excitation=Excitation.RANDOM, input_dof=3, fs=20.0, block=1024, averages=20, overlap=0.5)
)
while not acq.done:
    acq.step()  # one block per step
est = FrfEstimator(acq, Processing(window=Window.HANN, response_noise=0.02)).estimate()
est.freqs, est.H, est.coherence  # (F,), (F, N), (F, N)

from vib_tutorial.core.identification import auto_select, lscf, lsfd, match_modes

band = (0.0, acq.settings.band)
stab = lscf(est.freqs, est.H, band, max_order=30)  # poles at every order
ident = lsfd(est.freqs, est.H, band, [stab.pole(o, i) for o, i in auto_select(stab)])
[(r.mode, r.identified and r.identified.fn_hz, r.mac) for r in match_modes(ident.modes, res, 8.0)]

from vib_tutorial.core.rotor import STEEL, Bearing, RotorSystem
from vib_tutorial.core.rotor_modes import campbell, synchronous_response
from vib_tutorial.core.rotor_simulator import RPM, RotorSimulator

rotor = RotorSystem(position=0.3, bearing_a=Bearing(kx=2e4, ky=8e4))  # disc off centre, A anisotropic
M, C, G, K = rotor.matrices()  # 8x8; M q'' + (C + ΩG) q' + (K + ΩH) q = f
[(w * RPM, whirl) for w, whirl, zeta in campbell(rotor, 1000.0).criticals]  # rpm, +1 forward
Q = synchronous_response(rotor, np.array([150.0]))  # steady whirl at 150 rad/s, complex (1, 8)
bent = rotor.with_(bow=10e-6, bow_angle=np.pi, skew=np.radians(0.1))  # bow against the heavy spot, disc skewed
weighted = rotor.with_(weights=(2e-5 * np.exp(1j * np.pi),))  # a 20 g·mm balance weight at 180° from the mark
rotor.with_(gravity=9.81).static_deflection()  # sag under its own weight, (8,)
heavy = rotor.with_(density=STEEL, elements=8)  # the shaft's own mass: beam elements
heavy.n_dof, heavy.fixed_interface_freqs  # (12, ...): q = 8 stations + 2 shaft modes per plane
spin = RotorSimulator(rotor)
spin.target = 3000 / RPM  # ramps at spin.accel (rad/s²)
r = spin.advance(0.25)  # r.t, r.q (steps, 8), r.omega, r.phase

from vib_tutorial.core.rotor_sweep import RunUpCoastDown, probe, steady_vectors

V = steady_vectors(rotor, np.linspace(10.0, 300.0, 500))  # 1X vectors (500, 4 stations, x/y), complex
spin.accel = 1000 / RPM  # 1000 rpm/s
up, down = RunUpCoastDown(spin, 800 / RPM, 2400 / RPM).run()  # each leg tracked once per revolution
w, v, peak = up.trace(1, "x")  # disc, x probe: speed, 1X vector, max |x|
up.peak(1, "orbit")  # (largest 1X major axis, speed it came at)

from vib_tutorial.core.rotor_modes import gravity_response
from vib_tutorial.core.rotor_stability import full_spectrum, stability_onset

unstable = RotorSystem(internal_damping=20.0, bearing_a=Bearing(kxy=5e3))  # H = unstable.circulatory()
onset = stability_onset(unstable, 1000.0)  # Onset(omega, freq_hz, whirl) or None
whip = RotorSystem(bearing_a=Bearing(swirl=0.5), bearing_b=Bearing(swirl=0.5))  # k_xy grows as cΩ/2
stability_onset(whip, 1000.0).order  # 0.5: the whirl at half the speed at onset
overhung = RotorSystem(position=1.2)  # the disc 0.2 L past bearing B
f, amp = full_spectrum(r.t, r.q[:, [1, 5]])  # disc orbit: +f forward, −f backward
two_pole = RotorSystem(asymmetry=0.15, gravity=9.81)  # EI(1 ± 0.15), stiff axis at the mark
band = stability_onset(two_pole, 300.0)  # unstable from band.omega to band.end (rad/s)
q0, q2 = gravity_response(two_pole, np.array([82.2]))  # mean sag, and the 2X whirl near half the critical

from vib_tutorial.core.fluid_bearing import JournalBearing

oil = Bearing(film=JournalBearing())  # a plain journal bearing (short-bearing theory)
upright = RotorSystem(bearing_a=oil, bearing_b=oil, nonlinear_films=True)  # stepped with the films' whole force
JournalBearing().force(5e-6, -8e-6, 0.0, 1e-3, 300.0)  # the whole film's force (N) at any position, velocity

from vib_tutorial.core.magnetic_bearing import MagneticBearing
from vib_tutorial.core.rotor import Crack
from vib_tutorial.core.rotor_modes import steady_harmonics

floating = RotorSystem(bearing_a=Bearing(magnet=MagneticBearing()), bearing_b=Bearing(magnet=MagneticBearing()))
floating.n_states  # 2 n_dof + the controllers' states
MagneticBearing().dynamic_stiffness(2j * np.pi * 50.0)  # k_i G(s) - k_m at 50 Hz (N/m, complex)
cracked = RotorSystem(crack=Crack(position=0.5, depth=0.4), gravity=9.81, unbalance=5e-6)
q0, v = steady_harmonics(cracked, np.array([400 / RPM]))  # mean sag, and the 1X, 2X, 3X vectors

from vib_tutorial.core.rotor_waterfall import Waterfall

wf = Waterfall(0.5, 100.0, rotor)  # 0.5 s blocks, |f| up to 100 Hz
wf.feed(r.t, r.q[:, 1] + 1j * r.q[:, 5], r.omega)  # z = x + iy, (k, stations); returns new blocks
[(b.omega * RPM, b.natural) for b in wf.latest_ramp(up=True)]  # each block's speed, free whirl lines (Hz)

from vib_tutorial.core.rotor_balance import SteadyMeasurement, correction, influence, weight

v0 = probe(SteadyMeasurement(spin, 1200 / RPM).run()[1], "x")  # disc, x probe: settled 1X reading
trial = weight(0.5e-3, 0.02, 0.0)  # 0.5 g at 20 mm, at the mark (kg·m)
spin.set_system(rotor.with_(weights=(trial,)))
v1 = probe(SteadyMeasurement(spin, 1200 / RPM).run()[1], "x")
W = correction(v0, influence(v0, v1, trial))  # the weight that cancels v0 (kg·m)

# Two planes on the disc's faces (PlaneWeight(z, w, disc=True)), probes at A and B (x).
from vib_tutorial.core.rotor import PlaneWeight
from vib_tutorial.core.rotor_balance import corrections, influence_matrix

skewed = rotor.with_(position=0.3, skew=np.radians(0.5))
planes = [PlaneWeight(skewed.a - 0.02, 0j, disc=True), PlaneWeight(skewed.a + 0.02, 0j, disc=True)]


def read(s):  # steady 1X readings at the two bearings
    v = steady_vectors(s, np.array([1200 / RPM]))[0]
    return np.array([probe(v[0], "x"), probe(v[3], "x")])


v0 = read(skewed)
runs = [read(skewed.with_(plane_weights=(p._replace(weight=trial),))) for p in planes]
alpha = influence_matrix(v0, runs, [trial, trial])  # 2 x 2: a column per plane
W = corrections(v0, alpha)  # [7.32 g, 6.32 g] at 20 mm, 180° and 0°
balanced = skewed.with_(plane_weights=tuple(p._replace(weight=w) for p, w in zip(planes, W)))
```


## Page machinery

What every page is built from, by job, in both apps. CLAUDE.md's *Page machinery* holds the rules; this says where
each piece lives. Python paths are under `src/vib_tutorial/`, the egui app's under `native/app/src/`.

- **The registry and the course:** `course/links.py` (`COURSE`, the order; `PAGE_CLASSES`, which the window builds
  the pages from; `KEYS`; the paths and the notes' links). `gui/main_window.py` holds the pages and what spans
  them: the chain the pages follow, Defaults, the Theory and Practice windows, the theme, present mode and the keys.
  In egui, `shell.rs` is the window and `page.rs` the trait a page implements (`page::make` returns it). Both read
  the course from `course/native_data.py`'s export, the egui app through `data.rs`.
- **A live page:** `view_models/live_run.py`'s `LiveRun`, a live model's record, clock and changes' marks with no Qt,
  stepped by `core/stepping.py`'s `Stepper`; `gui/live_page.py`'s `LivePage`, its frame, its budget, Start and Pause, and
  when the reader has played. The model is the Single oscillator: `view_models/live_mass.py` with
  `view_models/grips.py` and `view_models/free_body.py`, drawn by `gui/live_body.py` and
  `gui/free_body_view.py`; in egui, `drawn.rs`, and `plane_body.rs` for a body cut free in the plane.
- **The state and its controls:** `view_models/chain_state.py`'s `ChainFields` for a page that follows the chain;
  `gui/bindings.py`, the controls bound to the state, so Defaults round-trips; `core/plain.py`, a state, trial or
  problem to JSON and back. egui's controls are `controls.rs`.
- **Trials, practice and challenges:** `gui/lesson.py` (`TrialCombo`, `TrialSteps`, `RunButton`, `Dot`) runs a
  page's `TRIALS`; `core/practice.py` and `gui/practice.py` its `PROBLEMS` and the Practice window;
  `gui/challenge.py` a spec checked on the page. In egui: `trials.rs`, `practice.rs`, `challenge.rs`.
- **Measuring as it runs:** `view_models/recorder.py`, a steady response measured at the drive; `gui/scrub.py`, the
  paused run's scrub.
- **The frame:** `gui/frame_loop.py`'s `FrameLoop`, timed by `gui/frame_stats.py` (`VIB_FRAME_STATS=1`, and
  `scripts/mac_timings.py`'s scenarios); `gui/recompute.py`, work over ~100 ms off the frame; `gui/coalesce.py`,
  one redraw for a batch of changes. The egui app's timings are `timing.rs`, run by `scripts/egui_timings.py`.
- **Painting:** `gui/plot_patches.py` (with the measurements behind its rules), `gui/live_label.py`'s `LiveLabel`,
  `gui/drag.py` (a value dragged on a plot), `gui/plot_export.py` (every plot's right-click menu); in egui,
  `plots.rs`, `tables.rs` and `shown.rs` (the painted texts kept for AccessKit).
- **The text and the look:** `view_models/text.py`, every number printed; `course/style.py`'s themes, read through
  `gui/theming.py`; `gui/layouts.py` and `gui/panels.py`, the forms and panes that fit 1280 px. In egui:
  `look.rs`, the fonts and the theme, and `rich.rs`, the notes' rich text.
- **The notes:** `theory/<page>.html`, read by `links.load_notes`, shown in `gui/notes_view.py`'s `NotesBrowser`,
  and exported as static HTML by `course/notes_export.py` (`scripts/export_notes.py`), which the egui app serves to
  the browser on the loopback address (`notes_server.rs`), so a goal's *Try it* and *Practice it* come back to the
  app; unserved, it opens them as files (`notes_link.rs`, the URL and the redirect that keeps a section's anchor).
- **Object lifetimes (Python only):** `gui/weak.py`, a signal's slot that doesn't keep its window, and
  `close_graphics`, which tears a page's plots down before PySide does.

## The pages, module by module

Each page in the course's order (`links.COURSE`): its GUI module and the core modules it uses. Paths are under `src/vib_tutorial/`; a page's `*_trials.py` and `*_figures.py` are in `course/`. `links.PAGE_CLASSES` is the registry the window builds the pages from.

- One oscillator:
  - Single oscillator (`sdof_page`): `gui/sdof.py` (#478's pilot, live, with the Damping models page merged in: its damper's law picked as it runs; its view model `view_models/sdof.py`, its session `view_models/sdof_session.py` (the run, the recorder, the sweep and the scrub, no Qt), the laws' panels `view_models/damping.py`; `sdof_trials.py`, its trials, problems and notes, the laws' from `damping_trials.py`; `live_body.py`, the mass drawn with its grips; `free_body_view.py`, its forces beside it; `live_parts.py`, the Energy and Loop & loss tabs; `bindings.py`); core `sdof`, `simulator`, `damping_models`, `arm_mass`
  - Pendulums (`pendulum_page`): `gui/pendulum.py` (#478 Phase 4's first, live: its view model `view_models/pendulum.py`, stepping `view_models/live_pendulum.py`; `pendulum_trials.py`, its trials, problems and notes; `pendulum_view.py`, the pendulum drawn with its grips; the moments beside it by `free_body_view.py`; the Energy tab `live_parts.py`'s); core `pendulum`
  - Vibration isolation (`isolation_page`): `gui/isolation.py` (#478 Phase 4, live: its view model `view_models/isolation.py`, stepping `view_models/live_isolation.py`, shaken by the machine or the floor; `isolation_trials.py`, its trials, problems and notes; `isolation_view.py`, the machine on its mounts drawn with its grips; its forces beside it by `free_body_view.py`); core `isolation`, `sdof`
  - Forcing an oscillator (`forcing_page`): `gui/forcing.py` (#478 Phase 4, live, Transient response and Periodic forcing merged: its view model `view_models/forcing.py`, stepping `view_models/live_forcing.py`; `forcing_trials.py`, its trials, problems and notes; `forcing_figures.py`, both halves' figures; the mass drawn by `live_body.py`, its forces by `free_body_view.py`); core `sdof`, `transient`, `periodic`
- Equations:
  - Deriving the equations (`deriving_page`): `gui/deriving.py` (#478 Phase 4, live: a disc rolling on a sliding block, or a double pendulum; its view model `view_models/deriving.py`, stepping `view_models/live_disc_block.py` and `live_double_pendulum.py`; `deriving_trials.py`, its trials, problems and notes; `deriving_view.py`, both bodies drawn with their grips; each body's forces by `free_body_view.py`); core `disc_block`, `double_pendulum`
  - Coordinates & bases (`bases_page`): `gui/bases.py` (#478 Phase 4's new page, live: its view model `view_models/bases.py`, stepping `view_models/live_bases.py`; `bases_trials.py`, its trials, problems and notes; `bases_view.py`, the two masses drawn with their grips; `bases_plane.py`, the (x₁, x₂) plane with the basis's arrows; the Energy tab `live_parts.py`'s); core `bases`
  - State-space modes (`state_page`): `gui/state_space.py` (#478 Phase 4, live, after Coordinates & bases on its masses: its view model `view_models/state_space.py`, stepping `view_models/live_bases.py`; `state_space_trials.py`, its trials, problems and notes; `state_planes.py`, the (x₁, x₂) plane with the modes' shapes and the coordinate pairs' planes; the masses drawn by `bases_view.py`); core `bases`, `state_modes`
  - 3D rigid body (`rigid_body_page`): `gui/rigid_body.py` (#478 Phase 4, live: its view model `view_models/rigid_body.py`, stepping `view_models/live_rigid_body.py`; `rigid_body_trials.py`, its trials, problems and notes; `rigid_body_view.py`, the body drawn with its grips, point mass and kick, and the frame turned by hand; `equations_snapshot.py`; `components_tab.py`, its Components tab); core `rigid_body`, `rotation`
- Modes:
  - Simulation & modal analysis (`sim_page`): `gui/simulation_page.py` (on the Qt-free template, its content not yet rebuilt: its view model and state `view_models/simulation.py`; `sim_trials.py`, its trials, problems and notes; `panels.py`, the chain's and the force's boxes; `plots.py`, its table, mode shapes, phasors, FRF and strip chart; `animation.py`, the chain drawn; `damping_tab.py`, the Damping tab, one damper swept by hand, its model `view_models/damper_sweep.py`); core `simulator`, `modal`, `model`, `forcing`, `energy`, `presets`
  - FRF matrix (`frf_page`): `gui/frf_matrix.py` (on the Qt-free template, follows the Simulation page's chain with no live body of its own (the user's call): its view model and state `view_models/frf_matrix.py`, the Antiresonances tab's model too; the Forces tab's `view_models/frf_forces.py` and `gui/frf_forces.py`; `frf_trials.py`, its trials, problems, tooltips and notes); core `frf_matrix`, `force_id`
  - Rigid body on mounts (`mounts_page`): `gui/rigid_mounts.py` (#478 Phase 4, live, a spinning disc on the box: its view model `view_models/mounts.py`, stepping `view_models/live_mounts.py`; `mounts_trials.py`, its trials, problems and notes; `mounts_view.py`, the box in 3D with its grips and its forces beside it); core `rigid_mounts`
- Building models:
  - Modal coupling (`coupling_page`): `gui/modal_coupling.py` (on the Qt-free template, follows the Simulation page's chain with no live body of its own (the user's call): its view model and state `view_models/coupling.py`; `coupling_trials.py`, its trials, problems and notes; `coupling_matrices.py`, the Matrices tab); core `modal_coupling`
  - Substructuring (CMS) (`cms_page`): `gui/substructuring.py` (on the Qt-free template, follows the Simulation page's chain with no live body of its own (the user's call): its view model and state `view_models/cms.py`; `cms_trials.py`, its trials, problems, notes and controls' tips (the port's too); `cms_matrices.py`, the Matrices tab; `cms_time.py` and `cms_recovery.py`, the Time response and Back expansion tabs' live runs; `view_tables.py` draws its and Modal coupling's tables); core `substructure`, `back_expansion`
  - Numerical integration (`integration_page`): `gui/integration.py` (#478 Phase 4, live: two schemes' masses stepping beside the true motion, Δt dragged on the spectral plots; its view model `view_models/integration.py`, stepping `view_models/live_integration.py`; `integration_trials.py`, its trials, problems and notes; the masses drawn by `live_body.py`); core `integration`
- Continuous systems:
  - Continuous systems (`continuum_page`): `gui/continuum.py` (#478 Phase 4, live, Beams & plates merged in: a string, bar, beam or plate above, the mesh that copies it below; its view model `view_models/continuum.py`, stepping `view_models/live_continuum.py`; `continuum_trials.py`, its trials, problems and notes; `continuum_view.py`, both bodies drawn with their grips, and the plate from above); core `continuum`, `continuum_bodies`, `beams_plates` (`continuum_waves`, the waveguide's reference)
  - Frame builder (`frame_page`): `gui/frame_builder.py` (#478 Phase 4, live: plucked, tapped and shaken by hand, its members shaded by their forces; its view model `view_models/frame_builder.py`, stepping `view_models/live_frame.py`; `frame_builder_trials.py`, its trials, problems, notes and tips (the egui port reads them too); `frame_builder_canvas.py`, the canvas, built and handled); core `frame`, `frame_response`
- Signals and random:
  - Signals & spectra (`signals_page`): `gui/signals.py` (#478 Phase 4, live: a body shaken or struck, an accelerometer on it, sampled and analyzed as it runs, the spectrum built block by block against the truth; its view model `view_models/signals.py`, stepping `view_models/live_signals.py`; `signals_trials.py`, its trials, problems and notes; `signals_view.py`, the body drawn with its accelerometer and grips; its forces beside it by `free_body_view.py`); core `signals`
  - Random vibration (`random_page`): `gui/random_vibration.py` (#478 Phase 4, live: the chain shaken as it runs, its response's RMS, PSD and statistics counted against the exact ones, up to 100×; follows the Simulation page's chain, changed live on this page only; its view model `view_models/random_vibration.py`, stepping `view_models/live_random.py`; `random_trials.py`, its trials, problems and notes; `random_chain_view.py`, the chain drawn with its handles); core `random_vibration`
- Rotating machines:
  - Gyroscope (`gyroscope_page`): `gui/gyroscope.py` (#478 Phase 5, live: its view model `view_models/gyroscope.py`, stepping `view_models/live_top.py`; `gyroscope_trials.py`, its trials, problems and notes; `gyroscope_view.py`, the 3D view with its push and spin grips; the tips in `course/gyroscope_trials.py`, for the export too); core `gyroscope`, `rotation`, `sliding_top`
  - Torsional vibration (`torsional_page`): `gui/torsional.py` (with `torsional_view.py`, the train drawn; its tips in `course/torsional_trials.py`, for the export too); course `torsional_trials`, `torsional_figures`; view models `torsional`, `live_train`; core `torsional`, `torsional_startup`, `torsional_run`
  - Jeffcott rotor (`rotor_page`): `gui/jeffcott.py` (with `jeffcott_view.py`, the rotor handled by hand, on `rotor_view.py`; its tips in `course/jeffcott_trials.py`, for the export too); course `jeffcott_trials` (its notes `theory/jeffcott.html`), `rotor_figures`, `rotor_practice`; view models `jeffcott`, `live_rotor`; core `rotor`, `rotor_modes`, `rotor_simulator`, `rotor_sweep`, `rotor_balance`, `rotor_presets`
  - Rotor stability (`stability_page`): `gui/stability.py` (on the Jeffcott page's `jeffcott_view.py`); course `stability_trials` (its notes `theory/stability.html`), `rotor_practice`; view models `stability`, `stability_session` (the rotor and its run's rules, no Qt), `jeffcott` (the body, the forces, the strip), `live_rotor` (with its waterfall and trip); core `rotor` (its `Seal`), `rotor_stability`, `rotor_waterfall`
  - Bearings (`bearings_page`): `gui/bearings.py` (with `bearing_view.py`, the journal in its bearing, pushed by hand); course `bearings_trials` (its notes `theory/bearings.html`), `rotor_figures`; view models `bearings`, `live_bearing` (journal A watched: its locus and the shaker's dynamic stiffness, on `live_rotor`); core `fluid_bearing`, `magnetic_bearing`, `rotor`, `rotor_simulator` (its `hand_at` and `shake`), `rotor_stability`
  - Rotor builder (`rotor_builder_page`): `gui/rotor_builder.py` (#478 Phase 5, live; with `rotor_builder_views.py`, the side view with its Hand and the 3D whirl); course `rotor_builder_trials` (its trials, problems and notes `theory/rotor_builder.html`), `rotor_builder_figures`; view models `rotor_builder`, `live_builder` (stepped in the Ritz basis); core `rotor_builder`, `rotor_builder_sweep`, `rotor_sweep`, `fluid_bearing`, `magnetic_bearing`
  - Machinery diagnostics (`diagnostics_page`): `gui/diagnostics.py` (#478 Phase 5, live; with `machine_view.py`, the machine turning, knocked by a press); course `diagnostics_trials` (its trials, problems and notes `theory/diagnostics.html`), `diagnostics_figures`; view models `diagnostics`, `live_machine` (the casing fed the shaft's angle each step, on `live_rotor`); core `diagnostics` (its `Casing` and `CasingStepper`), `rotor` (the crack, the rub's ring, `Morton`), `rotor_simulator`
- Testing:
  - Virtual modal test (`test_page`): `gui/modal_test.py` (with `modal_extraction.py`'s MAC matrix); `view_models/modal_test.py`, `live_modal_test.py`; `course/modal_test_trials.py`; core `identification`, `measurement`
  - Model updating (`updating_page`): `gui/model_updating.py`; `course/updating_trials.py`; `view_models/updating.py`, `live_updating.py`; core `complex_modes`, `model_updating`
  - Operational modal analysis (`oma_page`): `gui/oma.py`; `view_models/oma.py`, `live_oma.py`; `course/oma_trials.py`; core `identification`, `measurement`, `oma`
  - Rotor measurements (`rotor_measurements_page`): `gui/rotor_measurements.py` (#478 Phase 6, live; the Rotor builder's rotor, its `WhirlView`, beside the shown bearing end on); course `rotor_measurements_trials` (its trials, problems and notes `theory/rotor_measurements.html`); view models `rotor_measurements`, `live_measurement` (on `live_builder`: the run-up and coast-down, the sensors, the trackers); core `rotor_measurements` (sensors, bow, runout, the trackers, compatibility), `rotor_fits` (half-power, phase slope, circle and LSCF over speed; MAC against speed), `rotor_swept_fit` (the run modeled at its ramps), `identification`
  - Test planning (`planning_page`): `gui/test_planning.py`; `course/planning_trials.py`; `view_models/planning.py`, `live_planning.py`; core `test_planning`
  - Variability & localization (`variability_page`): `gui/variability.py`, `ring_view.py`; `course/variability_trials.py`; `view_models/variability.py`, `live_ring.py`; core `random_vibration`, `variability`
- Environments:
  - Shock and earthquakes (`shock_page`): `gui/shock.py`, `table_view.py`; `course/shock_trials.py`, `shock_figures.py`; `view_models/shock.py`, `live_shock.py`; core `random_vibration`, `seismic`, `shock`
  - Quarter-car (`quarter_car_page`): `gui/quarter_car.py` (#478 Phase 5, live: a car driven over a road laid as it goes, the quarter car or half a car; its view model `view_models/quarter_car.py`, stepping `view_models/live_car.py`; `quarter_car_trials.py`, its trials, problems and notes; `car_view.py`, the car drawn with its grips; the body's forces by `free_body_view.py`); core `quarter_car`
  - Fatigue (`fatigue_page`): `gui/fatigue.py` (#478 Phase 5, live: a bracket on a randomly shaken base, its root's stress counted by rainflow as it runs; its view model `view_models/fatigue.py`, stepping `view_models/live_fatigue.py` on Random vibration's run; `fatigue_trials.py`, its trials, problems and notes; the bracket drawn by `random_chain_view.py`, its forces by `free_body_view.py`); core `fatigue`, `random_vibration`
  - Vibro-acoustics & SEA (`acoustics_page`): `gui/vibroacoustics.py` (#478 Phase 5, live: a panel in a wall driven by a shaker or sound, its σ, TL and loss factors built by dwelling; its view model `view_models/acoustics.py`, stepping `view_models/live_acoustics.py`; `acoustics_trials.py`, its trials, problems and notes; `acoustics_view.py`, the panel and the slice of sound; the forces by `free_body_view.py`); core `beams_plates`, `continuum_bodies`, `radiation`, `sea`
- Nonlinear and flow:
  - Duffing & Mathieu (`duffing_page`): `gui/duffing.py` (#478, live: a mass on a hardening or softening spring, free, driven or pumped, its response, backbone and Ince–Strutt points built by hand; its view model `view_models/duffing.py`, stepping `view_models/live_duffing.py`; `duffing_trials.py`, its trials, problems and notes; the mass drawn by `live_body.py`, its forces by `free_body_view.py`); core `duffing`
  - Fluid–structure (`fluid_page`): `gui/fluid_structure.py` (#478, live; with `fluid_view.py`, the cylinder and its flow, or the tank); course `fluid_trials` (its trials, problems and notes `theory/fluid_structure.html`), `fluid_structure_figures`; view models `fluid`, `live_fluid` (the cylinder, the held tank or the tank on its structure, stepped by FOH); core `added_mass`, `sloshing`, `beams_plates` (the notes' plate)
  - Self-excited vibration (`self_excited_page`): `gui/self_excited.py` (#478, live; with `self_view.py`, the block on its belt, or the square, the cylinder and its wake, or the wing, on its springs in the flow); course `self_excited_trials` (its trials, problems and notes `theory/self_excited.html`), `self_excited_figures`; view models `self_excited`, `live_self` (the four bodies, stepped by RK4); core `self_excited`
- Control:
  - Active control (`active_control_page`): `gui/active_control.py` (#478, live: the chain with its sensor, actuator and absorber drawn on it); course `active_control_trials` (its trials, problems and notes `theory/active_control.html`), `active_control_figures`; view models `active_control` (the page's state and panels), `live_control` (the chain with its loop, stepped by FOH, saturating at the actuator's limit; a tap's ring split into its poles); core `active_control`

## Running in a browser (Pyodide)

The numerics (`core/`), the course's data, the view models and the notes' figures and math load without Qt
(`tests/test_qt_free.py`), so a browser front end could run them under [Pyodide](https://pyodide.org). Recorded
2026-11-16 (#316 D9), what stands in the way, each with the change it would take:

- **Threads.** Pyodide's standard build can't start a thread. Two pools would: the Simulation page's stepping
  worker (`core/simulator.py`, `_STEPS`, a one-thread `ThreadPoolExecutor` that steps ahead while a frame draws)
  and `gui/recompute.py`'s `Recompute` (a slow control change worked out off the UI thread). The stepper needs
  no change: it hands steps to its worker only for friction in Rust (`Simulator.steps_aside`), and without
  `_native` (below) it steps inline already. A `Recompute` would run its job inline as its `now(job)` does (the
  job is a pure function of the controls' values), the page waiting for it.
- **Version floors.** `pyproject.toml` asks for numpy ≥ 2.5.3 and scipy ≥ 1.18.1, the versions it's tested on.
  Pyodide ships its own builds, often a release or two behind: check its package list, and run the suite on its
  versions before lowering a floor.
- **The port's shared data.** `native/data/` holds what the egui shell takes from the Python rather than a copy kept
  by hand: the course's order (`course.json`), the themes (`themes.json`), the keys (`keys.json`) and each ported
  page's Things to try and tips (`sdof_page.json`, `stability_page.json`), written by
  `scripts/export_native_data.py` from `course/native_data.py`. `tests/test_native_data.py` fails while they're
  out of date.
- **The egui app.** `native/app/` (`vib-app`, #689 item 14) is the shell the ported pages run in: the course's pages
  down the left in their groups, the run bar (Pages, which folds that list away; Previous, n / N, Next; Start/Pause
  and Reset; Defaults, the page as it opened (Ctrl+R); the theme; the keys; the notes, opened in the browser from `scripts/export_notes.py`'s folder; Practice (Ctrl+F2), `practice.rs`'s window of each page's problems, their questions `vib-models`'), and the page. A page is a `page::Page`;
  until it's ported, an `Unported` placeholder (`page::PORTED` lists those that are: every page now). Ported: the Single oscillator
  (`sdof_page.rs`, on `vib-models`' session and views), Pendulums (`pendulum_page.rs`, the pendulum drawn and
  handled by `pendulum_drawn.rs`), Vibration isolation (`isolation_page.rs`, the machine on its mounts drawn and
  handled by `isolation_drawn.rs`, its forces in columns by `drawn.rs`, its specs tuned on the page in
  `challenge.rs`'s box), Forcing an oscillator (`forcing_page.rs`, on the Single oscillator's body, its
  Convolution, Pulse spectrum and Harmonics tabs `vib-models`' views), Deriving the equations (`deriving_page.rs`, the disc on its block and the
  double pendulum drawn by `deriving_drawn.rs`, the derivations' matrices drawn beside their text), Coordinates & bases
  (`bases_page.rs`, the two masses drawn by `bases_drawn.rs`, the plane and its arrows dragged on an `egui_plot`, the
  matrices drawn as tinted tables by `tables.rs`), State-space modes (`state_page.rs`, on the same masses, the
  (x₁, x₂) plane and the coordinate pairs' planes held square, your own shapes dragged, the matrices by `tables.rs`),
  3D rigid body (`rigid_body_page.rs`, the body tumbling and the frame turned by hand drawn by `rigid_drawn.rs`, the
  equations at an instant and the orientation four ways laid out by `equations_ui.rs`), Simulation & modal analysis (`sim_page.rs`, the
  chain drawn by `chain_drawn.rs`, the energy bars and the strip chart's thinning by `sim_drawn.rs`), FRF matrix
  (`frf_page.rs`, its N × N grid painted; it and the Simulation page follow the chain the shell keeps), Rigid body on mounts (`mounts_page.rs`, the box on its mounts
  in 3D and the forces on it drawn and handled by `mounts_drawn.rs`, its six modes a table whose rows let it go), Modal coupling (`coupling_page.rs`, its schematic painted; it follows the chain too), Substructuring (`cms_page.rs`, its schematic painted, its live Time response and Back expansion tabs by `cms_runs.rs`, its Matrices tab by `cms_matrices.rs`; it follows the chain too), Numerical integration (`integration_page.rs`, its two masses drawn by `drawn.rs`, a blown-up run's as the outline alone), Continuous systems (`continuum_page.rs`, the continuum over its mesh and a plate's deflection painted, its nodal lines by marching squares), Frame builder (`frame_page.rs`, the frame built with ten tools on its grid, Undo and Redo, its matrices typeset as tables with the picked element's share tinted), Signals & spectra (`signals_page.rs`, its body `drawn.rs`'s with an accelerometer on it, a press striking it, its spectrogram painted as a texture), Random vibration (`random_page.rs`, its chain `chain_drawn.rs`'s with a handle on each mass, spring and damper; it follows the chain, its live changes its own), the Gyroscope (`gyroscope_page.rs`, the top in 3D drawn and handled by `gyroscope_drawn.rs`: a push from the end of its axis, a spin on the ring at its rim), Torsional vibration (`torsional_page.rs`, the train turning drawn and handled by `torsional_drawn.rs`: a press picks a disk or shaft, a drag twists a disk; the strip's band filled per pixel column), the Jeffcott rotor (`jeffcott_page.rs`, on
  Rotor stability's `rotor_drawn.rs`, its heavy spot hidden for balancing blind; the Bode, polar and Campbell plots
  built from the run, balancing by hand) and Rotor stability
  (`stability_page.rs`, the rotor drawn in 3D by `rotor_drawn.rs`; its frames budgeted by `stepping::Budget`),
  Bearings (`bearings_page.rs`, journal A in its bearing painted with the film's pressure or the magnets' currents,
  pressed and dragged to push it; the locus and the magnets' dynamic stiffness built from the run), the Rotor builder
  (`builder_page.rs`, the rotor built on its side view with six tools, Undo and Redo, the side view and the run in 3D
  drawn by `builder_drawn.rs`; its sweeps on a worker thread, the newest change's kept), Machinery diagnostics
  (`diagnostics_page.rs`, the gearbox and shaft drawn turning by `diagnostics_drawn.rs`, a press on the casing
  knocking it; the run-up's maps painted as images, the tabs worked out afresh every 0.25 s as it runs), the
  Virtual modal test (`test_page.rs`, the chain under test with its accelerometers marked, the MAC matrix painted
  cell by cell, a pole on the stabilization diagram picked by a click; the modes worked out again only when what they
  depend on changes), Operational modal analysis (`oma_page.rs`, the same chain shaken by forces nobody measures,
  the singular values building block by block with each peak's bell filled, a peak on s₁ or a pole on the
  stabilization diagram picked by a click; FDD and EFDD worked out again only when a block comes in, SSI once the
  record is in or on Fit now), Rotor measurements (`measurements_page.rs`, the Rotor builder's rotor run up and coasted down, its bearing end on beside the whirl, its probes' and pedestals' signals; the Bode, polar, fit and MAC tabs, a pole picked by a click, the fit's band dragged on its plot, the swept fit on a thread of its own reporting its steps; the rotor passed between it and the builder by the shell, `Page::rotor` and `follow_rotor`, as the Python's main window does), Model updating (`updating_page.rs`, the course's chain as tested beside its model, both driven at a measured mode, the model handled as it runs, the structure's view `fixed`; Update one Gauss–Newton step live, a hammer test measured at once; the MAC, auto-MAC and sensitivities by `matrix_plot.rs`, the Virtual modal test's MAC too), Test planning (`planning_page.rs`, the course's chain under a sine on one mass, its ODS built live; a click on a mass's sensor spot places the sensors by hand, `chain_drawn::SensorSpots`; the spectrum's curves worked out again only when the chain or the driven mass changes), Variability & localization (`variability_page.rs`, the bladed disk running under its engine-order force drawn and handled by `ring_drawn.rs`: a click picks a blade, a handle on each blade's spring and on the coupling; the Scatter tab's chains worked out only when the chain, a scatter or the count changes, the amplification curve once for each ring and order), Shock and earthquakes (`shock_page.rs`, the shaking table, the building and the row of oscillators drawn and handled by `table_drawn.rs`: a click picks an oscillator, a handle on each floor its story's stiffness; the spectrum built live, solid once reached; the tabs worked out again only when the shot, the building, the row or whether the peaks are in changes, the design records once for each ground and ζ), the Quarter-car (`quarter_car_page.rs`, the car drawn driving and handled by `car_drawn.rs`: grips on the body, the wheel, the spring and the damper, the axes not held to one aspect; the body's free body a column a force; the tabs worked out again only when the PSD's blocks, whether the drive's point is in, the car or the road changes, the Trade-off's sweep once for each car and road), Fatigue (`fatigue_page.rs`, the bracket drawn shaking by `chain_drawn::ChainView` with grips on every mass, spring and damper and the root's spring watched, its free body in rows; the Rainflow tab worked out again when a reversal is read, Ranges and Damage every tenth frame as it runs), Vibro-acoustics (`acoustics_page.rs`, the panel's deflection and the slice's sound painted as one mesh of cells each, the panel's nodal lines by marching squares, the shaker a dot dragged on the panel; its free body a column a force; the sweep stepped as a point lands; a landed point's sound worked out on a worker thread from a frame, at once from a test's step; the tab worked out again only when a point lands or something changes), Duffing & Mathieu (`duffing_page.rs`, the Single oscillator's `drawn::BodyView` with k₃ on the spring's label and a pluck that reaches past a softening spring's hilltop; the run looked at every 0.2 s for a landed point, the Response worked out again then and on a change; Floquet's chart on a worker thread after a change, at once when its tab is picked, painted as one mesh of cells with its zero line by marching squares; a click on the chart pumps there), Fluid–structure (`fluid_page.rs`, its body `fluid_drawn.rs`: the cylinder in its fluid or pipe, its flow's speed a mesh of cells and its streamlines by marching squares, worked out once a body and moved with it, or the tank, held or on its structure, its surface from the modes' heights; the run looked at every 0.2 s for a landed point by `fluid_trials::Lander`), Self-excited vibration (`self_page.rs`, its body `self_drawn.rs`: the block on its belt, its marks moving at a pace that grows with the speed, or the square, the cylinder trailing its wake and the wing pitching about its elastic axis, on their springs in the flow; the forces across for the belt, up for a section; the landed tabs' views kept until the state or the points change, the theory's curves taking a while; the run looked at every 0.2 s by `self_trials::Lander`) and Active control (`control_page.rs`, the course's chain with its loop drawn by `chain_drawn::LoopSpots`: the sensor's diamond above a mass, the actuator's triangle under one with its push, the absorber set on its mass, a click on a spot moving them and on a mass tapping it; each tap's poles landed once its ring is long enough, a dwell every 0.25 s, a sweep by `recorder::Sweep`; a pole on the locus dragged along its path to set the gain; the tabs' views worked out again only when what they show changes), the
  planar free-body diagrams of Pendulums, Deriving and Rotor stability by `plane_body.rs`, drawn with
  `drawn.rs` (the body and its free-body diagram), `plots.rs` (egui_plot held still, with the Python's SI-prefixed
  units, pyqtgraph's ticks and which of them are labeled, legends kept off the data and held curves), `controls.rs`
  (the action toggles), `rich.rs` (the course's rich text, a theme role's color on `text::tint`'s spans) and `trials.rs` (Things to try, predictions after play). Its tests
  (`tests/shell.rs`, `tests/sdof_page.rs`, `tests/pendulum_page.rs`, `tests/isolation_page.rs`, `tests/forcing_page.rs`, `tests/deriving_page.rs`, `tests/bases_page.rs`, `tests/state_page.rs`, `tests/rigid_body_page.rs`, `tests/sim_page.rs`, `tests/frf_page.rs`, `tests/mounts_page.rs`, `tests/coupling_page.rs`, `tests/cms_page.rs`, `tests/integration_page.rs`, `tests/continuum_page.rs`, `tests/frame_page.rs`, `tests/signals_page.rs`, `tests/random_page.rs`, `tests/gyroscope_page.rs`, `tests/torsional_page.rs`, `tests/jeffcott_page.rs`, `tests/stability_page.rs`, `tests/bearings_page.rs`, `tests/builder_page.rs`, `tests/diagnostics_page.rs`, `tests/test_page.rs`, `tests/oma_page.rs`, `tests/measurements_page.rs`, `tests/updating_page.rs`, `tests/planning_page.rs`, `tests/variability_page.rs`, `tests/shock_page.rs`, `tests/quarter_car_page.rs`, `tests/fatigue_page.rs`, `tests/acoustics_page.rs`, `tests/duffing_page.rs`, `tests/fluid_page.rs`, `tests/self_page.rs`, `tests/control_page.rs`, `tests/practice.rs`) run it headless through
  AccessKit. They build as one program, `tests/main.rs`, a module a file (`autotests = false`), so a change links
  one test binary rather than one a file; one page's: `cargo test -p vib-app --test main isolation_page::`.
- **The port's parity.** `scripts/parity.py` puts a ported page in the same states in both apps (as it opens, and a
  few Things to try run on by the same time) and shows them side by side on every tab, with the texts only one
  shows: the Python's widgets' against the egui's AccessKit texts and its painted ones (`shown.rs`, which
  `plots.rs` and `drawn.rs` feed only while the check runs), from `native/app/examples/parity.rs`. What each page
  has ported, and its gaps, are in [`port-parity.md`](port-parity.md).
- **The port's frame timings.** `scripts/egui_timings.py` is `scripts/mac_timings.py` for the egui app: it runs the
  app with `--timings` on the real display, through the scenarios in `scripts/egui_timing_scenarios.json` (each
  labeled as `mac_timings.py` labels the same run), and writes the same report from the app's frame log
  (`native/app/src/timing.rs`: the work split into step, measure and draw as `frame_stats` splits it, a page's
  clock and speed by `Page::sim_clock` and `set_speed`, its stepping counted where it wraps it in
  `timing::stepping`); it opens with the pages panel folded, so each page has the room the Python's window gives
  it, and shows the frame-rate overlay (`timing::Overlay`, also shown when the app starts with
  `VIB_FRAME_STATS` set, as the Python's is). `tests/timing.rs` checks every scenario's page, trial, tab and speed. `--startup` times
  the app to its first painted frame (`timing::Startup`). `scripts/compare_timings.py` runs both apps back to back
  and puts their reports side by side by label; the few `mac_timings.py` scenarios that need more than a page, a
  trial, a tab and a speed (a damping law, a drag, a kept MAC) stay Python-only, "—" on the egui side.
- **The Rust kernels.** `_native` is built for desktop Pythons, not Pyodide. `core/native.py` falls back to the
  Python reference of every kernel when the module isn't built (as `VIB_NATIVE=0` forces), so the numbers are the
  same, only slower (the torsional start-up, the films' stepping). The kernel crate (`native/kernels/`) already
  builds for `wasm32-unknown-unknown`, so a front end could call it directly instead.
- **The models crate.** `native/models/` (`vib-models`, plain Rust on faer and the kernels, #689) is the egui port's
  core: models a Rust or WebAssembly front end runs whole. So far: the chain, its input and the step clock
  (`core/model.py`, `forcing.py`, `stepping.py`), the chain stepped with its energy ledger and live changes
  (`core/simulator.py`), the Single oscillator's closed forms (`core/sdof.py`), damping laws matched at
  f<sub>n</sub> (`core/damping_models.py`), mass with a Zener arm (`core/arm_mass.py`), live mass
  (`view_models/live_mass.py`), state and panels (`view_models/sdof.py`, `damping.py`), recorder and session
  (`recorder.py`, `sdof_session.py`), free-body diagram and grips (`free_body.py`, `grips.py`), energy books
  (`live_run.py`), its practice problems (`core/practice.py`, `course/sdof_trials.py` and `damping_trials.py`'s
  `PROBLEMS`, checked from the Python's recorded draws), the numbers as the pages print them (`view_models/text.py`), and Rotor stability's and the Jeffcott rotor page's rotors: the Jeffcott rotor (`core/rotor.py`'s `RotorSystem`
  without the residual bow, a shaft with mass reduced to its fixed-interface modes, a crack breathing or held open
  and its turning stiffness's harmonics, the sag by harmonic balance, the ring's and the hot journal's thermal bows
  in its time response: `rotor_system`, its
  oil films `fluid_bearing`), its whirl modes, Campbell diagram, steady 1X response, onset and presets
  (`rotor_modes.py`, `rotor_stability.py`, `rotor_presets.py`: `rotor_modes`), its stations' 1X vectors and the
  probes' phase and the 1X tracker (`rotor_sweep.py` without the staged runs: `rotor_sweep`), balancing's influence
  coefficients (`rotor_balance.py` without the steady measurement: `rotor_balance`), its time response
  (`rotor_simulator.py`: `rotor_simulator`, on the kernels' rub and film steps, with the magnets' controllers and
  the shaker), the active magnetic bearing (`magnetic_bearing.py`: `magnetic_bearing`), the live rotor
  (`view_models/live_rotor.py`, its sweeps and the rings' peaks: `live_rotor`; the Bearings page's, watched at
  journal A with its locus and the shaker's stiffness points: `live_bearing`) and its waterfall (`rotor_waterfall.py`), the Jeffcott
  rotor page's state, views and practice problems (`course/jeffcott_trials.py`: `jeffcott_trials`,
  `jeffcott_problems`; `view_models/jeffcott.py` with the page's balancing helpers: `jeffcott`), Rotor
  stability's state, views and session (`course/stability_trials.py`, `view_models/stability.py`,
  `stability_session.py`), the Bearings page's state, views and practice problems (`course/bearings_trials.py`:
  `bearings_trials`, `bearings_problems`; `view_models/bearings.py`: `bearings`), the Rotor builder's rotor
  (`core/rotor_builder.py`: `rotor_builder`, its repeated whirl pairs refined from the dynamic stiffness; its sweep,
  criticals, onset and unbalance response, `core/rotor_builder_sweep.py`: `rotor_builder_sweep`; its live run,
  `view_models/live_builder.py`: `live_builder`; its page's state, views and practice problems,
  `course/rotor_builder_trials.py`: `rotor_builder_trials`, `rotor_builder_problems`; `view_models/rotor_builder.py`:
  `builder_views`), the asymmetric shaft's rotating
  frame (its state matrix, growth rate
  and onset), and Pendulums' pendulum (`core/pendulum.py` without `swing`, the elliptic period or the period
  measured from a record, which only tests and notes use: `pendulum`, on `ode`, `core/ode.py`'s RK4 step and a
  Gauss–Kronrod `quad`) live pendulum (`view_models/live_pendulum.py`: `live_pendulum`), state, views and problems
  (`view_models/pendulum.py`: `pendulum_trials` and `pendulum_views`; `course/pendulum_trials.py`'s `PROBLEMS`:
  `pendulum_problems`), and Vibration isolation's machine on its mounts (`core/isolation.py` without `start_up`,
  `let_go` or `state_space`, which only tests use: `isolation`, its peak refined by `numeric`'s `fminbound`,
  SciPy's bounded search), its live run (`view_models/live_isolation.py`: `live_isolation`), state, views and
  problems (`view_models/isolation.py`: `isolation_trials` and `isolation_views`; `course/isolation_trials.py`'s
  `PROBLEMS`: `isolation_problems`), and Forcing an oscillator's forces: pulses and their spectra
  (`core/transient.py`: `transient`), periodic forces and their steady response (`core/periodic.py`: `periodic`),
  the live forced mass with its pulses' peaks, harmonics and convolution (`view_models/live_forcing.py`:
  `live_forcing`), its state, views and problems (`view_models/forcing.py`: `forcing_trials` and `forcing_views`;
  `course/forcing_trials.py`'s `PROBLEMS`: `forcing_problems`), and Deriving the equations' bodies: the disc
  rolling on a sliding block (`core/disc_block.py`: `disc_block`, stepped exactly through stick and slip, its events
  found by the kernels' `friction::first_root`) and the double pendulum (`core/double_pendulum.py` without `swing`,
  `divergence`, `sweep`, `mix` or `slipped`, which only the notes and tests use: `double_pendulum`), and their live
  runs (`view_models/live_disc_block.py`, `live_double_pendulum.py`: `live_disc_block`, `live_double_pendulum`; a
  change of the disc's masses by `chain::change_pieces`), with its state, views and problems
  (`view_models/deriving.py`: `deriving_trials` and `deriving_views`; `course/deriving_trials.py`'s `PROBLEMS`:
  `deriving_problems`); Coordinates & bases' two masses in any basis (`core/bases.py`: `bases`, its frequencies
  and modes in closed form for the 2 × 2 pencil) and their live run, free or on a rail (`view_models/live_bases.py`:
  `live_bases`), with its state, views and problems (`view_models/bases.py`: `bases_trials` and `bases_views`;
  `course/bases_trials.py`'s `PROBLEMS`: `bases_problems`); State-space modes' bases of the state
  (`core/state_modes.py`: `state_modes`), its state and views (`view_models/state_space.py`: `state_space_trials` and
  `state_space_views`) and problems (`course/state_space_trials.py`'s `PROBLEMS`: `state_space_problems`); 3D rigid
  body's rotations (`core/rotation.py`: `rotation`), its body tumbling (`core/rigid_body.py`: `rigid_body`) and its
  live run (`view_models/live_rigid_body.py`: `live_rigid_body`), its state and views (`view_models/rigid_body.py`: `rigid_body_trials`, `rigid_body_views`; `view_models/components.py`: `components`) and problems (`course/rigid_body_trials.py`'s `PROBLEMS`: `rigid_body_problems`), and the equations at an instant written out (`course/equations_snapshot.py`: `equations_snapshot`); Simulation & modal analysis's modal analysis (`core/modal.py`: `modal`), friction's describing-function response (`core/describing.py`: `describing`), the exact modes against the approximation and one element swept (`core/complex_modes.py`: `complex_modes`) and the presets (`core/presets.py`: `presets`), its state (`view_models/simulation.py`: `sim_trials`), views (`sim_views`), Damping tab (`view_models/damper_sweep.py`: `damper_sweep`) and problems (`course/sim_trials.py`'s `PROBLEMS`: `sim_problems`); FRF matrix's receptance matrix and its modal terms (`core/frf_matrix.py`: `frf_matrix`) and force identification (`core/force_id.py`: `force_id`, its noise NumPy's draws, given: `frf_draws`), its state and views (`view_models/frf_matrix.py`: `frf_views`), Forces tab (`view_models/frf_forces.py`: `frf_forces`) and problems (`course/frf_trials.py`'s `PROBLEMS`: `frf_problems`); Rigid body on mounts' box on its mounts, its modes, elastic centers, spectrum and spinning modes (`core/rigid_mounts.py`: `rigid_mounts`), its live run (`view_models/live_mounts.py`: `live_mounts`), its state and views (`view_models/mounts.py`: `mounts_trials`, `mounts_views`) and problems (`course/mounts_trials.py`'s `PROBLEMS`: `mounts_problems`); Modal coupling's two subsystems, their oscillators, the 2-DOF model, its FRFs and sweeps (`core/modal_coupling.py`: `modal_coupling`), its state and views (`view_models/coupling.py`: `coupling_views`, the cells in `table`) and problems (`course/coupling_trials.py`'s `PROBLEMS`: `coupling_problems`); Substructuring's reductions (`core/substructure.py`: `substructure`), the reduced model stepped beside the chain (`core/cms_response.py`: `cms_response`) and the back expansion (`core/back_expansion.py`: `back_expansion`), its state and views (`view_models/cms.py`: `cms_views`) and problems (`course/cms_trials.py`'s `PROBLEMS`: `cms_problems`); Numerical integration's schemes, closed form and spectral properties (`core/integration.py`: `integration`) its live run (`view_models/live_integration.py`: `live_integration`), its state and views (`view_models/integration.py`: `integration_views`) and problems (`course/integration_trials.py`'s `PROBLEMS`: `integration_problems`); Continuous systems' string, bar and beam, their exact modes, meshes, dispersion and convergence (`core/continuum.py`: `continuum`, its eigensolver faer's QR algorithm, which keeps a stiff mesh's low modes as LAPACK does) and thick beams and plates (`core/beams_plates.py`: `beams_plates`; integer-order Bessel functions in `numeric`), and its live bodies, modal, complex and the waveguide, the meshes and the plates (`core/continuum_bodies.py`: `continuum_bodies`), its live run (`view_models/live_continuum.py`: `live_continuum`), and its views and problems (`view_models/continuum.py`, `course/continuum_trials.py`: `continuum_views`, `continuum_problems`); Frame builder's frames, their elements, assembly and modes (`core/frame.py`: `frame`) and their forced response, the conventional and state-space models side by side (`core/frame_response.py`: `frame_response`, its eigensolver balanced first as LAPACK's `geev` is, by the kernels' `balanced`), its live run (`view_models/live_frame.py`: `live_frame`), and its views and problems (`view_models/frame_builder.py`, `course/frame_builder_trials.py`: `frame_views`, `frame_problems`); Signals & spectra's windows, averaged spectra, sensors and anti-alias filter (`core/signals.py`: `signals`, its blocks a power of two, transformed by `rotor_waterfall`'s `fft`) and its live run (`view_models/live_signals.py`: `live_signals`, its noise the app's own generator, `practice::Rng`, checked by its statistics), and its views and problems (`view_models/signals.py`, `course/signals_trials.py`: `signals_views`, `signals_problems`); Random vibration's band-limited inputs, white knots through a Butterworth band carried as states and the chain they drive (`core/noise.py`: `noise`, the band's states scipy's controller form, its gain from its poles and zeros), and its input, response PSD, Miles' estimates, Rice's rates and peak statistics (`core/random_vibration.py`: `random_vibration`, its record path left out: the live page counts its own run; `erf` in `numeric`), and its live run, the chain shaken through those filters, its response counted and analyzed as it runs (`view_models/live_random.py`: `live_random`, the knots silenced from a state set by hand; its own knots checked by their statistics), and its views and problems (`view_models/random_vibration.py`, `course/random_trials.py`: `random_views`, its runs silenced likewise, `random_problems`); the Gyroscope's top in a cup, its moments, Lagrange's closed forms (steady precession, the turning points, the nutation period by `ellipk`, the mean precession by `leggauss`) and the whole body stepped as a quaternion and L, Strang-split, with the hand's push and spin (`core/gyroscope.py`: `gyroscope`, its turning points from `np.roots` as `cubic_roots` gives them; the test references, the frames and `FreeSpin` left out), and its top on a table, sliding with smoothed friction, Jellett's J and E_J, stepped by RK4 to its events (`core/sliding_top.py`: `sliding_top`), and its live run, in the cup or on the table, pushed, spun on the rim and changed as it turns, its record thinned and its books closing (`view_models/live_top.py`: `live_top`), and its views and problems (`view_models/gyroscope.py`, `course/gyroscope_trials.py`: `gyroscope_views`, its state the trials' `GyroTrial`, `gyroscope_problems`); Torsional vibration's drive train, its modes, Holzer's walk, the orders and criticals and the steady response (`core/torsional.py`: `torsional`, the presets' notes and predictions left out), the motor and the load (`core/torsional_startup.py`: `torsional_startup`, its `StartUpSimulator` left out: the page runs the train live), and the train run live on the Newton kernel, a drive ramped to its speed, changed and handled as it runs (`core/torsional_run.py`: `torsional_run`), and its live run, a row a millisecond with each link's band, the order tracker landing a point a block and the books (`view_models/live_train.py`: `live_train`), and its views and problems (`view_models/torsional.py`, `course/torsional_trials.py`: `torsional_views`, its state the trials' `TorsionalTrial`, `torsional_problems`); Machinery diagnostics' casing, its accelerometer synthesized as the shaft turns, the bearing's and the gear's faults, the spectra, envelope, cepstrum and the run-up's order maps (`core/diagnostics.py`: `diagnostics`, its draws the app's generator, checked by replaying a sequence; SciPy's Butterworth sections, filters, Hilbert envelope and not-a-knot spline, and any length's transform by rustfft, in `filters`), and its live run, the casing fed the shaft's angle each step, the probes' 1X trend a revolution a point and the run-up's record (`view_models/live_machine.py`: `live_machine`, its golden runs replaying the casing's draws), and its views and problems (`view_models/diagnostics.py`, `course/diagnostics_trials.py`: `diagnostics_views`, its state the trials' `DiagnosticsTrial` in `diagnostics_trials`, `diagnostics_problems`); the Virtual modal test's identification, peak picking, the circle fit, LSCF and LSRF with their stabilization, LSFD and the match with the exact modes (`core/identification.py`: `identification`, SciPy's peaks and prominences beside it; its circle fit's angles by Levenberg–Marquardt held in SciPy's bounds, which lands on SciPy's minimum at a mode, though not at a noise peak's), and its measurement, the windows, the noise each channel takes, the settling time and the exact FRF (`core/measurement.py`: `measurement`, the batch acquisition left out: the page measures live), and its live run, the chain struck or shaken, each channel through its anti-alias filter, the blocks cut and averaged as it runs (`view_models/live_modal_test.py`: `live_modal_test`, on `Simulator::drive` with friction; its draws the app's generator, its golden runs replaying NumPy's). Its page's state, panels and problems: `view_models/modal_test.py` as `modal_test_trials` (the state, `resolve`) and `modal_test_views` (every panel, the modes extracted and matched, the stabilization diagram), `course/modal_test_trials.py`'s problems as `modal_test_problems`; the trials themselves are the export's (`native/data/test_page.json`); Operational modal analysis's Welch sums, FDD and EFDD, the kurtosis that tells a harmonic, and SSI-cov's stabilization (`core/oma.py`: `oma`, its Hermitian eigendecompositions and SVD faer's, the shapes compared once turned real; `hammer_modes` ported with Model updating, below), and its live run, the chain shaken by unmeasured forces (white, low-passed through `driven_chain`'s filter states, a machine's sine), the accelerometers filtered and sampled, Welch's sums grown as the record comes in (`view_models/live_oma.py`: `live_oma`, its draws through `noise::Normal`, the app's generator or, in its golden run, NumPy's replayed). Its page's state, panels and problems: `view_models/oma.py` as `oma_trials` (the state, `resolve`) and `oma_views` (every panel, FDD and EFDD on the blocks in, SSI on the record, each matched to the exact modes), `course/oma_trials.py`'s problems as `oma_problems` (its golden runs the app's own draws, which the Python replays); the trials themselves are the export's (`native/data/oma_page.json`); Rotor measurements' sensors, probes and pedestals' transducers read through the shaft's cubics, the bow, a constant force and the runout, the steady 1X vectors, the one-revolution DFT and the tracking filter (two lags stepped exactly) and whether a rotor can be measured, and the single mode tuned on its bearings (`core/rotor_measurements.py`: `rotor_measurements_model`, the trackers fed sample by sample where the Python takes chunks), and its fits: half-power, phase slope, the circle fit, LSCF and LSRF with their columns of a run's poles, the comparison and the MACs against speed (`core/rotor_fits.py`: `rotor_fits`; on the steady vectors each order finds the same poles to round-off, so which one LSCF picks is the BLAS's, and the fixture checks what it finds with picks; LSCF on a run hinges on the vectors' last digits and isn't checked), and the swept fit, the run modeled at its ramps through its trackers, and grown a mode at a time (`core/rotor_swept_fit.py`: `rotor_swept_fit`, its search Levenberg–Marquardt held in SciPy's bounds, to 1e-7 in speed and 1e-5 in ζ of SciPy's trust region; one callback reports its steps and stops it). Its live run (`view_models/live_measurement.py`: `live_measurement`) is the Rotor builder's (`live_builder`) with a load turning with the shaft added, its Bode points off and its steps handed on a chunk at a time, as the Python's subclass overrides `forcing` and `_take`; the noise is the app's generator's, which the fixture's Python draws too. Its state, trials and problems (`view_models/rotor_measurements.py`'s `MeasureState`, `course/rotor_measurements_trials.py`: `rotor_measurements_trials`, `rotor_measurements_problems`, the trials the export's, `native/data/rotor_measurements_page.json`) and its panels (`rotor_measurements_views`: the end view, the waves, Bode and polar, the band, the readout; the fit, its rows, diagram, pole table and kept fits; the MAC against speed, the kept MACs), the single mode's run made on the Python's rotor (its bearings' damping an eigensolve's to 1e-6). The fit's half-power, phase slope and circle views are checked against the Python's (`rotor_measurements_fit_views`, on the data stored to ten digits; the circle's ζ to 1e-5), LSCF's, LSRF's and the swept fit's against the Rust's own `rotor_fits` and `rotor_swept_fit`, since on a run their poles are the BLAS's; Model updating's model and its test (`core/model_updating.py`: `model_updating`: the measured modes, from the batch hammer test or the exact modes plus noise, the correlation, MACs, pairs and COMAC, the closed-form sensitivities, the residuals and the Gauss–Newton steps, its least squares cut at `RCOND` as NumPy's), the hammer test run as a batch (`core/measurement.py`'s `Acquisition` and `FrfEstimator` for the hammer only: `impact_blocks`, `estimate_blocks`; its anti-alias filter SciPy's elliptic design, `filters::ellip_sos`, on `numeric`'s `ellipj` and `ellipkm1`) and `oma::hammer_modes`, the draws the app's generator's, which the fixture's Python draws too; and its live run (`view_models/live_updating.py`: `live_updating`), the structure and its model stepped as one state under the sine at a measured mode, the model changed as it runs, an update press one Gauss–Newton step applied live, each mass's phasor fitted on the drive's phase. Its page's state, panels and problems: `view_models/updating.py` as `updating_trials` (the state, `resolve`, `configure`) and `updating_views` (every panel: the two chains, the free body, the trace, the readout, the correlation, the sensors and the updating), `course/updating_trials.py`'s problems as `updating_problems` (`Draw::uniform` added for its MAC table, which the fixture records); the trials themselves are the export's (`native/data/updating_page.json`); Test planning's sensor placement and ODS (`core/test_planning.py`: `test_planning`: effective independence and EfI-DPR with every step kept, evenly spaced or by hand, the placement's quality, the ODS, its modal parts solved together, its spectrum, at its phase; the small matrices' determinants and inverses an LU of its own, as LAPACK's to round-off, a singular placement's information round-off on both sides), and its live run (`view_models/live_planning.py`: `live_planning`: the chain under a sine on one mass, its ODS fitted live over the last whole periods and what a test records of it, the phase summed as the Python sums it so the fit's window falls on the same samples). Its page's state, plan, panels and problems: `view_models/planning.py` as `planning_trials` (the state, `resolve`, `plan`, `toggled`, `configure`) and `planning_views` (every panel: the chain, the free body, the trace, the ODS and its readout, the placement with EfI's steps and the methods compared, the spectrum and the modes' parts), `course/planning_trials.py`'s problems as `planning_problems`; the trials themselves are the export's (`native/data/planning_page.json`). Variability's scatter and mistuned ring (`core/variability.py`: `variability`: the chain's lognormal samples, Monte Carlo and first-order spreads; the ring's pattern, modes with a tuned pair turned to a cosine and a sine wave, participation, engine-order response, amplification and its curve; the draws the app's own generator's, replayed in the Python's fixture), and its live run (`view_models/live_ring.py`: `live_ring`: the ring under an engine-order force as two FOH inputs, dwelling or sweeping, its amplitudes fitted live and each blade's peak since the last change). Its page's state, panels and problems: `view_models/variability.py` as `variability_trials` (the state, `resolve`, `drive`, `configure`, `rolled`, `with_blade`) and `variability_views` (every panel: the ring drawn, the picked blade's free body and trace, the blades over the tuned ring's and the readout, the Scatter, Ring modes and Forced tabs), `course/variability_trials.py`'s problems as `variability_problems`; the trials themselves are the export's (`native/data/variability_page.json`). Shock and earthquakes' pulses, records and spectra (`core/shock.py`: `shock`: the classical pulses, the measured ones, at a mass by `chain_response` and a transient with noise, the synthesized damped sines and wavelets, their bank, SRS by the kernels' `srs` and one oscillator's response) and its building (`core/seismic.py`: `seismic`: the design spectrum, the modes and their peaks, the four combinations and the ground motions matched to the spectrum; a mode's sign `normal_modes`', so its fixture compares Γφ, Γ² and the peaks' sizes), their draws the app's generator's, which the Python draws too; and its live run (`view_models/live_shock.py`: `live_shock`: the table, the building and a row of oscillators stepped as one FOH state under the table's acceleration, a pulse or a ground motion fired on it, each oscillator's primary and residual peaks and when they're reached, the building's floors, drifts and shears). Its page's state, panels and problems: `view_models/shock.py` as `shock_trials` (the state, `resolve`, `building`, `design`, `shot`, `live`, `configure`, `fire`) and `shock_views` (every panel: the table drawn riding with the shot, the picked oscillator's free body and trace, the dots and the readout, the Spectrum, Building and Design tabs, the records' mean kept by the run's `Records`), `course/shock_trials.py`'s problems as `shock_problems`; the trials themselves are the export's (`native/data/shock_page.json`). The Quarter-car's cars and road (`core/quarter_car.py`: `quarter_car`: the quarter car and the half car, the transfer in closed form, the response and the tradeoff on their grids, the road laid knot by knot, its draws the app's generator, which the Python draws too, and its PSD as laid), and its live run (`view_models/live_car.py`: `live_car`: the quarter or half car driven over the road laid ahead of it, stepped by the exact FOH update a knot a step, changed as it drives, its channels counted and their PSDs built by Welch, the prediction by a real solve of twice the size where the Python takes A's eigenvectors). Its page's state, panels and problems: `view_models/quarter_car.py` as `quarter_car_trials` (the state, the cars it makes, `live`, `configure`) and `quarter_car_views` (every panel: the car drawn on its road, the body's free body, the trace, the readout, the PSDs, Trade-off and Half car tabs, the Trade-off's sweep kept by the page), `course/quarter_car_trials.py`'s problems as `quarter_car_problems`; the trials themselves are the export's (`native/data/quarter_car_page.json`); Fatigue's rates, S–N curve, narrow-band and Dirlik estimates, rainflow count (whole or as it arrives) and Miner's sum (`core/fatigue.py`: `fatigue`, its Γ Lanczos' in `numeric`; `Stress` and `synthesize`, the tests' records, not ported), and its live run (`view_models/live_fatigue.py`: `live_fatigue`: the bracket on Random vibration's `live_random`, its knots the app's generator as the Python's are, the root's stress counted as it runs). Its page's state, panels and problems: `view_models/fatigue.py` as `fatigue_trials` (the state, the bracket, shaking and curve it makes, `live`, `configure`, `dirlik_hours`) and `fatigue_views` (every panel: the bracket drawn now and back, the free body, the trace, the readout, the Rainflow, Ranges and Damage tabs), `course/fatigue_trials.py`'s problems as `fatigue_problems`. Vibro-acoustics' radiation (`core/radiation.py`: `radiation`: critical frequency, Wallace's σ_mn, Maidanik's band average, the radiation loss factor, transmission loss and the mass law, and a whole panel's radiated power, a sound wave's modal forces and the pressure slice), and its live run (`view_models/live_acoustics.py`: `live_acoustics`: the panel's modes on Continuous systems' `plate_body`, shaken or under sound, changed as it runs, its points landing by dwelling, the slice from the last one's phasors). Its page's state, panels and problems: `view_models/acoustics.py` as `acoustics_trials` (the state, the panel and drive it makes, `live`, `configure`, `landed_now`) and `acoustics_views` (every panel: the panel and the slice drawn, the free body, the envelope's trace, the readout, the Radiation, Transmission and SEA tabs), `course/acoustics_trials.py`'s problems as `acoustics_problems` (`core/sea.py`'s `group_speed` inlined, the rest of `sea` the notes', not ported). The Duffing oscillator's harmonic balance, its folds by Brent, the pump's tongue and half-harmonic curve, the Ince–Strutt chart by Floquet, the drive's sweeps and the simulator, the cubic and the pump by the kernels' `NewtonSteps`, each drive cycle's 1X and ½X summed as NumPy sums them (`core/duffing.py`: `duffing`, the pump's noise the app's generator, which the Python draws too; near a softening spring's hilltop the two part by round-off, so an escape is compared by when it comes), and its live run (`view_models/live_duffing.py`: `live_duffing`: free, driven or pumped, changed, held and swept as it runs, the books closing; the steady point, the pump's Ince–Strutt point, the backbone and the harmonics measured from it). Its page's state, panels and problems: `view_models/duffing.py` as `duffing_trials` (the state, `span`, the grips) and `duffing_views` (every panel: the info line, harmonic balance's curves, the response, phase and chart views with Floquet's chart and the first tongue, the readout and the section), `course/duffing_trials.py`'s problems as `duffing_problems`. Fluid–structure's added mass (`core/added_mass.py`: `added_mass`: a sphere's and a cylinder's, open or walled, the wet frequency and the potential flow drawn about it; the plate's, the notes' figures', not ported) and sloshing (`core/sloshing.py`: `sloshing`: a tank's modes, its spring–mass analog, effective mass, a tuned liquid damper's response and Den Hartog's tuning, the rigid mass summed as NumPy sums it; the tank's flow and the peak against depth, the figures', not ported), and its live run (`view_models/live_fluid.py`: `live_fluid`: the cylinder in water or air, open or in a pipe, or a tank held or on its structure, stepped by the exact FOH update, changed, held and plucked as it runs, the sloshing carried by its wave heights and the books closing; the ring's pencil, the added mass's, slosh's and dwell's points measured from it, the dwell's phasor fitted on the drive's phase by `signals::phasor_on`). Its page's state, panels and problems: `view_models/fluid.py` as `fluid_trials` (the state, `Landed`, and `Lander`, what the page lands as it runs, `gui/fluid_structure.py`'s `_measure`) and `fluid_views` (every panel: the info line, the strip's label, the Added mass, Sloshing and Damper tabs, the readout), `course/fluid_trials.py`'s problems as `fluid_problems`. Self-excited vibration's closed forms (`core/self_excited.py`: `self_excited`: the belt's friction, rest and onset, galloping's net power and averaged branches, the wing's poles, modes by continuity, flutter and divergence speeds, van der Pol's averaged amplitude and the lock-in; the fixed-step sweeps feed the notes' figures, not ported) and its live run (`view_models/live_self.py`: `live_self`: the block on its belt, split where it sticks, the square section in wind, the cylinder and its wake, the wing with its hardening pitch, each stepped by RK4 with its books, changed, held and tapped as it runs; a tap's onset by the matrix pencil, a steady swing's amplitude, `Landed`). Its page's state, panels and problems: `view_models/self_excited.py` as `self_trials` (the state, the grips, `Landed`, and `Lander`, what the page lands as it runs, `gui/self_excited.py`'s `_measure`) and `self_views` (every panel: the info line, the strip's and speed box's labels, the Onset, Amplitude and Phase plane tabs with their theory, the free body as drawn, the readout), `course/self_excited_trials.py`'s problems as `self_problems` (`Viv::added_mass` added for its lock-in). Active control's loop (`core/active_control.py`: `active_control`: the chain opened at the actuator with an absorber and the lags' states, the loop closed, its poles, root locus and receptance, the light-feedback estimate, each mode's damping followed over the gain by the assignment and the best gain, Den Hartog's absorber and the skyhook) and its live run (`view_models/live_control.py`: `live_control`: the chain and its loop stepped by the exact FOH update, the actuator saturating at its limit a step at a time, tapped, shaken by a sine or by the floor and changed as it runs; a tap's ring split by one matrix pencil over every mass, the dwell's response, the free body on the actuator's mass). Its page's state, panels and problems: `view_models/active_control.py` as `control_trials` (the state, `resolve`, `live`, `configure`, `gains`, `info` and `Landed`) and `control_views` (every panel: the chain now or scrubbed back, the trace, the Damping, Root locus and Response tabs, the readout, the sweep's frequencies; the locus's poles by size at each gain, where the Python's are in LAPACK's order), `course/active_control_trials.py`'s problems as `control_problems`. The Python stays the reference: its `cargo test` reads the golden fixtures (`tests/golden/`), and CI holds its wasm build to a size
  budget (`.github/workflows/tests.yml`); its tests are one program too, `tests/main.rs` (`cargo test -p vib-models
  --test main fatigue::` runs one file's), sharing `tests/helpers.rs`. Nothing in the Python app calls it.

Nothing else in `core/` touches the file system, the network or a native library beyond numpy and scipy.

---

[Contents](../README.md#contents)

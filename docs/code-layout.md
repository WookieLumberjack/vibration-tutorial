[Contents](../README.md#contents)

# Code layout

The app is Rust, in `native/`: `app/` the egui app (`vib-app`), `models/` its models (`vib-models`), `kernels/` the
numerical kernels both share (`vib-kernels`), and `src/` the kernels' binding for Python (`vib-native`). The Python
package, `src/vib_tutorial/`, holds the course's content: each page's trials, problems and notes (`course/`), the
reference models the Rust is checked against (`core/`), and what a page shows, worked out without drawing it
(`view_models/`). It exports the notes and the course's data for the app, and has no Qt (#950 A12: the Python app
that drew the pages with PySide6 was retired after v0.3.0; its code is in the git history).

## The Python package

Paths below are under `src/vib_tutorial/`.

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
- `course/`: the course's content: its order and links (`links.py`), symbols (`notation.py`), reading
  (`references.py`), color themes (`style.py`) and keys (`links.KEYS`); each page's state, trials, problems and notes
  (`*_trials.py`) and its notes' figures (`*_figures.py`); the notes gathered (`notes_pages.py`); and what the egui app
  and the notes' exporter read of it (`native_data.py`, written to `native/data/` by
  `scripts/export_native_data.py`). It imports `core/` and `view_models/`.
- `view_models/`: what a page shows, worked out from its state without drawing it (its curves, markers, ranges and
  readout texts): the reference the egui pages' views in `native/models` are checked against, and the live runs'
  (`live_*.py`) the same. `tests/test_view_models.py` and each page's own tests check them.
- The notes are HTML files in `theory/`, read by `course/links.py`'s `load_notes`. Their display equations are
  written in LaTeX, typeset in the browser by KaTeX (the exported notes, `native/notes`; `course/maths.py` reads each as plain
  text for its name and the search); the app's text is set in the
  bundled IBM Plex Sans and the math in STIX Two Text (`fonts/`, both under the SIL Open Font License). Each page's
  table of symbols and the glossary come from one list, `course/notation.py`, and its *Further reading* from
  `course/references.py`. The figures are SVG drawn in the theme's colors (`course/figures.py`).

To see the frame rate on your own display, start the egui app with `VIB_FRAME_STATS=1`: an overlay in the corner
shows the page's frames per second and the time each frame spends stepping, drawing and painting
(`native/app/src/timing.rs`). `uv run python scripts/egui_timings.py` times the course's scenarios one by one and
writes a report (`scripts/frame_report.py` summarizes a frame log). To try how frames are presented, set `VIB_PRESENT` (`vsync`,
`fifo`, `novsync` or `immediate`) and `VIB_FRAME_LATENCY` (the frames the display may queue: 3 on macOS, where 2 held
full screen to 30 fps, else wgpu's 2) for the app or the timings script.

`scripts/egui_screenshots.py` regenerates the images in `docs/images` from the egui app, each in
the state its caption describes, drawn headless through wgpu (`native/app/examples/screenshots.rs`
sets each up): `uv run python scripts/egui_screenshots.py`, or name the shots to retake, e.g.
`... chirp pluck`.

The `core` package is plain NumPy and SciPy, so you can use it from scripts or notebooks. Two whole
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

What every page is built from, by job. CLAUDE.md's *Page machinery* holds the rules; this says where each piece
lives. The app's paths are under `native/app/src/`, the models' under `native/models/src/`, the Python's under
`src/vib_tutorial/`.

- **The registry and the course:** `course/links.py` (`COURSE`, the order; `NOTES_MODULES`, each page's course
  module; `KEYS`; the paths and the notes' links), exported to `native/data/` and read by `data.rs`. `shell.rs` is
  the window: the course list, the run bar, what spans the pages (the chain and the rotor they follow, Defaults,
  Practice, the theme, Size, presenting, the keys, the notes). `page.rs` is the trait a page implements;
  `page::PAGES` lists each once: what makes it, its export and what asks its problems.
- **A live page:** a model stepped by the kernels' exact updates (`vib-models`' `stepping`, `live_run`), drawn with
  its grips and its forces by `drawn.rs` (the body and its free-body diagram) and `plane_body.rs` (a body cut free
  in the plane). The model is the Single oscillator: `sdof_page.rs` on `vib-models`' `live_mass`, `grips`,
  `free_body` and `sdof_session`.
- **The state and its controls:** a page's state, trials and problems are `vib-models`' `<page>_trials` and
  `<page>_problems`, from the Python's (`course/<page>_trials.py`, through `native/data/<page>.json`); `controls.rs`
  the boxes and toggles; Defaults puts a page's state back (`Page::defaults`).
- **What most pages share:** `page_methods!` (in `page.rs`) writes the `Page` methods most pages write alike, by
  part (`trials`, `tabs`, `practice`, `defaults`, `motion`, …): a page names the parts it shares and writes the rest
  itself.
- **Reading the course's data:** a page's state reads its trials from `native/data/<page>.json` through serde
  (`vib-models`' `plain`): every state is `serde(default, deny_unknown_fields)`, so a field the export leaves out
  takes its default and a key Rust doesn't know is an error; a Python name Rust can't spell is renamed
  (`serde(rename = "static")`), and a field the page reads from the trial itself is `plain::ignored`. `data.rs`
  reads it (`data::trial`, `data::trial_state` for the four states without a name or note).
- **Work off the frame:** `jobs.rs`' `Worker` runs a job on a thread of its own (a sweep, a fit, Variability's
  amplification curve), the newest job's answer kept and an older one dropped; the page shows the last answer
  meanwhile and asks for a repaint while it's busy. What changes only when the reader changes something is kept in
  `vib-models`' `memo::Memo`, keyed by the whole input, so a frame compares the key instead of solving again.
- **Trials, practice and challenges:** `trials.rs` runs a page's Things to try (predictions after play);
  `practice.rs` the Practice window; `challenge.rs` a spec checked on the page. `core/practice.py` is the
  problems' reference.
- **Measuring as it runs:** `vib-models`' `recorder`, a steady response measured at the drive; a page's scrub, the
  paused run.
- **The frame:** a page steps once a frame (`Page::step`), its frames budgeted; `timing.rs`, the frame log and the
  overlay, run by `scripts/egui_timings.py`.
- **When it fails:** `crash.rs`' panic hook writes `crash.txt` beside the settings and, on Windows, where a release
  build has no console, says so in a dialog.
- **Painting:** `plots.rs` (egui_plot held still, with SI-prefixed units, the ticks, legends kept off the data, held
  curves and the right-click menu), `tables.rs`, `matrix_plot.rs`, and `shown.rs` (the painted texts kept for
  AccessKit).
- **The text and the look:** `vib-models`' `text`, every number printed (`view_models/text.py`'s rules);
  `look.rs`, the fonts and the theme; `rich.rs`, the course's rich text; `present.rs`, F5's folded panes; `ink.rs`,
  F6's pointer and F7's ink; `grip.rs`, the grips' hand cursor and halo.
- **The notes:** `theory/<page>.html`, read by `links.load_notes`, exported as static HTML by `vib-notes`
  (`native/notes`), which the app serves to the browser on the loopback address
  (`notes_server.rs`: the same address every run, a thread a request), so a goal's *Try it* and *Practice it* come
  back to the app, the notes saying whether it took them; unserved, it opens them as files
  (`notes_link.rs`, the URL and the redirect that keeps a section's anchor).

## The pages, module by module

Each page in the course's order (`links.COURSE`): its egui module and the Python modules it's checked against.

- One oscillator:
  - Single oscillator (`sdof_page`): `sdof_page.rs`; `course/sdof_trials.py`, its trials, problems and notes; core `sdof`, `simulator`, `damping_models`, `arm_mass`
  - Pendulums (`pendulum_page`): `pendulum_page.rs`, drawn by `pendulum_drawn.rs`; `course/pendulum_trials.py`, its trials, problems and notes; core `pendulum`
  - Vibration isolation (`isolation_page`): `isolation_page.rs`, drawn by `isolation_drawn.rs`; `course/isolation_trials.py`, its trials, problems and notes; core `isolation`, `sdof`
  - Forcing an oscillator (`forcing_page`): `forcing_page.rs`; `course/forcing_trials.py`, its trials, problems and notes; core `sdof`, `transient`, `periodic`
- Equations:
  - Deriving the equations (`deriving_page`): `deriving_page.rs`, drawn by `deriving_drawn.rs`; `course/deriving_trials.py`, its trials, problems and notes; core `disc_block`, `double_pendulum`
  - Coordinates & bases (`bases_page`): `bases_page.rs`, drawn by `bases_drawn.rs`; `course/bases_trials.py`, its trials, problems and notes; core `bases`
  - State-space modes (`state_page`): `state_page.rs`; `course/state_space_trials.py`, its trials, problems and notes; core `bases`, `state_modes`
  - 3D rigid body (`rigid_body_page`): `rigid_body_page.rs`; `course/rigid_body_trials.py`, its trials, problems and notes; core `rigid_body`, `rotation`
- Modes:
  - Simulation & modal analysis (`sim_page`): `sim_page.rs`, drawn by `sim_drawn.rs`; `course/sim_trials.py`, its trials, problems and notes; core `simulator`, `modal`, `model`, `forcing`, `energy`, `presets`
  - FRF matrix (`frf_page`): `frf_page.rs`; `course/frf_trials.py`, its trials, problems and notes; core `frf_matrix`, `force_id`
  - Rigid body on mounts (`mounts_page`): `mounts_page.rs`, drawn by `mounts_drawn.rs`; `course/mounts_trials.py`, its trials, problems and notes; core `rigid_mounts`
- Building models:
  - Modal coupling (`coupling_page`): `coupling_page.rs`; `course/coupling_trials.py`, its trials, problems and notes; core `modal_coupling`
  - Substructuring (CMS) (`cms_page`): `cms_page.rs`; `course/cms_trials.py`, its trials, problems and notes; core `substructure`, `back_expansion`
  - Numerical integration (`integration_page`): `integration_page.rs`; `course/integration_trials.py`, its trials, problems and notes; core `integration`
- Continuous systems:
  - Continuous systems (`continuum_page`): `continuum_page.rs`; `course/continuum_trials.py`, its trials, problems and notes; core `continuum`, `continuum_bodies`, `beams_plates` (`continuum_waves`, the waveguide's reference)
  - Frame builder (`frame_page`): `frame_page.rs`; `course/frame_builder_trials.py`, its trials, problems and notes; core `frame`, `frame_response`
- Signals and random:
  - Signals & spectra (`signals_page`): `signals_page.rs`; `course/signals_trials.py`, its trials, problems and notes; core `signals`
  - Random vibration (`random_page`): `random_page.rs`; `course/random_trials.py`, its trials, problems and notes; core `random_vibration`
- Rotating machines:
  - Gyroscope (`gyroscope_page`): `gyroscope_page.rs`, drawn by `gyroscope_drawn.rs`; `course/gyroscope_trials.py`, its trials, problems and notes; core `gyroscope`, `rotation`, `sliding_top`
  - Torsional vibration (`torsional_page`): `torsional_page.rs`, drawn by `torsional_drawn.rs`; `course/torsional_trials.py`, its trials, problems and notes; core `torsional`, `torsional_startup`, `torsional_run`
  - Jeffcott rotor (`rotor_page`): `jeffcott_page.rs`; `course/jeffcott_trials.py`, its trials, problems and notes; core `rotor`, `rotor_modes`, `rotor_simulator`, `rotor_sweep`, `rotor_balance`, `rotor_presets`
  - Rotor stability (`stability_page`): `stability_page.rs`; `course/stability_trials.py`, its trials, problems and notes, and `stability_figures.py`, its figures; core `rotor` (its `Seal`), `rotor_stability`, `rotor_waterfall`
  - Bearings (`bearings_page`): `bearings_page.rs`; `course/bearings_trials.py`, its trials, problems and notes; core `fluid_bearing`, `magnetic_bearing`, `rotor`, `rotor_simulator` (its `hand_at` and `shake`), `rotor_stability`
  - Rotor builder (`rotor_builder_page`): `builder_page.rs`, drawn by `builder_drawn.rs`; `course/rotor_builder_trials.py`, its trials, problems and notes; core `rotor_builder`, `rotor_builder_sweep`, `rotor_sweep`, `fluid_bearing`, `magnetic_bearing`
  - Machinery diagnostics (`diagnostics_page`): `diagnostics_page.rs`, drawn by `diagnostics_drawn.rs`; `course/diagnostics_trials.py`, its trials, problems and notes; core `diagnostics` (its `Casing` and `CasingStepper`), `rotor` (the crack, the rub's ring, `Morton`), `rotor_simulator`
- Testing:
  - Virtual modal test (`test_page`): `test_page.rs`; `course/modal_test_trials.py`, its trials, problems and notes; core `identification`, `measurement`
  - Operational modal analysis (`oma_page`): `oma_page.rs`; `course/oma_trials.py`, its trials, problems and notes; core `identification`, `measurement`, `oma`
  - Rotor measurements (`rotor_measurements_page`): `measurements_page.rs`; `course/rotor_measurements_trials.py`, its trials, problems and notes; core `rotor_measurements` (sensors, bow, runout, the trackers, compatibility), `rotor_fits` (half-power, phase slope, circle and LSCF over speed; MAC against speed), `rotor_swept_fit` (the run modeled at its ramps), `identification`
  - Model updating (`updating_page`): `updating_page.rs`; `course/updating_trials.py`, its trials, problems and notes; core `complex_modes`, `model_updating`
  - Test planning (`planning_page`): `planning_page.rs`; `course/planning_trials.py`, its trials, problems and notes; core `test_planning`
  - Variability & localization (`variability_page`): `variability_page.rs`; `course/variability_trials.py`, its trials, problems and notes; core `random_vibration`, `variability`
- Environments:
  - Shock and earthquakes (`shock_page`): `shock_page.rs`; `course/shock_trials.py`, its trials, problems and notes; core `random_vibration`, `seismic`, `shock`
  - Quarter-car (`quarter_car_page`): `quarter_car_page.rs`; `course/quarter_car_trials.py`, its trials, problems and notes; core `quarter_car`
  - Fatigue (`fatigue_page`): `fatigue_page.rs`; `course/fatigue_trials.py`, its trials, problems and notes; core `fatigue`, `random_vibration`
  - Vibro-acoustics & SEA (`acoustics_page`): `acoustics_page.rs`; `course/acoustics_trials.py`, its trials, problems and notes; core `beams_plates`, `continuum_bodies`, `radiation`, `sea`
- Nonlinear and flow:
  - Duffing & Mathieu (`duffing_page`): `duffing_page.rs`; `course/duffing_trials.py`, its trials, problems and notes; core `duffing`
  - Fluid–structure (`fluid_page`): `fluid_page.rs`, drawn by `fluid_drawn.rs`; `course/fluid_trials.py`, its trials, problems and notes; core `added_mass`, `sloshing`, `beams_plates` (the notes' plate)
  - Self-excited vibration (`self_excited_page`): `self_page.rs`, drawn by `self_drawn.rs`; `course/self_excited_trials.py`, its trials, problems and notes; core `self_excited`
- Control:
  - Active control (`active_control_page`): `control_page.rs`; `course/active_control_trials.py`, its trials, problems and notes; core `active_control`

## The Rust crates

The kernels and the models build for WebAssembly too (`wasm32-unknown-unknown`; the *Tests* workflow builds both
and holds the models' build to a size budget), for a browser front end.

- **The course's data.** `native/data/` holds what the egui app takes from the Python rather than a copy kept
  by hand: the course's order (`course.json`), the themes (`themes.json`), the keys (`keys.json`) and each ported
  page's Things to try and tips (`sdof_page.json`, `stability_page.json`), and what the notes' exporter takes from
  the Python (`notes.json`, every figure frozen in `figures/`), written by
  `scripts/export_native_data.py` from `course/native_data.py`. `tests/test_native_data.py` fails while they're
  out of date.
- **The egui app.** `native/app/` (`vib-app`, #689 item 14) is the app. `shell.rs` is the window: the course's pages
  down the left in their groups, the run bar (Pages; Previous, n / N, Next; Start/Pause and Reset; Defaults; the
  theme; the keys; the notes, opened in the browser; Practice, `practice.rs`), and the page. A page is a `page::Page`,
  `page::make` builds each from its line in `page::PAGES`, and *Page machinery* above says what each is built from. Each
  page's own modules (`<page>_page.rs`, and `<page>_drawn.rs` where its body is drawn on its own) are in *The pages,
  module by module*. Its tests run each page headless through AccessKit (egui_kittest), every control found by its
  name as a screen reader finds it (`tests/<page>_page.rs`, `tests/shell.rs`, `tests/look.rs` for the fonts,
  `tests/contrast.rs` for the themes). They build as one program, `tests/main.rs`, a module a file (`autotests =
  false`), so a change links one test binary rather than one a file; one page's: `cargo test -p vib-app --test main
  isolation_page::`.
- **The frame timings.** `scripts/egui_timings.py` runs the app with `--timings` on the real display, through the
  scenarios in `scripts/egui_timing_scenarios.json` (a page, its Thing to try and tab, its speed), and writes a report
  from the app's frame log (`native/app/src/timing.rs`: the work split into step, measure and draw, a page's clock and
  speed by `Page::sim_clock` and `set_speed`, its stepping counted where it wraps it in `timing::stepping`); it opens
  with the pages panel folded and shows the frame-rate overlay (`timing::Overlay`, also shown when the app starts with
  `VIB_FRAME_STATS` set). `tests/timing.rs` checks every scenario's page, trial, tab and speed. `--startup` times the
  app to its first painted frame (`timing::Startup`). The *Frame timings* workflow runs it on GitHub's runners.
- **The notes' exporter.** `native/notes/` (`vib-notes`, #950 B2): `cargo run -p vib-notes -- <out>` writes every
  page's Theory as static HTML, the theory files' tags written out (`load.rs`), each page laid out for a browser
  (`page.rs`: figures, headings and contents, chips, the course down the side, symbols named; the inline maths read
  back as LaTeX for KaTeX, `inline_tex.rs`, the Unicode kept as its fallback), the stylesheet with
  every theme's colors (`style.rs`), the search index, and each page's Check yourself asked by `vib-models`'
  problems (`quiz.rs`, `problems::ask`). It took over from the Python's `course/notes_export.py` (retired; in the git
  history) writing the same pages but the quizzes' numbers; its tests export the whole course and check them (and
  drive a page in a headless Chromium, `tests/smoke.js`), and
  `tests/test_notes_assets.py` what it takes from the package (the fonts, the pinned KaTeX, `notes.js`).
- **The notes' widgets.** `native/widgets/` (`vib-widgets`, #950 B8): a few live figures in the notes, each showing
  what the app can't, worked out in Rust and built for WebAssembly by `scripts/build_widgets.py` into
  `native/data/widgets/` (committed; CI rebuilds it and fails if it differs), drawn by `native/widgets/js/`. A figure
  marked `<img src="fig:…" data-widget="name">` keeps its static SVG, which `widgets.js` replaces once the module has
  loaded; served from `file://`, where browsers won't fetch WebAssembly, the static figure stays.
- **The Rust kernels.** `native/kernels/` (`vib-kernels`, plain Rust) is the numerics the models and the Python
  share; `native/src/` (`vib-native`) binds them for Python (`vib_tutorial._native`, built by maturin), and
  `core/native.py` falls back to each kernel's Python reference when the module isn't built (as `VIB_NATIVE=0`
  forces), so the numbers are the same, only slower.
- **The models crate.** `native/models/` (`vib-models`, plain Rust on faer and the kernels, #689) is the app's core:
  every model, state, view and problem a page shows, which a Rust or WebAssembly front end runs whole. Each module is
  named after the Python it mirrors, and its docstring says which and what it leaves out: `core/x.py` is `x.rs`
  (`rotor_system.rs` for `core/rotor.py`'s system), `view_models/x.py` is `x_trials.rs` (the state) and `x_views.rs`
  (the panels), `view_models/live_x.py` is `live_x.rs` (the live run), and `course/x_trials.py`'s `PROBLEMS` is
  `x_problems.rs`. What the pages share: `chain` and `simulator` (the course's chain, stepped exactly), `stepping`
  (the step clock and the frame budget), `live_run` (the energy books), `free_body` and `grips`, `recorder` (a steady
  response measured at the drive), `text` (every number printed, as `view_models/text.py`), `plain` (the trials' serde
  form), `memo`, `practice` and `problems` (the practice problems and their draws), `numeric`, `ode` and `filters`
  (what SciPy did). Its tests check it against the Python's golden fixtures (`tests/golden/`, `tests/golden.py`):
  `tests/helpers.rs`' `fixture` and `near` compare a value against its node, and `VIB_BLESS=1 cargo test -p vib-models
  <page>` writes the Rust's values where they moved (only in the files that compare through `near`; CLAUDE.md's test
  policy), reviewed with `scripts/golden_diff.py`. The crate builds for WebAssembly within a size budget
  (`.github/workflows/tests.yml`); its tests are one program too, `tests/main.rs` (`cargo test -p vib-models --test
  main fatigue::` runs one file's), sharing `tests/helpers.rs`. The Python never calls it.

Nothing else in `core/` touches the file system, the network or a native library beyond numpy and scipy.

---

[Contents](../README.md#contents)

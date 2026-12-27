# Vibration Tutorial

An interactive, real-time teaching tool for multi-degree-of-freedom mechanical vibration.
It simulates a chain of lumped masses connected by springs and dampers, animates the
motion, and shows the modal-analysis solution for reference, all updating live while
you change parameters.

> **Disclaimer:** This entire project was created with [Claude Code](https://claude.com/claude-code).
> It is for educational use only, with no warranty, and its results are not guaranteed to be
> technically correct (see [Disclaimer and license](#disclaimer-and-license)).

```
ground ──[k1,c1]── m1 ──[k2,c2]── m2 ──[k3,c3]── m3 ──[k4,c4]── m4
```

![Main window: a harmonic force tuned to mode 2 drives the chain; the modal table and mode shapes are on the right](docs/images/main_window.png)

## Who it's for

Engineering students from about the third year of a degree, and engineers who want a refresher
or a place to try things out. The course assumes calculus and linear differential equations,
complex numbers (e<sup>iωt</sup>, a response's size and phase as one complex number), and
matrices with their eigenvalues and eigenvectors. The Laplace and Fourier transforms, Lagrange's
equations and the statistics of random signals are introduced on the pages that first use them.
Criteria quoted from standards (API, ISO, ASTM, the Eurocodes) come with their edition and are
for teaching, not design.

## Quick start

Standalone builds for Windows, macOS (Apple Silicon) and Linux, which need no Python
install, are on the [Releases](https://github.com/WookieLumberjack/vibration-tutorial/releases)
page. They aren't code-signed, so the system warns the first time you open one:

- **Windows:** unzip and run `vib-tutorial\vib-tutorial.exe`. If SmartScreen says "Windows
  protected your PC", click **More info → Run anyway**.
- **macOS:** unzip to get **Vibration Tutorial.app**. If macOS says the app "is damaged" or
  "can't be opened", run `xattr -dr com.apple.quarantine "Vibration Tutorial.app"` in
  Terminal once, then open it.
- **Linux:** unpack the `.tar.gz` and run `vib-tutorial/vib-tutorial` (needs an X11 or
  Wayland desktop).

To run from source instead, you need [uv](https://docs.astral.sh/uv/) and a
[Rust toolchain](https://rustup.rs/) (uv builds the app's Rust kernels, in `native/`, on
the first sync).

```bash
uv sync               # create .venv and install dependencies
uv run vib-tutorial   # launch the app (or: uv run python -m vib_tutorial)
uv run pytest         # run the tests
uv run ruff check     # lint (and `uv run ruff format` to format)
uv run mypy           # type-check
uvx pre-commit install  # run ruff and mypy before each commit
```

### The Rust app, being ported

The app is being ported to Rust, with an [egui](https://www.egui.rs/) interface
([#689](https://github.com/WookieLumberjack/vibration-tutorial/issues/689) tracks it, page by page).
Only the Single oscillator is ported so far; the other pages say "Not ported yet". There's no
release build yet, so run it from source: it needs only the [Rust toolchain](https://rustup.rs/)
(on macOS, also Xcode's command-line tools: `xcode-select --install`).

```bash
cd native
cargo run --release -p vib-app   # build and launch it (the first build takes a few minutes)
cargo test -p vib-app            # its tests, run headless
cargo test -p vib-app --test main isolation_page::   # one page's
```

Each crate's tests are one program, `tests/main.rs`, with a module for each file in `tests/`: add a new
file's `mod` there.

Its Notes button (F1) opens the page's notes in the browser, from a folder you export once:

```bash
uv run python scripts/export_notes.py notes     # from the repository's root
cd native && VIB_NOTES=../notes cargo run --release -p vib-app
```

The app serves the notes to your browser from this computer only (127.0.0.1), so each goal's *Try it* and
*Practice it* in them sets the page up in the app.

On Linux it needs the usual desktop libraries (X11 or Wayland, `libxkbcommon`). The
[code layout](docs/code-layout.md) describes the crates.

## Contents

The course runs through 11 groups of pages, in the order the app's tabs take them: each page uses only ideas from the pages before it.

**[One oscillator](docs/one-oscillator.md)**

- [Single oscillator](docs/one-oscillator.md#single-oscillator): one mass on a spring and a damper: free decay, resonance, half-power, beats, poles, and the damper's law: viscous, hysteretic, friction, viscoelastic
- [Pendulums](docs/one-oscillator.md#pendulums): gravity as the spring, large swings that soften, and the rotational form of every one-mass formula
- [Vibration isolation](docs/one-oscillator.md#vibration-isolation): a machine on mounts: transmissibility, static deflection, damping, two stages, start-up
- [Forcing an oscillator](docs/one-oscillator.md#forcing-an-oscillator): hits, pushes, pulses and periodic forces on the live mass: the impulse response, convolution, the Laplace transform, pulse spectra, Fourier series and resonance through a harmonic

**[Equations](docs/equations.md)**

- [Deriving the equations](docs/equations.md#deriving-the-equations): free-body diagrams against Lagrange's equations: a disc rolling on a sliding block, and a double pendulum
- [Coordinates & bases](docs/equations.md#coordinates--bases): two masses whose motion is a point in a plane: any basis, the coupling it brings, the modes that remove it, and Rayleigh's quotient from one arrow
- [State-space modes](docs/equations.md#state-space-modes): the same two masses in x and ẋ together: a basis of the state that uncouples any dampers, its modes' spirals and complex shapes
- [3D rigid body](docs/equations.md#3d-rigid-body): a body tumbling in space: its inertia tensor, principal axes, Euler's equations and the intermediate-axis flip

**[Modes](docs/modes.md)**

- [Simulation & modal analysis](docs/modes.md#simulation--modal-analysis): one mass, then a chain of them: modes, damping, energy, forcing, absorbers, friction
- [FRF matrix](docs/modes.md#frf-matrix): every receptance H<sub>jk</sub>, how the modes add up to it, and a force worked back from its response
- [Rigid body on mounts](docs/modes.md#rigid-body-on-mounts): a machine on four mounts in 3D: six coupled modes, the elastic center, and decoupling by tilting them

**[Building models](docs/building-models.md)**

- [Modal coupling](docs/building-models.md#modal-coupling): two parts joined, one mode each: when their modes split
- [Substructuring (CMS)](docs/building-models.md#substructuring-component-mode-synthesis): a chain reduced to a few modes per part, and back
- [Numerical integration](docs/building-models.md#numerical-integration): central difference, Newmark, HHT-α and Runge–Kutta against the exact update: stability, period error, numerical damping

**[Continuous systems](docs/continuous-systems.md)**

- [Continuous systems](docs/continuous-systems.md#continuous-systems): a string, a bar, a beam or a plate live beside the chain that copies it: dispersion, cut-off, thick beams and modal density
- [Frame builder](docs/continuous-systems.md#frame-builder): build a frame or truss from beams, bars and springs: assembly, supports, modes

**[Signals and random](docs/signals-and-random.md)**

- [Signals & spectra](docs/signals-and-random.md#signals--spectra): sampling, aliasing, leakage, windows and averaging, and the transducers that make the signals
- [Random vibration](docs/signals-and-random.md#random-vibration): a random force or base: the response's spectrum, RMS and peaks

**[Rotating machines](docs/rotating-machines.md)**

- [Gyroscope](docs/rotating-machines.md#gyroscope): a spinning top, pushed and spun as it runs: steady precession, nutation and the sleeping top
- [Torsional vibration](docs/rotating-machines.md#torsional-vibration): a drive train run up and twisted: its criticals, built by hand
- [Jeffcott rotor](docs/rotating-machines.md#jeffcott-rotor): a disk on a spinning shaft: its critical speeds, run up through and balanced
- [Rotor stability](docs/rotating-machines.md#rotor-stability): a rotor whose whirl grows by itself: internal damping, seals, oil whip, a two-pole shaft and rub
- [Bearings](docs/rotating-machines.md#bearings): a journal in its oil film or between its magnets: its locus, oil whip and a magnetic bearing's control
- [Rotor builder](docs/rotating-machines.md#rotor-builder): build a rotor from shafts, disks, bearings and seals and run it up live: its whirl modes, criticals and stability
- [Machinery diagnostics](docs/rotating-machines.md#machinery-diagnostics): one machine run live, its faults read from its signals: a run-up's orders, gear-mesh sidebands, bearing defects by the envelope, and a cracked, rubbing or hot shaft

**[Testing](docs/testing.md)**

- [Virtual modal test](docs/testing.md#virtual-modal-test): measuring the FRF from force and response signals, and fitting modes
- [Operational modal analysis](docs/testing.md#operational-modal-analysis): the modes from the responses alone, the forces unknown
- [Rotor measurements](docs/testing.md#rotor-measurements): a rotor run up and coasted down, measured by probes at its bearings: its criticals and damping fitted
- [Model updating](docs/testing.md#model-updating): comparing a model with a test, and correcting it
- [Test planning](docs/testing.md#test-planning): where to put the sensors, and what the structure does as it runs
- [Variability & localization](docs/testing.md#variability--localization): scatter in the chain's properties by Monte Carlo, and modes localized in a mistuned ring of blades

**[Environments](docs/environments.md)**

- [Shock and earthquakes](docs/environments.md#shock-and-earthquakes): a pulse or an earthquake fired on a shaking table under a row of oscillators and a building
- [Quarter-car](docs/environments.md#quarter-car): a car driven live over an ISO 8608 road: comfort, grip and travel, the PSDs built by driving, and half a car
- [Fatigue](docs/environments.md#fatigue): a bracket shaken at random, its stress counted by rainflow as it runs: S–N curves, Miner's rule, narrow-band and Dirlik estimates
- [Vibro-acoustics & SEA](docs/environments.md#vibro-acoustics--sea): a panel's sound, built live by dwelling: radiation efficiency, coincidence, the mass law and SEA's loss factors

**[Nonlinear and flow](docs/nonlinear-and-flow.md)**

- [Duffing & Mathieu](docs/nonlinear-and-flow.md#duffing--mathieu): a nonlinear spring: jumps, chaos, and parametric resonance
- [Fluid–structure](docs/nonlinear-and-flow.md#fluidstructure): a cylinder ringing in water, open or in a pipe, and a tank's sloshing, held or damping a structure, live
- [Self-excited vibration](docs/nonlinear-and-flow.md#self-excited-vibration): negative damping and limit cycles, live: stick-slip on a belt, galloping, vortex-induced vibration and flutter

**[Control](docs/control.md)**

- [Active control](docs/control.md#active-control): the chain live with a feedback loop on it: velocity or position, collocation, spillover, lag and the actuator's limit, against a tuned mass damper and a skyhook

**Reference**

- [The window](docs/the-window.md): the panes, the tabs, the Theory and Practice windows, and the themes
- [The math, briefly](docs/the-math.md): the equations behind the Simulation page
- [Code layout](docs/code-layout.md): the modules, the Rust kernels, and scripting the core
- [The page standard](docs/page-standard.md): what every page meets (live body, free-body diagram, discovery first, the view-model template), and why
- [Contributing](CONTRIBUTING.md): setting up, the checks before a pull request, and adding a page
- [Changelog](CHANGELOG.md): what changed in each release

## Disclaimer and license

This software is provided for **educational purposes only**. It was written with an AI coding
assistant, [Claude Code](https://claude.com/claude-code), and although it has an automated test
suite, its results are **not guaranteed to be technically correct**: the simulations, modal
analysis, substructuring, identification and theory notes may contain errors. Validate any
calculation independently (by hand, with established references or with qualified software)
before relying on it, and do not use it for design, certification, safety-related or other
engineering decisions.

The software is provided **"as is", without warranty of any kind**, express or implied,
including the warranties of merchantability, fitness for a particular purpose and
non-infringement. In no event shall the authors or copyright holders be liable for any claim,
damages or other liability arising from the software or its use.

Released under the [MIT License](LICENSE). Copyright (c) 2026 WookieLumberjack.

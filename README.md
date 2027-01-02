# Vibration Tutorial

An interactive course in mechanical vibration, in 39 pages, from one mass on a spring to rotors, modal testing,
random vibration and feedback control. On each page a system runs live on screen, and you learn by handling it:

- **It runs as you change it.** Masses, springs, dampers and the forcing change while it moves, by a grip on the
  body or in the boxes, and the motion carries on by the physics.
- **What's hidden is drawn.** The forces on the body are a live free-body diagram beside it; a body that turns is
  drawn as itself.
- **You build the plots.** A frequency response, a spectrum or a transmissibility builds up from the run, as you
  dwell or sweep, before a later page shows many at once.
- **Then you check yourself.** Things to try set the page up for an idea and ask you to predict first; practice
  problems have new numbers each time; each page's notes, in your browser, derive what it shows, with worked
  examples on the page's own numbers and books to read further.

> **Disclaimer:** This entire project was created with [Claude Code](https://claude.com/claude-code).
> It is for educational use only, with no warranty, and its results are not guaranteed to be
> technically correct (see [Disclaimer and license](#disclaimer-and-license)).

![The first page, the Single oscillator: a frequency response built by sweeping the drive, a point a frequency, beside the live mass and its forces](docs/images/single_oscillator.png)

<table>
<tr>
<td width="50%"><img src="docs/images/rotor_builder_run_up.png" alt="Rotor builder: a rotor built from shafts, a disk and bearings, run up through its critical speed live"></td>
<td width="50%"><img src="docs/images/quarter_car.png" alt="Quarter-car: a car driven over a random road, the body's acceleration spectrum built by driving"></td>
</tr>
<tr>
<td><i>Rotor builder: a rotor built from parts and run up through its critical speed, its orbit and lag building as
it goes.</i></td>
<td><i>Quarter-car: driven over an ISO 8608 road, the body's acceleration spectrum builds up against the exact
one.</i></td>
</tr>
</table>

## Who it's for

Engineering students from about the third year of a degree, and engineers who want a refresher
or a place to try things out. The course assumes calculus and linear differential equations,
complex numbers (e<sup>iωt</sup>, a response's size and phase as one complex number), and
matrices with their eigenvalues and eigenvectors. The Laplace and Fourier transforms, Lagrange's
equations and the statistics of random signals are introduced on the pages that first use them.
Criteria quoted from standards (API, ISO, ASTM, the Eurocodes) come with their edition and are
for teaching, not design.

## Quick start

Builds for Windows, macOS (Apple Silicon) and Linux are on the
[Releases](https://github.com/WookieLumberjack/vibration-tutorial/releases) page: unpack one and run it, with nothing
else to install. Keep the `notes` folder beside the app: the notes open from it in your browser (F1). The builds
aren't code-signed, so the system warns the first time you open one:

- **Windows:** unzip and run `vib-tutorial\vib-tutorial-egui.exe`. If SmartScreen says "Windows protected your PC",
  click **More info → Run anyway**.
- **macOS:** unzip to get **Vibration Tutorial.app**. If macOS says the app "is damaged" or "can't be opened", run
  `xattr -dr com.apple.quarantine "Vibration Tutorial.app"` in Terminal once, then open it.
- **Linux:** unpack the `.tar.gz` and run `vib-tutorial/vib-tutorial-egui` (needs an X11 or Wayland desktop, and
  `libxkbcommon-x11-0` on X11).

[The window](docs/the-window.md) describes the run bar, the notes, Practice, the themes and presenting.

## What it does on your computer

The app draws its pages and keeps a few settings; it has no network client and sends nothing anywhere. In full:

- **A settings file**, `egui-settings.json`, in your settings folder: `%APPDATA%\vib-tutorial` on Windows,
  `~/Library/Application Support/vib-tutorial` on macOS, `~/.config/vib-tutorial` (or `$XDG_CONFIG_HOME`) on
  Linux. It holds the theme, the Size, the pages you've seen and the problems you've solved. Beside it,
  `window.ron` holds the window's place (if the monitor it was on has gone, the app opens on one that's there; if
  the window ever doesn't show, delete `window.ron` alone and it opens where a new window would, your progress kept). If
  the app ever crashes, it writes `crash.txt` beside it. Delete the folder and the app starts afresh.
- **A notes server, on this computer only.** F1 opens a page's notes in your browser. So that a goal's *Try it*
  and *Practice it* in the notes can reach back into the running app, the app serves the `notes` folder itself, at
  `http://127.0.0.1:47815/<token>/` (any free port if that one is taken). 127.0.0.1 is the loopback address:
  the server listens there alone, so nothing else on your network, nor the internet, can connect to it. It also
  refuses a request that names any other host, serves only the notes folder's files, and puts a random token,
  kept in the settings folder, in every path, so another web page open in your browser can't guess its way in. It
  runs only while the app does.
- **Nothing from the internet.** The notes are plain HTML, CSS and JavaScript, with their fonts and KaTeX (the
  maths) in the folder; they load nothing from elsewhere.

**To run it without the server**, add `"serve_notes": false` to the settings file (the app writes
`"serve_notes": true` there after its first run; edit it while the app is closed), or start the app with
`--no-notes-server` for one run. F1 then opens the notes as files. Everything in them works but three things: the
*Try it* and *Practice it* links are hidden, and a live figure shows its static picture instead, since browsers
won't run WebAssembly from a file. You can also skip the app altogether and open `notes/index.html` in any
browser.

### From source

The app is written in Rust, with an [egui](https://www.egui.rs/) interface, in `native/`. To build it you need the
[Rust toolchain](https://rustup.rs/) (on macOS, also Xcode's command-line tools: `xcode-select --install`; on Linux,
the usual desktop libraries). The course's content and its notes come ready in `native/data/`; only changing them
needs the Python package and [uv](https://docs.astral.sh/uv/) (see [CONTRIBUTING](CONTRIBUTING.md)):

```bash
cd native && cargo run -p vib-notes -- ../notes              # the notes, once
VIB_NOTES=../notes cargo run --release -p vib-app   # build and launch it (the first build takes a few minutes)
```

```bash
cd native
cargo test -p vib-app                                  # the app's tests, run headless
cargo test -p vib-app --test main isolation_page::     # one page's
cargo test -p vib-models                               # the models', against the Python's goldens
uv run pytest -m "not slow"                            # the course's content, its notes' numbers and problems
```

[Contributing](CONTRIBUTING.md) has the checks a pull request passes, and the [code layout](docs/code-layout.md)
describes the crates and the Python package.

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

- [The window](docs/the-window.md): the run bar, the course list, the notes, Practice, the themes and presenting
- [The math, briefly](docs/the-math.md): the equations behind the Simulation page
- [Code layout](docs/code-layout.md): the modules, the Rust kernels, and scripting the core
- [The page standard](docs/page-standard.md): what every page meets (live body, free-body diagram, discovery first, plain data, the logic in the model), and why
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

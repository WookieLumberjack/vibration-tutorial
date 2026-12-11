← [Rotating machines](rotating-machines.md) · [Contents](../README.md#contents) · [Environments](environments.md) →

# Testing

Measuring a structure's modes, with and without the force, correcting a model with them, planning the test, and the scatter between structures built alike.

The pages in the order the app's tabs take them.

- [Virtual modal test](#virtual-modal-test): measuring the FRF from force and response signals, and fitting modes
- [Model updating](#model-updating): comparing a model with a test, and correcting it
- [Operational modal analysis](#operational-modal-analysis): the modes from the responses alone, the forces unknown
- [Test planning](#test-planning): where to put the sensors, and what the structure does as it runs
- [Variability & localization](#variability--localization): scatter in the chain's properties by Monte Carlo, and modes localized in a mistuned ring of blades

## Virtual modal test

The **Virtual modal test** page tests the chain the way a lab does, live: a hammer strikes a mass (or a shaker
drives it), accelerometers ride on the masses, and the FRF column is estimated block by block from the sampled
force and accelerations alone, never from M, C and K, and drawn over the exact one. The chain is the Simulation
page's; the page builds on Random vibration's run, with a force you choose in place of a random one.

- **The chain** runs as it's tested: drag a handle on a mass, spring or damper, or type in the boxes, and the
  chain carries on from where it is (a heavier mass keeps its momentum) while the test starts again on the new
  chain. **Friction** on every mass makes it nonlinear: the FRF then depends on the blow, and the coherence drops
  with no noise at all.
- **The test**: the impact hammer (how long its blow lasts, and its force), continuous random or burst random from
  a shaker; the mass it acts on; the accelerometers; the block and the averages. Each channel goes through an
  8-pole anti-alias filter at f<sub>s</sub>/2.56, and f<sub>s</sub> is set by the chain's highest mode. The line
  under the boxes counts the lines across each mode's half-power width, and flags one under four.
- **The center**: the chain, the accelerometers marked, beside the struck mass's free-body diagram; the force and
  the response as they run (paused, scrub back along them); *Hit* strikes now (a blow inside a block is a double
  hit, and the block is thrown away), *Measure again* empties the average.
- **Measurement**: the block filling, then the FRF so far over the exact one, its phase and the coherence. The
  window (none, Hann, or force + exponential), the estimator (H1 or H2) and the noise on each channel reprocess the
  blocks already in, without measuring again.
- **Things to try**: a force at a node, noise against H1 and H2, a short block, the exponential window's damping,
  burst random, friction's linearity check, two accelerometers, and one damper at the base, whose modes are complex.
- **Theory**: sampling and aliasing, the DFT and leakage, windows, averaging, H1 against H2, coherence, the
  excitation types, fitting the modes, complex modes (MPC, MPD, real against complex fits), and what friction does
  to a measured FRF.

![Virtual modal test: the opening hammer test of the default chain, its five blocks in; the measured FRF lies on the exact one](images/virtual_modal_test.png)

**Modal parameters** are extracted from the measured FRF column once the averages are in, and compared with the
exact modes:

- **Peak picking**: a mode at each peak, damping from the half-power points, the shape from the FRF at the peak.
  It shows the limits of the line spacing.
- **Circle fit**: ω<sub>n</sub> and ζ from the angles on each mode's mobility circle, between the frequency lines.
- **LSCF + LSFD**: a common-denominator fit of every response at every model order, shown as a **stabilization
  diagram**. The stable columns are picked automatically, and a click adds or drops a pole. A model of the decay
  itself, it reads even a block cut off while ringing.
- The **Modes** tab lists f<sub>n</sub>, ζ, MAC and MPC against the exact modes (missed and extra modes included),
  with a MAC matrix at the accelerometers and the picked mode's shape in the complex plane over the exact one's. The
  exponential window's damping can be taken off the poles, and *Real modes* fits each mode's constants real, the
  model of proportional damping, on the same poles.

![Stabilization diagram of a hammer test with 20 % noise on the force: modes 1 and 2 stand in stable columns and are picked automatically; modes 3 and 4 scatter](images/modal_extraction.png)

![Modes tab of the chain with one 20 N·s/m damper at the base: every shape found with a MAC of 1; mode 3's entries spread off their best-fit line, MPC 0.2 and MPD 28.8°](images/modal_test_complex.png)

## Model updating

The **Model updating** page treats the chain on the Simulation page as the structure under test, and keeps
a model of it with errors that you set: a factor on each mass, spring and damper. In practice the errors are
unknown; here they are set, so you can check what the correlation says against what is actually wrong.

- **The test**: the virtual modal test (a hammer on m1, H1, LSCF's stable poles and LSFD's shapes),
  whose modes carry its noise and curve-fit errors and may miss the most damped. Or, quickly, the exact
  modes with noise. *Sensors* choose the masses the shapes are read at.
- **Correlation**: the MAC of every test shape with every model shape, the pairs it makes (best MAC first,
  0.5 or more), and each pair's frequencies, damping ratios and frequency error. The tabs show:
  - *Frequencies*: the model's frequencies against the test's.
  - *Shapes*: a pair's two shapes.
  - *Auto-MAC*: the test's shapes against each other (spatial aliasing with too few sensors).
  - *COMAC*: the shapes' agreement at each sensor.
- **Updating** (*Updating* tab): the springs, masses or dampers you tick are changed by Gauss–Newton steps
  on their logarithms until the model's paired frequencies, and optionally its shapes and damping ratios,
  match the test's. The tab follows each parameter, as a fraction of the structure's true value, step by
  step, with the residual and J's singular values (a zero one is a combination of parameters that the data
  can't settle). Regularization λ holds the model near where it started. *Apply to the model* takes the
  result.
- **Sensitivity** (*Sensitivity* tab): ∂ln f/∂ln p of every model mode to every parameter, in closed form. A
  spring's is half its share of the mode's strain energy, and a mass's is minus half its share of the kinetic
  energy.
- **Things to try**:
  - a spring 30 % too stiff;
  - a mass 20 % too heavy;
  - every spring 10 % too soft (the frequencies move, the shapes don't);
  - dampers twice too strong;
  - only two sensors;
  - no error at all, which leaves only the test's own scatter;
  - four updates: the stiff spring found; masses and springs together (not unique); a strong
    regularization (the error kept); the dampers.

![Model updating page: the model's k3 is 30 % too stiff, and the hammer test finds three of the four modes. The MAC matrix pairs T1–T3 with M1–M3 at 1.00, 1.00 and 0.93; the model's frequencies are 2.15, 4.09 and 0.31 % high; the Frequencies tab plots them against the test's, and their errors](images/model_updating.png)

With the model's third spring 30 % too stiff, every frequency comes out high, mode 2's most and mode 3's
least, since that spring hardly stretches in mode 3. The MACs stay at 0.99 and up: the shapes don't
show the error, the pattern of frequency errors does. The third test mode's MAC of 0.93 is the test's own:
without any error in the model it is 0.92.

![Model updating page, the Updating tab: the springs updated against the hammer test's three frequencies and shapes. k3 falls from 1.30 of the structure's to 1.02 in a few steps while k1, k2 and k4 stay within 3.5 % of 1; the residual drops from 0.048 to 0.016 and stays there](images/model_updating_springs.png)

Updated against the hammer test's three frequencies and shapes, the springs find the error: k3 falls from
1.30 to 1.02 of the structure's in a few steps. What remains, a few percent on each spring, is the test's
error passed into the model. Update the masses as well and the fit gets better while the answer gets worse:
every factor comes out 2 to 4 % high, because a model that is uniformly stiffer and heavier has exactly the
same modes.

## Operational modal analysis

A bridge or a running machine can't be hammered: it is shaken by traffic, wind or its own
working, forces nobody measures. The **Operational modal analysis** page drives the chain with
random forces at every mass (or at one), records every mass's response only, and finds the modes
from those responses.

- **The record**: independent Gaussian forces, white or low-passed, through the same exact
  update as the rest of the app, after the start-up transient has died away; then the anti-alias
  filter, sampling, and sensor noise sized to each channel's RMS. The record length, sample rate
  and block length are set from the chain's modes (two thousand periods of the slowest).
- **Frequency domain decomposition (FDD)**: the responses' cross-spectral matrix by Welch's
  method, and its singular values at each line. The first peaks at every mode, its singular
  vector there the shape. Peaks are picked automatically; click to add or drop one.
- **Enhanced FDD**: the lines round each peak whose singular vector still matches make the mode's
  bell, and its inverse transform, the mode's autocorrelation, gives the damped frequency from
  its zero crossings and the damping from its decay (*EFDD* tab).
- **Stochastic subspace identification (SSI-cov)**: a state-space model fitted to the responses'
  correlations at every model order, the stable poles picked automatically from a stabilization
  diagram (or by clicking). It fits every mode at once, so close, heavily damped modes come out
  far better than from EFDD's bells.
- **A machine running**: an optional sine force on m1, a sharp peak with almost no damping that
  looks like a lightly damped mode. Peaks whose response, projected on their shape and filtered
  round them, has a kurtosis near a sine's 1.5 (a mode's is 3) and no damping are crossed out as
  harmonics.
- **Against the exact modes**: f<sub>n</sub>, ζ and MAC, as on the virtual modal test, with the
  shapes unscaled (no force, no modal mass). The *Methods* tab sets FDD + EFDD, SSI-cov and a
  hammer test (the virtual modal test's way, on m1) side by side.
- **Things to try**: a short record, short blocks (leakage: too much damping), forces at a node
  of a mode (it is missed), colored forces, noisy sensors, SSI on the close damped modes, and a
  machine running between two modes or right by one.

![Operational modal analysis of the default chain: the first singular value of the responses' cross-spectral matrix peaks at all four modes, each with its shaded EFDD bell; mode 1 found at 1.106 Hz and 1.9 % damping against the exact 1.105 Hz and 1.7 %](images/oma.png)

The default chain's two lower modes come out within a fraction of a percent in frequency and a
tenth in damping. Modes 3 and 4 are close and heavily damped (7.7 and 9.4 %):
their bells overlap and cut each other short, and EFDD's damping for them is poor. SSI-cov
gets them within about 15 %; the hammer test, knowing the force, does better on the modes it
finds.

![Operational modal analysis with a machine running 2 % above mode 2: its sine is a sharp peak, crossed out as a harmonic by its kurtosis of 1.5; SSI-cov's stabilization diagram has mode 2's column beside the sine's, and finds all four modes](images/oma_ssi.png)

With a machine running just above mode 2, FDD's peak there is the sine's, and mode 2 is lost
under it; SSI-cov fits mode 2 beside the sine, which the kurtosis test crosses out.

## Test planning

Before a test: where should the sensors go, and what does the structure do while it runs? For the chain's
target modes, sensors are placed by **effective independence** (from every mass, drop one at a time the one
with the smallest share of the Fisher information det(ΦᵀΦ)), by EfI weighted by the driving-point residue,
evenly, or by hand. The *Placement* tab shows EfI's eliminations step by step; *Noise & aliasing* sets the
placement beside the methods': the information, each mode's noise against a sensor on every mass, and the
auto-MAC at the sensors, whose off-diagonal shows spatial aliasing (three sensors bunched at the ground make
modes 1 and 2 look alike, MAC 0.976, and mode 1's noise 240 times larger). Below, the **operational
deflection shape** at a running frequency under a force on one mass, beside the mode most like it: the mode
itself at a lightly damped peak, a mix between peaks, and different when the force moves. The *ODS* tab
splits it into each mode's share, and the readout warns when the reference sensor sits where the ODS hardly
moves.

![Test planning page: three sensors on the eight-mass chain placed by effective independence at masses 2, 5 and 8, on the first three modes; the ODS at 1.842 Hz under a force on mass 4, beside mode 1 (MAC 0.650); the ODS tab shows every mass's response and each mode's share of the ODS](images/test_planning.png)

## Variability & localization

Scatter in what is built. The chain with every mass, spring and damper scattered (lognormal) by Monte
Carlo: the frequencies' histograms against the first-order estimate from each mode's energies, and the
band the receptance falls in. Then a bladed disk, a ring of identical blades weakly coupled: tuned, its
modes are waves round the ring; mistuned by about the coupling, they localize on a few blades, and an
engine-order force drives the worst blade harder than any tuned one, up to Whitehead's bound.

![Variability & localization page, a mistuned bladed disk: twelve blades coupled by 2 % springs, driven at engine order 3; this 1 % pattern's worst blade peaks 1.06 times the tuned ring, and over 12 patterns per level the worst reaches 1.42 at 2 % mistuning, under Whitehead's bound of 2.23](images/variability.png)

---

← [Rotating machines](rotating-machines.md) · [Contents](../README.md#contents) · [Environments](environments.md) →

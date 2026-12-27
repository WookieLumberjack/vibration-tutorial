← [Rotating machines](rotating-machines.md) · [Contents](../README.md#contents) · [Environments](environments.md) →

# Testing

Measuring a structure's modes, with and without the force, correcting a model with them, planning the test, and the scatter between structures built alike.

The pages in the order the app's tabs take them.

- [Virtual modal test](#virtual-modal-test): measuring the FRF from force and response signals, and fitting modes
- [Operational modal analysis](#operational-modal-analysis): the modes from the responses alone, the forces unknown
- [Rotor measurements](#rotor-measurements): a rotor run up and coasted down, measured by probes at its bearings: its criticals and damping fitted
- [Model updating](#model-updating): comparing a model with a test, and correcting it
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
- **The notes**: sampling and aliasing, the DFT and leakage, windows, averaging, H1 against H2, coherence, the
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

![Stabilization diagram of a hammer test with 20 % noise on the force: all four modes stand in columns of stable poles and are picked automatically, among the scattered spurious ones](images/modal_extraction.png)

![Modes tab of the chain with one 20 N·s/m damper at the base: every shape found with a MAC of 1; mode 3's entries spread off their best-fit line, MPC 0.2 and MPD 28.8°](images/modal_test_complex.png)

## Operational modal analysis

A bridge or a running machine can't be hammered: it is shaken by traffic, wind or its own
working, forces nobody measures. The **Operational modal analysis** page runs the chain live
under random forces at every mass (or at one), records its accelerometers only, and finds the
modes from those signals as the record comes in. It builds on the Virtual modal test's chain,
accelerometers and anti-alias filters.

- **The chain, live**: the forces are drawn on the picked mass's free-body diagram, never
  recorded; m, k and c change as it runs (on the chain's handles or in the boxes), and the record
  starts again. The record waits for the chain to settle from rest, then runs an hour by default
  (34 blocks of 4096 samples at the chain's 20 Hz); 100× runs it in 36 s.
- **The Spectrum tab, built live**: each half-overlapping Welch block joins the responses'
  cross-spectral matrix as it comes in, and its singular values sharpen block by block. s₁ peaks
  at every mode; each peak's EFDD bell is shaded, and a machine's sine is crossed out. Click near
  a peak to add or drop it. The block and the sensors' noise reprocess the record without
  recording again.
- **The Modes tab**: each exact mode against EFDD's (from s₁'s bells: the frequency from the
  autocorrelation's zero crossings, the damping from its decay) and SSI-cov's (a state-space model
  fitted to the responses' correlations, run once the record is in, or on *Fit now*), side by
  side, and one peak's bell and autocorrelation.
- **The Stabilization tab**: SSI's poles at every model order over s₁; click a pole to use it or
  drop it.
- **A machine running**: a sine force on m1, a sharp peak with almost no damping that looks like
  a lightly damped mode. A peak whose filtered response has a kurtosis near a sine's 1.5 (a mode's
  is 3) and no damping is crossed out as a harmonic.
- **Things to try**: a short record, short blocks (leakage: too much damping), forces at a node
  of a mode (it is missed), colored forces, noisy sensors, SSI on the close damped modes, and a
  machine running between two modes or right by one.

![Operational modal analysis of the default chain, the hour's record in: the first singular value of the responses' cross-spectral matrix peaks at all four modes, each with its shaded EFDD bell](images/oma.png)

On the opening record the two lower modes come out within a fraction of a percent in frequency
and a tenth in damping. Modes 3 and 4 are close and heavily damped (7.7 and 9.4 %): their bells
overlap and cut each other short, and EFDD's damping for mode 4 comes out less than half. SSI-cov
gets it within a few percent.

![Operational modal analysis with a machine running 2 % above mode 2: its sine is crossed out as a harmonic by its kurtosis, mode 2 hides under it from EFDD, and SSI-cov finds it beside the sine](images/oma_ssi.png)

## Rotor measurements

A machine's rotor isn't hammered: it is run up through its critical speeds and coasted down, its unbalance
driving it, and read by proximity probes at its bearings and velocity transducers on its pedestals. The
**Rotor measurements** page runs the Rotor builder's rotor that way, live, and fits its criticals and their
damping from the 1X vectors, the force never measured. It builds on the Rotor builder's rotor and
Operational modal analysis's unknown force.

- **A single mode first**: the page opens on one mode on its own, its natural frequency and damping yours, driven
  by its unbalance (growing with the speed squared) or by a constant force turning with the shaft. It runs to
  twice its critical and back on the same plots and fits, to learn what a ramp does to one resonance before a
  real rotor's tangle of modes. *Measure* switches to the Rotor builder's rotor.
- **The rotor, the builder's**: whatever the Rotor builder holds, if it can be run up here (a bearing, a
  forward critical below the top speed, stable all the way); if not, the page says why and loads one that can.
  Each Thing to try loads its rotor into the builder.
- **The run, live**: slow roll, then one Start runs it up and coasts it down at their own rates, each leg kept
  apart. The 3D whirl beside the shown bearing end on: its two probes, the orbit they read, and the shaft as a
  turning disk with the keyphasor notch, the heavy spot and the bow that no sensor reads, and the 1X high spot
  (with the heavy spot below the critical, opposite it above) on its rim. Below, the bearing's raw signals, noise and
  keyphasor pulses.
- **How it's measured**: the top speed (it starts at the Rotor builder's *Sweep to* and follows it; set here, it
  leaves the builder as it is); the probes at 45° either side of the top, up and sideways, or at any angles; their
  distance from the bearing; the noise; a one-revolution DFT or a band filter whose settling time is set beside the Tracker, with its bandwidth; a
  bowed shaft and runout, errors that slow-roll compensation takes off.
- **The sensors**, above the tabs: a checkbox each, grouped by bearing and pedestal, each in its curves' color;
  every tab plots and fits the checked ones, and the end view shows the bearing last checked (or a probe clicked
  there). The tracker, the legs, compensation and integration sit with them.
- **Bode & polar**: each checked sensor's 1X amplitude and phase lag against the speed, both legs beside the
  steady curve, and their polar plot: rings of amplitude, the lag clockwise round the rim from each sensor's zero
  where it's mounted, an arrow for the rotation. A pedestal's velocity can be integrated to compare with the probes.
- **Fit**: half-power, phase slope or circle fit on each checked sensor alone, each drawing what it read
  (half-power's peak, peak/√2 line and half-power speeds on the amplitude; phase slope's lag, steepest climb and
  slope; the circle fit's points, circle, center and Ω_n on a polar plot), LSRF beside LSCF (the same model in
  powers of iΩ, its own diagram), LSCF and the swept fit on them together (LSCF then each alone as a reference), each leg against the exact
  critical, over a band dragged on the whole run's plot; LSCF's stabilization diagram, every mode it used listed
  with its column (how many orders it held its frequency over, and its damping), the leg's reading the one with
  the most poles stable in damping too; its poles picked by a click, or from the pole table under it (a row a
  column of poles, a cell an order: a pole exactly, or the column by its middle pole), *Clear picks* giving the
  choice back; *Keep this fit* lists a fit at the top of the table, muted, its setup in its tooltip, through new runs until cleared,
  to compare. The swept fit models the run instead:
  each mode an oscillator driven at the leg's ramp and read by its tracker, its speed and damping searched from
  where LSCF or half-power put them, both legs fitted together; driven by an unbalance, a bow or both, the
  reader's choice. It draws the run it models and, dotted, the same modes held steady at its speed and ζ. As it
  searches, the run bar says what it's doing (where it started, the legs it's fitting, the misfit falling, a mode
  tried, added or dropped) and the plot draws its model so far; the table lists every mode it found, each leg's
  and both legs', against every exact critical in the band.
- **MAC**: all at the checked sensors, like with like: the measured vectors' MAC with each exact whirl mode the
  run passes against the speed, each found shape's (by leg, its speed marked on the chart), and the modes' AutoMAC,
  how far those sensors tell the modes apart; *Keep this MAC* keeps one a probe layout, dotted, to set another
  layout's beside it.
- **Things to try**: a slow run, a fast one (late and early peaks), a narrow tracking filter, 45° probes on a
  split critical, probes along its two whirls, a pedestal that moves too, a bowed shaft and runout.

![Rotor measurements with probes at 45° on the opening rotor's split critical, run up and coasted down at 200 rpm/s: one probe's 1X amplitude and lag against its steady curve, and its polar plot](images/rotor_measurements.png)

A probe at 45° reads both halves of the split critical, at 2584 rpm sideways and 2878 rpm up. Half-power on it
finds one peak between them, its damping nearly three times the upper half's; the MAC tab shows the measured
shape changing from one mode to the other.

![Rotor measurements fitting a fast run (2000 rpm/s up, 1000 down) by half-power on one probe: the run-up reads the critical 11 % high, the coast-down about 6 % low, the damping four to six times too high](images/rotor_measurements_fit.png)

## Model updating

The **Model updating** page drives two chains side by side: the structure, the Simulation page's chain as
tested, and a model of it with errors in it. In practice the errors are unknown; here they are set, so you can
check what the correlation says against what is actually wrong. It opens with the model's k3 30 % too stiff.

- **The two chains** are driven by the same sine on m1, at the frequency of the test mode you pick: the
  structure at its resonance, a quarter period behind the force, the model ahead or behind it as its mode is
  above or below the drive. Change the model's m, k and c as it runs, on its handles or in the boxes, and the
  readout says how its response compares. The structure is never changed here.
- **The test**: the virtual modal test (a hammer on m1, H1, LSCF's stable poles and LSFD's shapes), whose
  modes carry its noise and curve-fit errors and may miss the most damped. Or, quickly, the exact modes with
  noise. *Sensors* choose the masses the shapes are read at; *Measure again* measures with other noise.
- **Correlation**: the MAC of every test shape with every model shape, the pairs it makes (best MAC first, 0.5
  or more), each pair's frequencies, damping ratios and frequency error.
- **Sensors**: the test's shapes against each other (the auto-MAC, spatial aliasing with too few sensors),
  and the shapes' agreement at each sensor (the COMAC).
- **Updating**: each press of *Update* takes one Gauss–Newton step on the logarithms of the springs, masses
  or dampers you tick, toward the test's paired frequencies (and, if ticked, its shapes and damping ratios),
  and applies it to the model as it runs. The tab follows each parameter, as a fraction of the structure's
  true value, press by press, with the residual, J's singular values (a zero one is a combination of
  parameters the data can't settle), and every mode's sensitivity to every parameter. Regularization λ holds
  the model near where the updating started.
- **Things to try**: a mass 20 % too heavy; every spring 10 % too soft (the frequencies move, the shapes don't);
  dampers twice too strong; two sensors; no error at all, which leaves the test's own scatter; and three
  updates: the stiff spring found, masses and springs together (not unique), a strong regularization.

![Model updating page: the model's k3 is 30 % too stiff. The structure swings a quarter period behind the force at mode 1, the model less behind and smaller; the MAC pairs every test mode with its model mode at 0.985 and up, while the model's frequencies are up to 6.2 % high](images/model_updating.png)

With the model's third spring 30 % too stiff, every frequency comes out high, mode 4's most and mode 3's
least, since that spring hardly stretches in mode 3. Driven at the structure's first mode, the model swings
ahead of it and smaller, its own mode above the drive. The MACs stay at 0.99 and up: the shapes don't show the
error, the pattern of frequency errors does.

![Model updating page, the Updating tab: the springs updated against the hammer test's three frequencies and shapes. k3 falls from 1.30 of the structure's to 1.03 in four presses while k1, k2 and k4 stay within 4 % of 1; the model, ahead of the structure before, is now a little behind it](images/model_updating_springs.png)

Updated against the hammer test's three frequencies and shapes, the springs find the error: k3 falls from
1.30 to 1.02 of the structure's in a few presses, and the model closes in on the structure, from well ahead
of it to a little behind. What
remains, a few percent on each spring, is the test's error passed into the model. Update the masses as well
and the fit gets better while the answer gets worse: every factor comes out 2 to 4 % high, because a model
that is uniformly stiffer and heavier has exactly the same modes.

## Test planning

Before a test: where should the sensors go, and what does the structure do while it runs? The chain runs live
under a sine force on one mass, and its **operational deflection shape** is built from the response as it runs,
period by period, beside the mode most like it: the mode itself at a lightly damped peak, a mix between peaks,
and different when the force moves. Change a mass, spring or damper on its handles as it runs and the ODS builds
again. For the chain's target modes, sensors are placed by **effective independence** (from every mass, drop one
at a time the one with the smallest share of the Fisher information det(ΦᵀΦ)), by EfI weighted by the
driving-point residue, evenly, or by hand, a click on a mass's sensor spot. The *Placement* tab shows the target
modes with the sensors on them, EfI's eliminations step by step, and the placement beside the methods': the
information, each mode's noise against a sensor on every mass, and the auto-MAC at the sensors, whose
off-diagonal shows spatial aliasing (three sensors bunched at the ground make modes 1 and 2 look alike, MAC
0.976, and mode 1's noise 240 times larger). The *ODS* tab shows every mass's response over frequency with the
live ODS climbing onto it, and each mode's share; the readout warns when the reference sensor sits where the ODS
hardly moves.

![Test planning page: the eight-mass chain driven at 1.842 Hz by a force on mass 4, three sensors placed by effective independence at masses 2, 5 and 8; the ODS has settled, beside mode 1 (MAC 0.650); the ODS tab shows every mass's response over frequency, the live ODS's dots on it at the drive, and each mode's share](images/test_planning.png)

## Variability & localization

Scatter in what is built. A bladed disk runs live: a ring of twelve identical blades, each on a spring to the
disk, weakly coupled to its neighbors, under an engine-order force, a wave of force traveling round the ring,
dwelling at one frequency or sweeping through the band. Drag a blade's spring to change its stiffness, or the
coupling spring's handle, as it runs, or roll a pattern of mistuning: each blade is shaded by its share of the
largest response, and bars set each blade's response against the tuned ring's. Mistuned by about the coupling,
the modes localize on a few blades (*Ring modes* tab), and the worst blade answers harder than any tuned one, up
to Whitehead's bound (*Forced* tab). The *Scatter* tab scatters the chain itself: every mass, spring and damper
drawn lognormal by Monte Carlo, the frequencies' histograms against the first-order estimate from each mode's
energies, and the band the receptance falls in.

![Variability & localization page: the twelve-blade ring with a 2 % coupling, blade 1 made 5 % softer, driven at engine order 3's tuned resonance; settled, the soft blade answers 0.5 times the tuned ring's amplitude and its neighbor, blade 2, 1.45 times; the Forced tab shows each blade's response over the band and the amplification against mistuning, this ring's level with the worst of 12 random patterns, all under Whitehead's bound of 2.23](images/variability.png)

---

← [Rotating machines](rotating-machines.md) · [Contents](../README.md#contents) · [Environments](environments.md) →

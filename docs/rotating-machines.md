← [Signals and random](signals-and-random.md) · [Contents](../README.md#contents) · [Testing](testing.md) →

# Rotating machines

Spinning bodies: tops, drive trains, rotors on their bearings, and diagnosing a running machine.

The pages in the order the app's tabs take them.

- [Gyroscope](#gyroscope): a spinning top, pushed and spun as it runs: steady precession, nutation and the sleeping top
- [Torsional vibration](#torsional-vibration): a drive train run up and twisted: its criticals, built by hand
- [Jeffcott rotor](#jeffcott-rotor): a disk on a spinning shaft: its critical speeds, run up through and balanced
- [Rotor stability](#rotor-stability): a rotor whose whirl grows by itself: internal damping, seals, oil whip, a two-pole shaft and rub
- [Rotor stability and bearings (old)](#rotor-stability-and-bearings-old): the old rotor page, kept until its stability and bearing topics are rebuilt: oil whip, rub, seals
- [Rotor builder](#rotor-builder): build a rotor from shafts, disks, bearings and seals: its whirl modes, criticals and stability
- [Machinery diagnostics](#machinery-diagnostics): order tracking under a run-up, gear-mesh sidebands, bearing defects by the envelope, and the cepstrum

## Gyroscope

Why a spinning top doesn't fall. The top runs live, its tip in a cup, and you handle it as it runs: drag the
end of its axis to push it (it nods), hold the ring on its rim to spin it up or down, and change its mass,
size or gravity in the boxes, its angular momentum kept, each change marked on its tilt. Beside it, the top
cut free: its weight and the cup's push, and gravity's moment, which turns L round instead of tipping it. Its
tabs build the ideas from the run: the *Path* the end of its axis traces from above (a circle, waves, cusps or
loops), the *Precession* a point per steady run (let it run 3 s and its rate lands against its spin, the
theory's two steady rates on request), and the *Potential* the well its tilt nods in, with the turning
points it has now. Lagrange's top keeps the spin and the angular momentum about the vertical: steady
precession at either root of I₁ cos θ φ'² − I₃ω₃φ' + mgl = 0, nutation between the turning points, and
upright it sleeps above I₃ω₃ = 2√(I₁mgl). A square plate in place of the disk moves exactly as a disk of
radius s/√3 does. The simulation steps the whole rigid body (a quaternion and L, gravity's moment and the
free top each exact), your hand's couples added to gravity's, each jump booked in the energy.

Out of the cup, a round tip slides on a table with Coulomb friction. Only Jellett's constant
λ = L·(a e₃ + R ẑ) survives it, so the energy sinks onto the least energy that λ allows at each tilt:
on a slippery table a disk on a round tip rises toward sleeping, and a tippe top turns over onto its
top if 1 − α < I₁/I₃ < 1 + α, ending with its own spin reversed at the rate λ gives. An asymmetric body
(the tennis-racket flip) runs on the 3D rigid body page.

![Gyroscope page, a tippe top on a table: a 20 g ball weighted 4.5 mm below its center, spun at 1200 rpm, turned past 150° in 2 s, its energy sinking onto the least that Jellett's constant allows](images/gyroscope_table.png)

![Gyroscope page, let go at rest: a 0.5 kg disk 40 mm in radius, 30 mm up its stem, spun at 1500 rpm and let go at 30° nods between 30° and 31.48° while it precesses, its axis tracing cusps, the forces on it drawn beside it](images/gyroscope.png)

## Torsional vibration

The **Torsional vibration** page runs a drive train live: a line of disks (a motor, couplings, gears, a fan, an
engine's cranks, a generator) on shafts, turning whole while each disk twists against the next. Gear meshes keep
both gears' inertias and join them by the teeth's stiffness along the line of action, so the far shaft turns at
z<sub>in</sub>/z<sub>out</sub> times the near one's speed. It builds on Pendulums' disk on a twisting shaft and the
chain of masses, turned on its side.

- **The body**: the train side on, drawn turning with it so what shows is the twist (each disk's mark rises or
  falls with it, magnified), each shaft drawn heavier the more torque it carries, a dial with the motor's turn,
  and the picked disk cut free beside it, end on, the torques on it as arcs adding up to J θ̈. Drag a disk up or
  down to twist it and let go: the train rings at its modes.
- **The motor**: a drive set to a speed (an induction motor on a variable-frequency supply, ramping at 200 rpm a
  second and holding the speed set), an induction motor switched straight on to the line, or a synchronous motor
  started on its cage and pulled into step by its field. Its torque falls as it speeds up, so an induction motor
  damps the train it drives. The load on the last disk rises as its speed squared.
- **Handled as it runs**: each disk's inertia and damping, each shaft's stiffness and damping, a mesh's stiffness
  and transmission error, and the excitation's orders change as it runs, each disk's angular momentum kept and
  each jump in energy booked; a disk added or removed, another train or motor starts it again. The strip chart
  shows the picked shaft's torque, a tooth-pass's kilohertz shaded in its band.
- **Criticals**: the interference diagram built from the run: each order's swing in the picked shaft, measured
  where it ran (order tracking against the motor's angle), drawn at that speed and the order's frequency, larger
  the bigger it is. Run up, coast down or dwell to add points. *Show the theory* adds the modes, the orders' lines
  and where they cross, and the steady response the points lie on, the motor and the load counted as dampers.
- **Modes**: each mode's shape referred to the motor's shaft, the gears made rigid beside it (the lower modes
  stay, the mesh's own goes), and Holzer's walk by hand: what's left over past the last disk at a frequency you
  pick, zero at a mode.
- **Things to try**: a disk twisted by hand, a run-up through the fan's critical, a coupling softened as it runs,
  a direct-on-line start, damping at a critical, the gears' own mode, a synchronous start and a diesel's firing
  orders.

![Torsional vibration page, the motor and fan run up to 1800 rpm: on the interference diagram the misalignment's 2× points trace a line through the origin, growing where it crosses the coupling's 52.3 Hz mode at 1569 rpm; below, the coupling's measured swing peaks there at about 61 N·m on the steady response's curve](images/torsional_runup.png)

Run up to 1800 rpm, the motor and fan's misalignment twists the coupling twice a turn, and the Criticals tab
traces it as it goes: the swing peaks where 2× meets the coupling's 52.3 Hz mode at 1569 rpm, a little after it
running up, on the steady response's curve.

![Torsional vibration page, the geared compressor at 1344 rpm: the bull gear's 120-tooth tooth-pass meets the mesh's own 2688 Hz mode; the strip chart's band shows the mesh's torque swinging ±7.1 kN·m about the 2.0 kN·m it carries; the Modes tab shows the three modes at 38.9, 83.1 and 2688 Hz, the first two unchanged with the gears rigid](images/torsional_compressor.png)

The geared compressor's couplings make two modes, at 38.9 and 83.1 Hz, and the teeth a third, the two gears
bouncing on the mesh at 2688 Hz. Made rigid, the n² reflection keeps the first two to within 0.1 % but loses that
one, and it is the one the tooth-pass meets at 1344 rpm: there the mesh swings ±7.1 kN·m about the 2.0 kN·m it
carries.

## Jeffcott rotor

The **Jeffcott rotor** page runs a disk on a flexible shaft live, between two bearings or overhung past one, each
bearing on springs and dampers: why a spinning shaft has critical speeds, what unbalance does through them, and how
to balance it. It builds on the Single oscillator's unbalance and the Gyroscope's moment.

- **The body**: the shaft whirling in 3D, magnified, with the orbits of the bearings, the disk and midspan, and
  the disk cut free beside it, end on: the unbalance's pull through the heavy spot, the shaft's spring pulling it
  back toward the bearings' axis, any damping and your push, adding up to m a. Through the critical the shaft's
  pull swings round from behind the heavy spot to opposite it. Press the disk and drag to push it, and let go: it
  rings. Press a bearing or the shaft to pick it.
- **Handled as it runs**: the speed it ramps to at 200 rpm a second; the disk's mass, position and unbalance, the
  shaft's diameter and span, and each bearing's stiffness both ways and damping, the disk's momentum kept; another
  rotor starts it again. *Tap the disk* hits it a little off center, so its tilting modes ring too.
- **Response**: the Bode plot built from the run, the 1X at a station and probe a revolution a point, or the polar
  plot; *Show the theory* adds the steady response and the critical speeds.
- **Campbell**: built by tapping: a second after a tap at a steady speed, what the disk rang at lands there,
  forward and backward; *Show the theory* adds the whirl modes' branches and where 1X meets them.
- **Balancing**: by hand, in one plane (the disk's) or two (near the bearings): read it as found, stick a trial
  weight on and read again, and put on the correction the readings call for.
- **Things to try**: a run-up through the critical, the disk centering itself far above it, an off-center disk
  tapped at speed, an overhung disk, supports stiffer one way, a shaft with its own mass, and balancing in one
  plane and in two, the heavy spot hidden.

![Jeffcott rotor page, the classic rotor run up at 200 rpm a second, now at 1800 rpm: the Bode plot built from the run a revolution a point peaks at about 0.22 mm just past the 1584 rpm critical (dotted), on the steady response (dashed), its phase falling through 90° there to nearly 180° behind; the disk, cut free, shows the shaft's pull opposite the unbalance's](images/jeffcott_live.png)

Run up through the critical, the Response tab builds the Bode plot as it goes: the whirl peaks a little past
1584 rpm, late at 200 rpm a second, and above it the high spot swings round to nearly opposite the heavy spot.

## Rotor stability

The **Rotor stability** page runs the Jeffcott rotor page's disk where its free whirl grows by itself: the shaft's
internal damping, a seal's cross-coupling and swirl, oil whirl and whip, a two-pole shaft and rub. It builds on the
Jeffcott rotor page's live rotor.

- **The body**: the Jeffcott page's rotor whirling in 3D, and the disk cut free beside it, end on: besides the
  unbalance's pull, the shaft's spring, the damping and your push, the cross-coupled push, at right angles to the
  disk's displacement and along its forward whirl, and a ring's push where the rotor has one. Press the disk and
  drag to push it; press a bearing or the shaft to pick it.
- **Handled as it runs**: the speed; the disk's mass and unbalance, the shaft's diameter and internal damping, the
  supports' stiffness, damping and swirl, the seal's damping, swirl and fixed cross-coupling, and the ring's
  clearance and friction. Past its onset the whirl grows until the run trips at 10 mm, as a machine's protection
  would stop it; Start then runs it again from rest.
- **Stability**: built by tapping: held at a speed, a tap's ring lands how damped the disk's least damped whirl
  is, ζ, negative where it grew; *Show the theory* adds every lightly damped mode's ζ against the speed and the
  onset.
- **Waterfall**: the disk's full spectrum each half second of the run, forward and backward, stacked up in time,
  with 1X and ½X.
- **Things to try**: internal damping's onset, a fixed cross-coupling, a seal's swirl and a swirl brake, oil whirl
  turning into whip, a two-pole shaft's unstable band, a partial rub's ½X and a full rub's backward whirl.

![Rotor stability page, the classic rotor with the shaft's internal damping, tapped at 1000, 2000 and 3000 rpm: the Stability tab's three points fall on the least damped forward whirl's ζ, through zero at the 2526 rpm onset (dotted); at 3000 rpm the whirl grows on the strip, and the disk's cross-coupled push shows on its free-body diagram](images/stability_live.png)

Tapped at three held speeds, the Stability tab lands ζ falling with the speed, on the theory's curve; past the
2526 rpm onset the third tap's whirl grows instead of dying away.

## Bearings

The **Bearings** page runs the Jeffcott rotor in its bearings and watches one journal in its bearing: a plain
journal bearing's oil film, or an active magnetic bearing's four electromagnets. It builds on the Rotor stability
page's rotor, whose oil whip it opens up.

- **The body**: journal A in its bearing, end on, the clearance magnified: the film's pressure drawn round it, or
  the magnets' coil currents; beside it the journal cut free, the bearing's push, the shaft's, its weight, a
  shaker's and your own. Press the journal and drag to push it.
- **Handled as it runs**: the speed; the rotor's mass (the bearings' load) and unbalance; an oil film's length,
  diameter, clearance and viscosity; a magnet's proportional, integral and derivative gains, bias current and
  amplifier bandwidth. Past the whip's onset the whirl grows until the run trips; a magnetic bearing's journal
  that reaches its backup bearing lands, and the run stops.
- **Fluid film**: the journal's locus built by hand, a point per held speed, against the short bearing's locus,
  and the film's eight stiffness and damping coefficients where the journal is now.
- **Magnetic**: the bearing's dynamic stiffness built by shaking journal A, a spring and a damper per frequency,
  against the controller's.
- **Things to try**: the journal off center, up the locus, a heavier rotor, a push below and past the onset, a
  magnetic bearing holding the journal centered, too little gain, and a slow amplifier.

![Bearings page, the journal held at 1000 rpm in its oil film: the film's pressure round it, the journal 48% of its clearance off center at 55° from the load line, its locus point landed on the short bearing's curve](images/bearings_live.png)

Held at 1000 rpm, the journal settles 48% of its clearance off center, 55° round from the load line; the Fluid
film tab's point lands on the short bearing's locus.

## Rotor stability and bearings (old)

The old rotor page, kept until Bearings rebuilds its topics (#478 Phase 5; Rotor stability, before it, has
taken its problems): oil whip and whirl, internal damping, cross-coupling and seals, rub, the asymmetric and cracked
shafts, the Newkirk effect and magnetic bearings. It is described here as it was.

The page spins a disk on a flexible shaft, between two bearings
or overhung past one, each bearing on springs and dampers to ground, horizontally and vertically (or in an oil film,
or floating in an active magnetic bearing). The disk has a mass,
polar and diametral moments of inertia, and a mass unbalance; the disk can also be skewed on
the shaft, the shaft bent (bowed), made stiffer about one axis than the other (asymmetric), and cracked. With the Jeffcott model's massless shaft the model has 8 DOFs: in each
plane, both journals, the disk, and the shaft's slope at the disk. Give the shaft its mass and
it becomes a beam finite element model, reduced to those 8 DOFs plus a few of the shaft's own
modes. It is stepped in state space with the same exact first-order-hold update as the chain, as
the speed ramps to a target.

- **Presets**: the classic Jeffcott rotor, an off-center disk, anisotropic supports, an
  overhung rotor, a long shaft whose own mass matters, a two-pole rotor with an asymmetric shaft,
  a cracked shaft, oil swirl at λ = ½, and plain journal bearings, both going into oil whip, an
  upright rotor in oil whirl, an overhung rotor on magnetic bearings that its controller's lag
  makes unstable, and three rotors rubbing a stator ring: a partial rub with ½X, a full rub that
  flips into backward whirl, and a light rub that bows the shaft (the Newkirk effect). Each loads a rotor with a speed range to suit it and a note on what to look for.
- **Shaft mass**: tick it (and set the density) and the shaft gets its mass, its sections'
  rotary inertia and their gyroscopic moment. It is then 2 to 60 Euler–Bernoulli beam elements
  with consistent or lumped mass, reduced Craig–Bampton style to the stations and the shaft's
  modes with the stations held, up to 1 kHz. The Campbell diagram draws the massless model's
  branches dashed beside the real ones.
- **3D view**: the whirling shaft, the disk with its heavy spot, and the supports, drawn
  in perspective on an ordinary 2D plot, with no OpenGL. Drag to turn it.
- **Orbits** at bearing A, the disk, midspan and bearing B, seen from the B end, with
  once-per-revolution (keyphasor) marks. A line on the disk's orbit points at the heavy spot,
  so the phase lag can be read off it: 0° below the critical speed, 90° at it, 180° above.
- **Speed**: a target and a ramp rate, for run-ups and coast-downs through the criticals.
  Tapping the disk rings every mode, forward and backward; it can also tap again and again as
  it runs, like an impact test at speed.
- **Run-up and coast-down**: one button ramps to a starting speed, lets the start-up transient
  die away, then runs up to a second speed and back at the ramp rate. Once per revolution a
  keyphasor-triggered DFT takes the 1X vector (a tracking filter), along with the largest
  displacement over the revolution. Each leg becomes its own trace; earlier sweeps can be held
  to compare ramp rates, and a table gives each one's peak and the speed it came at against
  the steady state.
- **Bode and polar plots**: the steady-state 1X (or 2X) amplitude and phase against speed at
  either bearing, the disk or midspan, read by an x or a y probe or as the orbit's major axis,
  with the tracked sweeps over it and a marker at the current speed. On the polar plot the
  steady-state vector traces a near-circle through each critical speed. Phase counts as a lead,
  counter-clockwise, the way the shaft turns, as every angle on the page does (a lag is negative);
  each polar plot draws a key (the keyphasor mark at 0°, the rotation, positive phase, the probes),
  and the notes' *Which way phase is counted* converts to the lag most field instruments show.
- **Bent shaft and skewed disk**: two more sources that turn with the shaft. The bow, a set
  bend δ<sub>b</sub> at the disk at an angle from the keyphasor mark, drives the rotor with a force
  kδ<sub>b</sub> that does not grow with speed: the probes read it at slow roll, the polar curve
  starts from it, and well above the critical the disk settles on the bearings' axis. Against
  the unbalance it adds or cancels, depending on its angle. The skew τ is a couple unbalance,
  a moment (I<sub>d</sub> − I<sub>p</sub>)τΩ² on the disk's tilt.
- **Gravity**: lay the rotor horizontal and it sags (378 µm at the disk with the defaults)
  and whirls about the sagged position, its orbits below the bearings' center. *Static sag*
  switches the drawing between a DC-coupled probe's view and an AC-coupled one. The tracking,
  the spectrum and the phase always use the vibration about the sag, which is exactly the
  response without gravity: gravity alone makes no whirl, even on anisotropic supports (unless
  the shaft is asymmetric or cracked). Cross-coupled bearings and internal damping push the sag sideways.
- **Asymmetric shaft**: a shaft stiffer about one axis, EI(1 + Δ), than across it, EI(1 − Δ),
  as a two-pole generator's slots make it, its stiff axis at an angle from the keyphasor mark.
  Its stiffness turns with it, so it has two critical speeds and between them an unstable band
  where the whirl grows locked to 1X; laid horizontal, its weight drives a 2X whirl that peaks
  near half the critical speed (the gravity critical); and its 1X response depends on where the
  heavy spot sits from the stiff axis. The modes are exact Floquet modes (from axes turning with
  the shaft, or Hill's method on anisotropic supports), the steady states come by harmonic
  balance, and the time step splits off the turning stiffness as a mid-step kick.
- **Cracked shaft**: a transverse crack, its depth (up to half the shaft), its place along the
  shaft and its mouth's angle from the mark. Open, it is a hinge whose compliance comes from
  fracture mechanics (much larger to bending that opens it), condensed exactly onto the stations.
  Breathing, the shaft's weight opens and shuts it once a turn (weight dominance, as in Mayes and
  Davies' model), so its stiffness has 1X, 2X and 3X in it: the weight drives 2X and 3X whirls
  near a half and a third of the critical speed, and adds its own 1X to the unbalance's. The same
  machinery takes it, Hill's method and harmonic balance over every harmonic; the Bode and polar
  plots track 3X too.
- **Balancing, in one plane or two**: the field procedure by influence coefficients. Read the
  slow roll, the 1X vector as found, then with a trial weight, and the page works out the
  correction weight (grams at a radius and an angle from the keyphasor mark), puts it on and
  checks it. Each reading is a measurement on the running simulation: ramp, settle, average
  ten revolutions. *Mystery unbalance* hides the heavy spot to find. A polar plot draws the
  readings with the weights where they sit on the disk (trial, correction, heavy spot), so read
  below the critical the correction lands opposite the reading. The response before and after
  against speed (amplitude and phase) shows what one weight can and cannot do: subtract the slow roll and a
  bowed rotor is balanced at every speed, leaving only its runout; balance the raw reading and
  it is out of balance away from the balancing speed; a skewed disk's couple needs two planes.
  - **Two planes**: two probes, a trial run in each plane in turn, the 2 × 2 influence matrix
    with its condition number, and the two weights from its inverse. The planes are the disk's
    two faces (a set distance apart), which cancel its unbalance and couple at every speed, or
    anywhere on the shaft, which cancel the readings only at the balancing speed unless the
    planes are close to the unbalance. *Mystery unbalance* then hides a skew too.
- **Campbell diagram**: the damped natural frequencies against speed, colored by whirl
  direction, with the 1X line and the critical speeds, and the onset of instability with the
  growing modes crossed. Drag the speed line to set the target. The speed range is adjustable
  (up to 60,000 rpm, and the speed controls and plots follow it), and 2X and ½X lines can be
  drawn too.
- **Overhung disk**: put the disk past a bearing (a/L above 1 or below 0) and it tilts as much as
  it moves, so the gyroscopic moment acts on the first mode in full and its forward and
  backward criticals separate strongly.
- **Stability**: cross-coupled bearing stiffness k<sub>xy</sub> = −k<sub>yx</sub>, constant or
  growing with speed as λcΩ (a fluid-film bearing's oil swirling at λ times the shaft's speed), or a
  journal bearing's film itself,
  and the shaft's internal (rotating) damping. The stability map draws each mode's damping ratio or
  log decrement against speed and marks the onset speed, where a forward mode's damping
  crosses zero (and, for an asymmetric shaft, where its unstable band ends). The asymmetry chart
  maps the instability against the shaft's asymmetry and the speed, an Ince–Strutt chart with one
  tongue between the two axes' critical speeds. Below it, the full spectrum of an orbit (the FFT of x + iy) separates forward
  from backward whirl, so past the onset the subsynchronous whirl shows as a growing line below
  +1X. The simulation pauses once the whirl reaches 2% of the span.
- **Waterfall and cascade**: full spectra of a station's orbit taken block by block as the rotor
  runs, stacked against the speed of the latest run-up or coast-down (a cascade) or against time
  (a waterfall), on a log or linear scale. The 1X line and the free whirl frequencies at each
  line's speed are marked under it. Tapped all through a run-up, the peaks trace the Campbell
  diagram's branches. The block length trades frequency resolution against the smear of 1X while
  the speed ramps.
- **Fluid-film bearing**: a plain journal bearing by short-bearing (Ocvirk) theory, from its
  diameter, length, clearance, oil viscosity and load: the Sommerfeld number, the journal's
  eccentricity and attitude angle, its locus in the clearance circle as the speed rises, and the
  eight linearized stiffness and damping coefficients against the speed or (dimensionless, as on a
  design chart) S(L<sub>b</sub>/D<sub>b</sub>)², the modified Sommerfeld number, on which a short bearing depends alone,
  read at the rotor's speed now. Their skew part is exactly the
  λ = ½ swirl of the bearing table, and Lund's formula gives the speed at which a rigid rotor on the
  bearing goes into oil whirl. Choose *Oil-film journal bearings* under the bearing supports and the rotor runs in it at both ends,
  each under its share of the weight: their stiffness and damping change with the speed, the journals
  rest on the locus and rise along it (with *Static sag*), and oil whip comes from the bearing's own
  cross-coupling. Tick *Nonlinear film* beside it and the time response takes the films' whole force,
  in closed form, stepped by Newton's method beside the exact update: the journals stay inside their
  clearance through the critical, oil whirl settles to a limit cycle at half the speed, and oil whip
  grows on, the films holding the journals but not the shaft. Linearized, the page pauses when a
  journal reaches its clearance.
- **Magnetic bearing**: an active magnetic bearing, a pair of electromagnets on each axis under PID
  control. From the air gap, bias current, pole area and turns come the magnets' negative stiffness,
  the current gain and the load capacity; from the gains, the derivative's filter and the amplifier's
  bandwidth, the bearing's equivalent stiffness and damping against frequency, shaded where the
  damping is negative (the controller's lag), with the rotor's modes at the speed now drawn across
  them. Choose *Magnetic bearings* under the bearing supports and the rotor floats in it at both ends:
  the controllers' states join the rotor's (the exact update still steps them), the integral holds
  the journals at the center under gravity, and a mode that moves out of the damped band, such as a
  forward tilting mode rising with the speed, grows. The page pauses when a journal lands on its
  backup bearing.
- **Rub**: a stator ring round the disk (a seal or a casing), with its clearance, its offset from the
  bearings' line, its mount's stiffness and damping, and the friction of the disk's rim on it. Once the
  whirl reaches it, the ring pushes the disk back and drags its rim against the slip, stepped by
  Newton's method beside the exact update. Brushing it on one side gives harmonics and, above twice
  the critical, ½X and ⅓X; held against it all round, enough friction flips the whirl backward, at the
  disk's frequency on the ring, until the rim rolls round it (dry whirl). The tab gives the gap at
  rest and the disk's frequency on the ring, and plots the ring's push; the ring is drawn round the
  disk in the 3D view and on its orbit. The ring is in the time response only. Give it a thermal gain
  and the rub's heat bows the shaft toward where it rubs, with a thermal lag (the Newkirk effect): a
  polar plot follows the disk's 1X vector and the bow, which spiral out below the critical speed and
  heal above it.
- **Equations & matrices**: M, C, G, K and the circulatory matrix H with the current numbers,
  the shaft's beam stiffness (condensed, or with mass reduced to the stations and the shaft's modes), the state matrix A(Ω), and the modes at the current
  speed. G is skew-symmetric: it sits beside C but does no work.
- **Theory**: whirl in complex coordinates, the classic case (the Jeffcott equation solved),
  heavy and high spot, the gyroscopic effect, the overhung
  rotor, forward and backward whirl, 2X and ½X excitations, anisotropic supports, run-ups through a critical speed (why a fast ramp
  peaks lower and later, beating, and the dimensionless ramp rate Ω'/ω<sub>c</sub>²), the bent
  shaft (slow-roll runout, why it is subtracted before balancing), the couple unbalance,
  gravity's static sag, the asymmetric shaft (its unstable band, the gravity critical and the
  unbalance angle), the breathing crack (its compliance, 2X and 3X, and its 1X),
  single- and two-plane balancing by influence coefficients (where the planes go, and why planes
  close together need large weights: the influence matrix's condition number),
  stability (why a skew stiffness feeds a forward whirl, the onset ω<sub>n</sub>(1 +
  c<sub>e</sub>/c<sub>i</sub>) of internal-damping whirl, oil whirl and whip at λΩ = ω), the
  fluid-film bearing (the film's sideways push, the locus, the coefficients and the threshold), active
  magnetic bearings (the negative stiffness, the PID's frequency-dependent stiffness and damping, and
  phase-lag instability), rotor–stator rub (partial rub and its sub-harmonics, the full rub's friction
  as a cross-coupling, dry whirl, and the Newkirk effect's spiral), waterfall and
  cascade plots (a measured Campbell diagram; block length against ramp rate), the shaft's own mass
  (beam elements, consistent against lumped mass, the reduction), and why the solution uses state
  space. Three figures, drawn in the current theme, show the heavy and high spots, a schematic
  Campbell diagram and a journal's attitude angle.

The default is the classic case: the disk at midspan on identical, isotropic supports, so its
translation and tilt are uncoupled, and the first critical speed is the textbook
√(k<sub>eq</sub>/m), 1580 rpm (1584 rpm with the journals' mass). Moving the disk off
center or making the bearings differ couples the tilt in, so the gyroscopic effect splits the
first mode. Different vertical and horizontal stiffness splits the critical speed in two,
with backward whirl between them.

![Jeffcott rotor at 1400 rpm, just below its 1584 rpm critical speed: the disk whirls 67 µm from center and its heavy spot leads the high spot by 20°](images/jeffcott_rotor.png)

A ramp through a critical speed gives the whirl no time to build up to its steady-state peak.
The faster the ramp, the lower the peak, and the further past the critical speed it comes: after
it on a run-up, before it on a coast-down. Whether a ramp counts as slow depends on
Ω'/ω<sub>c</sub>² against ζ². Once past the critical, the free vibration left over at the natural
frequency beats with the 1X response.

![Polar plot of the disk's 1X response with a 10 µm shaft bow set against the 20 g·mm unbalance (at 180°): the steady-state curve starts from the bow, -10 µm at slow roll, shrinks to 1.3 µm at 1116 rpm, where the two cancel, then loops through the 1596 rpm critical (110 µm), with a 500 rpm/s run-up and coast-down over it](images/jeffcott_bow.png)

A bent shaft drives the rotor with a force that does not grow with speed. Turning slowly, the
probes read the bow itself, so the polar curve starts from the bow, not from the origin. Here
the bow points opposite the heavy spot: its response falls as the unbalance's grows, and they
cancel at one speed. That is why the slow-roll vector is subtracted before balancing.

![Balancing tab: a rotor with a 20 µm shaft bow at 90° and the 20 g·mm unbalance, balanced at 1200 rpm with a probe at the disk and the slow roll subtracted. The trial weight gives the influence coefficient 1.33 µm per g·mm, the correction is 1.41 g at 20 mm and 225°, and afterwards the disk reads its 20 µm runout at every speed, where as found it peaked at 293 µm at the critical](images/jeffcott_balancing.png)

Balancing a bowed rotor shows why the slow roll is subtracted first. Relative to its bent shape,
a bowed shaft sees an unbalance m·δ<sub>b</sub>, so one weight removes every force the bow makes,
at every speed. What remains is the runout itself, which no weight removes and which makes no
force.

![Two-plane balancing of a disk at a/L = 0.3 skewed by 0.5°, with the 20 g·mm unbalance, in planes on the disk's faces 40 mm apart, probes at both bearings, balanced at 1200 rpm. The influence matrix's condition number is 27.6, the corrections are 7.27 g at 180° and 6.27 g at 0°, and afterwards both probes read flat at every speed, where as found bearing A peaked at 37 µm at the critical](images/jeffcott_two_plane.png)

A skewed disk is a couple unbalance, which one weight can't cancel. Two weights on the disk's
faces make a force and a couple, the same form as the unbalance and the skew, so they cancel both
at every speed. Planes on the shaft would cancel the readings only at the balancing speed, and
planes close together need large weights, which errors in the readings swing.

![Jeffcott rotor's stability map and full spectrum with internal damping 20 N·s/m: the forward mode's damping crosses zero at 3910 rpm, and at 5000 rpm a tap grows into a forward whirl at 26.9 Hz, 0.32× the speed](images/jeffcott_stability.png)

Damping inside the shaft (c<sub>i</sub>) or cross-coupled stiffness in the bearings
(k<sub>xy</sub>) pushes a forward whirl along its orbit. Past the onset speed the whirl grows by
itself at the rotor's natural frequency, not at the speed, and no balancing removes it. With
c<sub>i</sub> = 20 N·s/m the default rotor is stable up to 3910 rpm; with no damping in the
supports the onset falls to the first critical speed itself.

![Overhung rotor preset at 1250 rpm, just below its forward critical: a 3 kg disk 100 mm past bearing B tilts as it whirls. On the Campbell diagram the first mode fans out from 14.5 Hz at rest, meeting 1X backward at 664 rpm and forward at 1284 rpm, with the ½X line drawn](images/jeffcott_overhung.png)

An overhung disk tilts as much as it moves, so the gyroscopic moment acts on the first mode
itself: the forward whirl stiffens with speed and the backward one softens. The *Overhung rotor*
preset's first mode, 870 rpm at rest, becomes critical at 1284 rpm, 48% higher than without the
gyroscopic moment; only that forward crossing is driven by the unbalance. The *Oil swirl
λ = ½* preset turns the cross-coupling up with speed instead: the rotor goes
unstable at 3136 rpm, twice its first natural frequency, and above that whirls at that
frequency whatever the speed (oil whip). The *Journal bearings* preset gets the same from the
bearings themselves: plain journal bearings, far stiffer than the shaft, put the critical at
1845 rpm, close to the rigid-bearing 1854 rpm, and their film's cross-coupling drives oil whip from
3576 rpm, a little below twice that, at 30.5 Hz.

![Oil whirl preset at 3500 rpm, stepped with the oil films' whole force: the upright rotor's whirl has settled to a limit cycle at half the speed, 29.2 Hz on the full spectrum, the journals circling close to their 15 µm clearance and the disk whirling 160 µm about the center](images/jeffcott_oil_whirl.png)

Stood upright, the same rotor's bearings carry no load, so it whirls at any speed. With the films'
whole force, below twice its first natural frequency the whirl is oil whirl, at half the speed: the
film stiffens toward the wall and holds the journals circling close to it, a limit cycle. Past about
3700 rpm the whirl locks at the natural frequency instead, oil whip, and grows on.

![Magnetic bearings preset at 12,000 rpm, past its 8894 rpm onset: the Magnetic bearing tab plots the bearings' equivalent stiffness and damping against frequency, the damping positive only from 15.7 to 739 Hz (shaded outside), and the disk's forward tilting mode, risen to 778 Hz, sits in the shaded band and grows by e every 0.41 s, the journals held at the center by the integral](images/jeffcott_magnetic.png)

On magnetic bearings the stiffness and damping come from a controller, and they change with the
frequency. In the *Magnetic bearings* preset the amplifier's lag turns the damping negative above
739 Hz. The disk's forward tilting mode rises with the speed, and at 8894 rpm it crosses into that band
and goes unstable, exactly where the bearings' damping changes sign.

![Partial rub preset at 4400 rpm: the horizontal rotor sags 378 µm into a 385 µm seal ring and hits its bottom every other turn. The disk's orbit, drawn about the sag with the ring's bottom across it, closes every two revolutions (its keyphasor dots in two places), and the full spectrum's tallest lines are ½X, ±36.7 Hz](images/jeffcott_rub.png)

A rotor that reaches its seals rubs them. The *Partial rub* preset sags into the bottom of its seal
ring and, past about 4000 rpm, hits it every other turn: the orbit closes every two revolutions and
the spectrum shows ½X, the sub-harmonic that flags a rub. The *Full rub* preset's tighter ring holds
the disk all round, and its friction, pulling the rim backward, flips the whirl at 1545 rpm into
backward whirl at 227 Hz, the disk's frequency on the ring, rolling round it on an orbit of 7.3 mm.

![Newkirk effect preset at 1300 rpm, below the critical: a light rub on a seal set 10 µm low heats the shaft at its high spot and bows it that way. On the Rub tab's polar plot the disk's 1X vector and the thermal bow spiral out together, the 1X from 9.6 µm to 149 µm in 15 s, its lag growing by 26°](images/jeffcott_newkirk.png)

The rub's heat bows the shaft toward where it rubs. Below the critical speed that pushes the high
spot further into the rub, and the *Newkirk effect* preset's 1X vector spirals out, turning against
the spin; above the critical the bow pulls the high spot away, and the same rub heals.

![Bode plot of the disk's 1X response, run up and coasted down between 800 and 2400 rpm at 500 and 5000 rpm/s over the steady-state curve: the steady peak is 217 µm at 1590 rpm; the 500 rpm/s run-up reaches 95% of it at 1672 rpm, the 5000 rpm/s run-up 62% at 1957 rpm, and the coast-downs peak lower and below the critical speed](images/jeffcott_run_up.png)

![Cascade of the overhung rotor's disk orbit, run up from rest to 2500 rpm at 200 rpm/s with the disk tapped every 0.5 s: 49 full spectra on a log scale. The taps' peaks follow the first mode's backward whirl down from −14.5 to −5.6 Hz and its forward whirl up to 25.5 Hz, and the 1X ridge peaks at 209 µm at 1350 rpm, just past the forward critical](images/jeffcott_waterfall.png)

A cascade plot stacks the spectra taken through a run-up at their speeds. The unbalance makes a
ridge along 1X; a tap rings the free whirl frequencies, which move only as the gyroscopic effect
moves them. Tapped all the way up, the overhung rotor draws its own Campbell diagram: the
backward whirl falls and the forward one rises, and the 1X ridge grows where it crosses the
forward branch. On a full spectrum the backward branch lies on the other side of zero, so 1X
never meets it, which is why the backward crossing is not a critical speed.

![Long shaft preset at 6700 rpm, just past its second critical speed: a 2 kg disk on a 1 m steel shaft of 2.47 kg bends in its second mode. On the Campbell diagram the critical speeds are 1589 and 6582 rpm, and the dashed branches of the same rotor with a massless shaft put the first at 2146 rpm and have no second](images/jeffcott_shaft_mass.png)

Jeffcott's shaft has no mass, which is fine while it is light beside the disk: the default
rotor's steel shaft (0.31 kg under a 1 kg disk) only takes the critical speed from 1584 to 1458
rpm, about what adding 17/35 of its mass to the disk predicts. But a shaft also has bending modes of its own. In the
*Long shaft* preset it weighs more than the disk, and the massless model puts the first critical
35% too high (2146 rpm, not 1589) and misses the second, at 6582 rpm, altogether. With consistent
mass the second critical comes down from above as elements are added (7393, 6591 and 6582 rpm
with 2, 4 and 8); lumped mass has no such bound (8187, 6733 and 6620).

![Two-pole rotor preset (a horizontal shaft 15% stiffer about one axis and 15% softer across it) run up and coasted down between 500 and 1200 rpm at 200 rpm/s, with the Bode plot tracking the disk orbit's 2X: the steady-state 2X peak is 447 µm at 785 rpm, half the critical speeds of 1491 and 1665 rpm, and the sweeps reach 93% and 94% of it](images/jeffcott_asymmetric.png)

A two-pole generator's rotor is stiffer bending one way than the other, so its stiffness turns
with it. Laid horizontal, its own weight acts on a stiffness that changes twice per revolution
and drives a 2X whirl, largest where 2Ω meets the natural frequency: the *gravity critical*, at
half the critical speed. The *Two-pole rotor* preset's disk whirls 447 µm at 2X at 785 rpm,
more than its mean sag. Balancing does nothing to it.

![Stability tab's asymmetry chart for the same rotor at 785 rpm: the unstable tongue (shaded) between the critical speeds of round shafts as stiff as the soft and the stiff axis (dashed), its tip lifted to Δ = 0.12 by the damping; at Δ = 0.15 the rotor is unstable from 1527 to 1631 rpm. Below, the full spectrum of the disk orbit has its peak at +2X, on the free whirl frequency](images/jeffcott_asymmetry_chart.png)

Between its two critical speeds, one per axis, the asymmetric shaft is unstable: turning with the
shaft, the centrifugal force beats the soft axis's stiffness but not the stiff one's, and a whirl
grows locked to 1X. Undamped, the band runs exactly between the two critical speeds (a test
checks); damping narrows it, and below Δ = 0.123 on the default supports there is none. Above
it the rotor is stable again, unlike the instabilities from cross-coupling and internal damping.

![Cracked shaft preset (a crack 40% through the shaft at the disk, laid horizontal) run up and coasted down between 400 and 1000 rpm at 100 rpm/s, with the Bode plot tracking the disk orbit's 3X: the steady-state 3X peak is 18.6 µm at 522 rpm, a third of the critical speeds of 1562 and 1574 rpm; the run-up's peak comes at 547 rpm and the coast-down's at 499](images/jeffcott_cracked.png)

A crack in a horizontal shaft breathes: the weight opens it as its mouth turns down and shuts it
half a turn later. Its stiffness then changes once a turn, with 2X and 3X in it, so the weight
drives a 2X whirl near half the critical speed, as the asymmetric shaft's does, and a 3X near a
third of it, which the asymmetric shaft has none of. The *Cracked shaft* preset's disk whirls
37.6 µm at 2X at 783 rpm and 18.6 µm at 3X at 522 rpm, and its 1X at the critical is 164 µm
against 54 µm uncracked. Held open, the crack is an asymmetric shaft: no 3X, and twice the 2X.

## Rotor builder

Build a rotor the way the Frame builder builds a frame, from parts: a shaft of sections (each a solid or
hollow tube of steel, aluminum or titanium, cut into beam elements), disks from a library (by material and
size) or by their mass and inertias, bearings (springs and dampers, cross-coupled or not and stiffer one way
than the other; a plain journal bearing's oil film; or an active magnetic bearing under PID control) and
seals (a direct stiffness and damping, and the cross-coupling λΩc of their swirling fluid). Click the side
view to cut a section or put a part on the shaft, drag a part along it, and edit the picked one on the
left. Every node has x, y and their slopes; each shaft element is a rotating Timoshenko beam (or
Euler–Bernoulli's, with the sections' rotary inertia), and every change assembles M, C(Ω), G and K(Ω) again:
the *Assembly* tab shows them at the speed with the picked part's share tinted, the *Element* tab its own
(an oil film's eight coefficients under its share of the rotor's weight, a magnet's negative stiffness). The
modes at the speed come from the state space, the magnets' controllers included: each one's frequency,
damping ratio and log decrement, and whether it whirls forward or backward, drawn in 3D on the *Whirl* tab
with every node's orbit. The trials compare it with Euler's pinned and free beams and with the Jeffcott
rotor page's model, split a disk's modes by its spin, and part them on anisotropic bearings.

![Rotor builder page: a stepped compressor rotor, its middle section bored out, with two aluminum impellers between the bearings and a coupling hub overhung, at 6000 rpm; its second pair splits to 199.3 Hz backward and 207.4 Hz forward, and the Whirl tab draws the forward one in 3D with every node's orbit](images/rotor_builder.png)

Then sweep the speed. The *Campbell* tab plots every branch against it, forward and backward, and marks the
critical speeds where one meets 1X, each with its amplification factor 1/2ζ (those under 2.5 hollow:
critically damped) and the running speed's separation margin. Give the disks an unbalance (a library disk
has 10 µm of its mass) and the *Unbalance* tab plots any node's steady orbit and its lag behind the heavy spot
through the criticals, exactly in the full model: the overhung fan's peaks at 1003 µm at its forward critical
and barely shows its backward ones. The rotor can whirl in that response instead of a mode. The *Stability*
tab plots each branch's log decrement against API 684's 0.1, and finds where the rotor first grows by itself:
an oil film's whip at 5466 rpm, a seal's swirl at 6845, the shaft's internal damping at 1.44 ×
its critical. The sweeps work in a Ritz basis of the rotor's lowest modes, a millisecond a speed.

![Rotor builder page: the overhung titanium fan's Campbell diagram to 12,000 rpm, its branches fanning out forward and backward with the speed; the 1X line meets them at 4091 rpm (backward), 5480 rpm (forward, amplification factor 116) and 9507 rpm (backward), and the fan runs at 3000 rpm, 36.4 % below the nearest](images/rotor_builder_campbell.png)

## Machinery diagnostics

A gearbox's casing acceleration, synthesized: the shaft's 1X and 2X, the pinion's mesh, a gear fault
(an eccentric pinion or a cracked tooth) and a rolling bearing's defect (outer race, inner race or ball)
ringing a casing resonance. A run-up's spectrum against frequency and against order (resampled at
equal angles), each order tracked against its steady state; the sidebands round the mesh; envelope
analysis, which finds the bearing's strikes the plain spectrum hides; and the cepstrum, which gathers
a family of sidebands into one peak.

![Machinery diagnostics page: an outer race defect in a noisy machine; the plain spectrum reads 0.049 m/s² at BPFO = 107.4 Hz, on a floor of 0.043, but the band round the 3 kHz resonance has a kurtosis of 5.65 and its envelope spectrum reads 0.45, 0.34 and 0.23 m/s² at BPFO and its harmonics](images/machinery_diagnostics.png)

---

← [Signals and random](signals-and-random.md) · [Contents](../README.md#contents) · [Testing](testing.md) →

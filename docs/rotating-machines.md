← [Signals and random](signals-and-random.md) · [Contents](../README.md#contents) · [Testing](testing.md) →

# Rotating machines

Spinning bodies: tops, drive trains, rotors on their bearings, and diagnosing a running machine.

The pages in the order the app's tabs take them.

- [Gyroscope](#gyroscope): a spinning top, pushed and spun as it runs: steady precession, nutation and the sleeping top
- [Torsional vibration](#torsional-vibration): a drive train run up and twisted: its criticals, built by hand
- [Jeffcott rotor](#jeffcott-rotor): a disk on a spinning shaft: its critical speeds, run up through and balanced
- [Rotor stability](#rotor-stability): a rotor whose whirl grows by itself: internal damping, seals, oil whip, a two-pole shaft and rub
- [Bearings](#bearings): a journal in its oil film or between its magnets: its locus, oil whip and a magnetic bearing's control
- [Rotor builder](#rotor-builder): build a rotor from shafts, disks, bearings and seals and run it up live: its whirl modes, criticals and stability
- [Machinery diagnostics](#machinery-diagnostics): one machine run live, its faults read from its signals: a run-up's orders, gear-mesh sidebands, bearing defects by the envelope, and a cracked, rubbing or hot shaft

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

![Gyroscope page, a tippe top on a table: a 20 g ball weighted 4.5 mm below its center, spun at 1200 rpm, turned to nearly 150° in 2 s, its energy sinking onto the least that Jellett's constant allows](images/gyroscope_table.png)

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

## Rotor builder

Build a rotor the way the Frame builder builds a frame, from parts, and run it. A shaft of sections (each a
solid or hollow tube of steel, aluminum or titanium, cut into beam elements), disks from a library or by their
mass and inertias, each with its unbalance, bearings (springs and dampers, cross-coupled or stiffer one way
than the other; a plain journal bearing's oil film; or an active magnetic bearing under PID control), each on
the ground or in a pedestal (a mass of its own on springs and dampers, sideways and up apart), and seals
(a direct stiffness and damping, and the cross-coupling λΩc of their swirling fluid). Click the side view to
cut a section or put a part on the shaft, drag a part along it, and edit the picked one on the left. Each
shaft element is a rotating Timoshenko beam (or Euler–Bernoulli's), and every change assembles M, C(Ω), G and
K(Ω) again.

The rotor runs live, stepped in a Ritz basis of its lowest modes and the run's own shape, heading for the
speed you set at the ramp's rate: start it and it runs up through its criticals. It opens on a steel shaft with
an unbalanced 300 mm disk at midspan, its bearings in pedestals softer sideways than up, heading for 6000 rpm:
Start runs it up through its first critical split in two, sideways and up, and past the pedestals' own resonance,
its dots climbing the steady curve on the Response tab. The side view bends as it
runs, magnified, its shaft shaded by its bending moment and each bearing's push an arrow; beside it the run
in 3D, every node's orbit trailed, and the picked part cut free (a disk's unbalance, the shaft's push and its
gyroscopic moment; a bearing's or a seal's spring and damper; a pedestal's bearing and support). Take the Hand and pull the shaft or tap it,
or click a row of the modes to set it whirling in one; change a value as it runs and the motion carries on,
while a part added, moved or removed stops it at rest.

![Rotor builder page: a stepped compressor rotor, its middle section bored out, with two aluminum impellers between the bearings and a coupling hub overhung, running at 6000 rpm with its unbalance; the side view shaded by the bending moment, the run in 3D beside the impeller's free body, and the Campbell tab's branches and damping](images/rotor_builder.png)

The *Campbell* tab plots every branch against the speed, forward and backward, marks the critical speeds
where one meets 1X with their amplification factors 1/2ζ, and under it each branch's damping, finding where
the rotor first grows by itself: an oil film's whip, a seal's swirl past 6845 rpm, the shaft's internal
damping at 1.44 × its critical. The *Response* tab plots a node's steady unbalance orbit and lag, and the run
builds its own on top, a dot a revolution: run up at 500 rpm/s, the overhung fan reaches 635 µm, not the
steady peak's 1003 µm, at its forward critical. The *Assembly* tab shows the global matrix at the speed with
the picked part's share tinted, and the part's own under it (an oil film's eight coefficients, a magnet's
negative stiffness).

![Rotor builder page: the overhung titanium fan run up from rest at 500 rpm/s, its 1X dots, one a revolution, climbing the steady unbalance response on the Response tab and falling short of its 1003 µm peak at the forward critical, 5480 rpm](images/rotor_builder_run_up.png)

## Machinery diagnostics

The **Machinery diagnostics** page runs one machine live and reads its faults from its signals: a shaft on two
bearings, the Jeffcott rotor's, driving a 27-tooth pinion in a gearbox, watched by an accelerometer on the casing
and two proximity probes at the disk. It builds on the Bearings page's live shaft.

- **The body**: the gearbox end on, the pinion meshing with its wheel, the accelerometer on top; beside them the
  pinion's ball bearing, magnified, its balls rolling round on their cage and a defect flashing as a ball strikes
  it; and the shaft side on, its whirl magnified, a crack's tick opening and shutting. Press the casing to knock
  it: it rings at its 3 kHz resonance, where the envelope's band belongs. The accelerometer is fed the shaft's
  own angle every step, so the gearbox turns with the shaft.
- **Handled as it runs**: the speed; the pinion's teeth; a gear fault (an eccentric pinion, a cracked tooth); the
  bearing's defect (outer race, inner race, ball); a shaft fault (a breathing crack, a rub that bows it, a
  journal its film heats on one side); the noise; a run-up to a speed over a time. Each change is marked and the
  spectra start from it. Past its onset a rub's or a hot journal's bow grows until the protection trips.
- **Run-up**: the run-up's spectrum against frequency and against order (resampled at equal angles), built as
  it runs up, and its 1X and 2X tracked against their steady curves.
- **Gear & bearing**: the casing's spectrum, the whole of it or round the mesh, or its cepstrum; the envelope's
  band dragged on it; and the envelope's spectrum, which finds the bearing's strikes the plain spectrum hides.
- **Shaft**: the probes' orbit, the 1X vector's polar trend (a rub's or a hot journal's spiral), and the 1X, 2X
  and 3X against the speed (a crack's 2X at half the critical).
- **Things to try**: a healthy gearbox, an eccentric pinion, a cracked tooth, outer and inner race defects, a
  run-up through a resonance, a cracked shaft run up, and the Newkirk then the Morton effect.

![Machinery diagnostics page: an outer race defect in a noisy machine at 1797 rpm, the spall flashing at the bottom of the magnified bearing as a ball strikes it; the plain spectrum loses its strikes in the noise, but the band round the 3 kHz resonance has a kurtosis of 5.6 and its envelope spectrum reads 0.46 m/s² at BPFO = 107.4 Hz, with lines at its harmonics](images/machinery_diagnostics.png)

---

← [Signals and random](signals-and-random.md) · [Contents](../README.md#contents) · [Testing](testing.md) →

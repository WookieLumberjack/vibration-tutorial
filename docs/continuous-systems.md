← [Building models](building-models.md) · [Contents](../README.md#contents) · [Signals and random](signals-and-random.md) →

# Continuous systems

Continuous structures (a string, a bar, a beam, a plate, a frame) cut into elements: which of their modes to trust.

The pages in the order the app's tabs take them.

- [Continuous systems](#continuous-systems): a string, a bar, a beam or a plate live beside the chain that copies it: dispersion, cut-off, thick beams and modal density
- [Frame builder](#frame-builder): build a frame or truss from beams, bars and springs: assembly, supports, modes

## Continuous systems

The **Continuous systems** page goes the other way from the chain: a string, a bar, a beam or a plate
is a continuum with infinitely many modes, and the chain is what you get by cutting it into N equal
elements. Both run live, the continuum above and the mesh that copies it below, and their waves say
which of the mesh's modes to trust.

- **The medium**: a string (tension, mass per length), a bar (axial waves, drawn as sections that
  crowd and spread), a beam (bending, Euler–Bernoulli or, checked *Thick*, Timoshenko's frequencies on
  its shapes), or a simply supported rectangular or clamped circular plate, drawn from above with its
  height in color and its nodal lines. Each end fixed or free (a beam's clamped, pinned or free), or the
  string's or bar's right end *Matched*: a dashpot that takes every wave away.
- **The mesh**: 1 to 200 elements, linear for the string and bar and Hermite cubics for the beam, its
  mass *lumped* (beads on a string, or the Simulation page's chain), *consistent* or *mixed*, or *two a
  cell*, light and heavy beads in turn, which open a gap no wave crosses. A *joint* to a heavier
  stretch, dragged along the body, reflects (Z₁ − Z₂)/(Z₁ + Z₂) of a wave and passes 2Z₁/(Z₁ + Z₂).
  A plate has no mesh here.
- **Handling it**: drag either body to pluck both at that point, or click to tap them (a hammer); the
  ring at the right end drags the length. Shake the left end (or push the plate) at a frequency, and
  every control changes as it runs, the motion carrying on from where it is.
- **Dispersion** (tab): shaking the end at f lands a point for each body once its swing has settled,
  its wavenumber read off the pattern; drag the frequency line to land another. Past the mesh's
  cut-off, κ = π/Δx, the wave doesn't travel and its point is hollow. *Show the theory* draws each
  body's curve (and a beam's consistent mesh's second branch, or the two-a-cell mesh's two).
- **Mesh error** (tab): each mode's frequency error with each mass scheme against its number, and
  the chosen mode's against the number of elements on log scales, with the slope.
- **Modes per hertz** (tab): the modes below f, against the asymptote: f·2L/c for a string or bar,
  ∝ √f for a beam, and constant for a plate.
- **Things to try**: a guitar string as beads, building the dispersion curve, past the cut-off, a
  ruler's overtones, a thick beam, a joint and a matched end, two masses a cell, and a plate's nodal
  lines.

![Continuous systems page, A string in beads: a guitar's low E string, 648 mm at 73 N, plucked near one end, above the same string as 12 beads with lumped masses, a moment after the pluck; the string's two kinks run apart as straight lines while the beads' shape is rounded and behind, since their short waves are slow](images/continuum_string.png)

A low E string as 12 beads, plucked from the same shape: the beads' harmonics are flat, more the higher
they go (the 6th, four beads a wavelength, is 10 % low), so their kink falls behind the string's and
smears.

![Continuous systems page, A thick beam: a steel beam 100 mm deep on a 1 m span, pinned at both ends and shaken at its left end at 5 kHz, above 20 Euler–Bernoulli elements; on the Dispersion tab, with the theory shown, the continuum's point (Timoshenko, κ = 17.0 rad/m) sits on its curve below the mesh's (κ = 14.5 rad/m), whose curve rises far above it toward the mesh's cut-off at 62.8 rad/m](images/continuum_beam.png)

A deep steel beam shaken at 5 kHz: by Timoshenko's theory (shear and the sections' turning) its wave is
17.0 rad/m, shorter than the Euler–Bernoulli mesh's 14.5. Both points land as the swing settles.

![Continuous systems page, A joint and a matched end: a string joined halfway to one of twice the impedance, its right end matched by a dashpot, above 120 lumped elements, a moment after a tap at x = 0.2 L; one front has passed the joint and is squeezed to half its speed, the joint marked by a ring on the mesh, and the beads trail ripples behind the fronts](images/continuum_waves.png)

A tap sends a front each way. At the joint, twice the impedance, a third comes back upside down
(R = −1/3) and two thirds go on, at half the speed; the matched end takes what reaches it without an
echo.

![Continuous systems page, A plate's nodal lines: a simply supported steel plate 600 × 400 mm and 3 mm thick, pushed at a point at 266 Hz, seen from above, its height in color: four lobes, alternate ones up and down, with the two nodal lines that cross it, as its (2, 2) mode at 266.3 Hz; the Modes per hertz tab counts its modes below f, a staircase along the line of 0.0256 modes per hertz](images/continuum_plate.png)

A plate pushed near its (2, 2) mode at 266.3 Hz: the steady pattern is that mode's. Its modes come
evenly, 0.0256 a hertz (one every 39.1 Hz), however high the frequency.

## Frame builder

Build a plane frame or truss on a grid: click to place nodes, click two nodes to join them with a beam (it
bends and stretches), a bar (it only stretches) or a spring or damper (or anchor one to the ground), add
point masses and torsion springs, and give nodes supports (pinned, rollers, clamped, guided). Each node has
u, v and θ. It builds on the Continuous systems page's mesh: the same beam elements, now joined at angles.

The frame runs live, stepped exactly. With the *Hand*, drag a node and let go to pluck it, or click one to
tap it; click a mode's row to set it swinging in that mode. Each member is shaded by its bending moment or its
axial force (tension and compression in two colors) as it moves, and arrows at the supports show their
reactions. Change a section, a material, a point mass, a spring or the damping while it runs and the motion
carries on; add or remove a node, a member or a support and it stops at rest.

Every change assembles the global M, C and K again: the *Assembly* tab shows the whole matrix, with the
picked element's share Tᵀk'T tinted and the DOFs a support holds or no element touches (a truss node's turn)
struck out, and under it the element's own k' or m', its T, and the global DOFs it lands on. Massless DOFs (a
lumped beam's turns) are condensed out exactly, mechanisms show as modes at 0 Hz, and each mode's strain energy
splits between stretching, bending and the springs. Consistent or lumped mass, and Euler–Bernoulli or
Timoshenko beams.

![Frame builder page: a portal frame of 50 × 50 mm steel, clamped at its bases, swaying in its first mode at 14.90 Hz, its members shaded by their bending moment; the Assembly tab shows K with the picked column beam's share tinted and the bases' DOFs struck out](images/frame_builder.png)

Then shake it: a harmonic force on any DOF (a moment on a turn), with Rayleigh damping (ζ at the first two
modes) and the dampers you've placed. The *Response* tab plots the receptance to any DOF, with the shaker's
frequency a line to drag across it, and that DOF's motion as it runs. The receptance is worked out two ways:
the **conventional** model (the undamped modes, each a single oscillator with ζ = φᵀCφ/2ω, ΦᵀCΦ's
off-diagonal terms dropped) and the **state space** (A = [0 I; −M⁻¹K −M⁻¹C], nothing dropped). With
proportional damping they agree; a damper makes them part. The *Formulations* tab sets each undamped mode
beside the state space's, its f, ζ and MPC, with the complex shape in the complex plane; click its row and the
frame swings in it, its nodes out of step. A tuned mass damper is the worst case: its peaks come out a third
too low conventionally.

![Frame builder page: a cantilever with a tuned mass damper at its tip; the Response tab shows the tip's receptance near 40 Hz, the conventional model's (dashed) off by up to 57.8 % of the state space's (solid) peak, and the tip shaken at 40 Hz from rest, its swing building up](images/frame_response.png)

---

← [Building models](building-models.md) · [Contents](../README.md#contents) · [Signals and random](signals-and-random.md) →

← [Nonlinear and flow](nonlinear-and-flow.md) · [Contents](../README.md#contents)

# Control

Controlling vibration with feedback.

The pages in the order the app's tabs take them.

- [Active control](#active-control): the chain live with a feedback loop on it: velocity or position, collocation, spillover, lag and the actuator's limit, against a tuned mass damper and a skyhook

## Active control

Self-excited vibration showed a force in phase with the velocity feeding the motion; here you make that force
and choose its sign. The Simulation page's chain runs live with a feedback loop on it: a sensor on one mass (the
diamond above it), a force actuator on another (the triangle under it, its push the arrow), feeding back the
velocity (an active damper) or the displacement (an active spring), through two lags, up to the actuator's
limit. Click a mass to tap it, a spot to move the sensor or the actuator; change the gain, a mass, spring or
damper as it runs, and the motion carries on. Each tap's ring is split into its poles, which land on the
*Damping* tab against the gain, beside each mode's exact damping: collocated feedback damps every mode until
too much gain pins the mass and the chain rings around it. The *Root locus* tab shows the poles at the gain set
and the gains you've visited (drag a pole along its path and the gain follows): non-collocated, a mode crosses
into the right half plane and grows until the actuator pushes its limit, a limit cycle; lag does the same at a
high mode. The *Response* tab builds the receptance (or, with the floor shaking, the transmissibility) by
dwelling or sweeping, against a tuned mass damper of the same mass ratio and, on a machine on its mount, a
skyhook damper against a passive one.

![Active control page: velocity feedback at the tip of the uniform chain; taps landed at 5, 20, 60 and 200 N·s/m on the Damping tab beside each mode's exact ζ (mode 1 at 71.9 % at 20 N·s/m, then overdamped), and the chain just tapped again, the actuator pushing against m4's motion](images/active_control.png)

---

← [Nonlinear and flow](nonlinear-and-flow.md) · [Contents](../README.md#contents)

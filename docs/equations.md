← [One oscillator](one-oscillator.md) · [Contents](../README.md#contents) · [Modes](modes.md) →

# Equations

Where the equations come from: free-body diagrams and Lagrange's equations, the coordinates they're written in,
then a rigid body in 3D.

The pages in the order the app's tabs take them.

- [Deriving the equations](#deriving-the-equations): free-body diagrams against Lagrange's equations: a disc rolling on a sliding block, and a double pendulum
- [Coordinates & bases](#coordinates--bases): two masses whose motion is a point in a plane: any basis, the coupling it brings, the modes that remove it, and Rayleigh's quotient from one arrow
- [State-space modes](#state-space-modes): the same two masses in x and ẋ together: a basis of the state that uncouples any dampers, its modes' spirals and complex shapes
- [3D rigid body](#3d-rigid-body): a body tumbling in space: its inertia tensor, principal axes, Euler's equations and the intermediate-axis flip

## Deriving the equations

A disc rolls without slipping on a block that slides on the floor: the block tied to the wall by a spring and
a damper, the disc's axle tied to a post on the block by another pair, Coulomb friction under the block. It
joins a rotation to a translation, and its equations are derived two ways with the page's own numbers written
in. Lagrange's equations (T, V and Rayleigh's D, the floor's friction as a generalized force) give a mass matrix
coupled through the disc's mass, J/r² added for its spin whatever its size; the free-body diagrams, the block
and the disc cut apart, need the contact force at the disc's foot as an unknown to eliminate, which Lagrange's
never see. It runs live and exactly, the floor's friction sticking and slipping: pluck the block or the disc,
change the masses, springs, dampers and the disc's size by their grips as it runs, and watch each body's forces
beside it, the contact force in both, equal and opposite. The Two ways tab plots that force from the run and the
grip it needs; measured from the walls instead, both matrices couple and the frequencies stay put.

The page's second system is a double pendulum. Its free-body diagrams need the rods' pulls, found and
eliminated; Lagrange's equations never see them. Its whole equations are nonlinear and run live beside the
linear ones from the same release, and a twin a millionth of a radian further over: let go from high up, the
twin drifts away exponentially (chaos).

![Deriving the equations page: the block pulled and let go, the disc trading the motion with it; each body's forces beside them, the contact force F<sub>t</sub> on both, and the Two ways tab plotting it from the run](images/deriving_equations.png)

![Deriving the equations page: the double pendulum let go from 120° and 150°, its linear ghost far off and its twin, let go a millionth of a radian further over, already radians away](images/deriving_pendulum.png)

## Coordinates & bases

Two masses between two walls, tied to each other by a coupling spring, running live. Their configuration is one
point in the (x₁, x₂) plane, which traces a Lissajous figure as they swing. Two arrows on the plane are a basis,
x = q₁v₁ + q₂v₂: drag them while it runs and the matrices on the *Matrices* tab, VᵀMV and VᵀKV, change, their off-diagonal
coupling marked (static, dynamic, both or none), while the frequencies never do. The coordinates' traces below are
described again in the new basis, the past too. Along the modes both matrices are diagonal and each coordinate is
one clean sine; with unequal masses the modes aren't at right angles, only orthogonal through M, until the plane
is drawn mass-weighted, in √(m/m̄)·x, where they are at 90° whatever the masses. The Coupling tab
splits the energy into the motion along each arrow and a cross term, and adds them up in bars: plucking one mass, it beats across and back. Take
one arrow away, a reduced basis, and the masses swing at Rayleigh's quotient: the One arrow tab is built by hand, each angle's
measured frequency landing at its angle, lowest along mode 1. Masses and springs change as it runs by their grips;
one arrow can be kept, turned and given back its partner, each change booked in the energy balance.

![Coordinates & bases page, 1 and 2 kg masses described along their modes: the modes 80.1° apart on the plane (69.6° and 169.5°), each coordinate one clean sine, and on the Matrices tab VᵀMV and VᵀKV diagonal](images/coordinates_bases.png)

## State-space modes

The same two masses, now with x and ẋ together: the state, four numbers, z = (x₁, x₂, ẋ₁, ẋ₂), with ż = Az. The
page shows the state two numbers at a time, on two planes, in the basis picked: each mass's x and ẋ, the modes of
M and K (the last page's), A's own modes, or the reader's own: a shape for each mode, dragged on the Matrices tab as
m₂'s phasor over m₁'s, whose red in T⁻¹AT clears only at A's own shape. The matrices panel steps from M, C and K to A and on to T⁻¹AT in that
basis, its off-diagonal 2×2 blocks, the coupling between the pairs, marked in red. With a 2 kg m₂ the damping isn't
proportional (the dampers' forces in one mode push on the other), so the modes of M and K stay coupled through the dampers: started in mode 2, mode 1's pair climbs from
zero (the *Sizes* tab, on a log axis). In A's own modes, the real and imaginary parts of each conjugate pair of
eigenvectors, T⁻¹AT is block diagonal whatever the dampers: each pair spirals in on its own plane as e^(σt), a straight
line on the Sizes tab. The same basis can be shown complex, as an eigensolver gives it: Y, each pair's y and ȳ, with Y⁻¹AY
diagonal, λ and λ̄. Their shapes are complex: the masses don't move in step, a mode alone traces an ellipse on the
(x₁, x₂) plane, and the *Shapes* tab draws each mass's part as a phasor. Heavy enough dampers make a mode overdamped,
its block two real decay rates. Masses, springs and dampers change as it runs by their grips, the basis switches as it
runs, and dragging a point on a coordinate plane sets that pair.

![State-space modes page, 1 and 2 kg masses started in mode 2 of M and K: in those coordinates mode 1's pair climbs from zero as the dampers couple it, and T⁻¹AT keeps one red term in each velocity row](images/state_space_modes.png)

## 3D rigid body

A body free to turn any way, with no gravity and no support: a box, a cylinder or a sphere, with a point
mass that can sit anywhere on it. It runs live, and it's handled as it turns: drag the rings on its faces to
change its size, the ring on its corner for its mass, or the point mass to move it, and its angular
momentum L is kept, so ω follows the new inertia (pull the point mass in and it spins up, as a skater does);
drag across the body, or press *Kick*, to give it a torque impulse held in space or in the body. Its inertia
tensor about the center of mass comes from the shape's own moved there by parallel axes plus the point mass's,
products of inertia and all, and the *Principal axes* tab finds the axes in which it's diagonal by hand: turn a
frame's arrows until the products vanish, and it clicks onto them. Spun about one of them, L is along ω;
about any other they point apart, L fixed in space and ω wandering round it. The notes derive L = Iω, the
transport theorem for vectors in turning axes and Euler's equations, and why a body spun about its middle
axis turns over and back (the tennis-racket effect: 1° off at 6 rad/s, the default box turns over in about
1.4 s). The *Components* tab plots ω, L, τ or the tensor in fixed, body or principal axes, with the equations
written out with numbers at any instant, and *Energy* closes the energy through every kick and change.

The *Orientation* tab writes how the body is turned four ways at once: the rotation matrix, Euler's z-x-z
angles (with their rates, which blow up near the gimbal lock at θ = 0), the quaternion with its axis and angle,
and the 4 × 4 homogeneous transform that carries the point mass to space. Its start pose is set there as
Euler angles: at θ = 0 changing φ or ψ turns the body the same way. Its last part steps the same torque-free
run as a rotation matrix, as Euler angles and as a quaternion at one coarse step and plots how far each drifts
from the true orientation: the quaternion least, the matrix more (and it stops being a rotation), the Euler
angles most, and from a start near the lock they fail. The view can trace ω's path in space or on the body
itself, where, torque-free, it runs round a closed loop (Poinsot's polhode).

![3D rigid body page: the box with a 300 g point mass off its axes, its principal axes (dashed) tipped from its own x, y, z; on the Principal axes tab the box's own frame sees products of inertia of 13.8 % of the moments, its worst axis 18.2° from the nearest principal axis; turned to within 4° the frame clicks on](images/rigid_body.png)

---

← [One oscillator](one-oscillator.md) · [Contents](../README.md#contents) · [Modes](modes.md) →

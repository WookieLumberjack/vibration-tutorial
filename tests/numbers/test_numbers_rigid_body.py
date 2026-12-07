"""The numbers `theory/rigid_body.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
from notes_quoting import quoted


def test_rigid_body_notes():
    """The 3D rigid body notes' numbers: the default box's moments, the flip's growth rate and time, and the
    wobble about the greatest axis; and the trials' (a 0.02 N·m push for 1 s)."""
    from vib_tutorial.core.rigid_body import Body, Tumbler
    from vib_tutorial.course import rigid_body_trials as page
    from vib_tutorial.view_models.live_rigid_body import start_rate

    box = Body()
    I1, I2, I3 = box.principal()[0]
    assert [round(v * 1e3, 3 if v < 0.01 else 2) for v in (I1, I2, I3)] == [
        quoted("rigid_body", "4.167"),
        quoted("rigid_body", "8.333"),
        quoted("rigid_body", "10.83"),
    ]
    lam = 6 * math.sqrt((I2 - I1) * (I3 - I2) / (I1 * I3))
    assert round(lam, 2) == quoted("rigid_body", "2.88")
    assert round(math.radians(1.0), 5) == quoted("rigid_body", "0.01745")
    assert round(1 / math.radians(1.0), 1) == quoted("rigid_body", "57.3")
    assert round(math.log(57.3) / 2.88, 1) == quoted("rigid_body", "1.4")
    assert round(6 * math.sqrt((I3 - I1) * (I3 - I2) / (I1 * I2)), 2) == quoted("rigid_body", "4.16")
    # The flip takes about that long: the middle axis first points the other way near 1.4 s plus a little.
    trial = page.TRIALS[0]
    tm = Tumbler(box, tuple(start_rate(box, trial.spin_axis, trial.rate, trial.nudge)))
    s = tm.advance(3.0)
    from vib_tutorial.core import rotation

    along = rotation.matrix(s.q)[:, 1, 1]
    assert 1.4 < s.t[np.argmax(along < 0)] < 2.2
    kick = next(t for t in page.TRIALS if t.name == "A kick from rest")
    assert (kick.kick_axis, kick.kick_size, kick.kicked) == (2, 0.02, True)


def test_rigid_body_euler_rates_trial():
    """The trial's z passes 1.7° from Z, where φ̇ reaches about 67 rad/s, 33 times its 2 rad/s."""
    from vib_tutorial.core import rotation
    from vib_tutorial.core.rigid_body import Tumbler
    from vib_tutorial.course import rigid_body_trials as page
    from vib_tutorial.view_models.live_rigid_body import start_rate
    from vib_tutorial.view_models.rigid_body import body_of, pose

    t = next(t for t in page.TRIALS if t.name == "Euler's rates blow up at the lock")
    body = body_of(t)
    q = rotation.quaternion(rotation.from_euler(*np.radians(pose(t))))
    s = Tumbler(body, tuple(start_rate(body, t.spin_axis, t.rate, t.nudge)), q=list(q)).advance(1.0)
    least, fastest = 180.0, 0.0
    for qq, L in zip(s.q, s.momentum):
        B = rotation.matrix(qq)
        _, theta, psi, _ = rotation.to_euler(B)
        w = np.linalg.solve(body.inertia(), B.T @ L)
        least = min(least, math.degrees(theta))
        fastest = max(fastest, abs(rotation.euler_rates(theta, psi, w)[0]))
    assert round(least, 1) == quoted("rigid_body", "1.7") and round(fastest) == 67 and round(fastest / t.rate) == 33


def test_rigid_body_worked_example():
    """The worked example: the start's ω, L, |L|, energy and their angles (the readout's), and the off-center mass's
    G, I_xx, I_xy (the Inertia tab's) and principal moments and axis."""
    from vib_tutorial.core.rigid_body import Body
    from vib_tutorial.view_models.live_rigid_body import start_rate

    box = Body()
    sides = (quoted("rigid_body", "0.3"), quoted("rigid_body", "0.2"), quoted("rigid_body", "0.1"))
    assert (box.mass, box.a, box.b, box.c) == (1.0, *sides)
    w = start_rate(box, 1, 6.0, 1.0)
    L = box.inertia() @ w
    assert [round(v, 4) for v in w] == [0.0, 5.9991, quoted("rigid_body", "0.1047")]
    assert round(w[1], 3) == quoted("rigid_body", "5.999")
    assert (round(L[1], 5), round(L[2], 6), round(float(np.linalg.norm(L)), 5)) == (
        quoted("rigid_body", "0.04999"),
        quoted("rigid_body", "0.001134"),
        quoted("rigid_body", "0.05001"),
    )
    assert round(0.5 * float(w @ L), 4) == quoted("rigid_body", "0.1500")
    Ix, Iy = quoted("rigid_body", "8.333"), quoted("rigid_body", "10.83")
    tilt = math.degrees(math.atan(Iy / Ix * math.tan(math.radians(1.0))))
    assert round(tilt, 2) == quoted("rigid_body", "1.30")
    apart = math.degrees(math.acos(float(w @ L) / float(np.linalg.norm(w) * np.linalg.norm(L))))
    assert round(apart, 2) == quoted("rigid_body", "0.30")
    mp, x, y = quoted("rigid_body", "0.3"), quoted("rigid_body", "0.1"), quoted("rigid_body", "0.08")
    off = Body(point=mp, offset=(x, y, 0.0))
    assert 1 + mp == quoted("rigid_body", "1.3")
    G = off.centre()
    gx, gy = quoted("rigid_body", "0.02308"), quoted("rigid_body", "0.01846")
    assert [round(v * 1000, 1) for v in G[:2]] == [
        quoted("rigid_body", "23.1"),
        quoted("rigid_body", "18.5"),
    ]
    assert round(mp / 1.3 * y, 5) == gy
    assert round(mp / 1.3 * x, 5) == gx
    I = off.inertia()
    Ixx = round(I[0, 0] * 1e3, 3)
    assert (
        round((quoted("rigid_body", "4.167") * 1e-3 + gy**2 + mp * (y - gy) ** 2) * 1e3, 3)
        == Ixx
        == quoted("rigid_body", "5.644")
    )
    Ixy = round(-I[0, 1] * 1e3, 3)
    assert round((gx * gy + mp * (x - gx) * (y - gy)) * 1e3, 3) == Ixy == quoted("rigid_body", "1.846")
    assert round(mp / 1.3 * x * y, 6) == round(Ixy * 1e-3, 6)
    moments, P = off.principal()
    assert [round(v * 1e3, 3 if v < 0.01 else 2) for v in moments] == [
        quoted("rigid_body", "5.036"),
        quoted("rigid_body", "11.25"),
        quoted("rigid_body", "14.62"),
    ]
    assert round(math.degrees(math.atan2(P[1, 0], P[0, 0])), 1) == quoted("rigid_body", "18.2")


def test_rigid_body_drift_numbers():
    """The notes' and the trial's drift numbers: the last trial at 1/20 of a turn for 10 s, and the rates trial's
    start, which passes the lock."""
    from vib_tutorial.core import rotation
    from vib_tutorial.core.rigid_body import compare
    from vib_tutorial.course import rigid_body_trials as page
    from vib_tutorial.view_models.live_rigid_body import start_rate
    from vib_tutorial.view_models.rigid_body import body_of, pose

    names = [t.name for t in page.TRIALS]
    ends = {}
    for name in ("Step it three ways", "Euler's rates blow up at the lock"):
        t = page.TRIALS[names.index(name)]
        w = start_rate(body_of(t), t.spin_axis, t.rate, t.nudge)
        q0 = rotation.quaternion(rotation.from_euler(*np.radians(pose(t))))
        ends[name] = compare(body_of(t), w, q0, 10.0, 2 * math.pi / np.linalg.norm(w) / 20)
    d = ends["Step it three ways"]
    assert (round(d.quaternion[-1], 3), round(d.matrix[-1], 2), round(d.orthogonality[-1], 4)) == (
        quoted("rigid_body", "0.047"),
        quoted("rigid_body", "0.29"),
        quoted("rigid_body", "0.0038"),
    )
    assert round(d.euler[-1]) == 13 and d.euler[-1] > d.matrix[-1] > d.quaternion[-1]
    d = ends["Euler's rates blow up at the lock"]
    assert round(d.quaternion[-1], 3) == quoted("rigid_body", "0.006")
    # past the lock the Euler angles amplify rounding: 156–177° across the release builds' machines
    assert d.euler[-1] > 150  # the notes: "more than 150°"


def test_rigid_body_skater_numbers():
    """The notes' and the trial's point mass pulled in: I₃ from 18.33 to 10.83 ×10⁻³ kg·m², 4 to 6.77 rad/s, the
    energy 0.147 to 0.248 J, run live."""
    import dataclasses

    from vib_tutorial.course import rigid_body_trials as page
    from vib_tutorial.view_models.live_rigid_body import LiveRigidBody
    from vib_tutorial.view_models.rigid_body import body_of

    t = next(t for t in page.TRIALS if t.name == "Pull the point mass in")
    body = body_of(t)
    assert round(1e3 * body.inertia()[2, 2], 2) == quoted("rigid_body", "18.33")
    live = LiveRigidBody(body)
    live.start(t.spin_axis, t.rate, t.nudge)
    live.advance(0.5)
    before = live.kinetic()
    live.set_body(dataclasses.replace(body, offset=(0.0, 0.0, 0.0)))
    assert round(1e3 * live.body.inertia()[2, 2], 2) == quoted("rigid_body", "10.83")
    assert round(float(np.linalg.norm(live.omega())), 2) == quoted("rigid_body", "6.77")
    assert (round(before, 3), round(live.kinetic(), 3)) == (
        quoted("rigid_body", "0.147"),
        quoted("rigid_body", "0.248"),
    )

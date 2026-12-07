"""deriving_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _deriving_views(state):
    from vib_tutorial.view_models import deriving as v
    from vib_tutorial.view_models import live_disc_block as ldb
    from vib_tutorial.view_models import live_double_pendulum as ldp

    p, q = v.disc_block(state), v.double_pendulum(state)
    disc = ldb.LiveDiscBlock(p)
    disc.hold(0.02, -0.01)
    disc.let_go()
    disc.advance(0.5)
    swing = ldp.LiveDoublePendulum(q)
    swing.hold(0.4, 0.6)
    swing.let_go()
    swing.advance(0.5)
    rec, prec = disc.record, swing.record
    return (
        v.disc_info(p),
        v.pendulum_info(q),
        v.block_body(p, disc.z, disc.floor_force, disc.stuck),
        v.disc_body(p, disc.z, disc.floor_force, disc.stuck),
        v.bob_bodies(q, swing.z),
        v.disc_equations(p, state.coordinates),
        v.disc_two_ways(p),
        v.pendulum_equations(q, state.angles),
        v.pendulum_two_ways(q),
        v.contact_view(p, rec.t[: rec.size], rec.y[: rec.size]),
        v.pulls_view(q, prec.t[: prec.size], prec.y[: prec.size]),
        ldb.energy_view(rec.t[: rec.size], rec.y[: rec.size]),
        ldp.energy_view(prec.t[: prec.size], prec.y[: prec.size]),
    )


def ready() -> Ready:
    from vib_tutorial.course import deriving_trials
    from vib_tutorial.view_models.deriving import DerivingTrial

    return Ready(
        "deriving_page",
        lambda: DerivingTrial("", ""),
        lambda setup: DerivingTrial("", "", **setup),
        _deriving_views,
        lambda: deriving_trials.TRIALS,
        lambda: deriving_trials.PROBLEMS,
        qt_free_notes=True,
    )

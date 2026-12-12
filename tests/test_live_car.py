"""The Quarter-car page's live run: the road as ISO lays it, each channel against the exact PSD, the half car's
delay, the bump, and the live changes' rules."""

import numpy as np
import pytest

from vib_tutorial.core.oma import cross_spectra
from vib_tutorial.core.quarter_car import DS, Car, HalfCar, Output, Road, road_psd, transfer
from vib_tutorial.view_models.live_car import COLUMNS, LiveCar

FRONT, REAR = COLUMNS.index("z_f"), COLUMNS.index("z_r")


def drive(run: LiveCar, seconds: float) -> LiveCar:
    for _ in range(round(seconds)):
        run.advance(1.0)
    return run


def test_the_road_is_iso_8608s_above_its_cut():
    for f in (2.0, 5.0, 20.0):
        assert road_psd("C", 20.0, np.array([f]))[0] == pytest.approx(Road("C", 20.0).psd(np.array([f]))[0], rel=0.01)
    assert road_psd("E", 20.0, np.array([5.0]))[0] == pytest.approx(16 * road_psd("C", 20.0, np.array([5.0]))[0])


def test_the_laid_road_has_its_psd():
    run = drive(LiveCar(), 400)
    _, y = run.record.window(1e9)
    s = cross_spectra(y[:, [FRONT]], run.fs, 4096)
    band = (s.freqs > 1.0) & (s.freqs < 40.0)
    laid = np.trapezoid(s.G[band, 0, 0].real, s.freqs[band])
    exact = np.trapezoid(road_psd("C", 20.0, s.freqs[band]), s.freqs[band])
    assert laid == pytest.approx(exact, rel=0.08)


def test_the_transfer_is_the_cores():
    run = LiveCar()
    f = np.geomspace(0.3, 40.0, 50)
    H = run.transfer(f)
    core = transfer(Car(), f)
    for c, out in enumerate((Output.BODY, Output.TRAVEL, Output.TYRE)):
        assert np.allclose(H[c], core[out], rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("half", [None, HalfCar()])
def test_each_channel_meets_the_prediction(half):
    run = drive(LiveCar(half=half), 600)
    spectra = run.spectra()
    assert spectra is not None and spectra.blocks > 100
    f = spectra.f[1:]
    exact = np.sqrt(np.trapezoid(run.prediction(f), f, axis=1))
    assert run.rms() == pytest.approx(exact, rel=0.06)
    band = (f > 0.7) & (f < 20.0)
    for c in range(3):
        est = np.trapezoid(spectra.psd[1:, c][band], f[band])
        assert est == pytest.approx(np.trapezoid(run.prediction(f)[c][band], f[band]), rel=0.08)


def test_the_rear_wheel_reads_the_road_a_wheelbase_later():
    half = HalfCar()
    run = drive(LiveCar(half=half), 10)
    _, y = run.record.window(1e9)
    lag = round(half.wheelbase / DS)
    assert np.array_equal(y[lag:, REAR], y[:-lag, FRONT])


def test_a_flat_ride_bounces_its_ends_apart():
    half = HalfCar()
    assert half.modes()[:2] == pytest.approx(half.ends(), rel=0.01)
    assert HalfCar(index=1.4).modes()[0] != pytest.approx(half.ends()[0], rel=0.01)


def test_the_same_road_after_a_reset():
    run = drive(LiveCar(), 5)
    _, first = run.record.window(1e9)
    run.reset()
    drive(run, 5)
    _, again = run.record.window(1e9)
    assert np.array_equal(first, again)


def test_a_bump_lifts_the_road_ahead():
    plain = drive(LiveCar(grade="A"), 3)
    run = drive(LiveCar(grade="A"), 2)
    run.bump(0.08, 1.0)
    drive(run, 1)
    rise = run.record.window(1e9)[1][:, FRONT] - plain.record.window(1e9)[1][:, FRONT]
    assert rise.max() == pytest.approx(0.08)
    assert np.count_nonzero(rise) == round(1.0 / DS) - 1
    assert run.edits[-1] == pytest.approx(2.0)


def test_a_heavier_body_keeps_its_momentum_and_a_spring_books_its_energy():
    run = drive(LiveCar(), 3)
    v = run.z[2:].copy()
    run.set_car(Car(sprung=450.0))
    assert run.z[2] == pytest.approx(v[0] * 300 / 450)
    assert run.z[3] == pytest.approx(v[1])
    x = run.z[:2].copy()
    run.set_car(Car(sprung=450.0, spring=30e3))
    stretch = x[0] - x[1]
    assert run.jumps[-1].energy == pytest.approx(0.5 * 10e3 * stretch**2)
    assert run.counted() == 0.0 and run.edits[-1] == pytest.approx(run.t)


def test_switching_bodies_sets_the_car_down_at_rest_on_the_road():
    run = drive(LiveCar(), 3)
    run.set_body(HalfCar())
    assert run.n == 4 and not run.z[4:].any()
    assert run.half is not None
    _, _, K, E = run.half.matrices()
    assert K @ run.z[:4] == pytest.approx(E @ np.array(run.under()))
    drive(run, 2)
    run.set_body(None)
    assert run.n == 2 and run.z[0] == pytest.approx(run.z[1])


def test_speed_and_grade_restart_the_counts_and_the_road_goes_on():
    run = drive(LiveCar(), 3)
    where = run.distance
    run.set_speed(30.0)
    assert run.counted() == 0.0 and run.h == pytest.approx(DS / 30.0)
    drive(run, 1)
    assert run.distance == pytest.approx(where + 30.0, abs=DS)
    run.set_grade("D")
    assert run.counted() == 0.0

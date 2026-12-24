"""What the Rotor measurements page shows (#478 Phase 6), worked out from its state and its live run with no Qt: one
function per panel.

The page runs the Rotor builder's rotor (`live_measurement.LiveMeasurement`): up through its criticals and back down,
read by probes at its bearings and transducers on its pedestals, the force never measured. It opens on a **single
mode** first (`System.SINGLE`, `rm.one_mode`): one critical whose f_n and ζ the reader sets, driven by its unbalance
or by a constant force (`Drive`), run to `SINGLE_TOP` times its critical, its probes vertical and horizontal at the
bearings, no bow or runout; `run_rotor` and `run_top` say what's measured.

- `MeasureState` is the page's state (Defaults, trials and problems share it): the system (a single mode's f_n, ζ
  and drive), a trial's rotor and top speed (None: the Rotor builder's), how it's measured (the probes' layout, their angles at each bearing and their distance from
  it, the bow, the runout, the noise, the ramps, the band filter's settling time), and how it's looked at (the
  tracker, the legs, the sensors checked (`checked`: what Bode, polar and the fit use, each in its color,
  `sensor_role`) and the one last checked (`sensor`: its bearing drawn end on), compensation, integration, the
  weighting, the fit's method and band, the tab, the playback). `setup` turns it into the run's `Setup`; `live` into the run.
- `compatible` (cached) and `compatibility_text`: whether the rotor can be measured here, and why not, in words.
- `end_view`: the bearing shown, seen end on: the orbit the two probes draw (their readings solved for x and y,
  runout and noise and all, as an instrument draws it), the probes at their angles, the keyphasor mark turning, and
  what the probes never measure: the unbalance's heavy spot and the bow, turning with the shaft.
- `waves`: the bearing's raw signals against time, each keyphasor pulse ticked.
- `bode`, `polar`: each sensor's 1X vectors against the speed, both legs, beside the steady curve; a sensor's polar.
- `fit_view`: the fit on the chosen leg(s) (`core/rotor_fits.py`), its curve, the stabilization diagram, and a row
  against the exact critical for each leg and their mean.
- `mac_view`: the measured vectors' MAC with each exact whirl mode against the speed, and each found shape's.
- `readout`: the run in words.

**Interaction logic**: a run is measured under one setup: every measuring setting (`RUN_FIELDS`) is the next run's,
and changing one starts the run again, held until Start. How it's looked at changes the plots, never the run.

Working on it: Qt-free; `tests/test_rotor_measurements_view.py` checks the panels on a run, and the readiness entry
(`tests/readiness/rotor_measurements.py`) the state's JSON and the plain data.
"""

from __future__ import annotations

import cmath
import dataclasses
import enum
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..core import identification as ident
from ..core import rotor_fits as rf
from ..core import rotor_measurements as rm
from ..core import rotor_swept_fit as sf
from ..core import worker
from ..core.practice import Prediction
from ..core.rotor_builder import TWO_PI, Assembly, Rotor, assemble
from ..core.rotor_builder_sweep import Critical
from .live_measurement import LiveMeasurement, Setup, Stage
from .text import number

TAB_BODE, TAB_FIT, TAB_MAC, TAB_THEORY = range(4)
PLAYBACK = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
REAL_TIME = PLAYBACK.index(1.0)
VELOCITY_NOISE = 80.0  # 1/s: a velocity transducer's noise (m/s) per probe's (m), the page's one noise box
EXACT_POINTS = 400  # the steady curve's speeds
MAC_POINTS = 80  # speeds a leg's MAC against speed is worked out at, at most
LAG_FLOOR = 0.1  # the share of a curve's largest amplitude below which its lag isn't drawn
ORBIT_TURNS = 3  # revolutions the end view's orbit trails over
BAND = 0.12  # the fit's automatic band: this share below the lowest measured peak and above the highest
RUN_FIELDS = ("system", "fn", "zeta", "drive", "layout", "angles", "distance", "bow", "bow_angle", "runout", "scratch",
              "noise", "accel", "decel", "settling")  # fmt: skip
SINGLE_TOP = 2.0  # a single mode's run goes to this many times its critical speed


class System(enum.Enum):
    SINGLE = "Single mode"  # one mode on its own: the fundamentals (`rm.one_mode`)
    ROTOR = "Rotor"  # the Rotor builder's rotor


class Drive(enum.Enum):
    UNBALANCE = "Unbalance (Ω²)"
    CONSTANT = "Constant force"


class Layout(enum.Enum):
    DIAGONAL = "45°L and 45°R"
    XY = "Vertical and horizontal"
    CUSTOM = "Custom angles"


LAYOUT_ANGLES = {Layout.DIAGONAL: rm.DIAGONAL, Layout.XY: rm.XY}


class Tracking(enum.Enum):
    DFT = "One-revolution DFT"
    BAND = "Band filter"


class Legs(enum.Enum):
    BOTH = "Run-up and coast-down"
    UP = "Run-up"
    DOWN = "Coast-down"


@dataclass(frozen=True)
class MeasureState:
    """The page's state (see the module). Lengths as the boxes show them: µm, mm."""

    name: str
    note: str
    system: System = System.ROTOR  # the page opens on a single mode (`OPENING`); a trial says which it runs
    fn: float = 3000.0  # rpm: a single mode's undamped natural frequency
    zeta: float = 2.0  # %: its damping
    drive: Drive = Drive.UNBALANCE  # what drives it: its unbalance, or a constant force turning with the shaft
    rotor: Rotor | None = None  # a trial's rotor, loaded into the Rotor builder (None: the builder's, as it is)
    top_rpm: float | None = None  # its top speed (None: the speed the builder heads for)
    layout: Layout = Layout.DIAGONAL
    angles: tuple[tuple[float, float], ...] = ()  # custom: each bearing's pair (degrees from top, + right)
    distance: float = 40.0  # mm inboard of the bearing (negative: outboard)
    bow: float = 0.0  # µm at midspan
    bow_angle: float = 0.0  # degrees from the heavy spot
    runout: float = 0.0  # µm
    scratch: float = 0.0  # µm
    noise: float = 0.25  # µm RMS on the probes (the transducers' VELOCITY_NOISE times it, in m/s)
    accel: float = 500.0  # rpm/s
    decel: float = 250.0  # rpm/s
    settling: float = 1.0  # s: the band filter's
    tracking: Tracking = Tracking.DFT
    legs: Legs = Legs.BOTH
    checked: tuple[int, ...] = (0, 1)  # the sensors checked (into `rm.sensors`): what Bode, polar and the fit use
    sensor: int = 0  # the one last checked or clicked: its bearing in the end view, the waves and the readout
    compensate: bool = False
    integrate: bool = True  # the pedestals' velocities as displacements
    weight: rf.Weight = rf.Weight.NONE  # as measured: the reader finds what weighting does (#705)
    method: rf.Method = rf.Method.LSCF
    forcing: sf.Forcing = sf.Forcing.UNBALANCE  # what the swept fit says drives each mode
    band_lo: float = 0.0  # rpm (band_hi 0: round the first critical)
    band_hi: float = 0.0
    tab: int = TAB_BODE
    playback: int = REAL_TIME
    predict: Prediction | None = None

    def with_(self, **changes) -> MeasureState:
        return dataclasses.replace(self, **changes)


def angles(state: MeasureState, rotor: Rotor) -> tuple[tuple[float, float], ...]:
    """Each bearing's probe pair: the layout's, or the custom angles (DIAGONAL where none is given)."""
    n = len(rotor.bearings)
    if state.layout is Layout.CUSTOM:
        return tuple(state.angles[i] if i < len(state.angles) else rm.DIAGONAL for i in range(n))
    return (LAYOUT_ANGLES[state.layout],) * n


def sensor_names(state: MeasureState, rotor: Rotor) -> list[str]:
    """The sensors' names as the probes are laid out (each bearing's two by their angles, then each pedestal's)."""
    if not rotor.bearings:
        return []
    s = setup(state, rotor)
    return [x.label for x in rm.sensors(rotor, s.angles, s.distance)]


@lru_cache(maxsize=8)
def single_rotor(fn: float, zeta: float, drive: Drive) -> Rotor:
    """A single mode (`rm.one_mode`): `fn` rpm, ζ `zeta` %, driven by its unbalance or by a constant force."""
    return rm.one_mode(fn, zeta / 100.0, drive is Drive.UNBALANCE)


def run_rotor(state: MeasureState, builders: Rotor) -> Rotor:
    """The rotor the run measures: the single mode's, or the Rotor builder's."""
    return single_rotor(state.fn, state.zeta, state.drive) if state.system is System.SINGLE else builders


def run_top(state: MeasureState, builders: float) -> float:
    """Its top speed: SINGLE_TOP times a single mode's critical, or the Rotor builder's."""
    return SINGLE_TOP * state.fn if state.system is System.SINGLE else builders


def setup(state: MeasureState, rotor: Rotor) -> Setup:
    """The run's setup, in SI. A single mode's probes are vertical and horizontal, at the bearing, and it has no bow
    (a constant force drives it instead, if asked)."""
    if state.system is System.SINGLE:
        push = rm.push_size(rotor, state.zeta / 100.0) if state.drive is Drive.CONSTANT else 0.0
        state = state.with_(layout=Layout.XY, distance=0.0, bow=0.0)
    else:
        push = 0.0
    return Setup(
        push=push,
        angles=angles(state, rotor),
        distance=state.distance * 1e-3,
        bow=rm.Bow(state.bow * 1e-6, math.radians(state.bow_angle)),
        runout=rm.Runout(state.runout * 1e-6, 0.0, state.scratch * 1e-6),
        probe_noise=state.noise * 1e-6,
        velocity_noise=state.noise * 1e-6 * VELOCITY_NOISE,
        settling=state.settling,
        accel=state.accel,
        decel=state.decel,
    )


@lru_cache(maxsize=16)
def compatible(rotor: Rotor, top_rpm: float) -> rm.Compatibility:
    return rm.compatibility(rotor, top_rpm)


def live(state: MeasureState, rotor: Rotor, top_rpm: float) -> LiveMeasurement | None:
    """The run, at slow roll, waiting (None: the rotor can't be measured here)."""
    c = compatible(rotor, top_rpm)
    if not c.ok:
        return None
    return LiveMeasurement(rotor, top_rpm, c.slow_roll, setup(state, rotor))


def compatibility_text(c: rm.Compatibility) -> str:
    """Why the rotor can't be measured here, and what to do; or what the run will pass through."""
    if c.ok:
        crit = ", ".join(f"{number(x.rpm, 4)}" for x in c.criticals)
        speeds = "critical speeds" if len(c.criticals) > 1 else "critical speed"
        return (
            f"Up to {number(c.top, 4)} rpm and back, through its {speeds} at {crit} rpm, from slow roll at "
            f"{number(c.slow_roll, 3)} rpm."
        )
    if c.error is not None:
        why = c.error
    elif not c.bearings:
        why = "It has no bearing, and the probes sit at the bearings."
    elif c.onset is not None:
        why = f"It turns unstable at {number(c.onset, 4)} rpm: a whirl would grow by itself and swamp the 1X."
    else:
        why = f"It has no critical speed below {number(c.top, 4)} rpm for a run to pass through."
    return (
        f"This rotor can't be measured here. {why} Change it on the Rotor builder, or pick a Thing to try, which "
        "loads one that can."
    )


@lru_cache(maxsize=8)
def _assembly(rotor: Rotor) -> Assembly:
    return assemble(rotor)


def picked(run: LiveMeasurement, state: MeasureState) -> int:
    """The sensor last checked or clicked, within the rotor's."""
    return min(max(state.sensor, 0), len(run.sensors) - 1)


def checked(run: LiveMeasurement, state: MeasureState) -> list[int]:
    """The checked sensors the rotor has, in order (never none: the one last picked, if none is)."""
    out = sorted({k for k in state.checked if 0 <= k < len(run.sensors)})
    return out or [picked(run, state)]


def sensor_role(k: int) -> str:
    """Sensor k's color, the same on every plot: each sensor its own (eight, then round again)."""
    return f"mass.{k % 8}"


def shown_bearing(run: LiveMeasurement, state: MeasureState) -> int:
    """The bearing shown: the picked sensor's."""
    return run.sensors[picked(run, state)].bearing


def bearing_sensors(run: LiveMeasurement, bearing: int) -> list[int]:
    """The sensors at a bearing: its two probes, then its pedestal's H and V if it has one."""
    return [k for k, s in enumerate(run.sensors) if s.bearing == bearing]


def unit(sensor: rm.Sensor, integrate: bool) -> tuple[str, float]:
    """A sensor's 1X unit and its scale from SI: µm, or mm/s for a velocity left as measured."""
    if sensor.kind is rm.Kind.VELOCITY and not integrate:
        return "mm/s", 1e3
    return "µm", 1e6


# ------------------------------------------------------------------ the body
KEYPHASOR = 90.0  # the keyphasor's pickup (degrees from top, + right): the mark passes it at φ = 0, on +x


@dataclass(frozen=True)
class EndView:
    probes: tuple[float, ...]  # each probe's angle (degrees from top, + right)
    labels: tuple[str, ...]
    orbit: np.ndarray  # (k, 2) µm: the shaft's center relative to the housing, as the probes read it
    reach: float  # µm: the view's half-width
    mark: float  # rad: the keyphasor mark's angle now (from +x, counterclockwise)
    heavy: float | None  # rad: the heavy spot's angle now (None: no unbalance)
    bow: float | None  # rad: the bow's high side now (None: no bow)
    pedestal: bool
    title: str = ""  # which bearing, seen from where
    high: float | None = None  # rad: the high spot's angle now, from the orbit's forward 1X (None: lost in noise)


HIGH_CLEAR = 0.5  # the forward 1X's radius, at least this share of the orbit's reach, for the high spot to show


def end_view(run: LiveMeasurement, bearing: int, at: float | None = None, span: float = 0.0) -> EndView:
    """The bearing end on: the orbit from its two probes over the last revolutions, solved for x and y; at time
    `at` if given (paused, scrubbing back over the last `span` s of the record)."""
    ks = [k for k in bearing_sensors(run, bearing) if run.sensors[k].kind is rm.Kind.PROBE]
    probes = tuple(run.sensors[k].angle for k in ks)
    turn = TWO_PI / max(run.omega, 1e-6)
    phase = run.phase
    if at is None:
        _, y = run.raw.window(ORBIT_TURNS * turn)
    else:
        t, y = run.raw.window(span + ORBIT_TURNS * turn)
        y = y[t <= at + 1e-9]
        if y.size:
            phase = float(y[-1, 1])
            turn = TWO_PI / max(float(y[-1, 0]) * TWO_PI / 60.0, 1e-6)
            t = t[: len(y)]
            y = y[t >= t[-1] - ORBIT_TURNS * turn]
    orbit = np.zeros((0, 2))
    high = None
    if y.size and len(ks) == 2:
        n = np.array([run.sensors[k].direction for k in ks])  # rows: each probe's (nx, ny)
        if abs(np.linalg.det(n)) > 1e-6:
            orbit = np.linalg.solve(n, y[:, [2 + k for k in ks]].T).T * 1e6
            # the orbit's forward 1X, A: x + iy = A e^{iφ} + B e^{-iφ} + noise, so the mean of (x + iy) e^{-iφ} over
            # whole turns is A; the high spot now is where it points, arg A + φ
            forward = complex(np.mean((orbit[:, 0] + 1j * orbit[:, 1]) * np.exp(-1j * y[:, 1])))
            radius = float(np.hypot(orbit[:, 0], orbit[:, 1]).max())
            if radius > 0 and abs(forward) >= HIGH_CLEAR * radius:
                high = (cmath.phase(forward) + phase) % TWO_PI
    reach = max(float(np.abs(orbit).max()) if orbit.size else 0.0, 1.0) * 1.25
    u = rm.heavy_spot(run.rotor)
    has_unbalance = any(d.unbalance for d in run.rotor.discs)
    return EndView(
        probes,
        tuple(rm.angle_label(a) for a in probes),
        orbit,
        reach,
        phase % TWO_PI,
        (phase + u) % TWO_PI if has_unbalance else None,
        (phase + u + run.setup.bow.angle) % TWO_PI if run.setup.bow.size else None,
        run.rotor.pedestal_dof(bearing) is not None,
        f"Bearing {bearing + 1}, seen from the far end",
        high,
    )


@dataclass(frozen=True)
class Trace:
    label: str
    role: str  # the theme's color role
    unit: str
    values: np.ndarray


@dataclass(frozen=True)
class Waves:
    t: np.ndarray
    traces: tuple[Trace, ...]
    ticks: np.ndarray  # the keyphasor's pulses (s)


def waves_unit(w: Waves) -> str:
    """The time trace's axis: its signal and units, both when probes (µm) and pedestals (mm/s) share it."""
    units = list(dict.fromkeys(t.unit for t in w.traces))
    if len(units) == 1:
        return f"Signal ({units[0]})"
    return "Probes (µm), pedestals (mm/s)" if set(units) == {"µm", "mm/s"} else "Signal (" + ", ".join(units) + ")"


def waves(run: LiveMeasurement, bearing: int, seconds: float) -> Waves:
    """The bearing's raw signals over the last `seconds`: probes in µm, a pedestal's velocity in mm/s."""
    t, y = run.raw.window(seconds)
    traces = []
    for k in bearing_sensors(run, bearing):
        s = run.sensors[k]
        u, scale = unit(s, integrate=False)
        traces.append(Trace(s.label, sensor_role(k), u, y[:, 2 + k] * scale if y.size else np.zeros(0)))
    ticks = np.zeros(0)
    if t.size > 1:
        turns = np.floor(y[:, 1] / TWO_PI)
        ticks = t[1:][turns[1:] > turns[:-1]]
    return Waves(t, tuple(traces), ticks)


# ------------------------------------------------------------------ the vectors
def legs(state: MeasureState) -> tuple[Stage, ...]:
    return {Legs.BOTH: (Stage.UP, Stage.DOWN), Legs.UP: (Stage.UP,), Legs.DOWN: (Stage.DOWN,)}[state.legs]


def _arrays(run: LiveMeasurement, state: MeasureState, stage: Stage) -> tuple[np.ndarray, np.ndarray]:
    """(rpm, vectors (n, sensors)) of a leg by the tracker chosen, as measured: none yet, (0, sensors)."""
    leg = run.leg(stage)
    band = state.tracking is Tracking.BAND
    if leg is None or not (leg.band_rpm if band else leg.dft_rpm):
        return np.zeros(0), np.zeros((0, len(run.sensors)), dtype=complex)
    return leg.arrays(band=band)


def measured(run: LiveMeasurement, state: MeasureState, stage: Stage) -> tuple[np.ndarray, np.ndarray]:
    """(rpm, vectors (n, sensors)) of a leg by the tracker chosen, compensated if asked (as measured, not
    integrated)."""
    rpm, V = _arrays(run, state, stage)
    if state.compensate and V.size:
        V = rm.compensate(V, run.slow_roll[None, :])
    return rpm, V


def _shown(V: np.ndarray, rpm: np.ndarray, sensor: rm.Sensor, k: int, integrate: bool) -> np.ndarray:
    """A sensor's vectors as shown: a velocity integrated if asked, in the unit's scale."""
    v = V[:, k]
    if sensor.kind is rm.Kind.VELOCITY and integrate:
        v = rm.integrate(v, rpm)
    return v * unit(sensor, integrate)[1]


@lru_cache(maxsize=8)
def _exact(rotor: Rotor, top: float, slow: float, setup_: Setup) -> tuple[np.ndarray, np.ndarray]:
    near = [np.linspace(0.9 * c.rpm, 1.1 * c.rpm, EXACT_POINTS // 2) for c in compatible(rotor, top).criticals]
    rpm = np.unique(np.clip(np.concatenate([np.linspace(slow, top, EXACT_POINTS), *near]), slow, top))
    sensors = rm.sensors(rotor, setup_.angles, setup_.distance)
    return rpm, rm.steady_vectors(_assembly(rotor), sensors, rpm, setup_.bow, setup_.push)


def exact(run: LiveMeasurement) -> tuple[np.ndarray, np.ndarray]:
    """The steady 1X vectors from slow roll to the top speed: the curve a slow enough run follows."""
    return _exact(run.rotor, run.top, run.slow, run.setup)


@dataclass(frozen=True)
class Curve:
    label: str
    role: str
    dashed: bool  # the coast-down's, or the steady curve's (dotted)
    rpm: np.ndarray
    values: np.ndarray  # complex, in `unit`
    steady: bool = False


@dataclass(frozen=True)
class BodeView:
    curves: tuple[Curve, ...]
    unit: str  # the probes'; a velocity left as measured is in mm/s
    note: str


def bode(run: LiveMeasurement, state: MeasureState) -> BodeView:
    """The checked sensors' 1X amplitude and lag against the speed, each leg, beside the steady curve."""
    curves = []
    er, ev = exact(run)
    units = set()
    for k in checked(run, state):
        s = run.sensors[k]
        role = sensor_role(k)
        u, _ = unit(s, state.integrate)
        units.add(u)
        curves.append(Curve(f"{s.label} steady", role, False, er, _shown(ev, er, s, k, state.integrate), True))
        for stage in legs(state):
            rpm, V = measured(run, state, stage)
            if rpm.size:
                curves.append(
                    Curve(f"{s.label} {stage.value.lower()}", role, stage is Stage.DOWN, rpm,
                          _shown(V, rpm, s, k, state.integrate))
                )  # fmt: skip
    note = (
        f"Measured: {sum(len(g.dft) for g in run.legs if g.stage in (Stage.UP, Stage.DOWN))} revolutions. "
        "The dotted curves are the steady response, which a slow enough run follows."
    )
    if "mm/s" in units:
        note += " The pedestals' velocities are in mm/s; integrate them to compare with the probes."
    return BodeView(tuple(curves), "µm", note)


def lag(values: np.ndarray, cut: float = 0.0) -> np.ndarray:
    """The phase lag (degrees), the field's convention: wrapped, as an instrument plots it (noise at slow roll would
    unwrap into whole turns), into the 360° from `cut` (0: 0 to 360; `lag_cut` moves the wrap off the curves), a NaN
    where it wraps so no line crosses the plot, and where the amplitude is under LAG_FLOOR of the curve's largest."""
    out = cut + np.mod(-np.degrees(np.angle(values)) - cut, 360.0)
    if out.size:
        out[np.abs(values) < LAG_FLOOR * np.abs(values).max()] = np.nan  # too small to have a phase but noise's
    if out.size > 1:
        out[1:][np.abs(np.diff(out)) > 180.0] = np.nan
    return out


LAG_BIN = 10  # degrees: `lag_cut`'s bins


def lag_cut(curves: list[np.ndarray]) -> float:
    """Where to wrap the lag plot's 360° so no curve jumps across it (#705: wraps where the lag hovers at 0/360°):
    the middle of the widest run of LAG_BIN° bins none of the curves' lags (above LAG_FLOOR) falls in, rounded to the
    bin; 0 when every bin is used. One cut for every curve on the plot, so they stay comparable."""
    used = np.zeros(360 // LAG_BIN, dtype=bool)
    for values in curves:
        if not values.size:
            continue
        keep = np.abs(values) >= LAG_FLOOR * np.abs(values).max()
        deg = np.mod(-np.degrees(np.angle(values[keep])), 360.0)
        used[(deg // LAG_BIN).astype(int) % used.size] = True
    if used.all() or not used.any():
        return 0.0
    n = used.size
    best, best_len = 0, 0
    for start in range(n):  # the widest circular run of free bins
        if used[start] or not used[start - 1]:
            continue
        length = 0
        while length < n and not used[(start + length) % n]:
            length += 1
        if length > best_len:
            best, best_len = start, length
    return float(((best + best_len // 2) % n) * LAG_BIN)


@dataclass(frozen=True)
class PolarGrid:
    """A polar plot's frame, in the end view's (degrees from top, + clockwise, seen from the far end): rings of
    amplitude, the lag round the rim counted from the first sensor's zero, each sensor's zero where it's mounted."""

    rings: tuple[float, ...]  # each ring's amplitude, outward; the last the rim
    ring_labels: tuple[str, ...]
    ticks: tuple[tuple[float, str], ...]  # (angle, the first sensor's lag there: "90°")
    zeros: tuple[tuple[float, str, str], ...]  # each sensor's zero: (its angle, its name, its color role)
    rotation: int = 1  # +1: the shaft turns counterclockwise, as seen here (the lag runs clockwise)


@dataclass(frozen=True)
class PolarView:
    curves: tuple[Curve, ...]  # values: each point x + iy in the plot, as `on_polar` puts it
    label: str
    unit: str
    grid: PolarGrid | None = None  # None: nothing to scale it to yet


POLAR_TICK = 30  # degrees between the rim's lag labels
POLAR_RINGS = 4  # about this many rings of amplitude


def on_polar(values: np.ndarray, angle: float) -> np.ndarray:
    """1X vectors of a sensor mounted at `angle` (degrees from top, + right) as points x + iy on a polar plot in the
    end view's frame: the amplitude out from the center, at the sensor's angle plus its lag, clockwise (against the
    rotation, which is counterclockwise seen from the far end), as a machinery instrument draws it. A point is then
    where the high spot was as the keyphasor mark passed its pickup, so a round forward orbit puts every probe's point
    together."""
    theta = np.radians(angle) - np.angle(values)  # the lag is -arg V
    r = np.abs(values)
    return r * np.sin(theta) + 1j * r * np.cos(theta)


def polar_grid(reach: float, sensors: list[tuple[float, str, str]]) -> PolarGrid:
    """Rings out to `reach` (round steps of 1, 2 or 5), the first sensor's lag round the rim every POLAR_TICK°, and
    each sensor's zero: `sensors` (angle, name, role), the first's lag labeling the rim."""
    e = 10.0 ** math.floor(math.log10(max(reach, 1e-12) / POLAR_RINGS))
    step = min((m * e for m in (1, 2, 2.5, 5, 10)), key=lambda v: abs(reach / v - POLAR_RINGS))
    count = max(1, math.ceil(reach / step - 1e-9))
    rings = tuple(step * (i + 1) for i in range(count))
    zero = sensors[0][0] if sensors else 0.0
    ticks = tuple(((zero + lag) % 360.0, f"{lag}°") for lag in range(0, 360, POLAR_TICK))
    return PolarGrid(rings, tuple(number(x, 3) for x in rings), ticks, tuple(sensors))


def polar(run: LiveMeasurement, state: MeasureState) -> PolarView:
    """The checked sensors' 1X vectors on a polar plot (`on_polar`), each leg and the steady curve, each sensor in its
    Bode color, its zero where it's mounted, on rings scaled to the largest (`polar_grid`)."""
    er, ev = exact(run)
    ks = checked(run, state)
    curves = []
    for k in ks:
        s = run.sensors[k]
        role = sensor_role(k)
        curves.append(
            Curve(f"{s.label} steady", role, False, er, on_polar(_shown(ev, er, s, k, state.integrate), s.angle), True)
        )
        for stage in legs(state):
            rpm, V = measured(run, state, stage)
            if rpm.size:
                curves.append(
                    Curve(f"{s.label} {stage.value.lower()}", role, stage is Stage.DOWN, rpm,
                          on_polar(_shown(V, rpm, s, k, state.integrate), s.angle))
                )  # fmt: skip
    first = run.sensors[ks[0]]
    label = first.label if len(ks) == 1 else "1X"
    units = {unit(run.sensors[k], state.integrate)[0] for k in ks}
    reach = max((float(np.nanmax(np.abs(c.values))) for c in curves if c.values.size), default=0.0)
    grid = polar_grid(reach, [(run.sensors[k].angle, run.sensors[k].label, sensor_role(k)) for k in ks]) if (
        reach > 0) else None  # fmt: skip
    return PolarView(tuple(curves), label, units.pop() if len(units) == 1 else "µm", grid)


# ------------------------------------------------------------------ the fit
def band(run: LiveMeasurement, state: MeasureState) -> tuple[float, float]:
    """The fit's band: as set (from 0 up), or, its top left at 0 ("Auto"), round where the run peaks: BAND below
    the lowest of the checked sensors' peaks on the legs shown and above the highest (a run-up peaks late, a
    coast-down early: a band round the critical would cut them); before anything's measured, round the first
    critical."""
    if state.band_hi > state.band_lo >= 0:
        return state.band_lo, state.band_hi
    peaks = []
    for stage in legs(state):
        rpm, V = measured(run, state, stage)
        if rpm.size > 2:
            for k in checked(run, state):
                peaks.append(float(rpm[int(np.argmax(np.abs(V[:, k])))]))
    if peaks:
        return (1 - BAND) * min(peaks), (1 + BAND) * max(peaks)
    c = compatible(run.rotor, run.top)
    first = c.criticals[0].rpm if c.criticals else 0.5 * run.top
    return (1 - BAND) * first, (1 + BAND) * first


def prepared(run: LiveMeasurement, state: MeasureState, stage: Stage) -> rf.Prepared:
    """A leg's vectors ready to fit: compensated and integrated as asked, then weighted."""
    rpm, V = _arrays(run, state, stage)
    slow = run.slow_roll if state.compensate else None
    return rf.prepare(rpm, V, run.sensors, slow, run.slow, state.integrate, state.weight)


@dataclass(frozen=True)
class FitRow:
    who: str  # the sensors fitted: "All 4 checked", one sensor's name, or "" (the exact row)
    leg: str  # "Run-up", "Coast-down", "Mean" (the swept fit: "Both legs") or "Exact"
    rpm: float  # NaN: not found
    zeta: float
    rpm_error: float  # share, NaN for the exact row or a miss
    zeta_error: float
    orders: int = 0  # LSCF: how many orders its pole held its frequency over (0: not LSCF's)
    damped: int = 0  # LSCF: how many of its column's poles held their damping too (the leg's reading has the most)


Pick = tuple[str, int, int]  # a pole picked on the stabilization diagram: its leg (Stage's value), order, index
POLE_ROW_ORDERS = 3  # the pole table lists columns of this many orders or more


@dataclass(frozen=True)
class PoleColumn:
    """One column of the stabilization diagram's poles stable in frequency, as the pole table shows it (#705 note
    9): a row of the table, a cell an order, to pick a pole exactly, or the column by its middle pole."""

    leg: str  # Stage's value
    rpm: float  # its middle pole's
    zeta: float
    orders: int  # how many orders it holds its frequency over
    damped: int  # how many of its poles hold their damping too
    cells: tuple[tuple[int, int, str], ...]  # (order, index, status) of its poles, by order
    middle: tuple[int, int]  # (order, index): the pole a click on the column picks, as the fit's choice would
    used: bool  # the fit used one of its poles


@dataclass(frozen=True)
class StabPoint:
    rpm: float
    order: int
    status: str  # "new", "frequency" (stable in frequency against the order below) or "stable" (and in damping)
    zeta: float
    leg: str  # the leg whose fit it's from (Stage's value)
    index: int  # its index among its order's poles: a pick is (leg, order, index)
    used: bool  # one of the poles the fit used (the reader's picks, or the fit's own choice)

    @property
    def key(self) -> Pick:
        return (self.leg, self.order, self.index)


@dataclass(frozen=True)
class FitView:
    sensors: tuple[int, ...]  # the sensors fitted and drawn
    data: tuple[Curve, ...]  # the prepared vectors of the sensor drawn, each leg ("Run-up, measured"), the whole
    # leg (the band is dragged over it), scaled by the largest in the band
    fits: tuple[Curve, ...]  # LSCF's curve or the swept fit's modeled run, each leg, on the same scale (role "fit")
    rows: tuple[FitRow, ...]  # the checked sensors fitted together first (LSCF, the swept fit), then each alone (LSCF)
    stabilization: tuple[StabPoint, ...]  # each leg's LSCF poles at every order
    band: tuple[float, float]
    found: tuple[rf.Found, ...]  # each leg's mode nearest the critical (the swept fit: both legs' modes)
    note: str
    misfit: float = math.nan  # the swept fit's: how far its model misses the vectors in the band
    pole_table: tuple[PoleColumn, ...] = ()  # each leg's columns of poles stable in frequency, to pick from
    marks: tuple[Mark, ...] = ()  # what half-power read, on the amplitude plot, on its scale (#705 note 6)
    method: MethodView | None = None  # phase slope's lag, or the circle fit's polar plot, with what each read
    found_names: tuple[str, ...] = ()  # each found shape's leg and sensors ("Run-up, Bearing 1 45°R")


@dataclass(frozen=True)
class Mark:
    """A method's input drawn on a plot: a line through (x, y), or dots (`dots`), in a sensor's color, dashed on the
    coast-down; `label` says what it is (the plot's tooltip and the legend's row)."""

    label: str
    role: str
    dashed: bool
    x: np.ndarray
    y: np.ndarray
    dots: bool = False


@dataclass(frozen=True)
class MethodView:
    """The plot beside the amplitude that shows what a method read: "lag" (phase slope: each leg's lag over the band,
    its steepest point and slope), "polar" (the circle fit: the band's vectors on a polar plot, the points it fitted,
    its circle, center and Ω_n)."""

    kind: str
    curves: tuple[Curve, ...]  # lag: values the lag (degrees, real); polar: points x + iy (`on_polar`)
    marks: tuple[Mark, ...]
    grid: PolarGrid | None = None
    title: str = ""


STEADY_FIT = "steady at the fit's speed and ζ"  # the swept fit's dotted curve (its legend row)
NOTES = {
    "few": "too few revolutions in the band",
    "edge": "the peak at the band's edge",
    "no climb": "the phase doesn't climb here",
    "flat": "the phase barely climbs: no critical this sensor sees",
    "no circle": "no circle to fit: the half-power values kept",
    "unstable": "no pole held its frequency over enough orders: pick poles on the diagram",
    "no start": "nothing to start from: no fit found a mode in the band",
    "failed": "the search didn't settle",
}
SWEPT_NOTES = {"edge": "a mode ran to its bound: one the run doesn't drive, or a start too far off"}


@dataclass(frozen=True, eq=False)
class FitData:
    """What a fit needs, copied from the run: plain arrays, so a fit can run off the GUI thread while the run goes
    on. Each leg: its stage, its prepared vectors, its ramp (rpm/s, + up, - down)."""

    legs: tuple[tuple[Stage, rf.Prepared, float], ...]
    band: tuple[float, float]
    sensors: list[int]  # the sensors checked: fitted, and drawn
    criticals: tuple[Critical, ...]
    settling: float  # the band filter's (s); 0: the DFT's vectors
    labels: tuple[str, ...] = ()  # every sensor's name
    angles: tuple[float, ...] = ()  # every sensor's angle (degrees from top, + right), for the circle's polar plot


def fit_data(run: LiveMeasurement, state: MeasureState) -> FitData:
    rates = {Stage.UP: run.setup.accel, Stage.DOWN: -run.setup.decel}
    legs_ = tuple((stage, prepared(run, state, stage), rates[stage]) for stage in legs(state))
    return FitData(
        tuple(g for g in legs_ if g[1].rpm.size),
        band(run, state),
        checked(run, state),
        compatible(run.rotor, run.top).criticals,
        run.setup.settling if state.tracking is Tracking.BAND else 0.0,
        tuple(x.label for x in run.sensors),
        tuple(x.angle for x in run.sensors),
    )


def starts(
    data: FitData, picks: list[Pick] | None = None
) -> tuple[list[tuple[float, float]], list[tuple[Stage, rf.SpeedFit]]]:
    """Where the swept fit starts: the modes LSCF finds in the band (the reader's picks, or its own), each leg's
    paired with the other's nearest and averaged; failing that, half-power on the sensor drawn, averaged over the
    legs. Also each leg's LSCF fit, for the stabilization diagram."""
    lo, hi = data.band
    found: list[list[rf.Found]] = []
    fits: list[tuple[Stage, rf.SpeedFit]] = []
    for stage, p, _ in data.legs:
        f = rf.lscf(p, data.sensors, lo, hi, leg_picks(picks, stage))
        fits.append((stage, f))
        found.append([x for x in f.found if lo <= x.rpm <= hi and 0 < x.zeta < sf.ZETA[1]])
    source = "picks" if picks else "lscf"
    if not any(found):
        source = "half-power"
        found = [rf.half_power(p, data.sensors[0], lo, hi).found for _, p, _ in data.legs]
    base = max(found, key=len, default=[])
    out: list[tuple[float, float]] = []
    for mode in base:
        others = [_nearest(g, mode.rpm) for g in found if g is not base and g]
        group = [mode, *(x for x in others if abs(x.rpm / mode.rpm - 1) < sf.SPAN)]
        out.append((float(np.mean([x.rpm for x in group])), float(np.mean([x.zeta for x in group]))))
    out.sort()
    merged: list[tuple[float, float]] = []
    for rpm, zeta in out:  # two starts within 2 % are one mode
        if merged and rpm / merged[-1][0] - 1 < 0.02:
            continue
        merged.append((rpm, zeta))
    worker.report(SweptStart(source, tuple(merged)))
    return merged, fits


@dataclass(frozen=True)
class SweptStart:
    """Where the swept fit starts, reported before its first step (`worker.report`): "picks" (the reader's),
    "lscf" (LSCF's modes) or "half-power" (LSCF found none); and the modes, (rpm, ζ) each."""

    source: str
    modes: tuple[tuple[float, float], ...]


LEG_WORDS = {"up": "the run-up", "down": "the coast-down", "steady": "the steady run"}
START_WORDS = {"picks": "your picks", "lscf": "LSCF's modes", "half-power": "half-power's peak (LSCF found none)"}


def _speeds(modes: tuple[tuple[float, float], ...]) -> str:
    return ", ".join(number(rpm, 4) for rpm, _ in modes) + " rpm"


def step_text(step: sf.Step | SweptStart) -> str:
    """What the swept fit is doing, in words, as it goes (#705 note 7)."""
    if isinstance(step, SweptStart):
        return (
            f"Starting from {START_WORDS[step.source]}: {_speeds(step.modes)}."
            if step.modes
            else "No mode to start from."
        )
    legs = " and ".join(LEG_WORDS[x] for x in step.legs)
    together = "together" if len(step.legs) > 1 else "alone"
    if step.kind == "legs":
        return (f"Modeling {legs} {together}: each mode stepped through the measured ramp and read by the tracker, "
                f"from {_speeds(step.modes)}.")  # fmt: skip
    if step.kind == "misfit":
        modes = "; ".join(f"{number(rpm, 4)} rpm, ζ {number(100 * z, 2)} %" for rpm, z in step.modes)
        return f"Adjusting each mode's speed, damping and force to {legs}: {modes}. Misfit {number(100 * step.misfit, 2)} %."
    if step.kind == "trying":
        return f"Trying a mode more at {number(step.at, 4)} rpm, where the model misses {legs} most."
    if step.kind == "added":
        return f"Added the mode at {number(step.at, 4)} rpm: misfit {number(100 * step.misfit, 2)} %."
    if step.kind == "refused":
        why = "it barely cut the misfit" if step.why == "gain" else "a mode's damping ran to its bound"
        return f"Not added at {number(step.at, 4)} rpm: {why}."
    if step.kind == "dropped":
        return f"Dropped {_speeds(step.modes)}: its damping ran to a bound, which the band doesn't hold."
    return ""


def step_curves(step: sf.Step, ks: tuple[int, ...] | list[int], labels: list[str]) -> list[Curve]:
    """A misfit step's model of each leg, each sensor, scaled as the Fit plot draws the vectors (the band's largest
    is 1): the fit's running model, drawn while it searches."""
    out = []
    for leg, (r, model) in zip(step.legs, step.curves, strict=True):
        for j, k in enumerate(ks):
            out.append(Curve(f"{labels[k]}, {LEG_WORDS[leg]}, modeled so far", "fit", leg == "down", r, model[:, j]))
    return out


def leg_picks(picks: list[Pick] | None, stage: Stage) -> list[tuple[int, int]] | None:
    """The reader's picks on one leg's diagram, as `rotor_fits` takes them (None: none, the fit chooses)."""
    mine = [(o, i) for leg, o, i in picks or () if leg == stage.value]
    return mine or None


def _nearest(found: list[rf.Found], rpm: float) -> rf.Found:
    return min(found, key=lambda x: abs(x.rpm - rpm))


def swept_fit(
    data: FitData, forcing: sf.Forcing, picks: list[Pick] | None = None
) -> tuple[sf.SweptFit, list[tuple[Stage, rf.SpeedFit]]]:
    """The swept fit on the data's legs (all at once), from `starts`; and each leg's LSCF it started from."""
    begin, lscf = starts(data, picks)
    legs_ = [
        sf.SweptLeg(p.rpm, p.vectors, rate, data.settling, p.weight is rf.Weight.UNBALANCE) for _, p, rate in data.legs
    ]
    return sf.grow(legs_, data.sensors, *data.band, begin, forcing), lscf


def fit_view(run: LiveMeasurement, state: MeasureState, picks: list[Pick] | None = None) -> FitView:
    """The fit on each leg shown over the band, against the critical in it nearest the band's middle."""
    return fit_from(fit_data(run, state), state, picks)


def fit_from(data: FitData, state: MeasureState, picks: list[Pick] | None = None) -> FitView:
    """`fit_view` on the run's copied data: a pure function, for a worker thread.

    LSCF and the swept fit fit the checked sensors together (the stabilization diagram and the curves are that
    fit's); LSCF then, with more than one checked, each alone, as a reference (the swept fit doesn't: each sensor
    alone would run it again, five times over for four sensors, #705 note 11); the single-sensor methods fit each
    alone.
    """
    lo, hi = data.band
    ks = data.sensors
    middle = 0.5 * (lo + hi)
    inside = [x for x in data.criticals if lo <= x.rpm <= hi]
    target = min(inside, key=lambda x: abs(x.rpm - middle)) if inside else None
    aim = target.rpm if target else middle
    labels = data.labels or tuple(f"Sensor {k + 1}" for k in range(max(ks) + 1))
    data_curves: list[Curve] = []
    fits: list[Curve] = []
    rows: list[FitRow] = []
    found: list[rf.Found] = []
    found_names: list[str] = []  # each found shape's leg and sensors, for the MAC tab
    stab: list[StabPoint] = []
    table: list[PoleColumn] = []
    notes: list[str] = []
    misfit = math.nan
    amp_marks: list[Mark] = []  # half-power's, on the amplitude plot
    side_curves: list[Curve] = []  # phase slope's lag, or the circle fit's vectors
    side_marks: list[Mark] = []

    def add_stab(stage: Stage, f: rf.SpeedFit) -> None:
        if f.stabilization is None:
            return
        s = f.stabilization
        used = set(f.chosen)
        for order, poles, status in zip(s.orders, s.poles, s.status):
            for i, (lam, st) in enumerate(zip(poles, status)):
                zeta = -lam.real / abs(lam) if abs(lam) else math.nan
                stab.append(StabPoint(float(lam.imag / TWO_PI * 60.0), order, st.value, float(zeta), stage.value, i,
                                      (order, i) in used))  # fmt: skip
        for col in rf.columns(s):
            if len({o for _, o, _ in col}) < POLE_ROW_ORDERS:  # shorter: picked on the diagram
                continue
            mo, mi = rf.middle(s, col)
            lam = s.pole(mo, mi)
            orders, damped = rf.column_span(s, mo, mi)
            cells = tuple(sorted((o, i, s.status[s.orders.index(o)][i].value) for _, o, i in col))
            table.append(PoleColumn(stage.value, float(lam.imag / TWO_PI * 60.0), float(-lam.real / abs(lam)), orders,
                                    damped, cells, (mo, mi), any((o, i) in used for o, i, _ in cells)))  # fmt: skip

    def best(f: list[rf.Found]) -> rf.Found | None:
        return min(f, key=lambda x: abs(x.rpm - aim), default=None)

    inband = 0.0
    for k in ks:
        for stage, p, _ in data.legs:
            mask = p.band(lo, hi)
            if mask.any():
                inband = max(inband, float(np.abs(p.vectors[mask, k]).max()))
            data_curves.append(
                Curve(f"{labels[k]}, {stage.value.lower()}, measured", sensor_role(k), stage is Stage.DOWN, p.rpm,
                      p.vectors[:, k])
            )  # fmt: skip
    together = state.method in (*rf.POLES, rf.Method.SWEPT)
    groups: list[tuple[str, list[int]]] = []
    if together:
        groups.append((labels[ks[0]] if len(ks) == 1 else f"{len(ks)} together", ks))
    if not together or (len(ks) > 1 and state.method in rf.POLES):
        groups += [(labels[k], [k]) for k in ks]
    for g, (who, group) in enumerate(groups):
        first = g == 0
        if state.method is rf.Method.SWEPT:
            if not data.legs:
                continue
            sw, lscf = swept_fit(dataclasses.replace(data, sensors=group), state.forcing, picks if first else None)
            alone = sw.alone if len(data.legs) > 1 else [sw]
            for (stage, _, _), one in zip(data.legs, alone):  # every mode it found, each leg and both (#705 note 7)
                rows += _every(who, stage.value, one.found, data.criticals)
            if len(data.legs) > 1:
                rows += _every(who, "Both legs", sw.found, data.criticals)
            if first:
                for stage, f in lscf:
                    add_stab(stage, f)
                notes += [SWEPT_NOTES.get(n, NOTES.get(n, n)) for n in sw.notes]
                misfit = sw.misfit
                for (stage, _, _), (r, model) in zip(data.legs, sw.curves):
                    for k in ks:
                        fits.append(
                            Curve(f"{labels[k]}, {stage.value.lower()}, modeled run", "fit", stage is Stage.DOWN, r,
                                  model[:, k])
                        )  # fmt: skip
                if sw.steady is not None:  # the found speed and ζ with no ramp, dotted beside the run's model
                    r, model = sw.steady
                    fits += [
                        Curve(f"{labels[k]}, steady, {STEADY_FIT}", "fit", False, r, model[:, k], True) for k in ks
                    ]
                found = list(sw.found)
                found_names = [f"Both legs, {who}"] * len(found)
            continue
        legs_found: list[rf.Found] = []
        legs_named: list[str] = []
        for stage, p, _ in data.legs:
            f = rf.fit(p, state.method, group, lo, hi, leg_picks(picks, stage) if first else None)
            if state.method in rf.POLES:  # every mode used, the steadiest first: the leg's reading
                if first:
                    add_stab(stage, f)
                if f.curve is not None:
                    for k in ks if first else group:
                        fits.append(
                            Curve(f"{labels[k]}, {stage.value.lower()}, {FIT_NAMES[state.method]}", "fit",
                                  stage is Stage.DOWN, *_column(f.curve, k))
                        )  # fmt: skip
                notes += [NOTES.get(n, n) for n in f.notes]
                used = sorted(zip(f.found, f.spans, f.damped, strict=True), key=lambda t: (-t[2], -t[1]))
                if used:
                    legs_found.append(used[0][0])
                    legs_named.append(f"{stage.value}, {who}")
                for j, (x, span, damped) in enumerate(used if first else used[:1]):  # only the reading compared
                    row = _row(who, stage.value, x, _matched(x, data.criticals) if j == 0 else None, span)
                    rows.append(dataclasses.replace(row, damped=damped))
                if not used:
                    rows.append(_row(who, stage.value, None, target))
                continue
            notes += [NOTES.get(n, n) for n in f.notes]
            if f.inputs is not None:  # what the method read, to draw (#705 note 6)
                k = group[0]
                angle = data.angles[k] if k < len(data.angles) else 0.0
                on_amp, on_side, side = _read(f.inputs, f"{labels[k]}, {stage.value.lower()}", sensor_role(k),
                                              stage is Stage.DOWN, p, k, lo, hi, angle)  # fmt: skip
                amp_marks += on_amp
                side_curves += on_side
                side_marks += side
            if f.curve is not None and (first or not together):
                for k in ks if together else group:
                    fits.append(
                        Curve(f"{labels[k]}, {stage.value.lower()}, {FIT_NAMES[state.method]}", "fit",
                              stage is Stage.DOWN, *_column(f.curve, k))
                    )  # fmt: skip
            if first:
                add_stab(stage, f)
            b = best(f.found)
            if b is not None:
                legs_found.append(b)
                legs_named.append(f"{stage.value}, {who}")
            rows.append(_row(who, stage.value, b, target))
        if len(legs_found) == 2 and len(data.legs) == 2:
            a, b2 = legs_found
            rows.append(_row(who, "Mean", rf.Found(0.5 * (a.rpm + b2.rpm), 0.5 * (a.zeta + b2.zeta), a.shape), target))
        if first:
            found = legs_found
            found_names = legs_named
    if target is not None:  # every critical in the band, the one it centers on first
        for e in [target, *sorted((c for c in inside if c is not target), key=lambda c: c.rpm)]:
            rows.append(FitRow("", "Exact", e.rpm, e.zeta, math.nan, math.nan))
    top = inband or 1.0  # the band's largest is 1: outside it, a weighted slow roll may stand far higher
    data_curves = [dataclasses.replace(c, values=c.values / top) for c in data_curves]
    fits = [dataclasses.replace(c, values=c.values / top) for c in fits]
    amp_marks = [dataclasses.replace(m, y=m.y / top) for m in amp_marks]
    method_view = None
    if state.method is rf.Method.PHASE_SLOPE and side_curves:
        method_view = MethodView("lag", tuple(side_curves), tuple(side_marks), title="Phase lag over the band")
    elif state.method is rf.Method.CIRCLE and side_curves:
        side_curves = [dataclasses.replace(c, values=c.values / top) for c in side_curves]
        side_marks = [dataclasses.replace(m, x=m.x / top, y=m.y / top) for m in side_marks]
        reach = max(float(np.abs(c.values).max()) for c in side_curves if c.values.size)
        zeros = [(data.angles[k], labels[k], sensor_role(k)) for k in ks if k < len(data.angles)]
        method_view = MethodView("polar", tuple(side_curves), tuple(side_marks), polar_grid(reach, zeros),
                                 "The band's vectors, and each circle fitted")  # fmt: skip
    note = "" if target is not None else "No critical speed in the band: widen it."
    if math.isfinite(misfit):
        note += (" " if note else "") + f"The model misses the vectors by {number(100 * misfit, 2)} %."
    if notes:
        note += (" " if note else "") + "; ".join(dict.fromkeys(notes)).capitalize() + "."
    return FitView(
        tuple(ks),
        tuple(data_curves),
        tuple(fits),
        tuple(rows),
        tuple(stab),
        (lo, hi),
        tuple(found),
        note,
        misfit,
        pole_table=tuple(table),
        marks=tuple(amp_marks),
        method=method_view,
        found_names=tuple(found_names),
    )


def band_text(settling: float) -> str:
    """The band filter's bandwidth beside its settling time: how far from 1X it still passes half the power."""
    return f"±{number(60.0 * rm.band_width(settling), 2)} rpm"


def fit_axis(state: MeasureState) -> str:
    """The Fit plot's axis, saying what was done to the 1X vectors before fitting (#705 note 6: not "prepared")."""
    done = ["1X ÷ Ω²" if state.weight is rf.Weight.UNBALANCE else "1X"]
    if state.compensate:
        done.append("slow roll off")
    return ", ".join(done) + " (the band's largest 1)"


TANGENT_REACH = 3.0  # phase slope's tangent drawn this many of its fitted spans wide


def _read(
    got: rf.Inputs, name: str, role: str, dashed: bool, p: rf.Prepared, k: int, lo: float, hi: float, angle: float
) -> tuple[list[Mark], list[Curve], list[Mark]]:
    """What a single-sensor method read off one sensor's leg, as marks: on the amplitude plot (half-power's peak,
    its peak/√2 line and half-power speeds), and the side plot's curve and marks (phase slope's lag, its steepest
    point and tangent; the circle fit's vectors on a polar plot, the points it used, its circle, center and Ω_n)."""
    amp: list[Mark] = []
    curves: list[Curve] = []
    side: list[Mark] = []
    one = np.array
    if got.peak is not None:
        r0, m0 = got.peak
        level = m0 / math.sqrt(2.0)
        n1, n2 = got.half
        amp.append(Mark(f"{name}: the peak", role, dashed, one([r0]), one([m0]), dots=True))
        amp.append(Mark(f"{name}: peak/√2", role, dashed, one([n1 if n1 is not None else r0,
                                                                n2 if n2 is not None else r0]), one([level, level])))  # fmt: skip
        for n in (n1, n2):
            if n is not None:
                amp.append(Mark(f"{name}: a half-power speed", role, dashed, one([n, n]), one([0.0, level])))
    band = p.band(lo, hi)
    if got.steep is not None and got.window is not None:
        r = p.rpm[band]
        lag = rf.lag_degrees(p.vectors[band, k])
        curves.append(Curve(f"{name}, lag", role, dashed, r, lag.astype(complex)))
        r0, lag0, slope = got.steep
        half = 0.5 * TANGENT_REACH * (got.window[1] - got.window[0])
        side.append(Mark(f"{name}: the steepest climb", role, dashed, one([r0]), one([lag0]), dots=True))
        side.append(Mark(f"{name}: its slope", role, dashed, one([r0 - half, r0 + half]),
                         one([lag0 - slope * half, lag0 + slope * half])))  # fmt: skip
        ends = one(got.window)
        side.append(Mark(f"{name}: the span fitted", role, dashed, ends, lag0 + slope * (ends - r0), dots=True))
    if got.points is not None and got.circle is not None:
        curves.append(Curve(f"{name}, vectors", role, dashed, p.rpm[band], on_polar(p.vectors[band, k], angle)))
        pts = on_polar(got.points, angle)
        side.append(Mark(f"{name}: the points fitted", role, dashed, pts.real, pts.imag, dots=True))
        center, radius = got.circle
        ring = on_polar(center + radius * np.exp(1j * np.linspace(0.0, 2 * np.pi, 97)), angle)
        side.append(Mark(f"{name}: its circle", role, dashed, ring.real, ring.imag))
        c = on_polar(np.array([center]), angle)
        side.append(Mark(f"{name}: its center", role, dashed, c.real, c.imag, dots=True))
        if got.resonance is not None:
            q = on_polar(np.array([got.resonance]), angle)
            side.append(Mark(f"{name}: at its Ω_n", role, dashed, q.real, q.imag, dots=True))
    return amp, curves, side


@dataclass(frozen=True)
class KeptFit:
    """A fit kept to compare with later ones (#705 step 4): what it was measured and fitted with, and its rows."""

    label: str  # "Kept 1"
    setup: str  # in words: the system, the probes, the ramps, the tracker, the method, its weight, sensors and band
    rows: tuple[FitRow, ...]  # the sensors fitted together (or the first one alone): each leg, and their mean


def setup_text(run: LiveMeasurement, state: MeasureState, fv: FitView) -> str:
    """What a fit was measured and fitted with, in words, to tell kept fits apart."""
    s = run.setup
    system = (
        f"single mode at {number(state.fn, 4)} rpm, ζ {number(state.zeta, 3)} %, {state.drive.value.lower()}"
        if state.system is System.SINGLE
        else f"rotor to {number(run.top, 5)} rpm, probes {state.layout.value}"
    )
    tracker = state.tracking.value + (f" ({number(s.settling, 3)} s)" if state.tracking is Tracking.BAND else "")
    names = [run.sensors[k].label for k in fv.sensors]
    sensors = names[0] if len(names) == 1 else f"{len(names)} sensors ({', '.join(names)})"
    extras = [x for x, on in (("compensated", state.compensate), ("integrated", state.integrate)) if on]
    method = state.method.value + (f", {state.forcing.value.lower()}" if state.method is rf.Method.SWEPT else "")
    parts = [
        system[:1].upper() + system[1:],  # not capitalize(): it lowers the rest ("45°l")
        f"up {number(s.accel, 4)} rpm/s, down {number(s.decel, 4)} rpm/s",
        f"noise {number(state.noise, 3)} µm",
        tracker,
        method,
        f"weight {state.weight.value}",
        sensors,
        f"band {number(fv.band[0], 4)} to {number(fv.band[1], 4)} rpm",
        *extras,
    ]
    return "; ".join(parts) + "."


def keep(run: LiveMeasurement, state: MeasureState, fv: FitView, n: int) -> KeptFit:
    """The fit as it stands, kept as `Kept n`: its first sensors' rows (the global fit, or the first sensor's)."""
    first = next((r.who for r in fv.rows if r.leg != "Exact"), "")
    rows = tuple(r for r in fv.rows if r.who == first and r.leg != "Exact")
    return KeptFit(f"Kept {n}", setup_text(run, state, fv), rows)


FIT_NAMES = {rf.Method.LSRF: "LSRF fit", rf.Method.LSCF: "LSCF fit"}  # the methods that draw a curve


def _column(curve: tuple[np.ndarray, np.ndarray], k: int) -> tuple[np.ndarray, np.ndarray]:
    return curve[0], curve[1][:, k]


def _row(who: str, leg: str, f: rf.Found | None, target, orders: int = 0) -> FitRow:
    if f is None:
        return FitRow(who, leg, math.nan, math.nan, math.nan, math.nan, orders)
    if target is None:
        return FitRow(who, leg, f.rpm, f.zeta, math.nan, math.nan, orders)
    return FitRow(who, leg, f.rpm, f.zeta, f.rpm / target.rpm - 1, f.zeta / target.zeta - 1, orders)


def _every(who: str, leg: str, found: list[rf.Found], criticals: tuple[Critical, ...]) -> list[FitRow]:
    """A row for each mode found, by speed, each against the exact critical it matches (none: a mode of the fit's
    own); a row with nothing found if none."""
    if not found:
        return [_row(who, leg, None, None)]
    return [_row(who, leg, x, _matched(x, criticals)) for x in sorted(found, key=lambda x: x.rpm)]


def _matched(f: rf.Found, criticals: tuple[Critical, ...]) -> Critical | None:
    """The exact critical nearest a found mode, within `identification.MATCH_FREQ` of it (None: no mode of the
    rotor's there, a computational one)."""
    near = min(criticals, key=lambda c: abs(c.rpm - f.rpm), default=None)
    return near if near is not None and abs(near.rpm / f.rpm - 1) <= ident.MATCH_FREQ else None


# ------------------------------------------------------------------ the MAC
@dataclass(frozen=True)
class MacView:
    curves: tuple[Curve, ...]  # each exact mode's MAC against the speed (real values), each leg
    shapes: tuple[tuple[str, np.ndarray], ...]  # each found shape's MAC with each exact mode at its critical
    modes: tuple[str, ...]  # the exact modes' names: every mode with a critical in the run
    note: str
    found_at: tuple[tuple[float, str], ...] = ()  # each found shape's speed (rpm) and name, marked on the chart
    auto: np.ndarray | None = None  # the modes' AutoMAC at the checked sensors (N, N); None: under two sensors
    sensors: str = ""  # the sensors every MAC here is read at, in words


WHIRL = 0.3  # a mode whirls forward above this whirl ratio, backward below its negative, else on a straight line


def _mode_name(j: int, hz: float, whirl: float) -> str:
    kind = "forward" if whirl > WHIRL else "backward" if whirl < -WHIRL else "straight-line"
    return f"Mode {j + 1} ({kind}, {number(hz * 60, 4)} rpm at the critical)" if hz else f"Mode {j + 1}"


@lru_cache(maxsize=8)
def exact_grid(rotor: Rotor, sensors: tuple[rm.Sensor, ...], top_rpm: float) -> rf.ExactGrid:
    """The exact modes on the run's speed grid, solved once a rotor, sensors and top speed (#705: the MAC tab solved
    them again each redraw)."""
    c = compatible(rotor, top_rpm)
    grid = rf.grid_speeds(top_rpm, [x.rpm for x in c.criticals])
    return rf.exact_grid(_assembly(rotor), sensors, grid, rf.MAC_BRANCHES)


def _in_run(run: LiveMeasurement) -> list[Critical]:
    """The criticals the run passes through, by speed: the modes the MAC tab compares with."""
    c = compatible(run.rotor, run.top)
    return sorted((x for x in c.criticals if x.rpm <= run.top and x.branch < rf.MAC_BRANCHES), key=lambda x: x.rpm)


def _sensors_text(names: list[str]) -> str:
    return names[0] if len(names) == 1 else " and ".join([", ".join(names[:-1]), names[-1]])


def mac_view(
    run: LiveMeasurement, state: MeasureState, found: tuple[rf.Found, ...] = (), names: tuple[str, ...] = ()
) -> MacView:
    """The measured vectors' MAC with each exact mode the run passes against the speed, each found shape's at its
    critical (`names`: each one's leg), and the modes' AutoMAC: all at the checked sensors, like with like (#705
    note 13). The exact modes are read off a grid solved once (`exact_grid`), denser near the criticals."""
    ks = checked(run, state)
    words = _sensors_text([run.sensors[k].label for k in ks])
    crit = _in_run(run)
    branches = max((x.branch for x in crit), default=0) + 1
    by_branch = {x.branch: x for x in crit}
    modes = tuple(
        _mode_name(j, by_branch[j].hz if j in by_branch else 0.0, by_branch[j].whirl if j in by_branch else 0.0)
        for j in range(branches)
    )
    grid = exact_grid(run.rotor, run.sensors, run.top)
    curves = []
    for stage in legs(state):
        p = prepared(run, state.with_(integrate=True), stage)
        if not p.rpm.size:
            continue
        m = rf.mac_on_grid(grid, p, ks)
        for j in range(branches):
            curves.append(Curve(f"{modes[j]}, {stage.value.lower()}", f"mass.{j % 4}", stage is Stage.DOWN, m.rpm,
                                m.mac[:, j].astype(complex)))  # fmt: skip
    a = _assembly(run.rotor)
    shapes, found_at = [], []
    for i, f in enumerate(found):
        if f is None:
            continue
        name = f"{names[i] if i < len(names) else 'Found'}, at {number(f.rpm, 4)} rpm"
        shapes.append((name, rf.shape_mac(a, run.sensors, f, branches)))
        found_at.append((float(f.rpm), name))
    auto = rf.auto_mac(a, run.sensors, [by_branch[j] for j in sorted(by_branch)], ks) if len(ks) > 1 else None
    note = (
        f"Every MAC here is read at the checked sensors ({words}): 1, the same shape there; 0, nothing alike. The "
        "curves: the measured vectors at each speed against each exact mode at that speed, a curve a leg. The first "
        "table: each shape a fit found (its leg, at its speed: the marks on the chart) against each exact mode at its "
        "critical. The second: the exact modes against each other, how far these sensors tell them apart (off the "
        "diagonal near 1, two modes they can't). Forward and backward: the shaft whirls round with the rotation or "
        "against it; straight-line: its orbit is a line, the mode moving it to and fro along one direction, as on "
        "supports stiffer one way than the other."
    )
    if len(ks) < 2:
        note = (
            f"One sensor checked ({words}): any shape matches any mode at one sensor, every MAC is 1 or nothing. Check "
            "two or more to compare shapes."
        )
    return MacView(tuple(curves), tuple(shapes), modes, note, tuple(found_at), auto, words)


@dataclass(frozen=True)
class KeptMac:
    """A MAC against the speed kept to compare with another probe layout's (#705 step 4)."""

    layout: str  # its probes, in words
    curves: tuple[Curve, ...]  # each exact mode's MAC, the first leg shown


def kept_text(k: KeptFit) -> str:
    """Said when a fit is kept (#705 note 8)."""
    return (f"Kept as {k.label}: {k.setup}. Its rows sit at the top of the table, muted; change the method, the "
            "tracker, the band or the run and set the next fit beside it.")  # fmt: skip


def layout_name(state: MeasureState) -> str:
    """The probes' layout in words: a custom pair by its first bearing's angles."""
    if state.layout is Layout.CUSTOM:
        a, b = state.angles[0] if state.angles else rm.DIAGONAL
        return f"Probes at {number(a, 3)}° and {number(b, 3)}°"
    return state.layout.value


def keep_mac(mv: MacView, state: MeasureState) -> KeptMac:
    """The MAC shown, kept under its layout's name: the first leg's curves (the coast-down's when only it's shown)."""
    first = [c for c in mv.curves if not c.dashed] or list(mv.curves)
    name = layout_name(state)
    return KeptMac(
        name, tuple(dataclasses.replace(c, label=f"{c.label.rsplit(',', 1)[0]}, {name} (kept)") for c in first)
    )


# ------------------------------------------------------------------ in words
def readout(run: LiveMeasurement, state: MeasureState) -> str:
    """The stage, the speed, and the bearing's sensors' latest 1X."""
    text = f"{run.stage.value}: {number(run.rpm, 4)} rpm."
    leg = run.legs[-1] if run.legs else None
    if leg is not None and leg.dft:
        V = leg.dft[-1]
        parts = []
        for k in bearing_sensors(run, shown_bearing(run, state)):
            s = run.sensors[k]
            u, scale = unit(s, integrate=False)
            parts.append(
                f"{s.label} {number(abs(V[k]) * scale, 3)} {u} ∠{number(-math.degrees(cmath.phase(V[k])) % 360, 3)}°"
            )
        text += " 1X now: " + ", ".join(parts) + "."
    if run.finished:
        text += " The run is done: Reset to run it again."
    return text

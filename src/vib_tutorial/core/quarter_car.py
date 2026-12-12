"""A quarter-car on a rough road: ride comfort, road holding and suspension travel from the road's PSD.

The *Quarter-car* page. The body (sprung mass m_s) rides on the suspension (k_s, c_s) over the wheel (unsprung
m_u), which rides on the tire (k_t) over the road's height z_r(t). The road is an ISO 8608 class: a displacement
PSD in space G_d(n) = G_d(n₀)(n/n₀)^−2 (n in cycles/m, n₀ = 0.1), so at speed v its height's PSD in time is
G_d(f/v)/v and its vertical velocity is white. Each output's PSD is |H(f)|² G_z(f) (`response`) and its RMS the
square root of the area, worked out on a grid packed round the two modes (body bounce and wheel hop). `tradeoff`
sweeps the damper (and the spring) for the classic conflict between comfort and grip. `drive` synthesizes a road
with that PSD and steps the car over it by the exact FOH update, as a check. `HalfCar` is half a car (a bicycle
model): the body in bounce and pitch over two wheels, its rear wheel on the front's road a wheelbase later
(`view_models/live_car.py` drives it live, on a `LaidRoad`: the road laid knot by knot as it goes, its PSD
`road_psd`); at a dynamic index of 1 its ends bounce apart (`HalfCar.ends`).

Working on it
-------------
The road is ISO 8608's, the transfer in closed form, `drive` by the FOH update. `HalfCar.matrices` builds M, C, K
from the suspensions' stretches (Eᵀ diag(k) E); `tests/test_live_car.py` checks its body's modes against `ends`.
"""

from __future__ import annotations

import enum
import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np
import scipy.signal
import scipy.special

from .foh import respond
from .model import second_order

TWO_PI = 2.0 * math.pi
G = 9.80665
N0 = 0.1  # cycles/m, ISO 8608's reference spatial frequency
# ISO 8608 classes: G_d(n₀), the geometric mean of each class's range (m³)
CLASSES = {c: 16e-6 * 4.0**i for i, c in enumerate("ABCDEFGH")}
CLASS_NAMES = tuple(CLASSES)
BAND = (0.05, 60.0)  # Hz, the band the RMS values are integrated over
GRID = 3000
DS = 0.05  # m between a laid road's knots
LOW_N = 0.01  # cycles/m: a laid road's long waves cut below this (100 m)


class Output(enum.Enum):
    BODY = "Body acceleration"
    TRAVEL = "Suspension travel"
    TYRE = "Dynamic tire load"


OUTPUTS = tuple(Output)


@dataclass(frozen=True)
class Car:
    sprung: float = 300.0  # kg, a quarter of the body
    unsprung: float = 40.0  # kg, wheel, brake, half the axle
    spring: float = 20e3  # N/m
    damper: float = 1.5e3  # N·s/m
    tyre: float = 200e3  # N/m

    @property
    def weight(self) -> float:
        """The tire's static load (N)."""
        return (self.sprung + self.unsprung) * G

    def matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """M, C, K for q = [x_body, x_wheel] (up, from rest)."""
        M = np.diag([self.sprung, self.unsprung])
        C = self.damper * np.array([[1.0, -1.0], [-1.0, 1.0]])
        K = np.array([[self.spring, -self.spring], [-self.spring, self.spring + self.tyre]])
        return M, C, K

    def modes(self) -> tuple[float, float]:
        """The undamped body-bounce and wheel-hop frequencies (Hz)."""
        M, _, K = self.matrices()
        w2 = np.sort(np.linalg.eigvals(np.linalg.solve(M, K)).real)
        return float(np.sqrt(w2[0]) / TWO_PI), float(np.sqrt(w2[1]) / TWO_PI)

    def body_zeta(self) -> float:
        """The body's damping ratio on the suspension alone (wheel held): c / 2√(k_s m_s)."""
        return self.damper / (2 * math.sqrt(self.spring * self.sprung))


@dataclass(frozen=True)
class HalfCar:
    """Half a car, a bicycle model: the body (mass m, pitch inertia J = m r² about its center of mass G) on a front
    suspension a ahead of G and a rear one b behind it, each over its wheel and tire. q = [x_G, θ, x_f, x_r]: G's
    rise, the pitch (nose up), each wheel's rise, from rest. The body above an axle rises x_G + aθ (front) or
    x_G − bθ (rear). r² = ab by default: the dynamic index r²/ab is 1, so the body's two ends bounce apart, each
    on its own spring (`ends`); the front softer than the rear, as Olley's flat ride has it."""

    mass: float = 600.0  # kg: half the body (one front corner and one rear)
    front: float = 1.2  # m, a: G to the front axle
    rear: float = 1.4  # m, b: G to the rear axle
    index: float = 1.0  # the dynamic index r²/ab
    spring_f: float = 18e3  # N/m
    spring_r: float = 22e3
    damper_f: float = 1.5e3  # N·s/m
    damper_r: float = 1.5e3
    wheel: float = 40.0  # kg, each unsprung mass
    tyre: float = 200e3  # N/m, each tire

    @property
    def wheelbase(self) -> float:
        return self.front + self.rear

    @property
    def inertia(self) -> float:
        """J = m r², r² = index × a b (kg·m²)."""
        return self.mass * self.index * self.front * self.rear

    @property
    def weights(self) -> tuple[float, float]:
        """Each tire's static load (N): its share of the body by the lever rule, and its wheel."""
        L = self.wheelbase
        return (self.mass * self.rear / L + self.wheel) * G, (self.mass * self.front / L + self.wheel) * G

    def pieces(self) -> np.ndarray:
        """Each suspension's stretch, body above the axle minus the wheel: s = E q (2 × 4)."""
        a, b = self.front, self.rear
        return np.array([[1.0, a, -1.0, 0.0], [1.0, -b, 0.0, -1.0]])

    def matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """M, C, K and the inputs' matrix (4 × 2: the tires pressed by the road's heights under the front and rear
        wheels), for q = [x_G, θ, x_f, x_r]."""
        E = self.pieces()
        M = np.diag([self.mass, self.inertia, self.wheel, self.wheel])
        C = E.T @ np.diag([self.damper_f, self.damper_r]) @ E
        K = E.T @ np.diag([self.spring_f, self.spring_r]) @ E + np.diag([0.0, 0.0, self.tyre, self.tyre])
        inputs = np.array([[0.0, 0.0], [0.0, 0.0], [self.tyre, 0.0], [0.0, self.tyre]])
        return M, C, K, inputs

    def modes(self) -> np.ndarray:
        """The four undamped frequencies (Hz), lowest first: bounce and pitch (or each end's), then the wheels'."""
        M, _, K, _ = self.matrices()
        w2 = np.sort(np.linalg.eigvals(np.linalg.solve(M, K)).real)
        return np.sqrt(np.clip(w2, 0.0, None)) / TWO_PI

    def ends(self) -> tuple[float, float]:
        """Each end's frequency on its own spring, over a rigid tire (Hz): the share of the body over the axle,
        m b/L at the front and m a/L at the rear, the springs in series with the tires. Exact for the body's
        modes when the dynamic index is 1 and the wheels are held."""
        L = self.wheelbase
        rate_f = self.spring_f * self.tyre / (self.spring_f + self.tyre)
        rate_r = self.spring_r * self.tyre / (self.spring_r + self.tyre)
        return (
            math.sqrt(rate_f / (self.mass * self.rear / L)) / TWO_PI,
            math.sqrt(rate_r / (self.mass * self.front / L)) / TWO_PI,
        )


@dataclass(frozen=True)
class Road:
    grade: str = "C"
    speed: float = 20.0  # m/s

    @property
    def gd0(self) -> float:
        return CLASSES[self.grade]

    def psd(self, f: np.ndarray) -> np.ndarray:
        """The road height's one-sided PSD in time (m²/Hz) at f: G_d(f/v)/v = G_d(n₀) n₀² v / f²."""
        f = np.asarray(f, dtype=float)
        return self.gd0 * N0 * N0 * self.speed / (f * f)


def transfer(car: Car, f: np.ndarray) -> dict[Output, np.ndarray]:
    """Each output per unit road height, at f (Hz): body acceleration (m/s² per m), travel x_b − x_w (m/m), and
    the tire's dynamic load k_t (z_r − x_w) (N/m, positive pressing harder). The 2 × 2 solve in closed form."""
    w = TWO_PI * np.asarray(f, dtype=float)
    a11 = car.spring - w * w * car.sprung + 1j * w * car.damper
    a12 = -car.spring - 1j * w * car.damper
    a22 = car.spring + car.tyre - w * w * car.unsprung + 1j * w * car.damper
    det = a11 * a22 - a12 * a12
    xb, xw = -a12 * car.tyre / det, a11 * car.tyre / det
    return {Output.BODY: -w * w * xb, Output.TRAVEL: xb - xw, Output.TYRE: car.tyre * (1 - xw)}


def grid(car: Car) -> np.ndarray:
    """Frequencies over BAND, packed round the two modes."""
    f = [np.geomspace(*BAND, GRID)]
    for fn in car.modes():
        f.append(fn * np.geomspace(0.5, 2.0, 400))
    g = np.unique(np.concatenate(f))
    return g[(g >= BAND[0]) & (g <= BAND[1])]


@dataclass(frozen=True)
class Response:
    f: np.ndarray
    psd: dict[Output, np.ndarray]
    rms: dict[Output, float]
    weight: float

    @property
    def load_ratio(self) -> float:
        """σ of the dynamic tire load over the static load."""
        return self.rms[Output.TYRE] / self.weight

    @property
    def lift_probability(self) -> float:
        """P(dynamic load < −static load): the tire leaving the road, Gaussian."""
        return 0.5 * float(scipy.special.erfc(1 / (math.sqrt(2) * self.load_ratio)))


def response(car: Car, road: Road) -> Response:
    f = grid(car)
    Gz = road.psd(f)
    H = transfer(car, f)
    psd = {o: np.abs(h) ** 2 * Gz for o, h in H.items()}
    rms = {o: float(math.sqrt(np.trapezoid(p, f))) for o, p in psd.items()}
    return Response(f, psd, rms, car.weight)


@dataclass(frozen=True)
class Tradeoff:
    """For each spring (rows) and damper (columns): the RMS body acceleration, tire load ratio and travel."""

    springs: np.ndarray
    dampers: np.ndarray
    body: np.ndarray
    tyre: np.ndarray
    travel: np.ndarray


def tradeoff(car: Car, road: Road, springs: np.ndarray, dampers: np.ndarray) -> Tradeoff:
    shape = (len(springs), len(dampers))
    body, tyre, travel = np.empty(shape), np.empty(shape), np.empty(shape)
    f = np.geomspace(*BAND, 1200)
    for i, k in enumerate(springs):
        for j, c in enumerate(dampers):
            variant = replace(car, spring=float(k), damper=float(c))
            fg = np.unique(np.concatenate([f, *(fn * np.geomspace(0.6, 1.6, 120) for fn in variant.modes())]))
            H = transfer(variant, fg)
            G_ = road.psd(fg)
            body[i, j] = math.sqrt(np.trapezoid(np.abs(H[Output.BODY]) ** 2 * G_, fg))
            tyre[i, j] = math.sqrt(np.trapezoid(np.abs(H[Output.TYRE]) ** 2 * G_, fg)) / variant.weight
            travel[i, j] = math.sqrt(np.trapezoid(np.abs(H[Output.TRAVEL]) ** 2 * G_, fg))
    return Tradeoff(np.asarray(springs), np.asarray(dampers), body, tyre, travel)


def best_damper(car: Car, road: Road, output: Output, dampers: np.ndarray) -> float:
    """The damper (on the grid) that minimizes the output's RMS."""
    t = tradeoff(car, road, np.array([car.spring]), dampers)
    values = {Output.BODY: t.body, Output.TYRE: t.tyre, Output.TRAVEL: t.travel}[output][0]
    return float(dampers[int(np.argmin(values))])


@dataclass(frozen=True)
class Drive:
    t: np.ndarray
    road: np.ndarray  # m
    body: np.ndarray  # m/s²
    travel: np.ndarray  # m
    tyre: np.ndarray  # N
    body_x: np.ndarray  # m, up from rest
    wheel_x: np.ndarray  # m


def road_profile(road: Road, duration: float, fs: float, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(t, z_r): a road height with the PSD over BAND, random phases on lines 1/duration apart."""
    n = round(duration * fs)
    n += n % 2
    f = np.arange(n // 2 + 1) * fs / n
    psd = np.zeros_like(f)
    inside = (f >= BAND[0]) & (f <= BAND[1])
    psd[inside] = road.psd(f[inside])
    amp = np.sqrt(2 * psd * fs / n)
    rng = np.random.default_rng(seed)
    z = np.fft.irfft(amp * np.exp(1j * rng.uniform(0, TWO_PI, f.size)) * n / 2, n)
    return np.arange(n) / fs, z


def drive(car: Car, road: Road, duration: float = 60.0, fs: float = 400.0, seed: int = 1) -> Drive:
    """The car over a synthesized road, by the exact FOH update (the road linear between samples)."""
    t, z = road_profile(road, duration, fs, seed)
    M, C, K = car.matrices()
    A, B = second_order(M, C, K, inputs=np.array([0.0, car.tyre]))
    # start on the road's steady state at its first height (both masses lifted by z[0])
    states = respond(A, B, 1.0 / fs, z, np.array([z[0], z[0], 0.0, 0.0]))
    acc = states @ A[2].T + B[2, 0] * z
    x, w = states[:, 0], states[:, 1]
    return Drive(t, z, acc, x - w, car.tyre * (z - w), x, w)


# ------------------------------------------------------------------ a road laid as a car drives
def road_sigma(grade: str) -> float:
    """The knots' innovation: the slope's one-sided PSD 4π² G_d(n₀) n₀² (per cycle/m), over DS: σ² = S DS / 2."""
    return math.sqrt(4.0 * math.pi**2 * CLASSES[grade] * N0 * N0 * DS / 2.0)


RHO = math.exp(-TWO_PI * LOW_N * DS)  # the knots' memory, knot to knot


def road_psd(grade: str, speed: float, f: np.ndarray) -> np.ndarray:
    """The road height's one-sided PSD in time (m²/Hz) under a wheel at `speed`, as the run lays it: the knots'
    first-order process 2h σ² / |1 − ρ e^{−iωh}|², h = DS/v, times its linear interpolation's sinc⁴(f h). Below the
    knots' rate it is ISO's G_d(n₀) n₀² v / (f² + (v n_lo)²)."""
    f = np.asarray(f, dtype=float)
    h = DS / speed
    s = road_sigma(grade)
    return 2.0 * h * s * s / np.abs(1.0 - RHO * np.exp(-1j * TWO_PI * f * h)) ** 2 * np.sinc(f * h) ** 4


class LaidRoad:
    """The road laid down as a car drives (`view_models/live_car.py`): knots `DS` apart, a first-order process in
    distance (`RHO` knot to knot) whose slope is white: `take(count)` gives the next knots' heights."""

    def __init__(self, grade: str = "C", seed: int = 1) -> None:
        self.grade = grade
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.z = 0.0
        self.extra: deque[float] = deque()  # a bump's heights, knot by knot, still to lay

    def take(self, count: int) -> np.ndarray:
        e = self.rng.standard_normal(count) * road_sigma(self.grade)
        out, _ = scipy.signal.lfilter([1.0], [1.0, -RHO], e, zi=[RHO * self.z])
        self.z = float(out[-1])
        for k in range(min(count, len(self.extra))):
            out[k] += self.extra.popleft()
        return out

    def lay_bump(self, height: float, length: float, ahead: int = 0) -> None:
        """A 1 − cos bump `height` high over `length` m, starting `ahead` knots on."""
        knots = max(2, round(length / DS))
        bump = 0.5 * height * (1.0 - np.cos(TWO_PI * np.arange(knots + 1) / knots))
        lay = [0.0] * ahead + list(bump)
        for k, v in enumerate(lay):
            if k < len(self.extra):
                self.extra[k] += v
            else:
                self.extra.append(v)

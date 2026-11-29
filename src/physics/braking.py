"""Braking with wheel dynamics: brake pressure in, slip as a state.

    m v'  = -F - k v^2 - m g sin(grade)
    I w'  =  R F - Kb p
    F     =  m g cos(grade) mu(s) sqrt(1 - (a_y / (g D))^2),   s = 1 - R w / v

Line pressure follows the commanded pressure with a first-order lag `tau`. The
tyre force depends on slip and cornering only: slow brakes delay the torque, so
they delay the slip. All four wheels are lumped into one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from src.physics.wheel import DEFAULTS, PACEJKA_DRY, mu_pacejka

CAR = {**DEFAULTS, "R": 0.30, "I": 4.0, "Kb": 40.0}   # m, kg m^2, N m / bar
P_MAX = 160.0            # bar
V_STOP = 3.0             # m/s; slip is ill-defined near standstill
DT_LOG, SUBSTEPS = 0.01, 20

SENSOR_NOISE = {"v": 0.15, "w": 0.3, "p": 1.0, "ay": 0.15}   # m/s, rad/s, bar, m/s^2


@dataclass(frozen=True)
class Tyre:
    """Friction = mu(s) * lat(a_y)."""
    name: str
    mu: callable
    lat: callable

    def __call__(self, s, a_y):
        return self.mu(s) * self.lat(a_y)

    @cached_property
    def peak_mu(self) -> float:
        return self.peak[1]

    @property
    def peak(self) -> tuple[float, float]:
        s = np.linspace(0.0, 0.4, 4001)
        m = self.mu(s)
        i = int(np.argmax(m))
        return float(s[i]), float(m[i])


def _ellipse(a_y, limit: float, power: float):
    x = np.clip(np.abs(np.asarray(a_y, dtype=float)) / limit, 0.0, 1.0)
    return (1.0 - x ** power) ** (1.0 / power)


# The formula the grey-box fit assumes, and one it does not: Burckhardt's wet-asphalt
# curve with a squarer friction limit that cornering reaches first.
TEXTBOOK = Tyre("textbook", lambda s: mu_pacejka(s, **PACEJKA_DRY),
                lambda a: _ellipse(a, DEFAULTS["g"] * PACEJKA_DRY["D"], 2.0))
OFF_FORMULA = Tyre("off-formula", lambda s: 0.857 * (1 - np.exp(-33.822 * np.asarray(s, dtype=float))) - 0.347 * np.asarray(s, dtype=float),
                   lambda a: _ellipse(a, 6.8, 3.0))


def ay_range(tyre: Tyre) -> float:
    """Largest lateral acceleration the calibration runs reach, m/s^2."""
    return 7.0 if tyre is TEXTBOOK else 6.0


@dataclass
class Plan:
    """What the driver and the road do in one run.

    Give either `pressure(t)` (bar) or `slip_ref(t)`; the second runs a slip
    controller, as ABS does.
    """
    v0: float
    a_y: callable
    pressure: callable | None = None
    slip_ref: callable | None = None
    tau: float = 0.02
    grade: float = 0.0
    wind: float = 0.0
    pad: float = 1.0          # scales Kb: 0.8 is a faded pad
    t_final: float = 5.0


@dataclass
class Run:
    t: np.ndarray
    v: np.ndarray
    w: np.ndarray
    p: np.ndarray
    ay: np.ndarray
    F: np.ndarray
    s: np.ndarray
    tau: float = 0.0
    meta: dict = field(default_factory=dict)


def simulate(plan: Plan, tyre=TEXTBOOK, kb: float = CAR["Kb"], car: dict = CAR) -> Run:
    """RK4 at 0.5 ms, logged at 100 Hz until the car slows to V_STOP."""
    m, g, k, R, I = car["m"], car["g"], car["k"], car["R"], car["I"]
    N = m * g * np.cos(plan.grade)
    kb = kb * plan.pad
    dt = DT_LOG / SUBSTEPS
    x = np.array([plan.v0, plan.v0 / R, 0.0])
    integral = 0.0
    log = []

    def force(v, w, ay):
        return N * float(tyre(min(max(1.0 - R * w / v, 0.0), 1.0), ay))

    def rhs(x, cmd, ay):
        v, w, p = x
        F = force(v, w, ay)
        wd = (R * F - kb * p) / I
        if w <= 0.0 and wd < 0.0:
            wd = 0.0
        vd = -F / m - (k / m) * (v + plan.wind) ** 2 - g * np.sin(plan.grade)
        return np.array([vd, wd, (cmd - p) / plan.tau])

    for i in range(int(round(plan.t_final / DT_LOG))):
        t = i * DT_LOG
        ay = float(plan.a_y(t))
        s = min(max(1.0 - R * x[1] / x[0], 0.0), 1.0)
        log.append((t, x[0], x[1], x[2], ay, force(x[0], x[1], ay), s))
        for j in range(SUBSTEPS):
            tj = t + j * dt
            ay = float(plan.a_y(tj))
            if plan.slip_ref is None:
                cmd = plan.pressure(tj)
            else:
                e = plan.slip_ref(tj) - (1.0 - R * x[1] / x[0])
                integral = float(np.clip(integral + e * dt, -0.2, 0.2))
                cmd = 900.0 * e + 2500.0 * integral
            cmd = min(max(cmd, 0.0), P_MAX)
            k1 = rhs(x, cmd, ay)
            k2 = rhs(x + 0.5 * dt * k1, cmd, ay)
            k3 = rhs(x + 0.5 * dt * k2, cmd, ay)
            k4 = rhs(x + dt * k3, cmd, ay)
            x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            x[1] = max(x[1], 0.0)
            if x[0] <= V_STOP:
                break
        if x[0] <= V_STOP:
            break
    c = np.array(log).T
    return Run(*c, tau=plan.tau)


def sense(run: Run, rng: np.random.Generator, noise: dict = SENSOR_NOISE) -> Run:
    """What the car logs: four noisy channels. Force and slip are not measured."""
    n = len(run.t)
    nan = np.full(n, np.nan)
    return Run(run.t, run.v + rng.normal(0, noise["v"], n), run.w + rng.normal(0, noise["w"], n),
               run.p + rng.normal(0, noise["p"], n), run.ay + rng.normal(0, noise["ay"], n), nan, nan)

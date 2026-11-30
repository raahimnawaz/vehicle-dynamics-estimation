"""Closed-loop braking: ABS controllers and a supervisor that picks between them.

A controller sees noisy (v, w, p, a_y) at 200 Hz. Its command reaches the valve 5 ms
later and line pressure follows with a 20 ms lag. Slip is never measured. Gains and
thresholds come from `src/scenarios/tune.py`, on stops that are not in the comparison.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from src.physics.braking import CAR, P_MAX, SENSOR_NOISE, TEXTBOOK, Tyre, holding_pressure, _ellipse
from src.physics.wheel import K_DRAG, PACEJKA_WET, mu_pacejka
from src.scenarios.holdout import P_ON, S_MAX, Filter, Model

G, M, R, I = CAR["g"], CAR["m"], CAR["R"], CAR["I"]
DT, RATE, DELAY, TAU = 5e-4, 200, 0.005, 0.02
V_END = 2.0              # m/s; a stop ends here, and ABS hands back to the pedal below it


def _pacejka_road(name: str, **c) -> Tyre:
    return Tyre(name, lambda s: mu_pacejka(s, **c), lambda a: _ellipse(a, G * c["D"], 2.0))


WET = _pacejka_road("wet", **PACEJKA_WET)
SNOW = _pacejka_road("snow", B=5.0, C=2.0, D=0.3, E=1.0)
ICE = _pacejka_road("ice", B=4.0, C=2.0, D=0.1, E=1.0)


# What `python -m src.scenarios.tune controllers` prints to use.
DEFAULTS = {
    "rules": {"hi": 0.11, "lo": 0.4, "dump": 2500.0, "build": 160.0, "keep": 0.95},
    "pi": {"kp": 650.0, "ki": 8000.0, "ref": 0.12},
    "pinn": {"kp": 600.0, "ki": 400.0},
    "filter": {"q": (2e-4, 50.0, 0.01, 1e-5), "alarm": 6.0, "reopen": 0.2},
    "supervisor": {"sd_max": 0.12},
}


# --- controllers ----------------------------------------------------------------

class Controller:
    """`step` maps (time, sensors, pedal pressure) to a pressure command; `run` sets `dt`."""
    name, mode = "", ""
    dt = 1.0 / RATE

    def step(self, t: float, z: np.ndarray, demand: float) -> float:
        raise NotImplementedError


def raw_slip(z: np.ndarray) -> float:
    return 1 - R * z[1] / max(z[0], 1.0)


class Driver(Controller):
    """No ABS: the pedal goes straight to the wheel."""
    name = "No ABS"
    mode = "driver"

    def step(self, t, z, demand):
        return demand


class Rules(Controller):
    """Threshold ABS. Dump when slip is high and rising, hold while the wheel recovers, go
    back to most of the pressure that locked it, then build: slowly near that pressure,
    quickly above it, where the road must have improved."""
    name = "Rules"
    mode = "rules"
    FOLLOW, FAST = 3000.0, 300.0         # bar/s: following the pedal, and well below the limit

    def __init__(self, **params):
        p = {**DEFAULTS["rules"], **params}
        self.hi, self.lo, self.dump, self.build, self.keep = (p[k] for k in ("hi", "lo", "dump", "build", "keep"))
        self.p, self.p_lock, self.state = 0.0, None, "build"
        self.buf, self.prev = deque(maxlen=3), 0.0

    def step(self, t, z, demand):
        self.buf.append(raw_slip(z))
        s = float(np.mean(self.buf))
        rising, self.prev = s >= self.prev, s
        if demand < P_ON:                                  # pedal released: start afresh
            self.p_lock, self.state = None, "build"
        elif self.state != "dump" and s > self.hi and rising:
            self.p_lock, self.state = max(z[2], P_ON), "dump"
        elif self.state == "dump" and not rising:
            self.state = "hold"
        elif self.state == "hold" and s < self.lo:
            self.state = "build"
            self.p = max(self.p, self.keep * self.p_lock)
        if self.p_lock is None:
            rate = self.FOLLOW
        elif self.state == "build":
            rate = self.build if self.p < 1.1 * self.p_lock else self.FAST
        else:
            rate = -self.dump if self.state == "dump" else 0.0
        self.p = float(np.clip(self.p + rate * self.dt, 0.0, demand))
        return self.p


class SlipPI(Controller):
    """Proportional-integral control of slip computed from the two raw speeds."""
    name = "Slip PI"
    mode = "slip PI"

    def __init__(self, **params):
        p = {**DEFAULTS["pi"], **params}
        self.kp, self.ki, self.ref, self.i = p["kp"], p["ki"], p["ref"], 0.0

    def step(self, t, z, demand):
        e = self.ref - raw_slip(z)
        u = self.kp * e + self.i
        if not (u > demand and e > 0):                     # no wind-up against the pedal
            self.i = float(np.clip(self.i + self.ki * e * self.dt, 0.0, P_MAX))
        return min(max(u, 0.0), demand)


class GripFilter(Filter):
    """State (v, w, kb, k): a calibrated tyre whose grip is scaled by k; input (p, a_y).

    The wheel equation fixes k / kb, which is what sets the pressure the tyre can take.
    The road can change at once but the pads cannot, so when the sensors stop fitting
    (`alarm`), only k is opened up. With the brakes off there is nothing to learn about
    either: kb and k hold still, and the speeds follow the sensors, engine or not.
    """
    ROLLING = np.array([1.0, 20.0, 0.0, 0.0])            # process noise with the brakes off

    def __init__(self, model: Model, v0: float, w0: float, dt: float, **params):
        p = {**DEFAULTS["filter"], **params}
        tyre = model.tyre

        def f(x, u):
            mu = x[3] * float(tyre(min(max(1 - R * x[1] / x[0], -S_MAX), S_MAX), u[1]))
            p = u[0] if u[0] > P_ON else 0.0
            return np.array([-mu * G - K_DRAG * x[0] ** 2, (R * M * G * mu - x[2] * p) / I, 0.0, 0.0])
        super().__init__(f, [0, 1], [v0, w0, model.kb, 1.0], [0.05, 0.1, 25.0, 0.05 ** 2], p["q"],
                         [SENSOR_NOISE["v"] ** 2, SENSOR_NOISE["w"] ** 2], dt, 2)
        self.kb0, self.alarm, self.reopen = model.kb, p["alarm"], p["reopen"]
        self.nis_avg, self.quiet = 2.0, 0.0
        self.dt = dt

    def noise(self, u):
        return self.q if u[0] > P_ON else self.ROLLING

    def step(self, z: np.ndarray, u: np.ndarray) -> None:
        braking = u[0] > P_ON
        self.predict(u)
        if not braking:                                  # no covariance with the speeds, so no update
            self.P[:2, 2:] = self.P[2:, :2] = 0.0
        self.update(z[:2])
        self.nis_avg = self.nis_avg + min(self.dt / 0.03, 1.0) * (min(self.nis, 100.0) - self.nis_avg) if braking else 2.0
        self.quiet = max(self.quiet - self.dt, 0.0)
        if self.nis_avg > self.alarm and self.quiet == 0.0 and self.x[0] > 4.0:
            self.P[3, 3] += self.reopen ** 2
            self.P[0, 0] += self.R[0, 0]
            self.P[1, 1] += self.R[1, 1]
            self.nis_avg, self.quiet = 2.0, 0.1
        self.x[2] = min(max(self.x[2], 0.3 * self.kb0), 2.0 * self.kb0)
        self.x[3] = min(max(self.x[3], 0.05), 1.5)

    @property
    def slip(self) -> float:
        return 1 - R * self.x[1] / self.x[0]

    @property
    def grip_sd(self) -> float:
        return float(np.sqrt(self.P[3, 3]))


class TyreControl(Controller):
    """Slip control built on the learned tyre.

    The filter estimates slip, pads and grip; the learned curves give the pressure that
    holds peak grip at this cornering level. Feedback trims the rest, scaled by speed
    because the wheel responds faster as the car slows.
    """
    name = "PINN control"
    mode = "PINN"

    def __init__(self, model: Model, filter_args: dict | None = None, **params):
        p = {**DEFAULTS["pinn"], **params}
        self.model, self.kp, self.ki, self.filter_args = model, p["kp"], p["ki"], filter_args or {}
        self.s_ref, self.mu_peak = model.tyre.peak
        self.flt, self.u, self.i = None, None, 0.0

    def estimate(self, z) -> float:
        u = np.array([z[2], z[3]])
        if self.flt is None or self.flt.dt != self.dt:
            self.flt = GripFilter(self.model, z[0], z[1], self.dt, **self.filter_args)
        else:
            self.flt.step(z, 0.5 * (self.u + u))           # mean input over the step
        self.u = u
        return self.flt.slip

    def limit(self, a_y: float) -> float:
        """Pressure that holds peak friction on this road, at this cornering level."""
        mu = self.flt.x[3] * self.mu_peak * float(self.model.tyre.lat(a_y))
        return holding_pressure(mu, self.flt.x[2], self.s_ref)

    def step(self, t, z, demand, s=None):
        s = self.estimate(z) if s is None else s
        e = self.s_ref - s
        u = self.limit(z[3]) + self.kp * self.flt.x[0] / 20 * e + self.i
        if not (u > demand and e > 0) and not (u < 0 and e < 0):
            self.i = float(np.clip(self.i + self.ki * e * self.dt, -80.0, 80.0))
        return min(max(u, 0.0), demand)


class Supervisor(Controller):
    """Chooses the controller for the moment.

    driver          the pedal asks for less than the tyre can give, or the car is nearly stopped
    PINN            at the limit, with the grip the tyre was calibrated at
    PINN, rescaled  at the limit, with a grip the filter has re-estimated
    slip PI         at the limit while the filter works out a new grip
    """
    name = "Supervisor"
    MODES = ("driver", "PINN", "PINN, rescaled", "slip PI")

    def __init__(self, model: Model, tyre_args: dict | None = None, pi_args: dict | None = None, **params):
        p = {**DEFAULTS["supervisor"], **params}
        self.tc, self.pi = TyreControl(model, **(tyre_args or {})), SlipPI(**(pi_args or {}))
        self.sd_max, self.mode = p["sd_max"], "driver"

    def choose(self, z, demand) -> str:
        flt = self.tc.flt
        if flt.x[0] < V_END:
            return "driver"
        if flt.grip_sd >= self.sd_max:
            return "slip PI"
        share, most = (0.92, 0.10) if self.mode == "driver" else (0.80, 0.06)
        if flt.slip < most and demand <= share * self.tc.limit(z[3]):
            return "driver"
        return "PINN" if abs(flt.x[3] - 1.0) < 0.1 else "PINN, rescaled"

    def step(self, t, z, demand):
        self.tc.dt = self.pi.dt = self.dt
        s = self.tc.estimate(z)
        prev, self.mode = self.mode, self.choose(z, demand)
        if self.mode == "slip PI" and prev != "slip PI":   # start from the present pressure
            self.pi.i = float(np.clip(z[2] - self.pi.kp * (self.pi.ref - raw_slip(z)), 0.0, P_MAX))
        elif self.mode.startswith("PINN") and not prev.startswith("PINN"):
            self.tc.i = 0.0
        if self.mode == "driver":
            return demand
        return self.pi.step(t, z, demand) if self.mode == "slip PI" else self.tc.step(t, z, demand, s)


# --- the loop -------------------------------------------------------------------

@dataclass
class Stop:
    """One braking event. `demand` (bar), `a_y` and `road` are functions of time."""
    name: str
    v0: float = 30.0
    demand: Callable = lambda t: 140.0 if t > 0.15 else 0.0
    a_y: Callable = lambda t: 0.0
    road: Callable = lambda t: TEXTBOOK
    pad: float = 1.0
    t_max: float = 14.0


def run(stop: Stop, ctrl: Controller, seed: int = 0, delay: float = DELAY, rate: int = RATE) -> dict:
    """Drive one stop. Distance and lock time (slip above 50 %; `locked_fast` above 5 m/s)
    count from the first press of the pedal."""
    rng = np.random.default_rng(seed)
    nz = [SENSOR_NOISE[k] for k in ("v", "w", "p", "ay")]
    every, n_delay = int(round(1 / rate / DT)), int(round(delay / DT))
    ctrl.dt = every * DT
    x = np.array([stop.v0, stop.v0 / R, 0.0])
    queue = deque([0.0] * n_delay)
    cmd, dist, locked, locked_fast, pressed, log = 0.0, 0.0, 0.0, 0.0, False, []
    kb = CAR["Kb"] * stop.pad

    def rhs(x, c, tyre, ay):
        F = M * G * float(tyre(min(max(1 - R * x[1] / x[0], -1.0), 1.0), ay))
        wd = (R * F - kb * x[2]) / I
        if x[1] <= 0.0 and wd < 0.0:
            wd = 0.0
        return np.array([-F / M - K_DRAG * x[0] ** 2, wd, (c - x[2]) / TAU])

    for k in range(int(stop.t_max / DT)):
        t = k * DT
        tyre, ay = stop.road(t), float(stop.a_y(t))
        pressed = pressed or stop.demand(t) > 0
        if k % every == 0:
            z = np.array([x[0], x[1], x[2], ay]) + rng.normal(0, 1, 4) * nz
            cmd = float(np.clip(ctrl.step(t, z, float(stop.demand(t))), 0.0, P_MAX))
            if not np.isfinite(cmd):
                raise FloatingPointError(f"{type(ctrl).__name__} commanded {cmd} at {t:.3f} s")
            log.append((t, x[0], R * x[1], 1 - R * x[1] / x[0], x[2], cmd, ctrl.mode))
        queue.append(cmd)
        c = queue.popleft()
        k1 = rhs(x, c, tyre, ay)
        k2 = rhs(x + DT / 2 * k1, c, tyre, ay)
        k3 = rhs(x + DT / 2 * k2, c, tyre, ay)
        k4 = rhs(x + DT * k3, c, tyre, ay)
        x = x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        x[1] = max(x[1], 0.0)
        if pressed:
            dist += x[0] * DT
            if 1 - R * x[1] / x[0] > 0.5:
                locked += DT
                locked_fast += DT * (x[0] > 5.0)
        if x[0] <= V_END:
            break
    return {"dist": float(dist), "locked": float(locked), "locked_fast": float(locked_fast), "log": log, "stopped": bool(x[0] <= V_END)}


def best_possible(stop: Stop, delay: float = DELAY, rate: int = RATE) -> float:
    """Distance with the tyre at its peak as soon as the pressure can be there.

    For a pedal held down once pressed: the quasi-static wheel ignores spin-up energy.
    """
    every, n_delay = int(round(1 / rate / DT)), int(round(delay / DT))
    queue = deque([0.0] * n_delay)
    v, d, p, cmd, pressed = stop.v0, 0.0, 0.0, 0.0, False
    for k in range(int(stop.t_max / DT)):
        t = k * DT
        pressed = pressed or stop.demand(t) > 0
        if k % every == 0:
            cmd = float(stop.demand(t))
        queue.append(cmd)
        p += (queue.popleft() - p) * DT / TAU
        s, mu = stop.road(t).peak
        mu *= float(stop.road(t).lat(float(stop.a_y(t))))
        mu *= min(1.0, p / holding_pressure(mu, CAR["Kb"] * stop.pad, s))
        v -= (mu * G + K_DRAG * v * v) * DT
        if pressed:
            d += v * DT
        if v <= V_END:
            break
    return d


def extra(stop: Stop, result: dict) -> float:
    """Distance beyond the best possible, %."""
    return 100 * (result["dist"] / best_possible(stop) - 1)


# --- the stops ------------------------------------------------------------------

def stops(dry: Tyre = TEXTBOOK) -> list[Stop]:
    """The comparison. `road` defaults to `dry` throughout."""
    def between(a, b):
        return lambda t: WET if a < t < b else dry
    flat = lambda t: dry
    return [
        Stop("Gentle stop", demand=lambda t: 45.0 if t > 0.15 else 0.0, road=flat),
        Stop("Panic stop", road=flat),
        Stop("Panic stop in a corner", a_y=lambda t: 5.0, road=flat),
        Stop("Corner starts mid-stop", a_y=lambda t: float(np.clip((t - 1.0) / 0.5, 0, 1) * 6.0), road=flat),
        Stop("Faded pads, -20 %", pad=0.8, road=flat),
        Stop("Panic stop from 6 m/s", v0=6.0, road=flat),
        Stop("Cruise 8 s, then panic", demand=lambda t: 140.0 if t > 8.0 else 0.0, road=flat, t_max=22.0),
        Stop("Pedal lifted and pressed again", demand=lambda t: 140.0 if 0.15 < t < 1.2 or t > 1.6 else 0.0, road=flat),
        Stop("Dry to wet at 1.2 s", road=between(1.2, np.inf)),
        Stop("Wet patch, 1.2 to 2.2 s", road=between(1.2, 2.2)),
        Stop("Wet patch, corner, faded pads", a_y=lambda t: 3.0, pad=0.8, road=between(1.0, 1.8)),
        Stop("Onto ice at 0.6 s, from 14 m/s", v0=14.0, road=lambda t: dry if t < 0.6 else ICE, t_max=30.0),
    ]


def tuning_stops() -> list[Stop]:
    """What the gains are tuned on: other speeds and times, the textbook tyre."""
    def between(a, b):
        return lambda t: WET if a < t < b else TEXTBOOK
    return [
        Stop("dry", v0=27.0), Stop("corner", v0=33.0, a_y=lambda t: 3.5), Stop("pads", v0=25.0, pad=0.88),
        Stop("slow start", v0=9.0), Stop("cruise", v0=24.0, demand=lambda t: 140.0 if t > 4.0 else 0.0, t_max=18.0),
        Stop("wet from 0.9 s", v0=28.0, road=between(0.9, np.inf)), Stop("wet to 1.0 s", v0=26.0, road=between(0.0, 1.0)),
        Stop("wet patch", v0=32.0, road=between(0.8, 1.5)),
        Stop("snow from 0.7 s", v0=18.0, road=lambda t: TEXTBOOK if t < 0.7 else SNOW, t_max=20.0),
        Stop("snow to 1.2 s", v0=22.0, road=lambda t: SNOW if t < 1.2 else TEXTBOOK, t_max=20.0),
        Stop("lift", v0=29.0, demand=lambda t: 140.0 if 0.15 < t < 0.9 or t > 1.1 else 0.0),
    ]


def random_stop(seed: int) -> Stop:
    """A stop nobody chose: 5 to 36 m/s, one to three roads in turn, pads down to 75 %. One
    time in three each, a later pedal, a lighter pedal, and a corner that takes up to half
    the grip of the slipperiest road."""
    r = np.random.default_rng(seed)
    roads = [(TEXTBOOK, WET, SNOW, ICE)[i] for i in r.choice(4, int(r.integers(1, 4)), p=(0.5, 0.3, 0.15, 0.05))]
    change = np.sort(r.uniform(0.3, 4.0, len(roads) - 1))

    def sometimes(lo, hi, otherwise):
        x = float(r.uniform(lo, hi))
        return x if r.random() < 1 / 3 else otherwise
    press, pedal = sometimes(0.2, 6.0, 0.15), sometimes(20.0, 140.0, 140.0)
    a_y = sometimes(0.0, 0.5 * G * min(x.peak[1] for x in roads), 0.0)
    return Stop(f"random {seed}", float(r.uniform(5.0, 36.0)), lambda t: pedal if t > press else 0.0, lambda t: a_y,
                lambda t: roads[int(np.searchsorted(change, t))], float(r.uniform(0.75, 1.05)), t_max=120.0)

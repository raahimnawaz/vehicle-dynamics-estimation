"""Closed-loop braking: four controllers and a supervisor that picks between them.

The controller sees noisy (v, w, p, a_y) at 200 Hz, its command reaches the valve 5 ms
later, and line pressure follows with a 20 ms lag. Slip is never measured.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from src.physics.braking import CAR, P_MAX, SENSOR_NOISE, TEXTBOOK, Tyre
from src.physics.wheel import K_DRAG, PACEJKA_WET, mu_pacejka
from src.scenarios.holdout import Model, tyre_filter

G, M, R, I = CAR["g"], CAR["m"], CAR["R"], CAR["I"]
DT, RATE, DELAY, TAU = 5e-4, 200, 0.005, 0.02
V_END = 2.0
WET = Tyre("wet", lambda s: mu_pacejka(s, **PACEJKA_WET), TEXTBOOK.lat)


@dataclass
class Stop:
    """One braking event. `road(t)` and `pad(t)` may change during it."""
    name: str
    v0: float = 30.0
    demand: callable = lambda t: 140.0 if t > 0.15 else 0.0
    a_y: callable = lambda t: 0.0
    road: callable = lambda t: TEXTBOOK
    pad: float = 1.0
    t_max: float = 12.0


# --- controllers ----------------------------------------------------------------

# Gains come from grid searches on `tuning_stops`, scored like the test stops.

class Driver:
    """No ABS: the pedal goes straight to the wheel."""
    name = "No ABS"
    mode = "driver"

    def step(self, t, z, demand):
        return demand


class Rules:
    """Threshold ABS: dump when slip is high, hold while the wheel recovers, then return
    quickly to most of the pressure that locked it and build slowly from there."""
    name = "Rules"
    mode = "rules"

    def __init__(self, hi=0.11, lo=0.095, dump=2500.0, build=10.0, keep=0.95):
        self.hi, self.lo, self.dump, self.build, self.keep = hi, lo, dump, build, keep
        self.p, self.p_lock, self.state = 0.0, None, "build"
        self.buf, self.prev = deque(maxlen=3), 0.0

    def step(self, t, z, demand):
        self.buf.append(1 - R * z[1] / max(z[0], 1.0))
        s = float(np.mean(self.buf))
        rising, self.prev = s >= self.prev, s
        if self.state != "dump" and s > self.hi and rising:
            self.p_lock, self.state = max(z[2], 5.0), "dump"
        elif self.state == "dump" and not rising:
            self.state = "hold"
        elif self.state == "hold" and s < self.lo:
            self.state = "build"
            self.p = max(self.p, self.keep * self.p_lock)
        if self.p_lock is None:
            self.p = min(demand, self.p + 3000.0 / RATE)      # first application: follow the pedal
        else:
            rate = {"dump": -self.dump, "hold": 0.0, "build": self.build}[self.state]
            self.p = float(np.clip(self.p + rate / RATE, 0.0, demand))
        return self.p


class SlipPI:
    """Proportional-integral control of slip computed from the two raw speeds."""
    name = "Slip PI"
    mode = "slip PI"

    def __init__(self, kp=500.0, ki=8000.0, ref=0.12):
        self.kp, self.ki, self.ref, self.i = kp, ki, ref, 0.0

    def step(self, t, z, demand):
        e = self.ref - (1 - R * z[1] / max(z[0], 1.0))
        u = self.kp * e + self.i
        if not (u > demand and e > 0):             # no wind-up against the pedal
            self.i = float(np.clip(self.i + self.ki * e / RATE, 0.0, P_MAX))
        return min(max(u, 0.0), demand)


class Scaled:
    """A calibrated tyre with its grip multiplied by `k`."""

    def __init__(self, tyre):
        self.tyre, self.k = tyre, 1.0

    def __call__(self, s, a_y):
        return self.k * self.tyre(s, a_y)


class TyreControl:
    """Slip control built on the learned tyre.

    The filter estimates slip and brake gain; the learned curves give the pressure that
    holds peak grip at this cornering level. Feedback trims the rest, scaled by speed
    because the wheel responds faster as the car slows.
    """
    name = "PINN control"
    mode = "PINN"

    def __init__(self, model: Model, kp=600.0, ki=800.0):
        self.tyre = Scaled(model.tyre)
        self.model, self.kp, self.ki = Model(model.name, self.tyre, model.kb), kp, ki
        self.s_ref, self.mu_peak = model.tyre.peak
        self.flt, self.u, self.i = None, (0.0, 0.0), 0.0
        self.nis = 2.0

    def estimate(self, z):
        if self.flt is None:
            self.flt = tyre_filter(self.model, z[0], z[1], dt=1.0 / RATE)
            self.flt.n_sub, self.flt.dt = 2, 0.5 / RATE
            self.flt.Q = self.flt.Q * (0.5 / RATE) / (1.0 / RATE / 5)
        else:
            self.flt.predict(self.u)
            e = z[:2] - self.flt.H @ self.flt.x
            S = self.flt.H @ self.flt.P @ self.flt.H.T + self.flt.R
            self.nis += 0.05 * (float(e @ np.linalg.solve(S, e)) - self.nis)
            self.flt.update(z[:2])
        self.u = (z[2], z[3])
        return 1 - R * self.flt.x[1] / self.flt.x[0]

    def restart(self, z, kb, k=1.0):
        self.tyre.k = k
        self.flt.x = np.array([z[0], z[1], 0.0, kb])
        self.flt.P = np.diag([0.02, 0.1, 0.02, 1.0])
        self.nis = 4.0

    def limit(self, ay):
        """Pressure that holds peak friction, wheel inertia included."""
        mu = self.tyre.k * self.mu_peak * float(np.squeeze(self.tyre.tyre.lat(ay)))
        return mu * G * (R * M + I / R) / max(self.flt.x[3], 5.0)

    def step(self, t, z, demand, s=None):
        s = self.estimate(z) if s is None else s
        e = self.s_ref - s
        u = self.limit(z[3]) + self.kp * self.flt.x[0] / 20 * e + self.i
        if not (u > demand and e > 0):
            self.i = float(np.clip(self.i + self.ki * e / RATE, -40.0, 40.0))
        return min(max(u, 0.0), demand)


class Supervisor:
    """Chooses the controller for the moment.

    driver    the pedal asks for less than the tyre can give
    PINN      at the limit and the learned tyre explains the sensors
    slip PI   at the limit but it does not (the road changed)
    PINN, rescaled   the learned tyre, with its grip rescaled to the new road, explains them again
    release   the wheel is running away: cut pressure until it recovers
    low speed slip is too noisy to control: learned pressure limit with a margin
    """
    name = "Supervisor"

    def __init__(self, model: Model, tyre_args: dict, pi_args: dict, nis_hi=6.0, nis_lo=3.0, v_low=3.0, margin=(0.92, 0.7)):
        self.tc, self.pi = TyreControl(model, **tyre_args), SlipPI(**pi_args)
        self.nis_hi, self.nis_lo, self.v_low, self.margin = nis_hi, nis_lo, v_low, margin
        self.mode, self.valid, self.retest, self.last = "driver", True, 0.0, 0.0
        self.buf, self.p_avg, self.s_avg, self.grip = deque(maxlen=3), 0.0, 0.0, 1.0

    def flt_v(self):
        return self.tc.flt.x[0]

    def step(self, t, z, demand):
        s = self.tc.estimate(z)
        self.p_avg += (z[2] - self.p_avg) / (0.3 * RATE)
        self.s_avg += (1 - R * z[1] / max(z[0], 1.0) - self.s_avg) / (0.3 * RATE)
        self.buf.append(1 - R * z[1] / max(z[0], 1.0))
        raw = float(np.mean(self.buf))
        # is the learned tyre still the tyre under the car?
        if self.valid:
            self.kb = 0.98 * getattr(self, "kb", self.tc.model.kb) + 0.02 * self.tc.flt.x[3]
            if self.tc.nis > self.nis_hi:
                self.valid, self.retest = False, t
                self.kb_last = self.kb
        elif t - self.retest > 0.25:
            # ask again with a fresh filter: does the tyre now explain the sensors?
            if self.tc.nis < self.nis_lo:
                self.valid = True
            else:
                # alternate between the learned grip and the grip seen since the change
                k = 1.0 if self.tc.tyre.k != 1.0 else float(np.clip(self.grip, 0.2, 1.5))
                self.tc.restart(z, self.kb_last, k)
                self.retest = t
        if not self.valid:
            # pressure says how hard the tyre is working, the learned curve how hard it would
            used = self.kb_last * self.p_avg / (G * (R * M + I / R))
            full = float(self.tc.tyre.tyre(float(np.clip(self.s_avg, 0.02, 0.35)), z[3]))
            self.grip = used / max(full, 0.05)
        prev = self.mode
        if prev == "low speed" or (self.flt_v() < self.v_low and prev != "driver"):
            mode = "low speed"
        elif raw > 0.30 or (prev == "release" and raw > 0.15):
            mode = "release"
        elif prev == "driver" and self.valid and demand <= 0.92 * self.tc.limit(z[3]):
            mode = "driver"
        elif prev != "driver" and self.valid and demand <= 0.80 * self.tc.limit(z[3]) and raw < 0.06:
            mode = "driver"
        else:
            mode = "slip PI" if not self.valid else "PINN" if self.tc.tyre.k == 1.0 else "PINN, rescaled"
        # bumpless transfer: the incoming controller starts from the present pressure
        if mode != prev:
            p_now = z[2]
            if mode == "slip PI":
                self.pi.i = float(np.clip(p_now - self.pi.kp * (self.pi.ref - raw), 0.0, P_MAX))
            elif mode.startswith("PINN"):
                self.tc.i = 0.0
        self.mode = mode
        if mode == "driver":
            cmd = demand
        elif mode.startswith("PINN"):
            cmd = self.tc.step(t, z, demand, s)
        elif mode == "slip PI":
            cmd = self.pi.step(t, z, demand)
        elif mode == "release":
            cmd = 0.0
        else:
            if mode != prev:
                self.low = self.margin[0] * self.tc.limit(z[3]) if self.valid else self.margin[1] * self.p_avg
            cmd = min(self.low, demand)
        self.last = cmd
        return cmd


# --- the loop -------------------------------------------------------------------

def run(stop: Stop, ctrl, seed: int = 0, delay: float = DELAY, rate: int = RATE) -> dict:
    rng = np.random.default_rng(seed)
    nz = [SENSOR_NOISE[k] for k in ("v", "w", "p", "ay")]
    every, n_delay = int(round(1 / rate / DT)), int(round(delay / DT))
    x = np.array([stop.v0, stop.v0 / R, 0.0])
    queue = deque([0.0] * n_delay)
    cmd, dist, locked, log = 0.0, 0.0, 0.0, []
    kb = CAR["Kb"] * stop.pad

    def rhs(x, c, tyre, ay):
        F = M * G * float(tyre(min(max(1 - R * x[1] / x[0], 0.0), 1.0), ay))
        wd = (R * F - kb * x[2]) / I
        if x[1] <= 0.0 and wd < 0.0:
            wd = 0.0
        return np.array([-F / M - K_DRAG * x[0] ** 2, wd, (c - x[2]) / TAU])

    for k in range(int(stop.t_max / DT)):
        t = k * DT
        tyre, ay = stop.road(t), float(stop.a_y(t))
        if k % every == 0:
            z = np.array([x[0], x[1], x[2], ay]) + rng.normal(0, 1, 4) * nz
            cmd = float(np.clip(ctrl.step(t, z, float(stop.demand(t))), 0.0, P_MAX))
            s = 1 - R * x[1] / x[0]
            log.append((t, x[0], R * x[1], s, x[2], cmd, getattr(ctrl, "mode", "")))
        queue.append(cmd)
        c = queue.popleft()
        k1 = rhs(x, c, tyre, ay)
        k2 = rhs(x + DT / 2 * k1, c, tyre, ay)
        k3 = rhs(x + DT / 2 * k2, c, tyre, ay)
        k4 = rhs(x + DT * k3, c, tyre, ay)
        x = x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        x[1] = max(x[1], 0.0)
        dist += x[0] * DT
        locked += DT * (1 - R * x[1] / x[0] > 0.5)
        if x[0] <= V_END:
            break
    return {"dist": dist, "locked": locked, "time": t, "log": log, "stopped": bool(x[0] <= V_END)}


def best_possible(stop: Stop) -> float:
    """Distance if the tyre sat at its peak from the moment the pressure could arrive."""
    v, d, p = stop.v0, 0.0, 0.0
    for k in range(int(stop.t_max / DT)):
        t = k * DT
        p += (float(stop.demand(t)) - p) * DT / TAU
        tyre, ay = stop.road(t), float(stop.a_y(t))
        f = min(tyre.peak_mu * float(tyre.lat(ay)), CAR["Kb"] * stop.pad * p / (M * G * (R + I / (R * M))))
        v -= (f * G + K_DRAG * v * v) * DT
        d += v * DT
        if v <= V_END:
            break
    return d


# --- the stops ------------------------------------------------------------------

def stops(dry: Tyre = TEXTBOOK) -> list[Stop]:
    out = [
        Stop("Gentle stop", demand=lambda t: 45.0 if t > 0.15 else 0.0),
        Stop("Panic stop"),
        Stop("Panic stop in a corner", a_y=lambda t: 5.0),
        Stop("Corner starts mid-stop", a_y=lambda t: float(np.clip((t - 1.0) / 0.5, 0, 1) * 6.0)),
        Stop("Faded pads, -20 %", pad=0.8),
        Stop("Dry to wet at 1.2 s", road=lambda t: dry if t < 1.2 else WET),
        Stop("Wet patch, 1.2 to 2.2 s", road=lambda t: WET if 1.2 < t < 2.2 else dry),
        Stop("Wet patch, corner, faded pads", a_y=lambda t: 3.0, pad=0.8, road=lambda t: WET if 1.0 < t < 1.8 else dry),
    ]
    for s in out[:5]:
        s.road = lambda t: dry
    return out


def tuning_stops() -> list[Stop]:
    return [Stop("", v0=27.0), Stop("", v0=33.0, a_y=lambda t: 3.0), Stop("", v0=25.0, pad=0.9),
            Stop("", v0=28.0, road=lambda t: TEXTBOOK if t < 0.9 else WET)]


def score(make, stops_, seeds=(900, 901)) -> float:
    """Mean excess distance over the best possible, %."""
    return float(np.mean([100 * (run(s, make(), k)["dist"] / best_possible(s) - 1) for s in stops_ for k in seeds]))

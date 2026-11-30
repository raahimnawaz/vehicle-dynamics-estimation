"""Held-out comparison on equal information.

Every model is calibrated on the same noisy logs and then judged on runs it never
saw. Two questions:

  stopping   How far does the car travel under an ideal slip controller, and at what
             line pressure do the wheels lock? Answered from the calibrated model.
  tracking   How much grip is the tyre using now? Answered live, from the four
             sensors, under effects nobody told the estimator about.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares

from src.ml.wheel_pinn import Logs, WheelPINN, rts_smooth
from src.physics.braking import CAR, DT_LOG, SENSOR_NOISE, Plan, Run, Tyre, lock_pressure, sense, simulate
from src.physics.wheel import K_DRAG, mu_pacejka

G, M, R, I = CAR["g"], CAR["m"], CAR["R"], CAR["I"]
S_MAX = 0.35             # slip range the calibrations cover
P_ON = 5.0               # bar; below this the brakes count as off


# --- models calibrated on the logs -------------------------------------------

@dataclass
class Model:
    name: str
    tyre: Tyre
    kb: float


def _friction(d: Logs) -> np.ndarray:
    return -(d.dv + K_DRAG * d.v ** 2) / G


def _fit_kb(f: np.ndarray, d: Logs) -> float:
    """Brake gain by least squares on the wheel equation, given friction f."""
    y = R * M * G * f - I * d.dw
    return float(d.p @ y / (d.p @ d.p))


def one_number(d: Logs) -> Model:
    """A single friction value from near-limit braking, ignoring cornering."""
    f = _friction(d)
    mu = float(f[d.s > 0.08].mean())
    return Model("Batch fit: one friction value",
                 Tyre("", lambda s: mu * np.minimum(np.asarray(s) / 0.05, 1.0), lambda a: np.ones_like(np.asarray(a, dtype=float))),
                 _fit_kb(f, d))


def friction_circle(d: Logs) -> Model:
    """A single friction value with the textbook circle for cornering."""
    f, sel = _friction(d), d.s > 0.08
    fit = least_squares(lambda m: f[sel] - np.sqrt(np.clip(m[0] ** 2 - (d.ay[sel] / G) ** 2, 0, None)), [0.8])
    mu = float(fit.x[0])
    return Model("Batch fit: friction circle",
                 Tyre("", lambda s: mu * np.minimum(np.asarray(s) / 0.05, 1.0),
                      lambda a: np.sqrt(np.clip(1 - (np.asarray(a, dtype=float) / (G * mu)) ** 2, 0, None))),
                 _fit_kb(f, d))


def grey_box(d: Logs, free_limit: bool = False) -> Model:
    """Pacejka formula with the friction circle, or with a free cornering limit and exponent."""
    def lat(q, a):
        limit, power = (q[5], q[6]) if free_limit else (G * q[2], 2.0)
        x = np.clip(np.abs(np.asarray(a, dtype=float)) / limit, 0.0, 1.0 - 1e-9)
        return (1 - x ** power) ** (1 / power)

    def parts(q):
        f = np.sign(d.s) * mu_pacejka(np.abs(d.s), *q[:4]) * lat(q, d.ay) * G
        return d.dv + f + K_DRAG * d.v ** 2, (I * d.dw + q[4] * d.p) / (R * M) - f

    starts = [[8, 1.6, 0.8, 0.3, 30], [15, 1.4, 0.9, -0.5, 40], [25, 1.2, 0.7, 0.5, 50], [10, 2.0, 1.0, 0.0, 35]]
    lo, hi = [2, 1, 0.3, -2, 5], [40, 2.5, 1.3, 1, 100]
    if free_limit:
        starts, lo, hi = [x + [8.5, 2.0] for x in starts], lo + [5.0, 1.0], hi + [14.0, 6.0]
    w = (1.0, 1.0)
    for _ in range(3):                      # weight each equation by its own noise, as the network does
        fits = [least_squares(lambda q: np.concatenate([a * r for a, r in zip(w, parts(q))]), x, bounds=(lo, hi)) for x in starts]
        q = min(fits, key=lambda r: r.cost).x
        starts = [q] + starts[:3]
        w = tuple(1.0 / np.std(r) for r in parts(q))
    return Model("Batch fit: Pacejka, free cornering limit" if free_limit else "Batch fit: Pacejka",
                 Tyre("", lambda s: mu_pacejka(s, *q[:4]), lambda a: lat(q, a)), float(q[4]))


def from_net(net: WheelPINN, name: str, ay_max: float = 8.0) -> Model:
    """A trained network as interpolation tables."""
    s, a = np.linspace(0, S_MAX, 701), np.linspace(0, ay_max, 401)
    with torch.no_grad():
        mu = net.mu(torch.tensor(s, dtype=torch.float32)).numpy()
        lat = net.lat(torch.tensor(a, dtype=torch.float32)).numpy()
    return Model(name, Tyre("", lambda x: np.interp(x, s, mu), lambda x: np.interp(np.abs(x), a, lat)), float(net.kb.detach()))


@dataclass(frozen=True)
class Surface:
    """A friction surface that is not a product of two curves, with the interface of a Tyre."""
    table: RegularGridInterpolator

    def _at(self, s, a_y):
        s, a = np.broadcast_arrays(np.clip(s, 0.0, S_MAX), np.abs(a_y))
        return self.table(np.stack([s, a], -1)).reshape(s.shape)

    def __call__(self, s, a_y):
        return np.sign(s) * self._at(np.abs(s), a_y)

    def mu(self, s):
        return self._at(s, 0.0)

    def peak_at(self, a_y) -> tuple[float, float]:
        s = np.linspace(0.0, S_MAX, 701)
        m = self._at(s, a_y)
        i = int(np.argmax(m))
        return float(s[i]), float(m[i])

    @cached_property
    def peak(self) -> tuple[float, float]:
        return self.peak_at(0.0)

    def lat(self, a_y):
        return np.reshape([self.peak_at(x)[1] for x in np.ravel(a_y)], np.shape(a_y)) / self.peak[1]


def mlp_surface(d: Logs, seed: int = 0, epochs: int = 3000) -> Model:
    """Plain network: regress friction on (slip, a_y), with no equations of motion."""
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
    f = _friction(d)
    x = torch.tensor(np.c_[d.s * 5, np.abs(d.ay) / G], dtype=torch.float32)
    _fit_net(net, x, torch.tensor(f, dtype=torch.float32), torch.optim.Adam(net.parameters(), lr=5e-3), epochs)
    s, a = np.linspace(0, S_MAX, 351), np.linspace(0, 8, 161)
    with torch.no_grad():
        grid = net(torch.tensor(np.stack(np.meshgrid(s * 5, a / G, indexing="ij"), -1).reshape(-1, 2), dtype=torch.float32))
    table = RegularGridInterpolator((s, a), grid.numpy().reshape(len(s), len(a)), bounds_error=False, fill_value=None)
    return Model("MLP (no physics)", Surface(table), _fit_kb(f, d))


def _fit_net(net, x, y, opt, epochs: int) -> None:
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        (net(x).squeeze(-1) - y).pow(2).mean().backward()
        opt.step()
        sched.step()


# --- stopping -----------------------------------------------------------------

def abs_stop(tyre, kb, ay: float, v0: float = 30.0, v1: float = 10.0) -> float:
    """Distance from v0 to v1 with slip held at 0.12 by a controller that knows it exactly."""
    r = simulate(Plan(v0, lambda t: ay, slip_ref=lambda t: 0.12 if t > 0.1 else 0.0, t_final=9.0), tyre, kb)
    if r.v[-1] >= v1:
        raise RuntimeError(f"the car never slowed to {v1} m/s")
    i = int(np.argmax(r.v < v1))
    t = r.t[i - 1] + (r.v[i - 1] - v1) / (r.v[i - 1] - r.v[i]) * (r.t[i] - r.t[i - 1])
    return float(np.trapezoid(np.r_[r.v[:i], v1], np.r_[r.t[:i], t]))


def stopping(models: list[Model], tyre: Tyre, ays=(0.0, 2.0, 4.0, 5.5)) -> dict:
    """{model: {ay: (stop error %, lock-pressure error %)}}."""
    out = {m.name: {} for m in models}
    for ay in ays:
        d0, p0 = abs_stop(tyre, CAR["Kb"], ay), lock_pressure(tyre, CAR["Kb"], ay)
        for m in models:
            out[m.name][ay] = (100 * (abs_stop(m.tyre, m.kb, ay) / d0 - 1),
                               100 * (lock_pressure(m.tyre, m.kb, ay) / p0 - 1))
    return out


# --- live tracking ------------------------------------------------------------

# Window length and process noise per state, from `python -m src.scenarios.tune filters`:
# each method on its own, on runs and calibrations that are not in the comparison.
TUNED = {"batch": 0.25, "speed": (2e-5, 0.05), "torque": (2e-3, 2.0, 0.07, 1e-3, 0.25),
         "pacejka": (2e-5, 0.2, 5e-5, 0.1), "pacejka_free": (2e-3, 0.2, 5e-5, 1e-4), "pinn": (2e-5, 0.2, 5e-5, 0.1)}


class Filter:
    """EKF with numerical Jacobians and linearly implicit steps (the wheel is stiff).

    `q` and `r` are process noise per second and measurement variance.
    """

    def __init__(self, f, h_idx, x0, P0, q, r, dt: float = DT_LOG, n_sub: int = 5):
        n = len(x0)
        self.f, self.n_sub, self.h = f, n_sub, dt / n_sub
        self.x, self.P = np.array(x0, float), np.diag(np.array(P0, float))
        self.H, self.eye = np.eye(n)[list(h_idx)], np.eye(n)
        self.q, self.R = np.array(q, float), np.diag(r)
        self.eps = 1e-4 * np.maximum(np.abs(x0), 1.0)
        self.nis = float(len(h_idx))

    def noise(self, u) -> np.ndarray:
        return self.q

    def predict(self, u) -> None:
        Q = np.diag(self.noise(u)) * self.h
        for _ in range(self.n_sub):
            fx = self.f(self.x, u)
            J = np.column_stack([(self.f(self.x + e * self.eye[i], u) - fx) / e for i, e in enumerate(self.eps)])
            A = np.linalg.inv(self.eye - self.h * J)
            self.x = self.x + A @ fx * self.h
            self.P = A @ self.P @ A.T + Q

    def update(self, z) -> np.ndarray:
        e = z - self.H @ self.x
        S = np.linalg.inv(self.H @ self.P @ self.H.T + self.R)
        self.nis = float(e @ S @ e)                      # 2 on average when the model is right
        K = self.P @ self.H.T @ S
        self.x = self.x + K @ e
        B = self.eye - K @ self.H
        self.P = B @ self.P @ B.T + K @ self.R @ K.T
        self.x[0] = max(self.x[0], 1.0)
        return self.x


class TyreFilter(Filter):
    """State (v, w, d, kb) with a calibrated tyre inside; input (p, a_y).

    d is an unknown deceleration (hill, wind); kb lets a fading pad show itself. With the
    brakes off, pressure is only noise, so it is taken as zero and kb holds still.
    """

    def __init__(self, model: Model, v0: float, w0: float, q, dt: float = DT_LOG, n_sub: int = 5):
        tyre = model.tyre

        def f(x, u):
            mu = float(tyre(min(max(1 - R * x[1] / x[0], -S_MAX), S_MAX), u[1]))
            p = u[0] if u[0] > P_ON else 0.0
            return np.array([-mu * G - K_DRAG * x[0] ** 2 - x[2], (R * M * G * mu - x[3] * p) / I, 0.0, 0.0])
        super().__init__(f, [0, 1], [v0, w0, 0.0, model.kb], [0.05, 0.1, 0.5, 25.0], q,
                         [SENSOR_NOISE["v"] ** 2, SENSOR_NOISE["w"] ** 2], dt, n_sub)

    def noise(self, u) -> np.ndarray:
        return self.q if u[0] > P_ON else self.q * (1.0, 1.0, 1.0, 0.0)

    @property
    def slip(self) -> float:
        return 1 - R * self.x[1] / self.x[0]


def _run_filter(flt: Filter, zs: np.ndarray, us: np.ndarray) -> np.ndarray:
    """Filtered states; the input over a step is the mean of its two ends."""
    out = np.empty((len(zs), len(flt.x)))
    for k, z in enumerate(zs):
        if k:
            flt.predict(0.5 * (us[k - 1] + us[k]))
        out[k] = flt.update(z)
    return out


def batch_window(log: Run, model: Model | None = None, q: float = TUNED["batch"]) -> np.ndarray:
    """Least-squares line through the last q seconds of speed."""
    n = max(6, int(round(q / DT_LOG)))
    out = np.zeros(len(log.t))
    for k in range(5, len(log.t)):
        i = max(0, k - n + 1)
        t, v = log.t[i:k + 1] - log.t[i:k + 1].mean(), log.v[i:k + 1]
        out[k] = (-(t @ v) / (t @ t) - K_DRAG * v.mean() ** 2) / G
    return out


N_WIN = 25


def _windows(log: Run) -> np.ndarray:
    k = np.arange(N_WIN - 1, len(log.t))[:, None] + np.arange(-N_WIN + 1, 1)[None]
    v0 = log.v[k].mean(1, keepdims=True)
    return np.c_[log.v[k] - v0, R * log.w[k] - v0, log.p[k] / 50, log.ay[k] / 5, v0 / 30]


def mlp_window(runs: list[Run], seed: int = 0, epochs: int = 1500):
    """Plain network: 0.25 s of the four sensors to friction in use, trained on smoothed deceleration."""
    X, Y = [], []
    for r in runs:
        v, dv = rts_smooth(r.v, SENSOR_NOISE["v"], q=60.0)
        X.append(_windows(r))
        Y.append(-(dv + K_DRAG * v ** 2)[N_WIN - 1:] / G)
    x, y = (torch.tensor(np.concatenate(a), dtype=torch.float32) for a in (X, Y))
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    _fit_net(net, x, y, torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2), epochs)

    def run(log: Run, model: Model | None = None) -> np.ndarray:
        out = np.zeros(len(log.t))
        with torch.no_grad():
            out[N_WIN - 1:] = net(torch.tensor(_windows(log), dtype=torch.float32)).squeeze(-1).numpy()
        return out
    return run


def speed_ekf(log: Run, model: Model | None = None, q=TUNED["speed"]) -> np.ndarray:
    """State (v, mu) from speed alone."""
    flt = Filter(lambda x, u: np.array([-x[1] * G - K_DRAG * x[0] ** 2, 0.0]), [0], [log.v[:10].mean(), 0.0], [0.05, 0.05],
                 q, [SENSOR_NOISE["v"] ** 2], n_sub=1)
    return _run_filter(flt, log.v[:, None], np.zeros((len(log.t), 2)))[:, 1]


def torque_ekf(log: Run, model: Model, q=TUNED["torque"]) -> np.ndarray:
    """State (v, w, mu, kb): wheel torque balance, no tyre model. q[4] is kb's prior variance."""
    def f(x, u):
        return np.array([-x[2] * G - K_DRAG * x[0] ** 2, (R * M * G * x[2] - x[3] * u[0]) / I, 0.0, 0.0])
    flt = Filter(f, [0, 1], [log.v[:10].mean(), log.w[:10].mean(), 0.0, model.kb], [0.05, 0.1, 0.05, q[4]], q[:4],
                 [SENSOR_NOISE["v"] ** 2, SENSOR_NOISE["w"] ** 2])
    return _run_filter(flt, np.c_[log.v, log.w], np.c_[log.p, log.ay])[:, 2]


def tyre_ekf(log: Run, model: Model, q=TUNED["pinn"], full: bool = False):
    """Friction in use from a TyreFilter; with `full`, the filtered states too."""
    o = _run_filter(TyreFilter(model, log.v[:10].mean(), log.w[:10].mean(), q), np.c_[log.v, log.w], np.c_[log.p, log.ay])
    s = np.clip(1 - R * o[:, 1] / o[:, 0], -S_MAX, S_MAX)
    mu = np.array([float(model.tyre(a, b)) for a, b in zip(s, log.ay)])
    return (mu, o) if full else mu


def tracking_plans(tyre: Tyre) -> dict[str, Plan]:
    def hold(frac, ay=0.0):
        p = frac * lock_pressure(tyre, CAR["Kb"], ay)
        return lambda t: 0.0 if t < 0.3 else p
    flat, turn = (lambda t: 0.0), (lambda t: 5.0)
    return {
        "Nothing unusual": Plan(30, flat, hold(0.85)),
        "Hill (0.08 rad)": Plan(30, flat, hold(0.85), grade=0.08),
        "Headwind (12 m/s)": Plan(30, flat, hold(0.85), wind=12.0),
        "Slow brakes (0.5 s)": Plan(30, flat, hold(0.85), tau=0.5),
        "Cornering (5 m/s2)": Plan(30, turn, hold(0.85, 5.0)),
        "Slow brakes + cornering": Plan(30, turn, hold(0.85, 5.0), tau=0.5),
        "Faded pads (-20 %)": Plan(30, flat, hold(0.95), pad=0.8),
    }


def rmse(estimate: np.ndarray, truth: Run) -> float:
    """RMSE of the friction in use, from 0.05 s before the brakes to 6 m/s."""
    sel = (truth.t > 0.24) & (truth.v > 6.0)
    return float(np.sqrt(np.mean((estimate - truth.F / (M * G))[sel] ** 2)))


def tracking(filters: dict, tyre: Tyre, n_noise: int = 5, noise_seed: int = 500) -> dict:
    """{effect: {filter: RMSE of the friction in use}}; `filters` maps a name to fn(log)."""
    out = {}
    for name, plan in tracking_plans(tyre).items():
        truth = simulate(plan, tyre)
        logs = [sense(truth, np.random.default_rng(noise_seed + j)) for j in range(n_noise)]
        out[name] = {k: float(np.mean([rmse(fn(log), truth) for log in logs])) for k, fn in filters.items()}
    return out


def tuning_runs(tyre: Tyre) -> list[tuple[Run, Run]]:
    """(log, truth) pairs that are not in the comparison."""
    limit = lock_pressure(tyre, CAR["Kb"], 0.0)
    truth = [simulate(p, tyre) for p in (
        Plan(27, lambda t: 0.0, lambda t: 0.0 if t < 0.3 else 0.7 * limit, tau=0.1),
        Plan(28, lambda t: 1.0, lambda t: 0.0 if t < 0.3 else 0.8 * limit, tau=0.02),
        Plan(32, lambda t: 3.0, lambda t: 0.0 if t < 0.3 else (0.5 if t < 1.5 else 0.75) * limit, tau=0.05, grade=0.03),
        Plan(29, lambda t: 0.0, lambda t: 0.0 if t < 0.3 else 0.75 * limit, tau=0.2, pad=0.9))]
    return [(sense(r, np.random.default_rng(90 + j)), r) for r in truth for j in range(2)]

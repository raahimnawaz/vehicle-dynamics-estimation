"""Held-out comparison on equal information.

Every model is calibrated on the same noisy logs and then judged on runs it never
saw. Two questions:

  stopping   How far does the car travel under ABS, and at what line pressure do
             the wheels lock? Answered before the run, from the calibrated model.
  tracking   How much grip is the tyre using now? Answered live, from the four
             sensors, under effects nobody told the estimator about.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import least_squares

from src.ml.wheel_pinn import Logs, WheelPINN
from src.physics.braking import CAR, DT_LOG, SENSOR_NOISE, Plan, Run, Tyre, sense, simulate
from src.physics.wheel import K_DRAG, mu_pacejka

G, M, R, I = CAR["g"], CAR["m"], CAR["R"], CAR["I"]


# --- models calibrated on the logs -------------------------------------------

@dataclass
class Model:
    name: str
    tyre: Tyre
    kb: float


def _fit_kb(f: np.ndarray, d: Logs) -> float:
    """Brake gain by least squares on the wheel equation, given friction f."""
    y = R * M * G * f - I * d.dw
    return float(d.p @ y / (d.p @ d.p))


def one_number(d: Logs) -> Model:
    """A single friction value from near-limit braking, ignoring cornering."""
    sel = d.s > 0.08
    mu = float(np.mean(-(d.dv[sel] + K_DRAG * d.v[sel] ** 2) / G))
    f = -(d.dv + K_DRAG * d.v ** 2) / G
    return Model("Batch fit: one friction value", Tyre("", lambda s: mu * np.minimum(np.asarray(s) / 0.05, 1.0),
                                            lambda a: np.ones_like(np.asarray(a, dtype=float))), _fit_kb(f, d))


def friction_circle(d: Logs) -> Model:
    """A single friction value with the textbook circle for cornering."""
    sel = d.s > 0.08
    f = -(d.dv + K_DRAG * d.v ** 2) / G
    fit = least_squares(lambda m: f[sel] - np.sqrt(np.clip(m[0] ** 2 - (d.ay[sel] / G) ** 2, 0, None)), [0.8])
    mu = float(fit.x[0])
    return Model("Batch fit: friction circle", Tyre("", lambda s: mu * np.minimum(np.asarray(s) / 0.05, 1.0),
                                         lambda a: np.sqrt(np.clip(1 - (np.asarray(a, dtype=float) / (G * mu)) ** 2, 0, None))), _fit_kb(f, d))


def grey_box(d: Logs, free_limit: bool = False) -> Model:
    """Pacejka formula with the friction circle, or with a free cornering limit and exponent."""
    def lat(q, a):
        limit, power = (q[5], q[6]) if free_limit else (G * q[2], 2.0)
        x = np.clip(np.abs(np.asarray(a, dtype=float)) / limit, 0.0, 1.0 - 1e-9)
        return (1 - x ** power) ** (1 / power)

    def parts(q):
        f = mu_pacejka(d.s, *q[:4]) * lat(q, d.ay) * G
        return d.dv + f + K_DRAG * d.v ** 2, (I * d.dw + q[4] * d.p) / (R * M) - f

    starts = [[8, 1.6, 0.8, 0.3, 30], [15, 1.4, 0.9, -0.5, 40], [25, 1.2, 0.7, 0.5, 50], [10, 2.0, 1.0, 0.0, 35]]
    lo, hi = [2, 1, 0.3, -2, 5], [40, 2.5, 1.3, 1, 100]
    if free_limit:
        starts, lo, hi = [x + [8.5, 2.0] for x in starts], lo + [5.0, 1.0], hi + [14.0, 6.0]
    w, best = (1.0, 1.0), None
    for _ in range(3):                      # weight each equation by its own noise, as the network does
        fits = [least_squares(lambda q: np.r_[w[0] * parts(q)[0], w[1] * parts(q)[1]], x, bounds=(lo, hi)) for x in starts]
        best = min(fits, key=lambda r: r.cost).x
        starts = [best] + starts[:3]
        w = tuple(1.0 / np.std(r) for r in parts(best))
    q = best
    name = "Batch fit: Pacejka, free cornering limit" if free_limit else "Batch fit: Pacejka"
    return Model(name, Tyre("", lambda s: mu_pacejka(s, *q[:4]), lambda a: lat(q, a)), float(q[4]))


def from_net(net: WheelPINN, name: str, ay_max: float = 8.0) -> Model:
    s = np.linspace(0, 0.35, 701)
    a = np.linspace(0, ay_max, 401)
    with torch.no_grad():
        mu = net.mu(torch.tensor(s, dtype=torch.float32)).numpy()
        lat = net.lat(torch.tensor(a, dtype=torch.float32)).numpy()
    return Model(name, Tyre("", lambda x: np.interp(x, s, mu), lambda x: np.interp(np.abs(x), a, lat)), float(net.kb.detach()))


def mlp_surface(d: Logs, seed: int = 0, epochs: int = 3000) -> Model:
    """Plain network: regress friction on (slip, a_y), with no equations of motion."""
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
    f = -(d.dv + K_DRAG * d.v ** 2) / G
    x = torch.tensor(np.c_[d.s * 5, np.abs(d.ay) / G], dtype=torch.float32)
    y = torch.tensor(f, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        (net(x).squeeze(-1) - y).pow(2).mean().backward()
        opt.step(); sched.step()
    s, a = np.linspace(0, 0.35, 351), np.linspace(0, 8, 161)
    with torch.no_grad():
        grid = net(torch.tensor(np.stack(np.meshgrid(s * 5, a / G, indexing="ij"), -1).reshape(-1, 2), dtype=torch.float32)).numpy().reshape(len(s), len(a))
    from scipy.interpolate import RegularGridInterpolator
    rgi = RegularGridInterpolator((s, a), grid, bounds_error=False, fill_value=None)
    return Model("MLP (no physics)", Surface(rgi), _fit_kb(f, d))


@dataclass(frozen=True)
class Surface:
    """A friction surface that is not a product of two curves."""
    rgi: object

    def __call__(self, s, a_y):
        s, a = np.broadcast_arrays(np.clip(s, 0, 0.35), np.abs(a_y))
        return self.rgi(np.stack([s, a], -1)).reshape(s.shape)

    def mu(self, s):
        return self(s, 0.0)

    def peak_at(self, ay):
        s = np.linspace(0, 0.35, 701)
        m = self(s, ay)
        i = int(np.argmax(m))
        return float(s[i]), float(m[i])

    @property
    def peak(self):
        return self.peak_at(0.0)

    def lat(self, a):
        return np.array([self.peak_at(x)[1] for x in np.atleast_1d(a)]) / self.peak[1]


# --- stopping -----------------------------------------------------------------

def abs_stop(tyre, kb, ay: float, v0: float = 30.0, v1: float = 10.0) -> float:
    r = simulate(Plan(v0, lambda t: ay, slip_ref=lambda t: 0.12 if t > 0.1 else 0.0, t_final=9.0), tyre, kb)
    i = int(np.argmax(r.v < v1))
    if i == 0:
        return float("nan")
    return float(np.trapezoid(r.v[:i + 1], r.t[:i + 1]))


def lock_pressure(tyre: Tyre, kb: float, ay: float) -> float:
    return R * M * G * tyre.peak[1] * float(np.squeeze(tyre.lat(ay))) / kb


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

# Process noise per state, tuned by `tune_filters` on runs that are not in the comparison.
Q_BATCH = 0.25                              # window length, s
Q_SPEED = (2e-4, 0.1)
Q_TORQUE = (0.02, 20.0, 0.2, 0.1, 1.0)      # last: prior variance of Kb
Q_TYRE = (2e-4, 2.0, 5e-4, 0.1)


class Filter:
    """EKF with numerical Jacobians and implicit-Euler steps (the wheel is stiff)."""

    def __init__(self, f, h_idx, x0, P0, Q, Rm, dt=DT_LOG, n_sub=5):
        n = len(x0)
        self.f, self.n_sub, self.dt = f, n_sub, dt / n_sub
        self.x, self.P = np.array(x0, float), np.diag(np.array(P0, float))
        self.H = np.eye(n)[list(h_idx)]
        self.Q, self.R, self.eye = np.diag(Q) * self.dt, np.diag(Rm), np.eye(n)
        self.eps = 1e-4 * np.maximum(np.abs(x0), 1.0)

    def predict(self, u):
        for _ in range(self.n_sub):
            fx = self.f(self.x, u)
            J = np.column_stack([(self.f(self.x + e * self.eye[i], u) - fx) / e for i, e in enumerate(self.eps)])
            A = np.linalg.inv(self.eye - self.dt * J)
            self.x = self.x + A @ fx * self.dt
            self.P = A @ self.P @ A.T + self.Q

    def update(self, z):
        H, P = self.H, self.P
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + self.R)
        self.x = self.x + K @ (z - H @ self.x)
        B = self.eye - K @ H
        self.P = B @ P @ B.T + K @ self.R @ K.T
        self.x[0] = max(self.x[0], 1.0)
        return self.x


def _run_filter(f, h_idx, x0, P0, Q, Rm, zs, us, n_sub=5):
    flt = Filter(f, h_idx, x0, P0, Q, Rm, n_sub=n_sub)
    out = np.empty((len(zs), len(x0)))
    for k, z in enumerate(zs):
        if k:
            flt.predict(us[k - 1])
        out[k] = flt.update(z)
    return out


def batch_window(log: Run, model: Model, q=Q_BATCH) -> np.ndarray:
    """Least-squares line through the last q seconds of speed."""
    n = max(3, int(round(q / DT_LOG)))
    out = np.zeros(len(log.t))
    for k in range(2, len(log.t)):
        i = max(0, k - n + 1)
        t = log.t[i:k + 1] - log.t[i:k + 1].mean()
        v = log.v[i:k + 1]
        out[k] = (-(t @ v) / (t @ t) - K_DRAG * v.mean() ** 2) / G if k - i >= 5 else 0.0
    return out


N_WIN = 25


def _windows(log: Run) -> np.ndarray:
    k = np.arange(N_WIN - 1, len(log.t))[:, None] + np.arange(-N_WIN + 1, 1)[None]
    v0 = log.v[k].mean(1, keepdims=True)
    return np.c_[log.v[k] - v0, R * log.w[k] - v0, log.p[k] / 50, log.ay[k] / 5, v0 / 30]


def mlp_window(runs: list[Run], seed: int = 0, epochs: int = 1500):
    """Plain network: 0.25 s of the four sensors to friction in use, trained on smoothed deceleration."""
    from src.ml.wheel_pinn import rts_smooth
    X, Y = [], []
    for r in runs:
        v, dv = rts_smooth(r.v, SENSOR_NOISE["v"], q=60.0)
        X.append(_windows(r)); Y.append(-(dv + K_DRAG * v ** 2)[N_WIN - 1:] / G)
    x, y = torch.tensor(np.concatenate(X), dtype=torch.float32), torch.tensor(np.concatenate(Y), dtype=torch.float32)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        (net(x).squeeze(-1) - y).pow(2).mean().backward()
        opt.step(); sched.step()

    def run(log: Run, model: Model) -> np.ndarray:
        out = np.zeros(len(log.t))
        with torch.no_grad():
            out[N_WIN - 1:] = net(torch.tensor(_windows(log), dtype=torch.float32)).squeeze(-1).numpy()
        return out
    return run


def speed_ekf(log: Run, model: Model, q=Q_SPEED) -> np.ndarray:
    """State (v, mu) from speed alone: the repo's original filter idea."""
    def f(x, u):
        return np.array([-x[1] * G - K_DRAG * x[0] ** 2, 0.0])
    o = _run_filter(f, [0], [log.v[:10].mean(), 0.0], [0.05, 0.05], list(q), [SENSOR_NOISE["v"] ** 2],
                    log.v[:, None], np.zeros((len(log.t), 2)), n_sub=1)
    return o[:, 1]


def torque_ekf(log: Run, model: Model, q=Q_TORQUE) -> np.ndarray:
    """State (v, w, mu, kb): wheel torque balance, no tyre model."""
    def f(x, u):
        return np.array([-x[2] * G - K_DRAG * x[0] ** 2, (R * M * G * x[2] - x[3] * u[0]) / I, 0.0, 0.0])
    o = _run_filter(f, [0, 1], [log.v[:10].mean(), log.w[:10].mean(), 0.0, model.kb], [0.05, 0.1, 0.05, q[4]], list(q[:4]),
                    [SENSOR_NOISE["v"] ** 2, SENSOR_NOISE["w"] ** 2], np.c_[log.v, log.w], np.c_[log.p, log.ay])
    return o[:, 2]


def tyre_filter(model: Model, v0: float, w0: float, q=None, dt: float = DT_LOG) -> Filter:
    """State (v, w, d, kb): a calibrated tyre inside the filter; input (p, a_y).

    d is an unknown deceleration (hill, wind); kb lets a fading pad show itself.
    """
    def f(x, u):
        s = min(max(1 - R * x[1] / x[0], 0.0), 0.35)
        mu = float(model.tyre(s, u[1]))
        return np.array([-mu * G - K_DRAG * x[0] ** 2 - x[2], (R * M * G * mu - x[3] * u[0]) / I, 0.0, 0.0])
    return Filter(f, [0, 1], [v0, w0, 0.0, model.kb], [0.05, 0.1, 0.5, 25.0], list(q or Q_TYRE),
                  [SENSOR_NOISE["v"] ** 2, SENSOR_NOISE["w"] ** 2], dt=dt)


def tyre_ekf(log: Run, model: Model, q=None, full: bool = False):
    flt = tyre_filter(model, log.v[:10].mean(), log.w[:10].mean(), q)
    o = np.empty((len(log.t), 4))
    for k in range(len(log.t)):
        if k:
            flt.predict((log.p[k - 1], log.ay[k - 1]))
        o[k] = flt.update(np.array([log.v[k], log.w[k]]))
    s = np.clip(1 - R * o[:, 1] / o[:, 0], 0, 0.35)
    mu = np.array([float(model.tyre(a, b)) for a, b in zip(s, log.ay)])
    return (mu, o) if full else mu


def tracking_plans(limit) -> dict[str, Plan]:
    def hold(frac, ay=0.0):
        return lambda t: 0.0 if t < 0.3 else frac * limit(ay)
    flat = lambda t: 0.0
    turn = lambda t: 5.0
    return {
        "Nothing unusual": Plan(30, flat, hold(0.85)),
        "Hill (0.08 rad)": Plan(30, flat, hold(0.85), grade=0.08),
        "Headwind (12 m/s)": Plan(30, flat, hold(0.85), wind=12.0),
        "Slow brakes (0.5 s)": Plan(30, flat, hold(0.85), tau=0.5),
        "Cornering (5 m/s2)": Plan(30, turn, hold(0.85, 5.0)),
        "Slow brakes + cornering": Plan(30, turn, hold(0.85, 5.0), tau=0.5),
        "Faded pads (-20 %)": Plan(30, flat, hold(0.95), pad=0.8),
    }


def tracking(filters: dict, tyre: Tyre, n_noise: int = 5, noise_seed: int = 500) -> dict:
    """{effect: {filter: RMSE of the friction in use}} from 0.1 s before braking."""
    limit = lambda ay: lock_pressure(tyre, CAR["Kb"], ay)
    out = {}
    for name, plan in tracking_plans(limit).items():
        truth = simulate(plan, tyre)
        used = truth.F / (M * G)
        sel = (truth.t > 0.24) & (truth.v > 6.0)
        rows = {k: [] for k in filters}
        for j in range(n_noise):
            log = sense(truth, np.random.default_rng(noise_seed + j))
            for k, (fn, model) in filters.items():
                rows[k].append(np.sqrt(np.mean((fn(log, model) - used)[sel] ** 2)))
        out[name] = {k: float(np.mean(v)) for k, v in rows.items()}
    return out


def tune_filters(model: Model, tyre: Tyre) -> dict:
    """Best process noise for each filter over a grid, on separate tuning runs."""
    from itertools import product
    limit = lock_pressure(tyre, CAR["Kb"], 0.0)
    runs = [simulate(p, tyre) for p in (
        Plan(27, lambda t: 0.0, lambda t: 0.0 if t < 0.5 else 0.7 * limit, tau=0.1),
        Plan(28, lambda t: 1.0, lambda t: 0.0 if t < 0.4 else 0.8 * limit, tau=0.02),
        Plan(32, lambda t: 2.0, lambda t: 0.0 if t < 0.4 else (0.5 if t < 1.5 else 0.8) * limit, tau=0.05, grade=0.03),
        Plan(29, lambda t: 0.0, lambda t: 0.0 if t < 0.4 else 0.75 * limit, tau=0.2, pad=0.9))]
    logs = [(sense(r, np.random.default_rng(90 + j)), r) for r in runs for j in range(2)]

    def score(fn, q):
        e = []
        for log, r in logs:
            sel = (r.t > 0.2) & (r.v > 6.0)
            e.append(np.mean((fn(log, model, q=q) - r.F / (M * G))[sel] ** 2))
        return float(np.sqrt(np.mean(e)))
    grids = {batch_window: (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5),
             speed_ekf: product((2e-4, 2e-2), (0.02, 0.05, 0.1, 0.2, 0.5, 1.5)),
             torque_ekf: product((2e-3, 2e-2), (0.2, 2.0, 20.0), (0.02, 0.07, 0.2, 0.7, 2.0), (0.01, 0.1, 1.0), (1.0, 4.0)),
             tyre_ekf: product((2e-4, 2e-3), (0.2, 2.0, 20.0), (5e-4, 5e-3, 0.05), (1e-3, 0.01, 0.1))}
    return {fn.__name__: min(((score(fn, q), q) for q in g)) for fn, g in grids.items()}

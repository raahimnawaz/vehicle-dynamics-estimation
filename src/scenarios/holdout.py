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
    return Model("One friction value", Tyre("", lambda s: mu * np.minimum(np.asarray(s) / 0.05, 1.0),
                                            lambda a: np.ones_like(np.asarray(a, dtype=float))), _fit_kb(f, d))


def friction_circle(d: Logs) -> Model:
    """A single friction value with the textbook circle for cornering."""
    sel = d.s > 0.08
    f = -(d.dv + K_DRAG * d.v ** 2) / G
    fit = least_squares(lambda m: f[sel] - np.sqrt(np.clip(m[0] ** 2 - (d.ay[sel] / G) ** 2, 0, None)), [0.8])
    mu = float(fit.x[0])
    return Model("Friction circle", Tyre("", lambda s: mu * np.minimum(np.asarray(s) / 0.05, 1.0),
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
    name = "Pacejka formula, free cornering limit" if free_limit else "Pacejka formula"
    return Model(name, Tyre("", lambda s: mu_pacejka(s, *q[:4]), lambda a: lat(q, a)), float(q[4]))


def from_net(net: WheelPINN, name: str, ay_max: float = 8.0) -> Model:
    s = np.linspace(0, 0.35, 701)
    a = np.linspace(0, ay_max, 401)
    with torch.no_grad():
        mu = net.mu(torch.tensor(s, dtype=torch.float32)).numpy()
        lat = net.lat(torch.tensor(a, dtype=torch.float32)).numpy()
    return Model(name, Tyre("", lambda x: np.interp(x, s, mu), lambda x: np.interp(np.abs(x), a, lat)), float(net.kb.detach()))


# --- stopping -----------------------------------------------------------------

def abs_stop(tyre, kb, ay: float, v0: float = 30.0, v1: float = 10.0) -> float:
    r = simulate(Plan(v0, lambda t: ay, slip_ref=lambda t: 0.12 if t > 0.1 else 0.0, t_final=9.0), tyre, kb)
    i = int(np.argmax(r.v < v1))
    if i == 0:
        return float("nan")
    return float(np.trapezoid(r.v[:i + 1], r.t[:i + 1]))


def lock_pressure(tyre: Tyre, kb: float, ay: float) -> float:
    return R * M * G * tyre.peak[1] * float(tyre.lat(ay)) / kb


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
Q_SPEED = (2e-4, 0.1)
Q_TORQUE = (0.02, 20.0, 0.2, 0.1, 1.0)      # last: prior variance of Kb
Q_TYRE = (2e-4, 2.0, 5e-4, 0.1)


def _run_filter(f, h_idx, x0, P0, Q, Rm, zs, us, n_sub=5):
    """EKF with numerical Jacobians and implicit-Euler steps (the wheel is stiff)."""
    n = len(x0)
    x, P = np.array(x0, float), np.diag(np.array(P0, float))
    H = np.zeros((len(h_idx), n))
    for i, j in enumerate(h_idx):
        H[i, j] = 1.0
    Qd, Rd = np.diag(Q) * DT_LOG / n_sub, np.diag(Rm)
    out = np.empty((len(zs), n))
    dt = DT_LOG / n_sub
    eye = np.eye(n)
    eps = 1e-4 * np.maximum(np.abs(x0), 1.0)
    for k, z in enumerate(zs):
        if k:
            for _ in range(n_sub):
                fx = f(x, us[k - 1])
                J = np.column_stack([(f(x + e * eye[i], us[k - 1]) - fx) / e for i, e in enumerate(eps)])
                A = np.linalg.inv(eye - dt * J)
                x = x + A @ fx * dt
                P = A @ P @ A.T + Qd
        S = H @ P @ H.T + Rd
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ (z - H @ x)
        P = (eye - K @ H) @ P @ (eye - K @ H).T + K @ Rd @ K.T
        x[0] = max(x[0], 1.0)
        out[k] = x
    return out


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


def tyre_ekf(log: Run, model: Model, q=Q_TYRE, full: bool = False):
    """State (v, w, d, kb): learned tyre inside the filter.

    d is an unknown deceleration (hill, wind); kb lets a fading pad show itself.
    """
    def f(x, u):
        s = min(max(1 - R * x[1] / x[0], 0.0), 0.35)
        mu = float(model.tyre(s, u[1]))
        return np.array([-mu * G - K_DRAG * x[0] ** 2 - x[2], (R * M * G * mu - x[3] * u[0]) / I, 0.0, 0.0])
    o = _run_filter(f, [0, 1], [log.v[:10].mean(), log.w[:10].mean(), 0.0, model.kb], [0.05, 0.1, 0.5, 25.0],
                    list(q),
                    [SENSOR_NOISE["v"] ** 2, SENSOR_NOISE["w"] ** 2], np.c_[log.v, log.w], np.c_[log.p, log.ay])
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
        sel = (truth.t > 0.2) & (truth.v > 6.0)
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
    grids = {speed_ekf: product((2e-4, 2e-2), (0.02, 0.05, 0.1, 0.2, 0.5, 1.5)),
             torque_ekf: product((2e-3, 2e-2), (0.2, 2.0, 20.0), (0.02, 0.07, 0.2, 0.7, 2.0), (0.01, 0.1, 1.0), (1.0, 4.0)),
             tyre_ekf: product((2e-4, 2e-3), (0.2, 2.0, 20.0), (5e-4, 5e-3, 0.05), (1e-3, 0.01, 0.1))}
    return {fn.__name__: min(((score(fn, q), q) for q in g)) for fn, g in grids.items()}

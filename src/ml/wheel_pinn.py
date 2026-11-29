"""One physics-informed network for braking and cornering.

Learns three things from noisy logs of (v, w, p, a_y), with slip not measured:

    mu(s)       tyre curve, no assumed formula
    lat(a_y)    share of grip left while cornering, no assumed formula
    Kb          brake torque per bar of line pressure

by asking the two equations of motion to hold at once:

    v'  + mu(s) lat(a_y) g + K v^2            = 0    (car)
    I w' - R m g mu(s) lat(a_y) + Kb p        = 0    (wheel)

The product mu * lat leaves one scale free; lat(0) = 1 fixes it. Pressure enters
the wheel equation, so a slow brake needs no correction to the tyre.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from src.physics.braking import CAR, DT_LOG, SENSOR_NOISE, TEXTBOOK, Plan, Run, Tyre, ay_range, sense, simulate

V_MIN = 6.0      # below this, speed noise dominates slip


def rts_smooth(z: np.ndarray, sigma: float, q: float, dt: float = DT_LOG):
    """Smoothed signal and derivative from a constant-acceleration Kalman smoother."""
    F = np.array([[1, dt, dt * dt / 2], [0, 1, dt], [0, 0, 1]])
    g = np.array([dt ** 3 / 6, dt ** 2 / 2, dt])
    Q = np.outer(g, g) * q * q / dt
    n = len(z)
    x, P = np.array([z[:5].mean(), 0.0, 0.0]), np.diag([sigma ** 2, 25.0, 25.0 * 100])
    xs, Ps, xp, Pp = [], [], [], []
    for k in range(n):
        if k:
            x, P = F @ x, F @ P @ F.T + Q
        xp.append(x); Pp.append(P)
        K = P[:, 0] / (P[0, 0] + sigma ** 2)
        x = x + K * (z[k] - x[0])
        P = P - np.outer(K, P[0])
        xs.append(x); Ps.append(P)
    for k in range(n - 2, -1, -1):
        C = Ps[k] @ F.T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xs[k] + C @ (xs[k + 1] - xp[k + 1])
    xs = np.array(xs)
    return xs[:, 0], xs[:, 1]


@dataclass
class Logs:
    v: np.ndarray
    s: np.ndarray
    p: np.ndarray
    ay: np.ndarray
    dv: np.ndarray
    dw: np.ndarray
    s_true: np.ndarray


def build_logs(runs: list[Run], truth: list[Run] | None = None, noise: float = 1.0) -> Logs:
    roll = [(r.v[:20].mean(), r.w[:20].mean()) for r in runs]        # rolling free, before the brakes
    R = sum(v for v, _ in roll) / sum(w for _, w in roll)
    out = []
    for i, r in enumerate(runs):
        v, dv = rts_smooth(r.v, noise * SENSOR_NOISE["v"], q=60.0)
        w, dw = rts_smooth(r.w, noise * SENSOR_NOISE["w"], q=4000.0)
        p, _ = rts_smooth(r.p, noise * SENSOR_NOISE["p"], q=3e4)
        ay, _ = rts_smooth(r.ay, noise * SENSOR_NOISE["ay"], q=40.0)
        s = 1.0 - R * w / v
        keep = (v > V_MIN) & (r.w > 5.0)
        keep[:8] = keep[-8:] = False
        st = truth[i].s if truth is not None else s
        out.append(np.stack([v, s, p, ay, dv, dw, st])[:, keep])
    return Logs(*np.concatenate(out, axis=1))


def calibration_plans(seed: int = 0, n_runs: int = 24, corner: str = "mixed", tyre: Tyre = TEXTBOOK) -> list[Plan]:
    """Half the runs sweep slip through the peak, half hold pressure below the limit."""
    rng = np.random.default_rng(1000 + seed)
    hi = ay_range(tyre)
    plans = []
    for i in range(n_runs):
        ay0, ay1 = 0.0, 0.0
        if corner == "mixed" and i % 3:
            ay0, ay1 = rng.uniform(0, 1.0), rng.uniform(2.0, hi)
            if rng.random() < 0.5:
                ay0, ay1 = ay1, ay0
        elif corner == "never_straight":
            ay0, ay1 = rng.uniform(0.5 * hi, hi, 2)
        sign = rng.choice([-1.0, 1.0])
        t0, dur = rng.uniform(0.2, 1.0), rng.uniform(0.8, 2.0)

        def lat(t, a=ay0, b=ay1, t0=t0, dur=dur, sign=sign):
            return sign * (a + (b - a) * min(max((t - t0) / dur, 0.0), 1.0))

        v0 = rng.uniform(24, 34)
        if i % 2 == 0:
            s_max, dur_s = rng.uniform(0.22, 0.32), rng.uniform(2.0, 3.0)
            plans.append(Plan(v0, lat, slip_ref=lambda t, m=s_max, d=dur_s: m * min(max(t - 0.2, 0) / d, 1.0),
                              tau=rng.uniform(0.012, 0.02)))
        else:
            a_max = max(abs(ay0), abs(ay1))
            limit = CAR["R"] * CAR["m"] * CAR["g"] * tyre.peak[1] * float(tyre.lat(a_max)) / CAR["Kb"]
            lv = rng.uniform(0.4, 0.92, 3) * limit
            plans.append(Plan(v0, lat, pressure=lambda t, lv=lv: 0.0 if t < 0.2 else float(lv[min(int((t - 0.2) / 1.2), 2)]),
                              tau=rng.uniform(0.02, 0.3)))
    return plans


def calibration_set(seed: int = 0, n_runs: int = 24, corner: str = "mixed", tyre: Tyre = TEXTBOOK,
                    noise: float = 1.0, radius_error: float = 0.0, pressure_delay: int = 0) -> Logs:
    """Simulated, sensed and smoothed calibration runs.

    `radius_error` scales the wheel speed the car reports; `pressure_delay` shifts the
    pressure channel by that many 10 ms samples.
    """
    logs, truth = calibration_runs(seed, n_runs, corner, tyre, noise, radius_error, pressure_delay)
    return build_logs(logs, truth, noise)


def calibration_runs(seed: int = 0, n_runs: int = 24, corner: str = "mixed", tyre: Tyre = TEXTBOOK,
                     noise: float = 1.0, radius_error: float = 0.0, pressure_delay: int = 0):
    """Sensed runs and the truth behind them."""
    rng = np.random.default_rng(seed)
    truth = [simulate(p, tyre) for p in calibration_plans(seed, n_runs, corner, tyre)]
    logs = [sense(r, rng, {k: noise * v for k, v in SENSOR_NOISE.items()}) for r in truth]
    for r in logs:
        r.w = r.w * (1.0 + radius_error)
        if pressure_delay:
            r.p = np.r_[np.full(pressure_delay, r.p[0]), r.p[:-pressure_delay]]
    return logs, truth


def _mlp(h: int = 32) -> nn.Sequential:
    return nn.Sequential(nn.Linear(1, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))


class WheelPINN(nn.Module):
    def __init__(self, use_lateral: bool = True):
        super().__init__()
        self.mu_head, self.lat_head = _mlp(), _mlp()
        self.log_kb = nn.Parameter(torch.log(torch.tensor(25.0)))
        self.use_lateral = use_lateral

    @property
    def kb(self):
        return self.log_kb.exp()

    def mu(self, s):
        return 1.1 * torch.sigmoid(self.mu_head(s.reshape(-1, 1))).squeeze(-1)

    def lat(self, ay):
        if not self.use_lateral:
            return torch.ones_like(ay)
        return 1.05 * torch.sigmoid(self.lat_head((ay.abs() / CAR["g"]).reshape(-1, 1))).squeeze(-1)

    def forward(self, s, ay):
        return self.mu(s) * self.lat(ay)


def residuals(net, b):
    """Both equations of motion, in m/s^2."""
    f = net(b["s"], b["ay"]) * CAR["g"]
    car = b["dv"] + f + CAR["k"] / CAR["m"] * b["v"] ** 2
    wheel = (CAR["I"] * b["dw"] + net.kb * b["p"]) / (CAR["R"] * CAR["m"]) - f
    return car, wheel


def train(logs: Logs, seed: int = 0, epochs: int = 4000, lr: float = 5e-3, w_anchor: float = 50.0,
          use_wheel: bool = True, use_lateral: bool = True) -> WheelPINN:
    torch.manual_seed(seed)
    net = WheelPINN(use_lateral)
    b = {k: torch.tensor(getattr(logs, k), dtype=torch.float32) for k in ("v", "s", "p", "ay", "dv", "dw")}
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr / 50)
    zero = torch.zeros(1)
    wc, ww = 1.0, 1.0
    for e in range(epochs):
        opt.zero_grad()
        car, wheel = residuals(net, b)
        if e in (epochs // 4, epochs // 2):      # weight each equation by its own noise
            wc, ww = 1 / float(car.detach().var()), 1 / float(wheel.detach().var())
            n = wc + ww; wc, ww = 2 * wc / n, 2 * ww / n
        loss = wc * car.pow(2).mean() + 2.0 * net.mu(zero).pow(2).mean()
        if use_wheel:
            loss = loss + ww * wheel.pow(2).mean()
        if use_lateral:
            loss = loss + w_anchor * (net.lat(zero) - 1).pow(2).mean()
        loss.backward()
        opt.step(); sched.step()
    net.stats = {"car_rms": float(car.detach().std()), "wheel_rms": float(wheel.detach().std()), "wc": wc, "ww": ww}
    return net

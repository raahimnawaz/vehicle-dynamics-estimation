"""Recovering a tyre curve mu(s) when slip is measured directly.

  * `MuNet`      : s -> mu, free-form network, no shape prior.
  * `PacejkaNet` : four learnable constants in the analytic Pacejka formula.

Both train on the same ODE residual. `pinn_loss` records why three shape priors
were tried on MuNet and removed. The network for braking with wheel dynamics,
cornering and measured pressure is `src/ml/wheel_pinn.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from src.physics.wheel import (
    DEFAULTS,
    PACEJKA_DRY,
    mu_pacejka,
    ramp_slip,
    simulate,
    sweep_slip,
)


@dataclass
class Dataset:
    v: np.ndarray
    s: np.ndarray
    dv_dt: np.ndarray
    run_id: np.ndarray


class MuNet(nn.Module):
    """Small MLP s -> mu. 1.1*sigmoid caps mu just above 1.0 with headroom so
    the network can both reach and fall back from the Pacejka peak (~0.9) --
    a clean sigmoid at exactly 1.0 saturates the gradient and the network
    cannot represent the post-peak fall-off."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        x = s.view(-1, 1)
        return 1.1 * torch.sigmoid(self.net(x)).squeeze(-1)


def _smooth(arr: np.ndarray, w: int = 7) -> np.ndarray:
    """Centred moving average with EDGE padding, not zero padding.

    `np.convolve(mode="same")` pads with zeros, which drags the first/last w//2
    samples of a braking trace toward 0 -- e.g. v_s[0] fell to ~0.55*v0 and its
    finite-difference dv/dt spiked to ~330 m/s^2. Those corrupted boundary
    samples were only kept out of the training set incidentally, by the
    |dv/dt| < 12 mask downstream; a gentler schedule or a looser mask would let
    them through. Edge padding keeps the endpoints on the signal so the guard is
    no longer load-bearing. (Formal-inspection defect D-02.)
    """
    arr = np.asarray(arr, dtype=float)
    if w <= 1:
        return arr
    kernel = np.ones(w) / w
    padded = np.pad(arr, (w // 2, (w - 1) // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def generate_dataset(
    n_runs: int = 8,
    t_final: float = 4.0,
    dt: float = 0.01,
    noise_v: float = 0.15,
    seed: int = 0,
    pacejka: dict | None = None,
) -> tuple[Dataset, dict]:
    """Roll the system out under several brake-controller slip schedules.

    Ground truth is the Pacejka 'Magic Formula'; the PINN must recover the
    peak and post-peak fall-off without being told the functional form.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, t_final, dt)
    pj = pacejka or PACEJKA_DRY

    def mu_true(s):
        return mu_pacejka(s, **pj)

    vs, ss, dvs, rids = [], [], [], []
    for run in range(n_runs):
        v0 = float(rng.uniform(22.0, 32.0))
        # Use a sweep schedule (slip ramps from 0 to s_max across the whole
        # braking event) instead of a hold schedule. This is the key to making
        # the recovery problem well-posed: the data covers EVERY slip value in
        # [0, s_max] uniformly, so the post-peak fall-off is identifiable
        # rather than buried inside a single plateau.
        s_max = float(rng.uniform(0.20, 0.35))
        hold_start = float(rng.uniform(0.0, 0.3))
        sched = sweep_slip(s_max=s_max, t_total=t_final, hold_start=hold_start)

        v_clean = simulate(v0, t, sched, mu_true)
        v_noisy = v_clean + rng.normal(0.0, noise_v, size=len(t))
        s_t = np.array([sched(ti) for ti in t])

        v_s = _smooth(v_noisy, w=9)
        dv_dt = np.gradient(v_s, dt)
        # |dv/dt| < 12 m/s^2 covers everything physically plausible. Velocity
        # filter at 4 m/s keeps us above the noise floor while preserving
        # late-braking samples where slip is highest.
        mask = (v_s > 4.0) & (np.abs(dv_dt) < 12.0)
        vs.append(v_s[mask])
        ss.append(s_t[mask])
        dvs.append(dv_dt[mask])
        rids.append(np.full(int(mask.sum()), run, dtype=int))

    ds = Dataset(
        v=np.concatenate(vs),
        s=np.concatenate(ss),
        dv_dt=np.concatenate(dvs),
        run_id=np.concatenate(rids),
    )
    meta = {
        "model": "pacejka",
        "params": pj,
        "n_samples": int(len(ds.v)),
        "s_range": (float(ds.s.min()), float(ds.s.max())),
    }
    return ds, meta


def pinn_loss(net: MuNet, ds: Dataset, lam_concave: float = 0.0,
              lam_zero: float = 2.0) -> tuple[torch.Tensor, dict]:
    """Loss = ODE residual + boundary (+ optional concavity prior).

    `lam_concave` defaults to 0. Read the history before turning it back on --
    this loss went through three shape priors and every one of them encoded a
    claim about tire physics that turned out to be false:

      1. Monotonicity, penalising d_mu/ds < 0. A real tire curve FALLS after
         the peak, so this forbade the correct answer outright. The network
         saturated and it read as a capacity problem.

      2. Symmetric smoothness, penalising (d2_mu/ds2)^2. Same defect in
         disguise: it punishes the concavity that FORMS the peak exactly as
         hard as convexity.

      3. One-sided concavity, penalising relu(d2_mu/ds2)^2 -- the version
         this repo shipped. Subtler, and still wrong. The true Pacejka curve
         is CONVEX on s in [0.233, 0.300], 22.3% of the evaluation range,
         because the post-peak fall flattens out toward the sliding-friction
         asymptote. The prior penalises exactly that flattening; the penalty
         it assigns to the ground-truth curve is 0.34, not 0.

    With the prior on, the recovered curve has no interior peak at all -- its
    maximum sits at the right edge of the grid on every seed tested. Dropping
    it recovers the peak at s = 0.124-0.127 (truth: 0.127) with mean |d_mu| of
    0.013, against 0.061 with the prior, consistently across seeds.

    The data does not need the help: pointwise inversion of the ODE residual
    puts the empirical peak at s = 0.110, mu = 0.897, close to the true
    (0.127, 0.900). The shape was always in the measurements -- each prior was
    an assumption fighting them.

    The boundary term pins mu(0) ~ 0 (no force without slip), which is a
    genuine physical constraint rather than a guess about curve shape, and
    stays on.
    """
    p = DEFAULTS
    s = torch.tensor(ds.s, dtype=torch.float32)
    v = torch.tensor(ds.v, dtype=torch.float32)
    dv = torch.tensor(ds.dv_dt, dtype=torch.float32)

    mu = net(s)
    dv_pred = -mu * p["g"] - (p["k"] / p["m"]) * v * v
    loss_data = torch.mean((dv - dv_pred) ** 2)

    # Optional concavity prior on a dense grid: d2_mu / ds2 <= 0. Off by
    # default -- see the docstring. Skipped entirely when lam_concave == 0 so
    # we do not pay for two autograd passes we are going to multiply by zero.
    if lam_concave > 0.0:
        s_grid = torch.linspace(0.0, 0.3, 80, requires_grad=True)
        mu_grid = net(s_grid)
        dmu_ds = torch.autograd.grad(mu_grid.sum(), s_grid, create_graph=True)[0]
        d2mu_ds2 = torch.autograd.grad(dmu_ds.sum(), s_grid, create_graph=True)[0]
        loss_concave = torch.mean(torch.relu(d2mu_ds2) ** 2)
    else:
        loss_concave = torch.zeros((), dtype=torch.float32)

    # mu(0) = 0
    loss_zero = (net(torch.tensor([0.0])) ** 2).mean()

    total = loss_data + lam_concave * loss_concave + lam_zero * loss_zero
    return total, {
        "data":    float(loss_data.item()),
        "concave": float(loss_concave.item()),
        "zero":    float(loss_zero.item()),
    }


def train_pinn(ds: Dataset, *, epochs: int = 4000, lr: float = 5e-3,
               seed: int = 0, verbose: bool = False) -> tuple[MuNet, list[float]]:
    torch.manual_seed(seed)
    net = MuNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    history: list[float] = []
    for epoch in range(epochs):
        opt.zero_grad()
        loss, parts = pinn_loss(net, ds)
        loss.backward()
        opt.step()
        if epoch % 200 == 0 or epoch == epochs - 1:
            history.append(float(loss.item()))
            if verbose:
                print(f"  epoch {epoch:4d}  total={loss.item():.4f}  "
                      f"data={parts['data']:.4f}  "
                      f"concave={parts['concave']:.4f}  "
                      f"zero={parts['zero']:.4f}")
    return net, history


def evaluate_curve(net: MuNet, n: int = 200, s_max: float = 0.3
                   ) -> tuple[np.ndarray, np.ndarray]:
    s = np.linspace(0.0, s_max, n)
    with torch.no_grad():
        mu = net(torch.tensor(s, dtype=torch.float32)).numpy()
    return s, mu


# ---------------------------------------------------------------------------
# Grey-box Pacejka: parametric ID with 4 learnable scalars.
# ---------------------------------------------------------------------------

class PacejkaNet(nn.Module):
    """Grey-box Pacejka: four learnable scalars (B, C, D, E) wired through
    the analytic magic formula. Trained on the same ODE residual as MuNet
    but with no free-form MLP -- the shape is guaranteed physically valid by
    construction.

    Parameter ranges are kept physical via softplus / sigmoid wrappers so
    Adam can't drive them into nonsense values.
    """

    def __init__(self,
                 B0: float = 8.0, C0: float = 1.6,
                 D0: float = 0.85, E0: float = 0.3):
        super().__init__()
        # Use unconstrained params + smooth maps to physical ranges.
        # softplus keeps B,C strictly positive; sigmoid maps D in (0,1.2),
        # E in (-2, 2).
        import math
        self._B_raw = nn.Parameter(torch.tensor(math.log(math.expm1(B0))))
        self._C_raw = nn.Parameter(torch.tensor(math.log(math.expm1(C0))))
        self._D_raw = nn.Parameter(torch.tensor(
            math.log(D0 / (1.2 - D0))))                       # inv-sigmoid * 1.2
        self._E_raw = nn.Parameter(torch.tensor(
            math.log((E0 + 2.0) / (2.0 - E0))))               # inv-sigmoid * (-2,2)

    @property
    def B(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self._B_raw)

    @property
    def C(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self._C_raw)

    @property
    def D(self) -> torch.Tensor:
        return 1.2 * torch.sigmoid(self._D_raw)

    @property
    def E(self) -> torch.Tensor:
        return 4.0 * torch.sigmoid(self._E_raw) - 2.0

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        s_clip = torch.clamp(s, min=0.0)
        Bs = self.B * s_clip
        inner = Bs - self.E * (Bs - torch.arctan(Bs))
        return self.D * torch.sin(self.C * torch.arctan(inner))

    def params_dict(self) -> dict:
        return {
            "B": float(self.B.item()),
            "C": float(self.C.item()),
            "D": float(self.D.item()),
            "E": float(self.E.item()),
        }


def pacejka_loss(net: PacejkaNet, ds: Dataset) -> tuple[torch.Tensor, dict]:
    p = DEFAULTS
    s = torch.tensor(ds.s, dtype=torch.float32)
    v = torch.tensor(ds.v, dtype=torch.float32)
    dv = torch.tensor(ds.dv_dt, dtype=torch.float32)

    mu = net(s)
    dv_pred = -mu * p["g"] - (p["k"] / p["m"]) * v * v
    loss_data = torch.mean((dv - dv_pred) ** 2)
    return loss_data, {"data": float(loss_data.item())}


def train_pacejka(ds: Dataset, *, epochs: int = 3000, lr: float = 1e-2,
                  seed: int = 0, verbose: bool = False
                  ) -> tuple[PacejkaNet, list[float]]:
    torch.manual_seed(seed)
    net = PacejkaNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    history: list[float] = []
    for epoch in range(epochs):
        opt.zero_grad()
        loss, _ = pacejka_loss(net, ds)
        loss.backward()
        opt.step()
        if epoch % 200 == 0 or epoch == epochs - 1:
            history.append(float(loss.item()))
            if verbose:
                p = net.params_dict()
                print(f"  epoch {epoch:4d}  loss={loss.item():.4f}  "
                      f"B={p['B']:.2f} C={p['C']:.2f} D={p['D']:.3f} E={p['E']:.3f}")
    return net, history


def evaluate_pacejka_curve(net: PacejkaNet, n: int = 200, s_max: float = 0.3
                           ) -> tuple[np.ndarray, np.ndarray]:
    s = np.linspace(0.0, s_max, n)
    with torch.no_grad():
        mu = net(torch.tensor(s, dtype=torch.float32)).numpy()
    return s, mu

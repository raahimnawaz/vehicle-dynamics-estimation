"""On noiseless synthetic data the SciPy batch estimator must recover (mu, k)
within tight tolerance. If this regresses, the loss surface or the optimiser
configuration has drifted.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.estimation.kalman import VehicleEKF
from src.estimation.optimize import estimate
from src.ml.pinn import MuNet, evaluate_curve
from src.ml.train import FrictionNet, generate_training_data
from src.physics.wheel import K_DRAG, PACEJKA_DRY, mu_pacejka, pacejka_peak
from src.physics.wheel import simulate as simulate_given_slip
from src.simulation.run_sim import simulate


def test_recovers_parameters_noiseless():
    # true_k is deliberately OFF the optimiser's seed (estimate() starts k at
    # K_DRAG): with the truth equal to the seed the k half of "recovery" started
    # at the answer and a broken k-search could still pass (D-04). At 1.5*K_DRAG
    # the simplex must actually travel to find it.
    true_mu, true_k = 0.7, 1.5 * K_DRAG
    v0, dt = 30.0, 0.01
    t = np.arange(0, 4, dt)
    v = simulate([true_mu, true_k], v0, t, dt)

    mu_est, k_est = estimate(v, v0, t, dt)

    assert abs(mu_est - true_mu) < 1e-3, f"mu off: got {mu_est}, want {true_mu}"
    # Relative, not absolute: K_DRAG is ~2.7e-4, so the absolute 1e-3 bound this
    # replaces was ~4x the value it guards and would have passed for k_est = 0.
    # The bound is 2e-2 (not tighter) because Nelder-Mead's default xatol=1e-4 is
    # an ABSOLUTE simplex tolerance, so at this scale it stops refining k while
    # still a few e-3 out; mu, being O(1), lands far tighter.
    assert abs(k_est - true_k) / true_k < 2e-2, f"k off: got {k_est}, want {true_k}"


def test_recovers_mu_under_modest_noise():
    rng = np.random.default_rng(0)
    true_mu, true_k = 0.7, K_DRAG
    v0, dt = 30.0, 0.01
    t = np.arange(0, 4, dt)
    v = simulate([true_mu, true_k], v0, t, dt) + rng.normal(0, 0.1, size=len(t))

    mu_est, _ = estimate(v, v0, t, dt)
    assert abs(mu_est - true_mu) < 0.02


# --- the committed networks, against the truth they were trained for ---------------------

ROOT = Path(__file__).parents[1]


def test_friction_net_reads_constant_friction():
    """Guards the drag constant in its training data: with the wrong one it is off by far more."""
    net = FrictionNet(50)
    net.load_state_dict(torch.load(ROOT / "models" / "friction_net.pth", weights_only=True))
    t = np.arange(0, 1, 0.01)
    for mu in (0.5, 0.7, 0.9):
        v = simulate([mu, K_DRAG], 30.0, t, 0.01)
        obs = np.stack([v[:50] + np.random.default_rng(s).normal(0, 0.5, 50) for s in range(40)])
        with torch.no_grad():
            got = net(torch.tensor(obs, dtype=torch.float32)).numpy()
        assert abs(np.median(got) - mu) < 0.06, (mu, np.median(got))


def test_friction_net_training_data_uses_the_truth_drag():
    np.random.seed(0)
    X, y = generate_training_data(4000, 50)
    slope = (X[:, -1] - X[:, 0]).numpy() / 0.49
    v = X.mean(1).numpy()
    assert abs(np.mean(slope + y[:, 0].numpy() * 9.81 + K_DRAG * v ** 2)) < 0.1


def test_mu_net_recovers_the_curve():
    """The network baked into the C++ port."""
    net = MuNet()
    net.load_state_dict(torch.load(ROOT / "models" / "pinn_mu.pth", weights_only=True))
    s, mu = evaluate_curve(net, s_max=0.28)
    assert np.abs(mu - mu_pacejka(s, **PACEJKA_DRY)).mean() < 0.03
    assert s[int(np.argmax(mu))] == pytest.approx(pacejka_peak(**PACEJKA_DRY)[0], abs=0.02)


def test_filter_and_batch_share_the_truth_drag():
    t = np.arange(0, 3, 0.01)
    v = simulate_given_slip(28.0, t, lambda _: 0.13, mu_pacejka)
    obs = v + np.random.default_rng(0).normal(0, 0.25, len(t))
    mu = float(mu_pacejka(0.13))
    assert abs(estimate(obs, 28.0, t, 0.01)[0] - mu) < 0.02
    ekf = VehicleEKF(mu_init=0.5, v_init=28.0)
    ekf.R[0, 0] = 0.0625
    for z in obs:
        ekf.predict(0.01)
        ekf.update(z)
    assert abs(ekf.x[1] - mu) < 0.05
    assert ekf.rho_cd_a / (2 * ekf.m) == pytest.approx(K_DRAG)

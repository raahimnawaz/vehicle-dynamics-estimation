"""The wheel-dynamics simulator, the single PINN and the held-out comparison."""

import numpy as np
import pytest
import torch

from src.estimation.kalman import VehicleEKF
from src.estimation.optimize import estimate
from src.ml.wheel_pinn import WheelPINN, calibration_set, residuals, rts_smooth, train
from src.physics.braking import (CAR, OFF_FORMULA, TEXTBOOK, Plan, sense, simulate)
from src.physics.wheel import K_DRAG, mu_pacejka, simulate as simulate_given_slip
from src.scenarios import holdout as H

FLAT = lambda t: 0.0


def hold(p, t0=0.3):
    return lambda t: 0.0 if t < t0 else p


def test_energy_balance():
    """Work by the brakes, tyre slip and drag must equal the energy lost."""
    r = simulate(Plan(30, FLAT, hold(80.0), tau=0.05))
    ke = 0.5 * CAR["m"] * r.v ** 2 + 0.5 * CAR["I"] * r.w ** 2
    power = CAR["Kb"] * r.p * r.w + r.F * (r.v - CAR["R"] * r.w) + CAR["k"] * r.v ** 3
    assert (ke[0] - ke[-1]) == pytest.approx(np.trapezoid(power, r.t), rel=1e-3)


def test_steady_braking_force_matches_the_torque():
    r = simulate(Plan(30, FLAT, hold(60.0)))
    i = (r.t > 1.0) & (r.t < 2.0)
    assert np.allclose(CAR["R"] * r.F[i], (CAR["Kb"] * r.p + CAR["I"] * np.gradient(r.w, r.t))[i], rtol=1e-3)


def test_wheels_lock_above_the_limit_and_not_below():
    p = H.lock_pressure(TEXTBOOK, CAR["Kb"], 0.0)
    assert simulate(Plan(30, FLAT, hold(0.93 * p))).s.max() < 0.2
    assert simulate(Plan(30, FLAT, hold(1.08 * p))).s.max() > 0.9


def test_slow_brakes_do_not_change_the_tyre():
    """Force at a given slip must not depend on how fast the pressure arrived."""
    for tau in (0.02, 0.3, 0.8):
        r = simulate(Plan(30, FLAT, hold(80.0), tau=tau))
        assert np.allclose(r.F / (CAR["m"] * CAR["g"]), mu_pacejka(r.s), atol=1e-9)


def test_cornering_lengthens_the_stop():
    d = [H.abs_stop(TEXTBOOK, CAR["Kb"], ay) for ay in (0.0, 3.0, 5.5)]
    assert d[0] < d[1] < d[2]


def test_step_size_is_converged():
    import src.physics.braking as B
    a = simulate(Plan(30, FLAT, hold(90.0)))
    old, B.SUBSTEPS = B.SUBSTEPS, 80
    try:
        b = simulate(Plan(30, FLAT, hold(90.0)))
    finally:
        B.SUBSTEPS = old
    n = min(len(a.t), len(b.t))
    assert np.abs(a.v[:n] - b.v[:n]).max() < 1e-3


def test_sensors_hide_force_and_slip():
    log = sense(simulate(Plan(30, FLAT, hold(60.0))), np.random.default_rng(0))
    assert np.isnan(log.F).all() and np.isnan(log.s).all()


def test_smoother_recovers_a_derivative():
    t = np.arange(0, 3, 0.01)
    x, dx = rts_smooth(30 - 8 * t + np.random.default_rng(0).normal(0, 0.15, len(t)), 0.15, 60.0)
    assert np.abs(dx[20:-20] + 8).mean() < 0.4


def test_radius_error_is_calibrated_out():
    a = calibration_set(0, n_runs=4)
    b = calibration_set(0, n_runs=4, radius_error=0.01)
    assert np.abs(a.s - b.s).max() < 1e-3


def test_truth_satisfies_both_residuals():
    """With the true tyre, both equations close to the sensor noise."""
    d = calibration_set(0, n_runs=6)
    b = {k: torch.tensor(getattr(d, k), dtype=torch.float32) for k in ("v", "s", "p", "ay", "dv", "dw")}
    b["s"] = torch.tensor(d.s_true, dtype=torch.float32)
    net = WheelPINN()
    net.forward = lambda s, ay: torch.tensor(TEXTBOOK(s.numpy(), ay.numpy()), dtype=torch.float32)
    net.log_kb.data = torch.log(torch.tensor(CAR["Kb"]))
    car, wheel = residuals(net, b)
    car, wheel = car.detach(), wheel.detach()
    assert abs(float(car.mean())) < 0.05 and abs(float(wheel.mean())) < 0.05
    assert float(car.std()) < 0.6 and float(wheel.std()) < 0.2


def test_estimators_share_the_truth_drag():
    """Guards C1: with nothing perturbed, each estimator must be at the noise floor."""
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


@pytest.mark.slow
@pytest.mark.parametrize("tyre", [TEXTBOOK, OFF_FORMULA], ids=lambda t: t.name)
def test_pinn_recovers_both_tyres(tyre):
    from src.scenarios.wheel_study import errors
    e = errors(train(calibration_set(0, tyre=tyre), 0), tyre)
    assert e["mu"] < 0.012 and e["lat"] < 0.010
    assert abs(e["kb"] / CAR["Kb"] - 1) < 0.02
    assert abs(e["peak_s"] - tyre.peak[0]) < 0.02


@pytest.mark.slow
def test_recovery_needs_straight_line_data_or_the_anchor():
    from src.scenarios.wheel_study import errors
    assert errors(train(calibration_set(0), 0, w_anchor=2.0), TEXTBOOK)["mu"] > 0.1


@pytest.mark.slow
def test_held_out_prediction():
    d = calibration_set(1)
    pinn = H.from_net(train(d, 1), "PINN")
    rows = H.stopping([pinn, H.one_number(d)], TEXTBOOK)
    assert max(abs(x) for r in rows["PINN"].values() for x in r) < 3.0
    assert max(abs(x) for r in rows["Batch fit: one friction value"].values() for x in r) > 8.0


@pytest.mark.slow
def test_filter_finds_a_faded_pad():
    grey = H.grey_box(calibration_set(0))
    p = 0.95 * H.lock_pressure(TEXTBOOK, CAR["Kb"], 0.0)
    log = sense(simulate(Plan(30, FLAT, hold(p), pad=0.8)), np.random.default_rng(0))
    _, x = H.tyre_ekf(log, grey, full=True)
    assert x[-100, 3] == pytest.approx(0.8 * CAR["Kb"], rel=0.05)

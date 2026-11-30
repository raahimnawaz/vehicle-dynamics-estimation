"""The wheel-dynamics simulator, the single PINN and the held-out comparison."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import src.physics.braking as B
from src.ml.wheel_pinn import WheelPINN, build_logs, calibration_plans, calibration_runs, calibration_set, residuals, rts_smooth, train
from src.physics.braking import CAR, OFF_FORMULA, TEXTBOOK, Plan, lock_pressure, sense, simulate
from src.scenarios import holdout as H
from src.scenarios.wheel_study import errors, live_filters

ROOT = Path(__file__).parents[1]
FLAT = lambda t: 0.0


def hold(p, t0=0.3):
    return lambda t: 0.0 if t < t0 else p


def committed_net() -> WheelPINN:
    net = WheelPINN()
    net.load_state_dict(torch.load(ROOT / "models" / "wheel_pinn.pth", weights_only=True))
    return net


# --- the simulator ---------------------------------------------------------------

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


@pytest.mark.parametrize("tyre", [TEXTBOOK, OFF_FORMULA], ids=lambda t: t.name)
@pytest.mark.parametrize("ay", [0.0, 5.0])
def test_lock_pressure_is_where_the_wheels_lock(tyre, ay):
    p = lock_pressure(tyre, CAR["Kb"], ay)

    def slip(q):
        r = simulate(Plan(30, lambda t: ay, hold(q), t_final=6.0), tyre)
        return r.s[r.v > 8].max()
    assert slip(0.99 * p) < 0.2 and slip(1.01 * p) > 0.5


def test_slow_brakes_do_not_change_the_tyre():
    """Force at a given slip must not depend on how fast the pressure arrived."""
    for tau in (0.02, 0.3, 0.8):
        r = simulate(Plan(30, FLAT, hold(80.0), tau=tau))
        assert np.allclose(r.F / (CAR["m"] * CAR["g"]), [TEXTBOOK(s, 0.0) for s in r.s], atol=1e-9)


def test_a_rolling_wheel_follows_the_car():
    r = simulate(Plan(30, FLAT, hold(0.0), t_final=3.0))
    assert np.abs(r.s).max() < 1e-3


def test_hill_and_wind_have_the_right_sign():
    v = {k: simulate(Plan(30, FLAT, hold(50.0), t_final=2.0, **kw)).v[-1]
         for k, kw in {"flat": {}, "uphill": {"grade": 0.08}, "downhill": {"grade": -0.08},
                       "headwind": {"wind": 12.0}, "tailwind": {"wind": -12.0}}.items()}
    assert v["uphill"] < v["flat"] < v["downhill"] and v["headwind"] < v["flat"] < v["tailwind"]


def test_cornering_lengthens_the_stop():
    d = [H.abs_stop(TEXTBOOK, CAR["Kb"], ay) for ay in (0.0, 3.0, 5.5)]
    assert d[0] < d[1] < d[2]


def test_step_is_fourth_order_with_moving_inputs(monkeypatch):
    """Pressure and cornering are sampled inside the step, not only at its start."""
    plan = Plan(30, lambda t: 3.0 * min(t, 1.0), lambda t: 90.0 * min(max(t - 0.3, 0.0), 1.0), tau=0.05, t_final=2.0)
    v = {}
    for n in (10, 20, 80):
        monkeypatch.setattr(B, "SUBSTEPS", n)
        v[n] = simulate(plan).v
    assert np.abs(v[20] - v[80]).max() < 1e-6
    assert np.abs(v[10] - v[80]).max() > 8 * np.abs(v[20] - v[80]).max()


def test_instant_pressure_is_allowed():
    assert np.isfinite(simulate(Plan(30, FLAT, hold(60.0), tau=0.0, t_final=1.0)).v).all()


def test_car_parameters_are_used():
    a = simulate(Plan(30, FLAT, hold(40.0), t_final=1.5), car={**CAR, "Kb": 80.0})
    b = simulate(Plan(30, FLAT, hold(80.0), t_final=1.5))
    assert np.allclose(a.v, b.v, atol=1e-6)


def test_sensors_hide_force_and_slip():
    log = sense(simulate(Plan(30, FLAT, hold(60.0), t_final=1.0)), np.random.default_rng(0))
    assert np.isnan(log.F).all() and np.isnan(log.s).all()


# --- the network -----------------------------------------------------------------

def test_exact_facts_hold_for_any_weights():
    for seed in range(5):
        torch.manual_seed(seed)
        net = WheelPINN()
        s = torch.linspace(-0.3, 0.3, 61)
        assert net.mu(torch.zeros(1)).item() == 0.0 and net.lat(torch.zeros(1)).item() == 1.0
        assert torch.allclose(net.mu(-s), -net.mu(s)) and torch.allclose(net.lat(-s), net.lat(s))


def test_smoother_recovers_a_derivative():
    t = np.arange(0, 3, 0.01)
    x, dx = rts_smooth(30 - 8 * t + np.random.default_rng(0).normal(0, 0.15, len(t)), 0.15, 60.0)
    assert np.abs(dx[20:-20] + 8).mean() < 0.4


def test_calibration_never_sees_exact_slip():
    plans = calibration_plans(0, 8)
    assert all(p.sensor_seed is not None for p in plans if p.slip_ref is not None)
    assert len({p.sensor_seed for p in plans if p.slip_ref is not None}) == 4


def test_radius_error_is_calibrated_out():
    a, b = calibration_set(0, n_runs=4), calibration_set(0, n_runs=4, radius_error=0.01)
    assert np.abs(a.s - b.s).max() < 1e-3


def test_truth_satisfies_both_residuals():
    """With the true tyre, both equations close to the sensor noise."""
    runs, truth = calibration_runs(0, n_runs=6)
    d = build_logs(runs, truth)
    b = {k: torch.tensor(getattr(d, k), dtype=torch.float32) for k in ("v", "s", "p", "ay", "dv", "dw")}
    b["s"] = torch.tensor(d.s_true, dtype=torch.float32)
    net = WheelPINN()
    net.forward = lambda s, ay: torch.tensor(TEXTBOOK(s.numpy(), ay.numpy()), dtype=torch.float32)
    net.log_kb.data = torch.log(torch.tensor(CAR["Kb"]))
    car, wheel = (r.detach() for r in residuals(net, b))
    assert abs(float(car.mean())) < 0.08 and abs(float(wheel.mean())) < 0.08
    assert float(car.std()) < 1.2 and float(wheel.std()) < 1.2


def test_committed_network_is_the_published_one():
    study = json.loads((ROOT / "results" / "wheel_study.json").read_text())
    want = next(r for r in study["runs"] if r["tyre"] == "textbook" and r["seed"] == 0)["errors"]["PINN"]
    got = errors(H.from_net(committed_net(), "PINN"), TEXTBOOK)
    assert got == pytest.approx(want, rel=1e-3)
    assert got["mu"] < 0.02 and got["lat"] < 0.02 and abs(got["kb"] / CAR["Kb"] - 1) < 0.02


# --- estimators --------------------------------------------------------------------

@pytest.fixture(scope="module")
def calibrated():
    """Every calibrated model on a small textbook set, with the committed network as the PINN."""
    runs, truth = calibration_runs(0, n_runs=12)
    d = build_logs(runs, truth)
    models = (H.one_number(d), H.friction_circle(d), H.grey_box(d), H.grey_box(d, free_limit=True),
              H.mlp_surface(d, epochs=1500), H.from_net(committed_net(), "PINN"))
    return runs, {m.name: m for m in models}


def test_models_share_the_tyre_interface(calibrated):
    """Scalars and arrays, signed slip, and a peak, for every kind of model."""
    for m in calibrated[1].values():
        assert np.shape(m.tyre.lat(2.0)) == () and np.shape(m.tyre.lat(np.zeros(3))) == (3,)
        assert float(m.tyre(0.0, 0.0)) == 0.0 and float(m.tyre(-0.1, 1.0)) == pytest.approx(-float(m.tyre(0.1, 1.0)))
        assert 0.04 < m.tyre.peak[0] < 0.2 and 0.7 < m.tyre.peak[1] < 1.0
        assert m.kb == pytest.approx(CAR["Kb"], rel=0.05)


def test_stopping_errors_are_finite_and_ranked(calibrated):
    rows = H.stopping(list(calibrated[1].values()), TEXTBOOK, ays=(0.0, 5.0))
    e = {m: np.array([x for v in r.values() for x in v]) for m, r in rows.items()}
    assert all(np.isfinite(x).all() for x in e.values())
    assert np.abs(e["PINN"]).max() < 4.0 and np.abs(e["Batch fit: Pacejka"]).max() < 4.0
    assert np.abs(e["Batch fit: one friction value"]).max() > 6.0


def test_every_live_method_is_sound(calibrated):
    """Nominal run and a hill: errors near each method's noise floor. Guards drag and gravity too."""
    runs, models = calibrated
    rows = H.tracking(live_filters(models, runs, 0), TEXTBOOK, n_noise=1)
    limit = {"Batch fit": 0.16, "EKF, speed only": 0.15, "EKF, wheel torque": 0.07, "MLP": 0.06,
             "EKF + Pacejka": 0.03, "EKF + Pacejka, free limit": 0.03, "EKF + PINN": 0.03}
    for effect in ("Nothing unusual", "Hill (0.08 rad)"):
        for name, worst in limit.items():
            assert rows[effect][name] < worst, (effect, name, rows[effect][name])
    assert rows["Faded pads (-20 %)"]["EKF + PINN"] < 0.04


def test_brake_gain_holds_still_while_coasting():
    rng = np.random.default_rng(0)
    f = H.TyreFilter(H.Model("", TEXTBOOK, 40.0), 30.0, 100.0, H.TUNED["pinn"], dt=0.005, n_sub=2)
    for _ in range(2000):
        f.predict(np.array([rng.normal(0, 1.0), 0.0]))
        f.update(np.array([30.0 + rng.normal(0, 0.15), 100.0 + rng.normal(0, 0.3)]))
    assert f.x[3] == pytest.approx(40.0, abs=0.01)


def test_filter_finds_a_faded_pad(calibrated):
    p = 0.95 * lock_pressure(TEXTBOOK, CAR["Kb"], 0.0)
    log = sense(simulate(Plan(30, FLAT, hold(p), pad=0.8)), np.random.default_rng(0))
    _, x = H.tyre_ekf(log, calibrated[1]["PINN"], full=True)
    assert x[-100, 3] == pytest.approx(0.8 * CAR["Kb"], rel=0.06)


def test_a_car_that_never_slows_is_an_error():
    with pytest.raises(RuntimeError):
        H.abs_stop(TEXTBOOK, CAR["Kb"], 0.0, v0=30.0, v1=2.0)


# --- slow: training ------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("tyre", [TEXTBOOK, OFF_FORMULA], ids=lambda t: t.name)
def test_pinn_recovers_both_tyres(tyre):
    e = errors(H.from_net(train(calibration_set(0, tyre=tyre), 0), "PINN"), tyre)
    assert e["mu"] < 0.02 and e["lat"] < 0.02
    assert abs(e["kb"] / CAR["Kb"] - 1) < 0.02
    assert abs(e["peak_s"] - tyre.peak[0]) < 0.03


@pytest.mark.slow
def test_factors_need_the_anchor():
    assert errors(H.from_net(train(calibration_set(0), 0, anchored=False), ""), TEXTBOOK)["mu"] > 0.1


@pytest.mark.slow
def test_held_out_prediction():
    d = calibration_set(1)
    e = np.array([x for r in H.stopping([H.from_net(train(d, 1), "PINN")], TEXTBOOK)["PINN"].values() for x in r])
    assert np.isfinite(e).all() and np.abs(e).max() < 3.0

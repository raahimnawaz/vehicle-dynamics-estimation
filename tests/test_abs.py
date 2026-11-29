"""The closed ABS loop and the supervisor that picks the controller."""

import numpy as np
import pytest
import torch

from src.control import abs_loop as A
from src.ml.wheel_pinn import WheelPINN
from src.scenarios import holdout as H


@pytest.fixture(scope="module")
def pinn():
    net = WheelPINN()
    net.load_state_dict(torch.load("models/wheel_pinn.pth", weights_only=True))
    return H.from_net(net, "PINN")


def stop(name):
    return next(s for s in A.stops() if s.name.startswith(name))


def modes(r):
    m = [row[6] for row in r["log"]]
    return [(r["log"][i][0], m[i]) for i in range(len(m)) if i == 0 or m[i] != m[i - 1]]


def extra(s, r):
    return 100 * (r["dist"] / A.best_possible(s) - 1)


def test_no_abs_locks_the_wheel():
    assert A.run(stop("Panic stop"), A.Driver())["locked"] > 2.0


@pytest.mark.parametrize("make", [A.Rules, A.SlipPI])
def test_model_free_abs_holds_the_wheel(make):
    s = stop("Panic stop")
    r = A.run(s, make(), 1)
    assert r["stopped"] and r["locked"] < 0.3 and extra(s, r) < 15


def test_no_controller_beats_the_physics(pinn):
    for s in A.stops()[1:4]:
        assert extra(s, A.run(s, A.TyreControl(pinn), 2)) > -0.5


def test_supervisor_leaves_a_gentle_stop_to_the_driver(pinn):
    assert {m for _, m in modes(A.run(stop("Gentle"), A.Supervisor(pinn, {}, {}), 1))} <= {"driver"}


def test_supervisor_uses_the_tyre_model_on_a_known_road(pinn):
    s = stop("Panic stop in a corner")
    r = A.run(s, A.Supervisor(pinn, {}, {}), 1)
    assert [m for _, m in modes(r)][:2] == ["driver", "PINN"]
    assert "slip PI" not in {m for _, m in modes(r)} and extra(s, r) < 4


def test_supervisor_falls_back_on_a_wet_patch_and_returns(pinn):
    s = stop("Wet patch, 1.2")
    r = A.run(s, A.Supervisor(pinn, {}, {}), 1)
    m = modes(r)
    left = next(t for t, k in m if k == "slip PI")
    back = next(t for t, k in m if k == "PINN" and t > 2.2)
    assert 1.2 <= left < 1.3 and back < 3.0 and extra(s, r) < 8


def test_supervisor_rescales_the_tyre_when_the_road_stays_wet(pinn):
    s = stop("Dry to wet")
    r = A.run(s, A.Supervisor(pinn, {}, {}), 1)
    assert "PINN, rescaled" in {m for _, m in modes(r)}
    assert extra(s, r) < extra(s, A.run(s, A.SlipPI(), 1))


def test_commands_never_exceed_the_pedal(pinn):
    for make in (A.Rules, A.SlipPI, lambda: A.TyreControl(pinn), lambda: A.Supervisor(pinn, {}, {})):
        r = A.run(A.Stop("", demand=lambda t: 70.0 if t > 0.15 else 0.0), make(), 1)
        assert max(row[5] for row in r["log"]) <= 70.0


def test_loop_is_seeded(pinn):
    a, b = (A.run(stop("Panic stop"), A.Supervisor(pinn, {}, {}), 5)["dist"] for _ in range(2))
    assert np.isclose(a, b)

"""The closed ABS loop and the supervisor that picks the controller."""

from pathlib import Path

import numpy as np
import pytest
import torch

import reproduce
from src.control import abs_loop as A
from src.ml.wheel_pinn import WheelPINN
from src.physics.braking import CAR, TEXTBOOK
from src.scenarios import holdout as H
from src.scenarios import tune

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def pinn():
    net = WheelPINN()
    net.load_state_dict(torch.load(ROOT / "models" / "wheel_pinn.pth", weights_only=True))
    return H.from_net(net, "PINN")


def stop(name):
    return next(s for s in A.stops() if s.name == name)


def modes(r):
    m = [row[6] for row in r["log"]]
    return [(r["log"][i][0], m[i]) for i in range(len(m)) if i == 0 or m[i] != m[i - 1]]


def used(r, v_min=4.0):
    return {row[6] for row in r["log"] if row[1] > v_min}


# --- the harness ---------------------------------------------------------------------

def test_no_abs_locks_the_wheel():
    assert A.run(stop("Panic stop"), A.Driver())["locked"] > 2.0


def test_no_controller_beats_the_physics(pinn):
    for s in A.stops():
        for make in (A.SlipPI, lambda: A.TyreControl(pinn)):
            assert A.extra(s, A.run(s, make(), 2)) > 0.0, s.name


def test_best_possible_is_close_for_a_perfect_controller():
    """A controller that knows everything must come within a point of the bound."""
    s = stop("Panic stop")

    class Oracle(A.Controller):
        def step(self, t, z, demand):
            return min(demand, H.lock_pressure(TEXTBOOK, CAR["Kb"], 0.0) * 0.998)
    assert 0.0 < A.extra(s, A.run(s, Oracle(), 0)) < 4.0


def test_distance_counts_from_the_pedal():
    late = A.Stop("", demand=lambda t: 140.0 if t > 3.0 else 0.0, t_max=20.0)
    early = A.best_possible(stop("Panic stop"))
    assert 0.93 * early < A.best_possible(late) < early           # drag has slowed the car a little


def test_wet_tyre_never_uses_more_grip_than_it_has():
    for tyre, peak in ((A.WET, 0.55), (A.SNOW, 0.3), (A.ICE, 0.1)):
        for ay in (0.0, 0.5 * peak * A.G, 0.9 * peak * A.G):
            assert np.hypot(tyre.peak[1] * float(tyre.lat(ay)), ay / A.G) <= peak + 1e-6


def test_random_stops_are_seeded_and_every_one_ends(pinn):
    for k in range(4):
        s, again = A.random_stop(k), A.random_stop(k)
        assert (s.v0, s.pad, s.demand(7.0), s.a_y(0.0), s.road(9.0).name) == (again.v0, again.pad, again.demand(7.0), again.a_y(0.0), again.road(9.0).name)
        r = A.run(s, A.Supervisor(pinn), k)
        assert r["stopped"] and A.extra(s, r) < 45
    assert len({A.random_stop(k).v0 for k in range(50)}) == 50


def test_loop_is_seeded(pinn):
    a, b = (A.run(stop("Panic stop"), A.Supervisor(pinn), 5)["dist"] for _ in range(2))
    assert a == b


# --- every controller ------------------------------------------------------------------

@pytest.mark.parametrize("make", [A.Rules, A.SlipPI], ids=["rules", "pi"])
def test_model_free_abs_holds_the_wheel(make):
    s = stop("Panic stop")
    r = A.run(s, make(), 1)
    assert r["stopped"] and r["locked_fast"] == 0.0 and A.extra(s, r) < 15


def all_controllers(pinn):
    return (A.Rules, A.SlipPI, lambda: A.TyreControl(pinn), lambda: A.Supervisor(pinn))


def test_commands_never_exceed_the_pedal(pinn):
    for make in all_controllers(pinn):
        r = A.run(A.Stop("", demand=lambda t: 70.0 if t > 0.15 else 0.0), make(), 1)
        assert max(row[5] for row in r["log"]) <= 70.0


def test_lifting_the_pedal_and_pressing_again(pinn):
    s = stop("Pedal lifted and pressed again")
    for make in all_controllers(pinn):
        r = A.run(s, make(), 3)
        assert r["stopped"] and A.extra(s, r) < 20
        assert all(row[5] == 0.0 for row in r["log"] if 1.22 < row[0] < 1.58)


def test_a_second_stop_with_the_same_controller(pinn):
    for make in all_controllers(pinn):
        c = make()
        A.run(stop("Dry to wet at 1.2 s"), c, 1)
        s = stop("Panic stop")
        assert A.extra(s, A.run(s, c, 2)) < A.extra(s, A.run(s, make(), 2)) + 4.0


def test_controllers_follow_the_loop_rate(pinn):
    s = stop("Panic stop")
    for make in (A.SlipPI, lambda: A.TyreControl(pinn), lambda: A.Supervisor(pinn)):
        for rate in (200, 400, 1000):
            assert A.extra(s, A.run(s, make(), 1, rate=rate)) < 5.0


# --- PINN control and the supervisor ------------------------------------------------------

@pytest.mark.parametrize("seed", range(6))
def test_no_false_alarm_on_a_road_that_does_not_change(pinn, seed):
    for name in ("Panic stop", "Panic stop in a corner", "Faded pads, -20 %"):
        r = A.run(stop(name), A.Supervisor(pinn), 100 + seed)
        assert used(r) <= {"driver", "PINN"}, (name, modes(r))
        assert A.extra(stop(name), r) < 3.0


def test_a_long_cruise_changes_nothing(pinn):
    s = stop("Cruise 8 s, then panic")
    for make in (lambda: A.TyreControl(pinn), lambda: A.Supervisor(pinn)):
        c = make()
        assert A.extra(s, A.run(s, c, 4)) < 3.0


def test_supervisor_leaves_a_gentle_stop_to_the_driver(pinn):
    assert used(A.run(stop("Gentle stop"), A.Supervisor(pinn), 1), 0.0) == {"driver"}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_supervisor_finds_the_new_grip_and_the_old_one(pinn, seed):
    s = stop("Wet patch, 1.2 to 2.2 s")
    r = A.run(s, A.Supervisor(pinn), seed)
    wet = {row[6] for row in r["log"] if 1.4 < row[0] < 2.2}
    dry = {row[6] for row in r["log"] if row[0] > 2.5 and row[1] > 5.0}
    assert "PINN, rescaled" in wet and "PINN" not in wet and dry == {"PINN"} and A.extra(s, r) < 6


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_grip_estimate_on_a_wet_road(pinn, seed):
    s = stop("Dry to wet at 1.2 s")
    c = A.TyreControl(pinn)
    r = A.run(A.Stop(s.name, road=s.road, t_max=2.2), c, seed)
    assert not r["stopped"] and c.flt.x[3] == pytest.approx(A.WET.peak[1] / TEXTBOOK.peak[1], abs=0.08)
    assert A.extra(s, A.run(s, A.Supervisor(pinn), seed)) < A.extra(s, A.run(s, A.SlipPI(), seed))


def test_supervisor_copes_with_ice(pinn):
    s = stop("Onto ice at 0.6 s, from 14 m/s")
    r = A.run(s, A.Supervisor(pinn), 1)
    assert r["stopped"] and r["locked_fast"] < 0.5 and A.extra(s, r) < A.extra(s, A.run(s, A.SlipPI(), 1)) + 5


def test_every_shipped_setting_is_one_the_search_can_choose():
    d = A.DEFAULTS
    q = dict(zip(("q_v", "q_w", "q_kb", "q_k"), d["filter"]["q"]))
    shipped = {**d, "pinn": {**d["pinn"], **q, "alarm": d["filter"]["alarm"], "reopen": d["filter"]["reopen"]}}
    for kind, grid in tune.GRIDS.items():
        assert set(shipped[kind]) == set(grid) and all(v in grid[k] for k, v in shipped[kind].items()), kind


def test_the_figure_has_a_colour_for_every_mode():
    assert set(reproduce.MODE_COLOUR) == set(A.Supervisor.MODES)

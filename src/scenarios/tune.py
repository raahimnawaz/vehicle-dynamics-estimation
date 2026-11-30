"""The searches behind every tuned constant, on runs that are not in the comparison.

    python -m src.scenarios.tune filters        # holdout.TUNED
    python -m src.scenarios.tune controllers    # defaults in control/abs_loop.py

Models come from calibration seed 100, which the study does not use. The controllers'
search starts from the middle of every grid and prints the settings to use: for each one,
the middle of the range around its best value that scores within FLAT of the best.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import torch

from src.control import abs_loop as A
from src.ml.wheel_pinn import WheelPINN, calibration_set, train
from src.physics.braking import OFF_FORMULA, TEXTBOOK, Tyre
from src.scenarios import holdout as H

SEED = 100
NOISE = (900, 901, 902)
FLAT = 0.1               # points of extra distance

# kind -> {parameter: values to try}.
GRIDS = {
    "rules": {"hi": (0.10, 0.11, 0.13, 0.16, 0.20), "lo": (0.08, 0.095, 0.11, 0.13, 0.16, 0.2, 0.3, 0.4, 0.5),
              "build": (10.0, 20.0, 40.0, 80.0, 160.0, 300.0), "keep": (0.75, 0.85, 0.9, 0.95, 1.0), "dump": (800.0, 1500.0, 2500.0, 5000.0)},
    "pi": {"kp": (200.0, 300.0, 400.0, 500.0, 650.0, 800.0, 1000.0), "ki": (2000.0, 5000.0, 8000.0, 10000.0, 12000.0),
           "ref": (0.09, 0.10, 0.11, 0.12, 0.13, 0.14)},
    "pinn": {"kp": (300.0, 450.0, 600.0, 900.0, 1300.0), "ki": (0.0, 400.0, 800.0, 1600.0),
             "q_v": (2e-4, 2e-3, 2e-2, 0.2, 2.0), "q_w": (2.0, 10.0, 50.0, 200.0, 1000.0), "q_kb": (1e-3, 0.01, 0.1, 1.0, 10.0),
             "q_k": (1e-6, 1e-5, 1e-4, 1e-3, 1e-2), "alarm": (4.0, 6.0, 8.0, 12.0, 20.0), "reopen": (0.1, 0.2, 0.3, 0.5)},
    "supervisor": {"sd_max": (0.04, 0.06, 0.08, 0.12, 0.2)},
}


def _pinn_args(p: dict) -> dict:
    q = tuple(p[k] for k in ("q_v", "q_w", "q_kb", "q_k"))
    return {"kp": p["kp"], "ki": p["ki"], "filter_args": {"q": q, "alarm": p["alarm"], "reopen": p["reopen"]}}


def _one(job) -> tuple[float, float]:
    """Extra distance (%) and lock time (s) of one tuning stop; one that never ends counts as 300 %."""
    kind, params, state, pinn_args, i, noise = job
    torch.set_num_threads(1)
    if kind in ("pinn", "supervisor"):
        net = WheelPINN()
        net.load_state_dict(state)
        model = H.from_net(net, "PINN")
    make = {"rules": lambda: A.Rules(**params), "pi": lambda: A.SlipPI(**params),
            "pinn": lambda: A.TyreControl(model, **_pinn_args(params)),
            "supervisor": lambda: A.Supervisor(model, tyre_args=pinn_args, **params)}[kind]
    stop = A.tuning_stops()[i]
    r = A.run(stop, make(), noise)
    return A.extra(stop, r) if r["stopped"] else 300.0, r["locked"]


def search(kind: str, ex, state=None, pinn_args=None, max_sweeps: int = 5) -> dict:
    """Coordinate search, one parameter at a time over its grid until a sweep changes nothing,
    then the middle of each flat range. The score is the mean extra distance. A best value at
    the end of its grid is reported, so the grid can be widened."""
    grids, seen, runs = GRIDS[kind], {}, [(i, k) for i in range(len(A.tuning_stops())) for k in NOISE]

    def scores(tries):
        new = [p for p in tries if tuple(p.values()) not in seen]
        out = list(ex.map(_one, [(kind, p, state, pinn_args, *r) for p in new for r in runs], chunksize=2))
        seen.update((tuple(p.values()), m) for p, m in zip(new, np.reshape(out, (len(new), len(runs), 2)).mean(1)))
        return [seen[tuple(p.values())] for p in tries]

    best = {k: g[len(g) // 2] for k, g in grids.items()}
    value, locked = scores([best])[0]
    print(f"  {kind}: start {value:.2f} %, locked {locked:.2f} s")
    for _ in range(max_sweeps):
        before = value
        for name, grid in grids.items():
            tries = [{**best, name: g} for g in grid]
            got = scores(tries)
            print(f"    {name:9s} " + "  ".join(f"{g:g}: {s:.2f} ({k:.2f} s)" for g, (s, k) in zip(grid, got)), flush=True)
            i = int(np.argmin([s for s, _ in got]))
            if got[i][0] < value - 1e-9:
                value, best = got[i][0], tries[i]
        if value == before:
            break
    edge = [k for k, g in grids.items() if best[k] in (g[0], g[-1])]
    print(f"  {kind}: best {value:.2f} %  {best}" + (f"   at a grid edge: {', '.join(edge)}" if edge else ""))
    chosen = {}
    for name, grid in grids.items():
        got = [s for s, _ in scores([{**best, name: g} for g in grid])]
        lo = hi = grid.index(best[name])
        while lo > 0 and got[lo - 1] <= value + FLAT:
            lo -= 1
        while hi < len(grid) - 1 and got[hi + 1] <= value + FLAT:
            hi += 1
        chosen[name] = grid[(lo + hi) // 2]
    final = scores([chosen])[0]
    print(f"  {kind}: use  {final[0]:.2f} %, locked {final[1]:.2f} s  {chosen}", flush=True)
    return chosen


def tune_controllers() -> None:
    state = train(calibration_set(SEED), SEED).state_dict()
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1), mp_context=mp.get_context("spawn")) as ex:
        search("rules", ex)
        search("pi", ex)
        search("supervisor", ex, state, _pinn_args(search("pinn", ex, state)))


FILTER_GRIDS = {
    "batch": [(q,) for q in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)],
    "speed": list(product((2e-5, 2e-4, 2e-3, 2e-2), (0.02, 0.05, 0.1, 0.2, 0.5, 1.5))),
    "torque": list(product((2e-4, 2e-3, 2e-2), (2.0, 20.0, 200.0), (0.007, 0.02, 0.07, 0.2, 0.7), (1e-3, 0.01, 0.1), (0.25, 1.0, 4.0))),
    "tyre": list(product((2e-5, 2e-4, 2e-3, 2e-2), (0.02, 0.07, 0.2, 2.0), (5e-5, 5e-4, 5e-3, 0.05), (1e-4, 1e-3, 0.01, 0.1, 1.0))),
}
_runs, _models = [], []


def _freeze(m: H.Model) -> tuple:
    """A model as tables, so it can be sent to a worker."""
    s, a = np.linspace(0, H.S_MAX, 1401), np.linspace(0, 8.5, 851)
    return s, m.tyre.mu(s), a, m.tyre.lat(a), m.kb


def _thaw(d: tuple) -> H.Model:
    s, mu, a, lat, kb = d
    return H.Model("", Tyre("", lambda x: np.interp(x, s, mu), lambda x: np.interp(np.abs(x), a, lat)), kb)


def _start(frozen: list) -> None:
    torch.set_num_threads(1)
    _runs[:] = [H.tuning_runs(t) for t in (TEXTBOOK, OFF_FORMULA)]
    _models[:] = [{k: _thaw(v) for k, v in d.items()} for d in frozen]


def _filter_score(job) -> float:
    """RMSE of the friction in use, pooled over both tyres' tuning runs."""
    method, q = job
    fn, key = {"batch": (lambda log, m, q: H.batch_window(log, m, q[0]), "pinn"), "speed": (H.speed_ekf, "pinn"),
               "torque": (H.torque_ekf, "pacejka")}.get(method, (H.tyre_ekf, method))
    return float(np.sqrt(np.mean([H.rmse(fn(log, models[key], q=q), truth) ** 2
                                  for pairs, models in zip(_runs, _models) for log, truth in pairs])))


def tune_filters() -> None:
    frozen = []
    for tyre in (TEXTBOOK, OFF_FORMULA):
        d = calibration_set(SEED, tyre=tyre)
        models = {"pacejka": H.grey_box(d), "pacejka_free": H.grey_box(d, free_limit=True), "pinn": H.from_net(train(d, SEED), "PINN")}
        frozen.append({k: _freeze(m) for k, m in models.items()})
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1), mp_context=mp.get_context("spawn"), initializer=_start, initargs=(frozen,)) as ex:
        for method in ("batch", "speed", "torque", "pacejka", "pacejka_free", "pinn"):
            grid = FILTER_GRIDS.get(method, FILTER_GRIDS["tyre"])
            scores = list(ex.map(_filter_score, [(method, q) for q in grid], chunksize=2))
            order = np.argsort(scores)
            print(f"  {method:13s} best {grid[order[0]]}  RMSE {scores[order[0]]:.4f}   next {grid[order[1]]} {scores[order[1]]:.4f}", flush=True)


if __name__ == "__main__":
    {"filters": tune_filters, "controllers": tune_controllers}[sys.argv[1]]()

"""The studies behind the single PINN: recovery, ablations, stress, held-out tests, ABS."""

from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import torch

from src.control import abs_loop as A
from src.ml.wheel_pinn import WheelPINN, build_logs, calibration_runs, calibration_set, train
from src.physics.braking import AY_RANGE, OFF_FORMULA, TEXTBOOK
from src.scenarios import holdout as H

TYRES = {t.name: t for t in (TEXTBOOK, OFF_FORMULA)}


def errors(model: H.Model, tyre) -> dict:
    """Mean error of each recovered curve over the range the calibration covers."""
    s, a = np.linspace(0.0, 0.30, 301), np.linspace(0.0, AY_RANGE[tyre.name], 100)
    return {"mu": float(np.abs(model.tyre.mu(s) - tyre.mu(s)).mean()),
            "lat": float(np.abs(model.tyre.lat(a) - tyre.lat(a)).mean()),
            "peak_s": model.tyre.peak[0], "peak_mu": model.tyre.peak[1], "kb": model.kb}


# name: (calibration_set arguments, train arguments)
CASES = {
    "as shipped": ({}, {}),
    "lat(0) = 1 not imposed": ({}, {"anchored": False}),
    "never brakes straight": ({"corner": "never_straight"}, {}),
    "no cornering input": ({}, {"use_lateral": False}),
    "no wheel equation": ({}, {"use_wheel": False}),
    "6 runs, not 24": ({"n_runs": 6}, {}),
    "sensor noise x2": ({"noise": 2.0}, {}),
    "sensor noise x4": ({"noise": 4.0}, {}),
    "wheel radius 1 % wrong": ({"radius_error": 0.01}, {}),
    "pressure 30 ms late": ({"pressure_delay": 3}, {}),
}


def _case(job):
    name, seed = job
    torch.set_num_threads(1)
    ck, tk = CASES[name]
    return name, errors(H.from_net(train(calibration_set(seed, **ck), seed, **tk), name), TEXTBOOK)


def live_filters(models: dict[str, H.Model], runs, seed: int) -> dict:
    """The live methods, each with its own tuned settings."""
    grey, free, pinn = (models[k] for k in ("Batch fit: Pacejka", "Batch fit: Pacejka, free cornering limit", "PINN"))
    q = H.TUNED
    return {"Batch fit": H.batch_window, "EKF, speed only": H.speed_ekf,
            "EKF, wheel torque": partial(H.torque_ekf, model=grey), "MLP": H.mlp_window(runs, seed),
            "EKF + Pacejka": partial(H.tyre_ekf, model=grey, q=q["pacejka"]),
            "EKF + Pacejka, free limit": partial(H.tyre_ekf, model=free, q=q["pacejka_free"]),
            "EKF + PINN": partial(H.tyre_ekf, model=pinn, q=q["pinn"])}


def controllers(pinn: H.Model) -> dict:
    return {"No ABS": A.Driver, "Rules": A.Rules, "Slip PI": A.SlipPI,
            "PINN control": partial(A.TyreControl, pinn), "Supervisor": partial(A.Supervisor, pinn)}


def control(pinn: H.Model, tyre, seed: int, n_noise: int = 2) -> dict:
    """{stop: {controller: [one entry per run]}}; lock time is split at 5 m/s."""
    out = {}
    for stop in A.stops(tyre):
        out[stop.name] = {}
        for name, make in controllers(pinn).items():
            runs = [A.run(stop, make(), 9000 + 10 * seed + j) for j in range(n_noise)]
            out[stop.name][name] = [{"extra": A.extra(stop, r), "locked": r["locked"], "locked_fast": r["locked_fast"],
                                     "stopped": r["stopped"]} for r in runs]
    return out


def _held_out(job):
    tname, seed = job
    torch.set_num_threads(1)
    tyre = TYRES[tname]
    runs, truth = calibration_runs(seed, tyre=tyre)
    d = build_logs(runs, truth)
    net = train(d, seed)
    models = {m.name: m for m in (
        H.from_net(net, "PINN"), H.grey_box(d, free_limit=True), H.grey_box(d), H.mlp_surface(d, seed), H.friction_circle(d),
        H.one_number(d), H.from_net(train(d, seed, use_lateral=False), "PINN without cornering"))}
    return {"tyre": tname, "seed": seed, "errors": {k: errors(m, tyre) for k, m in models.items()},
            "stopping": H.stopping(list(models.values()), tyre),
            "tracking": H.tracking(live_filters(models, runs, seed), tyre, noise_seed=500 + 50 * seed),
            "control": control(models["PINN"], tyre, seed),
            "state": {k: v.clone() for k, v in net.state_dict().items()}}


def _random(job):
    state, k = job
    torch.set_num_threads(1)
    net = WheelPINN()
    net.load_state_dict(state)
    stop = A.random_stop(k)
    runs = {name: A.run(stop, make(), k) for name, make in controllers(H.from_net(net, "PINN")).items()}
    return {name: {"extra": A.extra(stop, r), "stopped": r["stopped"]} for name, r in runs.items()}


def _map(fn, jobs):
    workers = max(1, min(len(jobs), (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:   # fork hangs after torch has run
        return list(ex.map(fn, jobs))


def run_cases(seeds) -> dict:
    out: dict = {}
    for name, e in _map(_case, [(n, s) for n in CASES for s in seeds]):
        out.setdefault(name, []).append(e)
    return out


def run_held_out(seeds) -> list[dict]:
    return _map(_held_out, [(t, s) for t in TYRES for s in seeds])


def run_random(held: list[dict], n: int = 240) -> list[dict]:
    """Random stops on the textbook tyre's roads, shared out over its networks."""
    states = [r["state"] for r in held if r["tyre"] == TEXTBOOK.name]
    return _map(_random, [(states[k % len(states)], 20_000 + k) for k in range(n)])


def summarise_random(rows: list[dict]) -> dict:
    out = {}
    for c in rows[0]:
        e = np.array([r[c]["extra"] for r in rows])
        out[c] = {"n": len(e), "mean": float(e.mean()), "median": float(np.median(e)), "p95": float(np.percentile(e, 95)),
                  "worst": float(e.max()), "stopped": all(r[c]["stopped"] for r in rows)}
    return out


def summarise(held: list[dict]) -> dict:
    """What the tables show. `worst` is over single stops, never over averages."""
    out = {}
    for tyre in TYRES:
        rows = [r for r in held if r["tyre"] == tyre]
        models = {}
        for m in rows[0]["errors"]:
            err = {k: np.abs([[x[i] for x in r["stopping"][m].values()] for r in rows]) for i, k in enumerate(("stop", "lock"))}
            models[m] = {**{k: float(np.mean([r["errors"][m][k] for r in rows])) for k in ("mu", "lat", "kb", "peak_s")},
                         **{f"{k}_mean": float(e.mean()) for k, e in err.items()}, **{f"{k}_worst": float(e.max()) for k, e in err.items()}}
        tracking = {e: {k: float(np.mean([r["tracking"][e][k] for r in rows])) for k in rows[0]["tracking"][e]} for e in rows[0]["tracking"]}
        ctl = {}
        for s in rows[0]["control"]:
            ctl[s] = {}
            for c in rows[0]["control"][s]:
                x = [run for r in rows for run in r["control"][s][c]]
                ctl[s][c] = {"mean": float(np.mean([v["extra"] for v in x])), "worst": float(np.max([v["extra"] for v in x])),
                             "locked": float(np.mean([v["locked"] for v in x])), "locked_fast": float(np.max([v["locked_fast"] for v in x])),
                             "stopped": all(v["stopped"] for v in x)}
        out[tyre] = {"models": models, "tracking": tracking, "control": ctl}
    return out

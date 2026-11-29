"""The studies behind the single PINN: recovery, ablations, stress, held-out tests."""

from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from src.control import abs_loop as A
from src.ml.wheel_pinn import build_logs, calibration_runs, calibration_set, train
from src.physics.braking import OFF_FORMULA, TEXTBOOK, ay_range
from src.scenarios import holdout as H

TYRES = {"textbook": TEXTBOOK, "off-formula": OFF_FORMULA}


def errors(net_or_model, tyre) -> dict:
    m = net_or_model if isinstance(net_or_model, H.Model) else H.from_net(net_or_model, "PINN")
    s = np.linspace(0.005, 0.30, 200)
    a = np.linspace(0.0, ay_range(tyre), 100)
    return {"mu": float(np.abs(m.tyre.mu(s) - tyre.mu(s)).mean()),
            "lat": float(np.abs(m.tyre.lat(a) - tyre.lat(a)).mean()),
            "peak_s": m.tyre.peak[0], "peak_mu": m.tyre.peak[1], "kb": m.kb}


# name: (calibration_set kwargs, train kwargs)
CASES = {
    "as shipped": ({}, {}),
    "lat(0) = 1 weighted 2, not 50": ({}, {"w_anchor": 2.0}),
    "lat(0) = 1 removed": ({}, {"w_anchor": 0.0}),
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
    return name, errors(train(calibration_set(seed, **ck), seed, **tk), TEXTBOOK)


def _held_out(job):
    tname, seed = job
    torch.set_num_threads(1)
    tyre = TYRES[tname]
    runs, truth = calibration_runs(seed, tyre=tyre)
    d = build_logs(runs, truth)
    net = train(d, seed)
    pinn = H.from_net(net, "PINN")
    grey = H.grey_box(d)
    models = [H.one_number(d), H.friction_circle(d), grey, H.grey_box(d, free_limit=True), H.mlp_surface(d, seed),
              H.from_net(train(d, seed, use_lateral=False), "PINN without cornering"), pinn]
    filters = {"Batch fit": (H.batch_window, pinn), "EKF, speed only": (H.speed_ekf, pinn),
               "EKF, wheel torque": (H.torque_ekf, grey), "MLP": (H.mlp_window(runs, seed), pinn),
               "EKF + Pacejka": (H.tyre_ekf, grey), "EKF + PINN": (H.tyre_ekf, pinn)}
    return {"tyre": tname, "seed": seed, "errors": {m.name: errors(m, tyre) for m in models},
            "stopping": H.stopping(models, tyre),
            "tracking": H.tracking(filters, tyre, noise_seed=500 + 50 * seed),
            "control": control(pinn, tyre, seed),
            "state": net.state_dict(), "slip_rms": float(np.std(d.s - d.s_true)), "n": len(d.s)}


def controllers(pinn) -> dict:
    return {"No ABS": A.Driver, "Rules": A.Rules, "Slip PI": A.SlipPI,
            "PINN control": lambda: A.TyreControl(pinn), "Supervisor": lambda: A.Supervisor(pinn, {}, {})}


def control(pinn, tyre, seed: int, n_noise: int = 2) -> dict:
    """{stop: {controller: (extra distance %, wheel-lock time s, stopped)}}."""
    out = {}
    for stop in A.stops(tyre):
        best = A.best_possible(stop)
        out[stop.name] = {}
        for name, make in controllers(pinn).items():
            rs = [A.run(stop, make(), 9000 + 10 * seed + j) for j in range(n_noise)]
            out[stop.name][name] = (float(np.mean([100 * (r["dist"] / best - 1) for r in rs])),
                                    float(np.mean([r["locked"] for r in rs])), all(r["stopped"] for r in rs))
    return out


def _map(fn, jobs):
    workers = max(1, min(len(jobs), (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:   # fork hangs after torch has run
        return list(ex.map(fn, jobs))


def run_cases(seeds=(0, 1, 2)) -> dict:
    out: dict = {}
    for name, e in _map(_case, [(n, s) for n in CASES for s in seeds]):
        out.setdefault(name, []).append(e)
    return out


def run_held_out(seeds=(0, 1, 2, 3, 4)) -> list[dict]:
    return _map(_held_out, [(t, s) for t in TYRES for s in seeds])

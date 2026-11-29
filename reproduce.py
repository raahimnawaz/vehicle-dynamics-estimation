"""Regenerate every figure shown in the README.

Usage:
    python reproduce.py            # synthetic benchmark only
    python reproduce.py --real     # also run real-telemetry pipeline
    python reproduce.py --wheel    # the single PINN: recovery, ablations, held-out tests
    python reproduce.py --all      # everything
    python reproduce.py --all --quick   # one seed per study; does not overwrite results

Outputs land in results/. Synthetic runs are seeded so numbers match the README.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.telemetry import extract_braking_event, load_csv, resample_uniform
from src.estimation.kalman import VehicleEKF
from src.estimation.optimize import estimate
from src.ml.pinn import (
    PacejkaNet,
    evaluate_curve,
    evaluate_pacejka_curve,
    generate_dataset,
    train_pacejka,
    train_pinn,
)
from src.ml.train import FrictionNet
from src.physics.wheel import (
    DEFAULTS,
    K_DRAG,
    PACEJKA_DRY,
    mu_pacejka,
    pacejka_peak,
)
DEFAULTS_K = DEFAULTS["k"]
DEFAULTS_M = DEFAULTS["m"]
from src.scenarios.adversarial import biased_sensor, clean_sensor, dropout_sensor, mu_step
from src.scenarios import wheel_study
from src.scenarios.runner import run_scenario
from src.simulation.realism import add_noise
from src.simulation.run_sim import simulate
from src.visualization.plot import plot

RESULTS = "results"
FIGURES = "figures"


def run_synthetic(seed: int = 0) -> dict:
    np.random.seed(seed)
    torch.manual_seed(seed)

    true_mu, true_k, v0, dt = 0.7, K_DRAG, 30.0, 0.01
    t = np.arange(0, 10, dt)

    v_true = simulate([true_mu, true_k], v0, t, dt)
    v_obs = add_noise(v_true, rng=np.random.default_rng(seed))

    mu_est, k_est = estimate(v_obs, v0, t, dt)
    v_fit = simulate([mu_est, k_est], v0, t, dt)

    ekf = VehicleEKF(mu_init=0.3, v_init=v0)
    for vi in v_obs:
        if vi > 1.0:
            ekf.predict(dt)
            ekf.update(vi)

    ml_mu = None
    weights = os.path.join("models", "friction_net.pth")
    if os.path.exists(weights):
        window_size = 50
        net = FrictionNet(window_size)
        net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        net.eval()
        with torch.no_grad():
            ml_mu = net(torch.tensor(v_obs[10:10 + window_size], dtype=torch.float32)).item()

    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)
    plot(t, v_true, v_obs, v_fit)
    import shutil
    shutil.copyfile(
        os.path.join(FIGURES, "estimation_results.png"),
        os.path.join(RESULTS, "estimation_results.png"),
    )

    print("=== Synthetic benchmark ===")
    print(f"  true mu        = {true_mu:.4f}")
    print(f"  SciPy batch mu = {mu_est:.4f}")
    print(f"  EKF mu         = {ekf.x[1]:.4f}")
    if ml_mu is not None:
        print(f"  NN mu          = {ml_mu:.4f}")

    return {"mu": mu_est, "k": k_est, "ekf_mu": ekf.x[1], "ml_mu": ml_mu}


def run_real(csv_path: str = "data/sample_braking.csv") -> dict:
    t, v = load_csv(csv_path)
    t, v = extract_braking_event(t, v)

    dt = float(np.median(np.diff(t)))
    t_u, v_u = resample_uniform(t, v, dt)
    v0 = float(v_u[0])

    mu_est, k_est = estimate(v_u, v0, t_u, dt)
    v_fit = simulate([mu_est, k_est], v0, t_u, dt)

    ekf = VehicleEKF(mu_init=0.5, v_init=v0)
    ekf.Q[1, 1] = 1e-2
    mu_track = []
    for vi in v_u:
        if vi > 1.0:
            ekf.predict(dt)
            ekf.update(vi)
        mu_track.append(ekf.x[1])

    os.makedirs(RESULTS, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    plt.style.use("dark_background")
    fig.patch.set_facecolor("#0b0b0b")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0b0b0b")
        ax.grid(alpha=0.2)

    ax1.scatter(t_u, v_u, s=12, color="#FF3B3B", alpha=0.6, label="Telemetry (CSV)")
    ax1.plot(t_u, v_fit, color="#00FF85", linewidth=2, linestyle="--", label=f"Fit (mu={mu_est:.3f})")
    ax1.set_ylabel("Velocity (m/s)")
    ax1.set_title("Real-telemetry braking event")
    ax1.legend(facecolor="#111111", edgecolor="white")

    ax2.plot(t_u, mu_track, color="#00E5FF", linewidth=2, label="EKF mu estimate")
    ax2.axhline(mu_est, color="#00FF85", linestyle="--", label=f"Batch mu={mu_est:.3f}")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("mu")
    ax2.legend(facecolor="#111111", edgecolor="white")

    out = os.path.join(RESULTS, "real_estimation.png")
    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("=== Real telemetry ===")
    print(f"  source         = {csv_path}")
    print(f"  samples        = {len(t_u)}  dt = {dt:.3f}s")
    print(f"  SciPy batch mu = {mu_est:.4f}")
    print(f"  EKF mu (final) = {ekf.x[1]:.4f}")
    print(f"  wrote          = {out}")
    return {"mu": mu_est, "ekf_mu": ekf.x[1]}


def run_adversarial() -> None:
    label_step, sched_step = mu_step(mu_before=0.8, mu_after=0.35, t_change=2.0)
    label_drop, sensor_drop = dropout_sensor(rate=0.5, burst_len=60)
    label_bias, sensor_bias = biased_sensor(bias=1.5)
    _, sensor_clean = clean_sensor()

    results = [
        run_scenario("mu step (dry -> wet at 2s)", sched_step, sensor_clean, seed=0, q_mu=1e-2),
        run_scenario("sensor dropout bursts", lambda ti: 0.7, sensor_drop, seed=1),
        run_scenario("biased sensor (+1.5 m/s)", lambda ti: 0.7, sensor_bias, seed=2),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
    plt.style.use("dark_background")
    fig.patch.set_facecolor("#0b0b0b")

    for row, r in enumerate(results):
        ax_v, ax_mu = axes[row]
        for ax in (ax_v, ax_mu):
            ax.set_facecolor("#0b0b0b")
            ax.grid(alpha=0.2)

        ax_v.plot(r.t, r.v_true, color="#00E5FF", linewidth=2, label="True v")
        meas_t = r.t[~np.isnan(r.v_meas)]
        meas_v = r.v_meas[~np.isnan(r.v_meas)]
        ax_v.scatter(meas_t, meas_v, s=6, color="#FF3B3B", alpha=0.5, label="Measurement")
        ax_v.set_ylabel("v (m/s)")
        ax_v.set_title(r.label)
        if row == 0:
            ax_v.legend(facecolor="#111", edgecolor="white", fontsize=8)

        ax_mu.plot(r.t, r.mu_true, color="#FFD166", linewidth=2, linestyle="--", label="True mu")
        ax_mu.plot(r.t, r.mu_est, color="#00FF85", linewidth=2, label="EKF mu")
        ax_mu.fill_between(
            r.t,
            r.mu_est - 2 * r.mu_sigma,
            r.mu_est + 2 * r.mu_sigma,
            color="#00FF85",
            alpha=0.15,
            label="+/-2 sigma",
        )
        ax_mu.set_ylabel("mu")
        ax_mu.set_ylim(0, 1.1)
        if row == 0:
            ax_mu.legend(facecolor="#111", edgecolor="white", fontsize=8, loc="upper right")

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    plt.tight_layout()

    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, "adversarial_ekf.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("=== Adversarial EKF scenarios ===")
    for r in results:
        tail = slice(int(0.8 * len(r.t)), None)
        err = float(np.mean(np.abs(r.mu_est[tail] - r.mu_true[tail])))
        print(f"  {r.label:35s}  |mu_est - mu_true|(tail) = {err:.3f}")
    print(f"  wrote = {out}")


def _export_pinn_weights_to_cpp() -> None:
    """Regenerate `cpp/include/vd/pinn_weights.h` from `models/pinn_mu.pth`.

    Raises on failure instead of warning. By the time this runs the .pth on
    disk is already the freshly trained net, so a failed export leaves the pair
    out of sync -- and a warning buried in a long `--all` run that still exits 0
    is exactly how the C2 drift went unnoticed. Fail loudly, then re-run
    `python tools/export_weights.py` once the cause is fixed.
    """
    import subprocess
    tool = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "tools", "export_weights.py")
    res = subprocess.run([sys.executable, tool], capture_output=True, text=True)
    if res.returncode != 0:
        detail = (res.stderr.strip() or res.stdout.strip()
                  or f"exit status {res.returncode}, no output")
        raise RuntimeError(
            "could not re-export C++ PINN weights, so models/pinn_mu.pth and "
            "cpp/include/vd/pinn_weights.h are now out of sync:\n" + detail)
    print("  re-baked cpp/include/vd/pinn_weights.h from models/pinn_mu.pth")


def run_pinn(seed: int = 0, epochs: int = 6000) -> None:
    """Train BOTH the free-form PINN (MuNet) and the grey-box PacejkaNet on
    the same Pacejka-truth dataset, then plot them side by side. The figure
    is the cost-of-priors story:

      * MuNet is function-free and carries no shape prior. The 1D problem is
        well posed, so the ODE residual alone recovers the curve including the
        interior peak (mean |dmu| ~ 0.013).
      * PacejkaNet is a 4-scalar parametric fit; it nails the curve.

    See docs/RESULTS.md section 3a: what used to read here as "the cost of being
    function-free" was mostly the cost of a concavity prior that penalised the
    true curve. `pinn_loss` now defaults to `lam_concave = 0.0`.
    """
    ds, meta = generate_dataset(n_runs=16, t_final=4.0, seed=seed)
    s_peak, mu_peak = pacejka_peak(**PACEJKA_DRY)
    print("=== PINN: discovering Pacejka mu(s) ===")
    print(f"  ground truth   = Pacejka magic formula, params={meta['params']}")
    print(f"                   true peak: s={s_peak:.3f}, mu={mu_peak:.3f}")
    print(f"  samples        = {meta['n_samples']}   slip range {meta['s_range']}")

    # --- Free-form PINN -------------------------------------------------
    net_mu, hist_mu = train_pinn(ds, epochs=epochs, seed=seed)
    s, mu_hat = evaluate_curve(net_mu, s_max=0.3)
    mu_truth = mu_pacejka(s, **PACEJKA_DRY)
    in_range = (s >= meta["s_range"][0]) & (s <= meta["s_range"][1])
    mu_max_err  = float(np.max(np.abs(mu_hat[in_range] - mu_truth[in_range])))
    mu_mean_err = float(np.mean(np.abs(mu_hat[in_range] - mu_truth[in_range])))
    i_hat = int(np.argmax(mu_hat))
    s_hat_peak, mu_hat_peak = float(s[i_hat]), float(mu_hat[i_hat])

    # --- Grey-box parametric Pacejka ------------------------------------
    net_pj, hist_pj = train_pacejka(ds, epochs=3000, seed=seed)
    _, mu_hat_pj = evaluate_pacejka_curve(net_pj, s_max=0.3)
    pj_max_err  = float(np.max(np.abs(mu_hat_pj[in_range] - mu_truth[in_range])))
    pj_mean_err = float(np.mean(np.abs(mu_hat_pj[in_range] - mu_truth[in_range])))
    pj_params = net_pj.params_dict()
    i_pj = int(np.argmax(mu_hat_pj))
    s_pj_peak, mu_pj_peak = float(s[i_pj]), float(mu_hat_pj[i_pj])

    # --- Figure ---------------------------------------------------------
    os.makedirs(RESULTS, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    plt.style.use("dark_background")
    fig.patch.set_facecolor("#0b0b0b")
    for ax in axes:
        ax.set_facecolor("#0b0b0b")
        ax.grid(alpha=0.2)

    mu_implied = (-ds.dv_dt - (DEFAULTS_K / DEFAULTS_M) * ds.v ** 2) / 9.81

    # Panel 1: function-free PINN
    ax1 = axes[0]
    ax1.scatter(ds.s, mu_implied, s=4, color="#FF3B3B", alpha=0.15,
                label="Data (implied mu)")
    ax1.plot(s, mu_truth, color="#FFD166", linewidth=2.5, linestyle="--",
             label="Ground truth Pacejka")
    ax1.plot(s, mu_hat, color="#00FF85", linewidth=2.5,
             label="MuNet (function-free)")
    ax1.scatter([s_peak], [mu_peak], s=80, color="#FFD166", marker="o",
                edgecolor="white", zorder=5,
                label=f"True peak ({s_peak:.3f}, {mu_peak:.3f})")
    ax1.scatter([s_hat_peak], [mu_hat_peak], s=80, color="#00FF85", marker="s",
                edgecolor="white", zorder=5,
                label=f"MuNet peak ({s_hat_peak:.3f}, {mu_hat_peak:.3f})")
    ax1.set_xlim(0, 0.3)
    ax1.set_ylim(-0.1, 1.15)
    ax1.set_xlabel("slip ratio s")
    ax1.set_ylabel("mu")
    ax1.set_title(f"Function-free PINN  (mean |d_mu| = {mu_mean_err:.3f})")
    ax1.legend(facecolor="#111", edgecolor="white", fontsize=7, loc="lower right")

    # Panel 2: grey-box parametric Pacejka
    ax2 = axes[1]
    ax2.scatter(ds.s, mu_implied, s=4, color="#FF3B3B", alpha=0.15,
                label="Data (implied mu)")
    ax2.plot(s, mu_truth, color="#FFD166", linewidth=2.5, linestyle="--",
             label="Ground truth Pacejka")
    ax2.plot(s, mu_hat_pj, color="#00E5FF", linewidth=2.5,
             label="PacejkaNet (grey-box)")
    ax2.scatter([s_peak], [mu_peak], s=80, color="#FFD166", marker="o",
                edgecolor="white", zorder=5)
    ax2.scatter([s_pj_peak], [mu_pj_peak], s=80, color="#00E5FF", marker="s",
                edgecolor="white", zorder=5,
                label=f"Fit peak ({s_pj_peak:.3f}, {mu_pj_peak:.3f})")
    ax2.set_xlim(0, 0.3)
    ax2.set_ylim(-0.1, 1.15)
    ax2.set_xlabel("slip ratio s")
    ax2.set_title(f"Grey-box (B,C,D,E)  (mean |d_mu| = {pj_mean_err:.3f})")
    pj_text = (f"B={pj_params['B']:.2f}  "
               f"C={pj_params['C']:.2f}\n"
               f"D={pj_params['D']:.3f}  "
               f"E={pj_params['E']:.3f}")
    ax2.text(0.95, 0.05, pj_text, transform=ax2.transAxes,
             ha="right", va="bottom", color="#00E5FF",
             fontsize=9, family="monospace")
    ax2.legend(facecolor="#111", edgecolor="white", fontsize=7, loc="lower right")

    # Panel 3: training curves on shared axes
    ax3 = axes[2]
    ax3.plot(np.arange(len(hist_mu)) * 200, hist_mu, color="#00FF85",
             linewidth=2, label="MuNet")
    ax3.plot(np.arange(len(hist_pj)) * 200, hist_pj, color="#00E5FF",
             linewidth=2, label="PacejkaNet")
    ax3.set_yscale("log")
    ax3.set_xlabel("epoch")
    ax3.set_ylabel("loss")
    ax3.set_title("Training")
    ax3.legend(facecolor="#111", edgecolor="white", fontsize=8)

    plt.tight_layout()
    out = os.path.join(RESULTS, "pinn_recovery.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"  MuNet      : mean |d_mu| = {mu_mean_err:.3f}  max = {mu_max_err:.3f}  "
          f"peak (s, mu) = ({s_hat_peak:.3f}, {mu_hat_peak:.3f})")
    print(f"  PacejkaNet : mean |d_mu| = {pj_mean_err:.3f}  max = {pj_max_err:.3f}  "
          f"peak (s, mu) = ({s_pj_peak:.3f}, {mu_pj_peak:.3f})")
    print(f"               recovered params  "
          f"B={pj_params['B']:.2f}  C={pj_params['C']:.2f}  "
          f"D={pj_params['D']:.3f}  E={pj_params['E']:.3f}")
    print(f"               truth  params     "
          f"B={PACEJKA_DRY['B']:.2f}  C={PACEJKA_DRY['C']:.2f}  "
          f"D={PACEJKA_DRY['D']:.3f}  E={PACEJKA_DRY['E']:.3f}")
    print(f"  wrote = {out}")

    os.makedirs("models", exist_ok=True)
    torch.save(net_mu.state_dict(), os.path.join("models", "pinn_mu.pth"))
    torch.save(net_pj.state_dict(), os.path.join("models", "pacejka_net.pth"))

    # Re-bake the C++ weights header from the net we just trained. Without
    # this, `reproduce.py --all` silently invalidates the C++ parity claim:
    # models/pinn_mu.pth moves and cpp/include/vd/pinn_weights.h does not,
    # and tools/parity_check.py then reports ~1e-1 instead of ~1e-7.
    _export_pinn_weights_to_cpp()


INK, MUTED, GRID, SURFACE = "#e8e6e3", "#a8a6a0", "#33322f", "#0b0b0b"
TYRE_COLOUR = {"textbook": "#3987e5", "off-formula": "#d95926"}


def _style(ax, title, xlabel, ylabel=None):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.set_xlabel(xlabel, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def _summary(held: list[dict]) -> dict:
    out = {}
    for tyre in wheel_study.TYRES:
        rows = [r for r in held if r["tyre"] == tyre]
        models = {}
        for m in rows[0]["errors"]:
            stop = np.array([[abs(x[0]) for x in r["stopping"][m].values()] for r in rows])
            lock = np.array([[abs(x[1]) for x in r["stopping"][m].values()] for r in rows])
            models[m] = {**{k: float(np.mean([r["errors"][m][k] for r in rows])) for k in ("mu", "lat", "kb")},
                         "stop_mean": float(stop.mean()), "stop_worst": float(stop.max()),
                         "lock_mean": float(lock.mean()), "lock_worst": float(lock.max())}
        tracking = {e: {k: float(np.mean([r["tracking"][e][k] for r in rows])) for k in rows[0]["tracking"][e]}
                    for e in rows[0]["tracking"]}
        control = {s: {c: {"extra": float(np.mean([r["control"][s][c][0] for r in rows])),
                           "worst": float(np.max([r["control"][s][c][0] for r in rows])),
                           "locked": float(np.mean([r["control"][s][c][1] for r in rows])),
                           "stopped": all(r["control"][s][c][2] for r in rows)} for c in rows[0]["control"][s]}
                   for s in rows[0]["control"]}
        out[tyre] = {"models": models, "tracking": tracking, "control": control}
    return out


def _wheel_figures(held, summary):
    from src.scenarios import holdout as H
    from src.ml.wheel_pinn import WheelPINN
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(17, 4.8))
    axes = [fig.add_axes(r) for r in ([0.045, 0.13, 0.245, 0.77], [0.345, 0.13, 0.245, 0.77], [0.755, 0.13, 0.235, 0.77])]
    fig.patch.set_facecolor(SURFACE)
    for name, tyre in wheel_study.TYRES.items():
        nets = []
        for r in (r for r in held if r["tyre"] == name):
            net = WheelPINN()
            net.load_state_dict(r["state"])
            nets.append(H.from_net(net, "PINN").tyre)
        c = TYRE_COLOUR[name]
        s, a = np.linspace(0, 0.3, 200), np.linspace(0, wheel_study.ay_range(tyre), 200)
        for ax, x, f in ((axes[0], s, "mu"), (axes[1], a, "lat")):
            for j, n in enumerate(nets):
                ax.plot(x, getattr(n, f)(x), color=c, linewidth=2 if j == 0 else 0.8,
                        label=f"network, {name} tyre" if j == 0 else None)
            ax.plot(x, getattr(tyre, f)(x), color=INK, linewidth=1.4, linestyle=(0, (4, 3)),
                    label="truth" if name == "off-formula" else None)
    _style(axes[0], "Tyre curve, from noisy sensors", "slip", "friction")
    _style(axes[1], "Grip left while cornering", "lateral acceleration (m/s²)", "share of grip")
    axes[0].set_ylim(0, 1)
    axes[1].set_ylim(0, 1.05)
    for ax in axes[:2]:
        ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="lower right" if ax is axes[0] else "lower left")
    names = list(summary["textbook"]["models"])
    y = np.arange(len(names))[::-1]
    for k, (tname, off) in enumerate((("textbook", 0.2), ("off-formula", -0.2))):
        v = [summary[tname]["models"][n]["stop_worst"] for n in names]
        axes[2].barh(y + off, v, height=0.36, color=TYRE_COLOUR[tname], label=f"{tname} tyre")
        for yy, x in zip(y + off, v):
            axes[2].text(x + 0.25, yy, f"{x:.1f}", color=INK, va="center", fontsize=8.5)
    axes[2].set_yticks(y, [n.replace("Batch fit: Pacejka, free", "Batch fit: Pacejka,\nfree") for n in names])
    _style(axes[2], "Stopping distance, worst error", "error (%)")
    axes[2].grid(axis="y", visible=False)
    axes[2].tick_params(axis="y", colors=INK)
    axes[2].legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.62))
    fig.savefig(os.path.join(RESULTS, "wheel_pinn.png"), dpi=160, facecolor=SURFACE)
    plt.close(fig)


MODE_COLOUR = {"driver": "#6f6e6a", "PINN": "#3987e5", "slip PI": "#d95926", "PINN, rescaled": "#199e70",
               "release": "#e8e6e3", "low speed": "#a8a6a0"}


def _control_figure(state):
    from src.control import abs_loop as A
    from src.ml.wheel_pinn import WheelPINN
    from src.scenarios import holdout as H
    net = WheelPINN()
    net.load_state_dict(state)
    pinn = H.from_net(net, "PINN")
    stop = next(s for s in A.stops() if s.name.startswith("Wet patch, 1.2"))
    r = A.run(stop, A.Supervisor(pinn, {}, {}), 1)
    t, v, w, s, p, cmd = (np.array([row[i] for row in r["log"]], dtype=float) for i in range(6))
    modes = [row[6] for row in r["log"]]
    fig, ax = plt.subplots(3, 1, figsize=(11, 6.4), sharex=True, gridspec_kw={"height_ratios": [1, 1, 0.22]})
    fig.patch.set_facecolor(SURFACE)
    ax[0].plot(t, v, color=INK, linewidth=2, label="car")
    ax[0].plot(t, w, color="#3987e5", linewidth=1.4, label="wheel")
    ax[1].plot(t, p, color="#3987e5", linewidth=1.6, label="line pressure")
    _style(ax[0], "One stop with a wet patch: the supervisor changes controller", "", "speed (m/s)")
    _style(ax[1], "", "", "pressure (bar)")
    for a in ax[:2]:
        a.axvspan(1.2, 2.2, color="#ffffff", alpha=0.08, linewidth=0)
        a.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper right")
    ax[0].text(1.7, 2.0, "wet road", color=MUTED, ha="center", fontsize=9)
    _style(ax[2], "", "time (s)")
    ax[2].set_yticks([])
    ax[2].grid(visible=False)
    k = 0
    while k < len(t):
        j = k
        while j < len(t) and modes[j] == modes[k]:
            j += 1
        a, b = t[k], t[j - 1] + 1.0 / A.RATE
        ax[2].barh(0, b - a, left=a, height=1, color=MODE_COLOUR[modes[k]], edgecolor=SURFACE, linewidth=1)
        if b - a > 0.25:
            ax[2].text((a + b) / 2, 0, modes[k], color="#ffffff", ha="center", va="center", fontsize=9)
        k = j
    ax[2].set_ylim(-0.5, 0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "abs_loop.png"), dpi=160, facecolor=SURFACE)
    plt.close(fig)


def run_wheel(quick: bool = False) -> None:
    """The single PINN: ablations, stress tests and the held-out comparison."""
    print("=== One PINN: braking with wheel dynamics, cornering and pressure ===")
    cases = wheel_study.run_cases((0,) if quick else (0, 1, 2, 3, 4))
    for name, es in cases.items():
        print(f"  {name:32s} mu {np.mean([e['mu'] for e in es]):.3f}  lat {np.mean([e['lat'] for e in es]):.3f}  "
              f"peak {np.mean([e['peak_s'] for e in es]):.3f}  Kb {np.mean([e['kb'] for e in es]):.1f}")
    held = wheel_study.run_held_out((0,) if quick else (0, 1, 2, 3, 4))
    summary = _summary(held)
    for tyre, s in summary.items():
        print(f"  --- {tyre} tyre")
        for m, e in s["models"].items():
            print(f"  {m:38s} mu {e['mu']:.3f}  lat {e['lat']:.3f}  Kb {e['kb']:.1f}  stop {e['stop_mean']:.1f} / "
                  f"{e['stop_worst']:.1f} %  lock {e['lock_mean']:.1f} / {e['lock_worst']:.1f} %")
        for effect, row in s["tracking"].items():
            print(f"  {effect:26s} " + "  ".join(f"{k} {v:.3f}" for k, v in row.items()))
        for stop, row in s["control"].items():
            print(f"  {stop:30s} " + "  ".join(f"{k} {v['extra']:.1f}% ({v['locked']:.2f} s locked)" for k, v in row.items()))
    if quick:
        return
    _wheel_figures(held, summary)
    _control_figure(next(r["state"] for r in held if r["tyre"] == "textbook" and r["seed"] == 0))
    torch.save(next(r["state"] for r in held if r["tyre"] == "textbook" and r["seed"] == 0),
               os.path.join("models", "wheel_pinn.pth"))
    with open(os.path.join(RESULTS, "wheel_study.json"), "w") as f:
        json.dump({"cases": cases, "held_out": summary,
                   "runs": [{k: v for k, v in r.items() if k != "state"} for r in held]}, f, indent=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    for flag in ("real", "adversarial", "pinn", "wheel", "all"):
        ap.add_argument(f"--{flag}", action="store_true")
    ap.add_argument("--quick", action="store_true", help="one seed per wheel study")
    ap.add_argument("--synthetic-only", action="store_true")
    ap.add_argument("--csv", default="data/sample_braking.csv")
    args = ap.parse_args()

    run_synthetic()
    if args.synthetic_only:
        return
    if args.real or args.all:
        run_real(args.csv)
    if args.adversarial or args.all:
        run_adversarial()
    if args.pinn or args.all:
        run_pinn()
    if args.wheel or args.all:
        run_wheel(args.quick)


if __name__ == "__main__":
    main()

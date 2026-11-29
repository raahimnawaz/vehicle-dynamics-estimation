# Results in full

Every experiment behind the [README](../README.md): setup, tables, ablations and limits, plus the physical model at the end. Section numbers are the ones [CORRECTIONS.md](CORRECTIONS.md) and [ROADMAP.md](ROADMAP.md) cite.

## Scope

What these numbers do and do not show:

- **Simulated truth.** Recovery errors are measured against known tyres. The one real clip (§2) has no ground truth.
- **§3 gives the networks slip.** §3a and §3b isolate the tyre-curve problem: slip follows a schedule and is known exactly. §3c and §4 simulate the wheel, and slip has to be worked out from noisy sensors.
- **One lumped wheel.** No load transfer, no front-to-rear split, no bicycle or yaw model. Lateral acceleration is an input; the tyre's lateral force is not solved for.
- **Known to every model in §4:** mass, wheel inertia, drag and the sensor noise levels. Unknown: tyre curve, cornering loss, brake gain and, in calibration, the exact rolling radius.

---

## 1. Synthetic benchmark

Constant-μ forward model, ground-truth μ = 0.7, sensor noise applied; three estimators recover μ from the same noisy trace.

![Synthetic estimation](../figures/estimation_results.png)

| Method | μ̂ | error | latency | role |
|---|---:|---:|---|---|
| Ground truth | 0.7000 | — | — | — |
| SciPy batch (Nelder-Mead) | 0.6994 | 0.1 % | offline | offline-optimal |
| Extended Kalman Filter | 0.6902 | 1.4 % | 7 ns / step (C++) | online |
| FrictionNet (MLP, 50-sample window) | 0.6393 | 8.7 % | 262 ns (C++ PINN path) | one-shot inference |

The MLP is the weakest, as expected: it has no physics and must infer a slope from 50 raw velocity samples, across which velocity falls only 3.5 m/s against 0.5 m/s of sensor noise.

**These are one noise draw.** Over 20 seeds, the batch fit's error has median 0.1 % (max 0.7 %), the EKF's 1.5 % (p10–p90 0.9–2.3 %), and the MLP's 2.7 % with p10–p90 of 0.4–8.2 %, so the draw above is an unlucky one for the MLP. Read the ordering, not the third digit.

## 2. Real telemetry

[`src/data/telemetry.py`](../src/data/telemetry.py) loads `time,speed` CSVs (seconds, m/s), the format of most OBD-II / GPS pipelines and of [comma2k19](https://github.com/commaai/comma2k19) after a one-line conversion. On the shipped braking clip ([`data/sample_braking.csv`](../data/sample_braking.csv), 41 samples at 10 Hz, `python reproduce.py --real`):

| Method | μ̂ |
|---|---:|
| SciPy batch | 0.8333 |
| EKF (final) | 0.7482 |

Both converge without retuning. There is no ground truth for this clip, so the useful signal is agreement between two independent estimators rather than either value on its own.

---

## 3. PINN: discovering the Pacejka curve from data

Real tires do not have a constant friction coefficient. μ depends on the slip ratio $s = (R\omega - v)/v$ and follows the **Pacejka magic formula**:

$$\mu(s) \;=\; D \cdot \sin\!\Big( C \cdot \arctan\!\big( B s - E (B s - \arctan(B s)) \big) \Big).$$

The curve **rises, peaks near $s \approx 0.13$, then falls**. Left of the peak the tire is self-correcting (more slip, more force); right of it $d\mu/ds < 0$ and the loop inverts, so slip grows until the wheel locks. Holding the operating point just left of the peak is what an ABS controller exists to do.

Two networks recover this curve from the same noisy braking data (figure below), illustrating the cost of prior strength; a third (§3c) adds cornering and wheel dynamics.

![Recovering the tire curve from noisy braking data](../results/pinn_recovery.png)

*A network with no assumed functional form recovers the Pacejka friction curve — rise, peak and post-peak fall — from the scattered red cloud of noisy trajectory data behind it, locating the peak at (0.127, 0.889) against a true (0.127, 0.900).*

### 3a. Function-free PINN (`MuNet`)

A small MLP $\mu_\theta : s \mapsto \mu$ trained against the ODE residual, with no prescribed functional form and **no shape prior**.

| | value |
|---|---:|
| Architecture | 1 → 32 → 32 → 1 MLP, tanh + scaled-sigmoid output |
| Training | 5,310 collocation points, 16 sweep schedules, 6,000 epochs |
| Constraint | $\mu(0) = 0$ boundary only |
| Recovered peak (s, μ) | $(0.127,\ 0.889)$ — true peak $(0.127,\ 0.900)$ |
| mean $\lvert \hat\mu - \mu_{\text{true}} \rvert$ (in-range) | **0.013** |
| max  $\lvert \hat\mu - \mu_{\text{true}} \rvert$ (in-range) | 0.163 at $s = 0.300$, the edge of the data; 0.029 over $s \leq 0.28$ ([C7](CORRECTIONS.md#c7--two-inspection-fixes-that-moved-published-numbers)) |

**Every shape prior this net once carried was a false claim about tire physics.** Monotonicity forbade the post-peak fall outright. Symmetric smoothness penalised the concavity that forms the peak. One-sided concavity, shipped for months, penalised the true curve too, because Pacejka is convex on $s \in [0.233, 0.300]$ as it flattens toward sliding friction. With that prior on, the recovered peak sat at the grid edge on every seed:

| | peak location (3 seeds) | mean \|Δμ\| |
|---|---|---:|
| `lam_concave = 1.0` | 0.300, 0.300, 0.300 | 0.061 |
| `lam_concave = 0.0` | 0.124, 0.127, 0.125 | **0.013** |

The 1D problem is well posed: $\mu(s)$ is the only unknown, so the ODE residual already determines it and a shape prior can only add bias. Only $\mu(0) = 0$ remains, and that is physics, not a guess about shape. Later networks turned out the same way ([C6](CORRECTIONS.md#c6--a-shape-prior-that-was-standing-in-for-an-under-weighted-anchor)): every net here trains shape-prior free, pinned only by identities true by construction. Full history in [C3](CORRECTIONS.md#c3--a-shape-prior-that-penalised-the-ground-truth).

### 3b. Grey-box Pacejka (`PacejkaNet`)

The industry-standard approach: four learnable scalars $(B, C, D, E)$ through the analytic Pacejka formula, trained against the **same ODE residual**. The physics guarantees a valid curve.

| Parameter | truth | recovered | error |
|---|---:|---:|---:|
| $B$ (stiffness) | 10.00 | 9.35 | 6.5 % |
| $C$ (shape) | 1.90 | 2.05 | 7.9 % |
| $D$ (peak) | 0.900 | 0.889 | 1.2 % |
| $E$ (curvature) | 0.50 | 0.68 | — |
| **mean $\lvert \hat\mu - \mu_{\text{true}} \rvert$** | — | — | **0.007** |
| **recovered peak** | $(0.127, 0.900)$ | $(0.125, 0.889)$ | 1.6 % in s, 1.2 % in μ |

**Why both?** `PacejkaNet` reaches 0.007 because it *knows the family*; `MuNet` reaches 0.013 without that assumption. That gap is the real cost of being function-free, and it is much smaller than it looked while a misspecified prior was in the way (0.053 against 0.007): **most of the apparent price of dropping structural assumptions was the price of adding a wrong one.** If you know your tire family, take the grey-box. `MuNet` earns its place when the truth sits outside the family you would have assumed.

### 3c. One network for braking and cornering (`WheelPINN`)

Brake pressure $p$ makes torque at the wheel, the wheel slips, and slip makes force:

$$m\,\dot v = -F - k v^2, \qquad I\,\dot\omega = R F - K_b\,p, \qquad F = m g\,\mu(s)\,\ell(a_y), \qquad s = 1 - \frac{R\omega}{v}$$

The pressure in the line follows the pedal with a lag, so a slow brake delays the torque and through it the slip. Force at a given slip does not depend on pressure. The car logs four noisy channels at 100 Hz:

| channel | noise (1σ) |
|---|---:|
| speed $v$ | 0.15 m/s |
| wheel speed $\omega$ | 0.3 rad/s (0.09 m/s at the tyre) |
| line pressure $p$ | 1 bar |
| lateral acceleration $a_y$ | 0.15 m/s² |

`WheelPINN` learns $\mu(s)$ and $\ell(a_y)$ with no formula for either, plus the brake gain $K_b$, by asking both equations to hold:

$$\mathcal L = w_c\,\overline{\big(\dot v + g\mu\ell + K v^2\big)^2} + w_w\,\overline{\Big(\tfrac{I\dot\omega + K_b p}{mR} - g\mu\ell\Big)^2} + 2\,\mu(0)^2 + 50\,(\ell(0)-1)^2$$

Derivatives come from a Kalman smoother on each channel; $w_c$ and $w_w$ are set from each equation's own residual variance. Slip is $1 - R\omega/v$ from the smoothed channels, with $R$ calibrated from the moments the wheel rolls free. Calibration is 24 braking runs: half sweep slip through the peak, half hold pressure below the limit with lags of 0.02–0.3 s, two thirds of them while cornering.

![One network, two tyres](../results/wheel_pinn.png)

*Five seeds are drawn per tyre in the first two panels. Right: worst error over four cornering levels and five seeds.*

**Two tyres.** The textbook tyre is the Pacejka formula with a friction circle, the form the grey-box fit assumes. The off-formula tyre is Burckhardt's published wet-asphalt curve with a squarer cornering limit ($\ell = (1-(a_y/6.8)^3)^{1/3}$). That cornering limit is my own choice, made to fall outside the circle.

| | textbook | off-formula |
|---|---:|---:|
| mean error in $\mu(s)$ | **0.005** | **0.005** |
| mean error in $\ell(a_y)$ | **0.003** | **0.004** |
| $K_b$ (true 40.0 N m/bar) | 39.7 | 39.7 |

**Ablations and stress** (textbook tyre, mean of five seeds):

| case | $\mu$ error | $\ell$ error | peak slip (true 0.127) | $K_b$ |
|---|---:|---:|---:|---:|
| **as shipped** | **0.005** | **0.003** | 0.129 | 39.7 |
| $\ell(0)=1$ weighted 2 instead of 50 | 0.231 | 0.212 | 0.342 | 40.1 |
| $\ell(0)=1$ removed | 0.233 | 0.221 | 0.333 | 39.6 |
| never brakes straight | 0.191 | 0.143 | 0.304 | 39.6 |
| no cornering input | 0.049 | 0.119 | 0.166 | 39.1 |
| no wheel equation | 0.004 | 0.003 | 0.129 | not learned |
| 6 runs instead of 24 | 0.007 | 0.005 | 0.132 | 39.7 |
| sensor noise ×2 | 0.013 | 0.006 | 0.128 | 39.3 |
| sensor noise ×4 | 0.035 | 0.013 | 0.134 | 38.3 |
| wheel radius reported 1 % wrong | 0.005 | 0.003 | 0.129 | 39.7 |
| pressure channel 30 ms late | 0.006 | 0.004 | 0.134 | 39.9 |

- **$\ell(0)=1$ has to bind in the loss and in the data.** Only the product $\mu\ell$ is observed, so one scale is free. Weaken the constraint, or never brake in a straight line (four of five seeds fail), and the factors come out wrong by 0.2 while the data still fit.
- **The wheel equation does not improve the tyre curve.** The car equation already determines it. What the wheel equation adds is $K_b$, and with it the pressure at which the wheels lock (§4a) and a filter that notices a faded pad (§4b).
- **Noise is the limit.** Slip is the ratio of two noisy speeds, so errors grow with noise: 0.005, 0.013, 0.035 at ×1, ×2, ×4.

## 4. Held-out comparison on equal information

Every model is calibrated on the same noisy logs and judged on runs it never saw. Five calibration seeds, two tyres. All numbers are in [`results/wheel_study.json`](../results/wheel_study.json).

### 4a. Predicting a stop

From 30 to 10 m/s under a slip controller at $a_y$ = 0, 2, 4 and 5.5 m/s², predicted from the calibrated model alone, and the line pressure at which the wheels lock. Mean and worst absolute error, %:

| Model | stop, textbook | stop, off-formula | lock pressure, textbook | lock pressure, off-formula |
|---|---:|---:|---:|---:|
| One friction value | 7.0 / 12.7 | 6.5 / 17.6 | 9.0 / 14.7 | 8.4 / 22.9 |
| Friction circle | 6.1 / 12.2 | 4.6 / 10.3 | 9.0 / 13.7 | 5.6 / 10.9 |
| Pacejka formula | 0.8 / 1.5 | 3.6 / 7.5 | 0.3 / 1.0 | 3.8 / 7.8 |
| Pacejka formula, free cornering limit | 0.9 / 1.2 | 2.6 / 3.2 | 0.4 / 0.8 | 1.7 / 2.6 |
| PINN without cornering | 6.5 / 15.8 | 6.4 / 19.0 | 10.3 / 28.7 | 9.1 / 29.1 |
| **PINN** | **0.4 / 0.9** | **0.3 / 1.4** | **0.4 / 0.9** | **0.7 / 2.1** |

On the tyre whose formula it knows, the Pacejka fit is about as good as the network. Off that formula it is wrong by up to 7.5 %, and still 3.2 % when its cornering limit is freed; the network stays within 1.4 %. The formula is fitted from four starting points with each equation weighted by its own noise, as the network is. Fitted without the weighting it does slightly better in the worst case (1.2 % and 7.5 %; 1.1 % and 3.0 % freed), which changes no conclusion. Cornering levels stay inside the calibrated range (7 and 6 m/s²).

### 4b. Grip in use, live

Four filters see the same four sensors and start from the same first readings. Each one's process noise was tuned by grid search on separate runs (`holdout.tune_filters`), on the textbook tyre. Error is the RMSE of the friction coefficient in use, mean of five calibrations × five noise draws:

| Effect (textbook tyre) | Speed only | Wheel torque | Pacejka formula | PINN |
|---|---:|---:|---:|---:|
| Nothing unusual | 0.111 | 0.036 | **0.015** | 0.018 |
| Hill, 0.08 rad | 0.127 | 0.059 | **0.014** | 0.015 |
| Headwind, 12 m/s | 0.109 | 0.036 | **0.016** | 0.019 |
| Slow brakes, 0.5 s | 0.060 | 0.020 | **0.012** | 0.015 |
| Cornering, 5 m/s² | 0.089 | 0.029 | 0.017 | **0.016** |
| Slow brakes + cornering | 0.055 | 0.019 | **0.015** | **0.015** |
| Faded pads, −20 % | 0.098 | 0.055 | **0.014** | 0.018 |

| Effect (off-formula tyre) | Speed only | Wheel torque | Pacejka formula | PINN |
|---|---:|---:|---:|---:|
| Nothing unusual | 0.097 | 0.031 | 0.020 | **0.016** |
| Hill, 0.08 rad | 0.117 | 0.057 | 0.021 | **0.014** |
| Headwind, 12 m/s | 0.095 | 0.032 | 0.018 | **0.017** |
| Slow brakes, 0.5 s | 0.056 | 0.019 | **0.014** | **0.014** |
| Cornering, 5 m/s² | 0.081 | 0.026 | 0.034 | **0.018** |
| Slow brakes + cornering | 0.054 | 0.019 | 0.028 | **0.017** |
| Faded pads, −20 % | 0.086 | 0.054 | 0.020 | **0.016** |

- **Speed only** has the same two states as the EKF of §5, retuned: speed in, random-walk friction. It ignores three of the four sensors.
- **Wheel torque** adds wheel speed and pressure with no tyre model: friction from the torque balance, brake gain allowed to drift.
- **Pacejka formula** and **PINN** put the calibrated tyre inside the filter, with two more states: an unknown deceleration (hill, wind) and the brake gain, which is how a faded pad shows itself (`tests/test_wheel.py` requires it within 5 %).

The formula leads the network by up to 0.004 on its own tyre, and the network is marginally ahead in cornering. The network wins or ties every row on the other one. A tyre model of either kind beats the torque balance everywhere on the textbook tyre; on the off-formula tyre the Pacejka filter loses to the torque balance in both cornering rows.

---

## 5. Adversarial EKF scenarios

The same EKF, stressed three ways. Each panel pair shows the velocity track (dropouts as gaps) and the μ estimate with $\pm 2\sigma$ bounds.

![Adversarial EKF](../results/adversarial_ekf.png)

| Scenario | final-window error in μ | what it shows |
|---|---:|---|
| **Mid-run road change** (dry μ = 0.8 → wet μ = 0.35 at $t = 2$ s) | 0.018 | Process noise on μ tuned to chase abrupt transitions ($q_\mu = 10^{-2}$). |
| **Sensor dropout bursts** (50 % rate, 60-sample bursts) | 0.010 | Covariance grows during blackout, collapses on reacquire. |
| **Biased sensor** (+1.5 m/s constant offset) | 0.005 | A small bias in μ — bounds the practical risk of a miscalibrated wheel-speed sensor. |

Tuning knob: `q_mu` in [`src/scenarios/runner.py`](../src/scenarios/runner.py). The step-change panel uses $10^{-2}$, the steady-state benchmark $10^{-4}$; it is the first trade-off you reach for when porting a filter to a real ECU.

---

## 6. C++ edge port

[`cpp/`](../cpp/) ports the EKF and PINN to header-only, allocation-free C++17. Weights are baked in at compile time by [`tools/export_weights.py`](../tools/export_weights.py): no file I/O, no PyTorch runtime, no ONNX. The 2×2 matrix type is hand-rolled rather than pulled from Eigen so the port cross-compiles to Cortex-M unchanged.

### 6a. Latency

Apple M-series, arm64, median across batched samples. Both columns are archived in [`benchmarks/`](../benchmarks/) and regenerable (`python tools/bench_python.py`, `make -C cpp bench-json`).

| Op | Python | C++ | Speedup |
|---|---:|---:|---:|
| EKF step — vs NumPy `VehicleEKF` | 2,520 ns | **7 ns** | 360× |
| EKF step — vs scalar Python, same math | 289 ns | **7 ns** | **41×** |
| PINN forward (1→32→32→1) | 10,580 ns | **262 ns** | 40× |

**41× is the fair number.** The NumPy filter spends most of its time on per-call dispatch for 2×2 arrays, which is where an earlier 3,414× headline came from ([history](CORRECTIONS.md#the-3414-speedup)). Latency was never the constraint anyway: even the slowest Python EKF step measured here, 34 µs, fits a 100 Hz control budget nearly 300 times over.

![Python vs C++ benchmark](../results/bench_python_vs_cpp.png)

*The figure plots the older x86_64 / MSYS2 pair (`benchmarks/x86_64-*.json`).*

### 6b. Footprint

| | Python | C++ (stripped, arm64) |
|---|---|---|
| Deployable binary | ~60 MB (CPython + NumPy + PyTorch) | **33 KB**, of which 16 KB is `__TEXT` |
| Runtime allocations per EKF step | 7 (small NumPy temporaries) | **0** |
| Heap touched by PINN inference | grows with autograd graph | **512 bytes** of stack (fp64) |
| Undefined symbols in the shipped code | — | **`exp`, `tanh`, stack guard.** That is the whole list |

The 33 KB is `make -C cpp footprint`: a binary that links only the shipped headers (EKF step, PINN forward pass, baked-in weights), not the benchmark harness. It links no allocator at all, so the shipped code cannot allocate, and CI fails if one appears.

### 6c. Numerical parity

Both implementations are fed the same noisy input stream and diffed point-wise:

| Quantity | max $\lvert \Delta \rvert$ Py − C++ |
|---|---:|
| EKF $v$ | $7.4 \times 10^{-9}$ |
| EKF $\mu$ | $2.0 \times 10^{-9}$ |
| EKF $\sigma_v$, $\sigma_\mu$ | $5 \times 10^{-11}$ — $3.9 \times 10^{-10}$ |
| PINN $\mu_\theta(s)$ | $3.2 \times 10^{-7}$ (float32 weights in the Python net set the floor) |

The EKF gap is FP-reordering noise under `-ffast-math`. `parity_check.py` also asserts that the C++ and Python drag constants agree, and exits non-zero on any tolerance breach.

```bash
make -C cpp run-bench                    # builds + runs C++ bench
python tools/bench_python.py             # writes benchmarks/*-python.json
python tools/plot_bench_comparison.py    # writes results/bench_python_vs_cpp.png
python tools/parity_check.py             # verifies Py <-> C++ agreement
```

**Not yet done:** no SIMD, fp16/int8 or fixed-point path; no MISRA or static-analysis pass; no proven stack bound; no embedded aarch64 numbers. `-ffast-math` should be dropped for anything safety-relevant, since it permits reassociation and assumes no NaN or Inf reaches a covariance. The covariance update uses the simple $(I - KH)P$ form, which computes the two off-diagonals by different expressions and does not force $P$ to stay positive semi-definite; Joseph form is the standard hardening and is cheap at 2×2.

---

## Physical model

### Force balance

Normal force $N = mg$; friction force $F_f = \mu N$; aerodynamic drag $F_d = \tfrac{1}{2} \rho C_d A v^2$. Newton's second law gives

$$m \frac{dv}{dt} \;=\; -F_f - F_d \;=\; -\mu m g \;-\; \tfrac{1}{2} \rho C_d A v^2 \quad\Longrightarrow\quad \frac{dv}{dt} \;=\; -\mu g \;-\; K_{\text{drag}}\, v^2.$$

`K_DRAG` is defined once in [`src/physics/wheel.py`](../src/physics/wheel.py) as $\tfrac{1}{2}\rho C_d A / m = 0.4 / 1500 = 2.667\times10^{-4}$ m⁻¹, and every model, estimator, training set, tool and the C++ port import it. That gives 0.21 m/s² of drag deceleration at 28 m/s against 8.8 m/s² of tire friction: aero drag is a ~2 % correction at road speeds.

### Tire slip model

Slip ratio $s = (R\omega - v)/v$. Two friction models are implemented in [`src/physics/wheel.py`](../src/physics/wheel.py):

- `mu_exponential(s, μ_max, C)` — saturating ablation, $\mu(s) = \mu_{\max}(1 - e^{-Cs})$. Monotone, no peak.
- `mu_pacejka(s, B, C, D, E)` — **default ground truth**. Pacejka 1989 magic formula, rises → peak → falls.

§3a and §3b use a slip schedule. §3c and §4 simulate the wheel in [`src/physics/braking.py`](../src/physics/braking.py): RK4 at 0.5 ms, logged at 100 Hz, stopping at 3 m/s because slip is ill-defined near standstill. [`tests/test_wheel.py`](../tests/test_wheel.py) checks the energy balance, the torque balance, lock-up on either side of the limit and step-size convergence.

### Numerical integration

- Euler (baseline), RK4 (default), SciPy adaptive (`solve_ivp`).
- [`tests/test_rk4_order.py`](../tests/test_rk4_order.py) verifies 4th-order convergence against a closed-form solution.
- The slip-aware model uses an **inline** RK4 in `wheel.simulate` rather than the generic helper in `solvers/rk4.py`, because a time-varying slip schedule makes the ODE non-autonomous. Each stage must sample $s(t)$ at $t$, $t + dt/2$ and $t + dt$; the generic autonomous helper samples only at the step start and silently degrades to 1st order.

### Inverse problem

Given observed $v_{\text{obs}}(t)$, recover $\theta = \{\mu \text{ or } (B,C,D,E),\ k_{\text{drag}}\}$ by minimising

$$\mathcal{L}(\theta) \;=\; \sum_t \big(v_{\text{obs}}(t) - v_{\text{sim}}(t, \theta)\big)^2$$

via Nelder-Mead (Batch), joint state-parameter EKF, FrictionNet, MuNet or PacejkaNet. `WheelPINN` (§3c) solves the two-equation version.

For the EKF the state is $x = [v, \mu]^T$ with μ modelled as a random walk. Only velocity is observed, so $H = [1, 0]$, the innovation covariance $S = P_{00} + R$ is a scalar, and no matrix inverse appears anywhere in the filter; the C++ port specialises identically. μ is observable not from the measurement directly but through the off-diagonal $P_{10}$ that the propagation step builds up via the $-g\,dt$ Jacobian entry, coupling μ to the velocity residual.

---

## Reproducibility

`python reproduce.py --all` regenerates every estimation figure from seeded inputs (about 6 minutes for the wheel study on a 10-core M5) and re-bakes the C++ weights header, so `tools/parity_check.py` stays valid. It asserts nothing, so the guarantees live in CI:

| job | what it catches |
|---|---|
| `test` | ordinary unit regressions, on 3.11 and 3.12 |
| `regression-guards` | `pytest -m slow`, including the invariant that keeps [C1](CORRECTIONS.md#c1--a-75-drag-coefficient-inconsistency-between-the-two-forward-models) from recurring. `pytest.ini` deselects slow tests by default, so it needs its own job |
| `cpp-parity` | a stale `pinn_weights.h` against the committed model, any Python ↔ C++ divergence, and any allocator linked into the footprint binary |
| `reproduce` | the end-to-end pipeline still runs, one seed per wheel study (`--all --quick`) |

Latency and binary-size figures are host-dependent and labelled with the machine that produced them; both sides of every benchmark pair are archived under [`benchmarks/`](../benchmarks/).

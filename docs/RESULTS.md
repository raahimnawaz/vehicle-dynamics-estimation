# Results in full

Every experiment behind the [README](../README.md): setup, tables, ablations and limits, plus the physical model at the end.

## Scope

What these numbers do and do not show:

- **Simulated truth.** Recovery errors are measured against known tyres. The one real clip (§2) has no ground truth.
- **§3a and §3b give the networks slip.** They isolate the tyre-curve problem: slip follows a schedule and is known exactly. §3c and §4 simulate the wheel, and slip has to be worked out from noisy sensors.
- **One lumped wheel.** No load transfer, no front-to-rear split, no bicycle or yaw model. Lateral acceleration is an input; the tyre's lateral force is not solved for.
- **Known to every model in §4:** mass, wheel inertia, drag, rolling radius and the sensor noise levels. Unknown: tyre curve, cornering loss and brake gain. Calibration works out the rolling radius for itself.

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

Real tires do not have a constant friction coefficient. μ depends on the slip ratio $s = 1 - R\omega/v$ and follows the **Pacejka magic formula**:

$$\mu(s) \thickspace =\thickspace  D \cdot \sin\negthinspace \Big( C \cdot \arctan\negthinspace \big( B s - E (B s - \arctan(B s)) \big) \Big).$$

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
| max  $\lvert \hat\mu - \mu_{\text{true}} \rvert$ (in-range) | 0.163 at $s = 0.300$, the edge of the data; 0.029 over $s \leq 0.28$ |

**No shape prior.** The obvious priors each contradict the true curve. Monotonicity forbids the post-peak fall, symmetric smoothness penalises the concavity that forms the peak, and one-sided concavity penalises the flattening toward sliding friction, because Pacejka is convex on $s \in [0.233, 0.300]$. The ablation below was measured with an earlier boundary smoother. With a concavity prior, the recovered peak sits at the grid edge on every seed:

| | peak location (3 seeds) | mean \|Δμ\| |
|---|---|---:|
| `lam_concave = 1.0` | 0.300, 0.300, 0.300 | 0.061 |
| `lam_concave = 0.0` | 0.124, 0.127, 0.125 | **0.013** |

The 1D problem is well posed: $\mu(s)$ is the only unknown, so the ODE residual already determines it and a shape prior can only add bias. Only $\mu(0) = 0$ remains, and that is physics, not a guess about shape. Every network here trains without a shape prior, pinned only by identities that are true by construction.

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

**Why both?** `PacejkaNet` reaches 0.007 because it *knows the family*; `MuNet` reaches 0.013 without that assumption. That gap is the cost of being function-free. If you know your tire family, take the grey-box. `MuNet` earns its place when the truth sits outside the family you would have assumed.

### 3c. One network for braking and cornering (`WheelPINN`)

Brake pressure $p$ makes torque at the wheel, the wheel slips, and slip makes force:

$$m\thinspace \dot v = -F - k v^2, \qquad I\thinspace \dot\omega = R F - K_b\thinspace p, \qquad F = m g\thinspace \mu(s)\thinspace \ell(a_y), \qquad s = 1 - \frac{R\omega}{v}$$

The pressure in the line follows the pedal with a lag, so a slow brake delays the torque and through it the slip. Force at a given slip does not depend on pressure. It takes the sign of the slip, so a rolling wheel follows the car. The car logs four noisy channels at 100 Hz:

| channel | noise (1σ) |
|---|---:|
| speed $v$ | 0.15 m/s |
| wheel speed $\omega$ | 0.3 rad/s (0.09 m/s at the tyre) |
| line pressure $p$ | 1 bar |
| lateral acceleration $a_y$ | 0.15 m/s² |

`WheelPINN` learns $\mu(s)$ and $\ell(a_y)$ with no formula for either, plus the brake gain $K_b$, by asking both equations to hold:

$$r_{\text{car}} = \dot v + g\mu\ell + K v^2, \qquad r_{\text{wheel}} = \frac{I\dot\omega + K_b p}{mR} - g\mu\ell$$

$$\mathcal{L} = w_c\langle r_{\text{car}}^2\rangle + w_w\langle r_{\text{wheel}}^2\rangle$$

Each curve is a network minus its value at zero, so $\mu(0)=0$ and $\ell(0)=1$ hold exactly. Derivatives come from a Kalman smoother on each channel; $w_c$ and $w_w$ are set from each equation's own residual variance. Slip is $1 - R\omega/v$ from the smoothed channels, with $R$ calibrated from the moments the wheel rolls free. Calibration is 24 braking runs, two thirds of them cornering. Half sweep slip through the peak with a slip controller that sees only its own noisy speeds at 200 Hz; half hold pressure below the limit, with lags of 0.02–0.3 s.

![One network, two tyres](../results/wheel_pinn.png)

*Five seeds are drawn per tyre in the first two panels. Right: worst error over four cornering levels and five seeds (§4a).*

**Two tyres.** The textbook tyre is the Pacejka formula with a friction circle, the form the grey-box fit assumes. The other tyre is Burckhardt's published wet-asphalt curve with a squarer cornering limit ($\ell = (1-(a_y/6.8)^3)^{1/3}$). That cornering limit was chosen to fall outside the circle.

<!-- table:recovery -->
|  | Textbook tyre | Other tyre |
|---|---:|---:|
| mean error in $\mu(s)$ | 0.006 | 0.005 |
| mean error in $\ell(a_y)$ | 0.003 | 0.004 |
| $K_b$ (true 40.0 N m/bar) | 39.7 | 39.7 |
<!-- /table -->

**Ablations and stress** (textbook tyre, mean of five seeds):

<!-- table:cases -->
| case | $\mu$ error | $\ell$ error | peak slip (true 0.127) | $K_b$ |
|---|---:|---:|---:|---:|
| **as shipped** | 0.006 | 0.003 | 0.129 | 39.7 |
| $\ell(0)=1$ not imposed | 0.239 | 0.399 | 0.128 | 39.7 |
| never brakes straight | 0.325 | 0.701 | 0.128 | 39.7 |
| no cornering input | 0.049 | 0.119 | 0.134 | 39.0 |
| no wheel equation | 0.003 | 0.003 | 0.129 | not learned |
| 6 runs, not 24 | 0.006 | 0.008 | 0.128 | 39.7 |
| sensor noise ×2 | 0.015 | 0.005 | 0.135 | 39.2 |
| sensor noise ×4 | 0.037 | 0.013 | 0.137 | 37.9 |
| wheel radius 1 % wrong | 0.006 | 0.003 | 0.129 | 39.7 |
| pressure 30 ms late | 0.005 | 0.003 | 0.130 | 39.9 |
<!-- /table -->

- **$\ell(0)=1$ is what separates the factors.** Only the product $\mu\ell$ is observed. Without the constraint the tyre curve is wrong by 0.23–0.25 in every seed while the data still fit. The constraint also has to appear in the data: a car that never brakes in a straight line gives errors of 0.08–0.52.
- **The wheel equation does not improve the tyre curve.** The car equation already determines it. What the wheel equation adds is $K_b$, and with it the pressure at which the wheels lock (§4a) and a filter that notices a faded pad (§4b).
- **Noise is the limit.** Slip is the ratio of two noisy speeds, so errors grow with noise: 0.006, 0.015, 0.037 at ×1, ×2, ×4.

## 4. Held-out comparison on equal information

Every model is calibrated on the same noisy logs and judged on runs it never saw. Five calibration seeds, two tyres. Every number is in [`results/wheel_study.json`](../results/wheel_study.json), the tables are written from it by [`tools/docs_tables.py`](../tools/docs_tables.py), and a test holds them to it. Tuned constants come from the searches in [`src/scenarios/tune.py`](../src/scenarios/tune.py), which use other runs and a calibration (seed 100) the study does not.

### 4a. Predicting a stop

From 30 to 10 m/s at $a_y$ = 0, 2, 4 and 5.5 m/s², with slip held at 0.12 by a controller that knows it exactly, so that only the tyre model differs; and the line pressure above which the wheels lock, which the tests check against simulated lock-up to 1 %. Mean / worst absolute error, %:

<!-- table:stops_full -->
| Model | stop, textbook | stop, other | lock pressure, textbook | lock pressure, other |
|---|---:|---:|---:|---:|
| PINN | 0.5 / 1.0 | 0.5 / 1.8 | 0.5 / 1.2 | 0.9 / 1.9 |
| Batch fit: Pacejka, free cornering limit | 1.0 / 1.2 | 2.9 / 4.4 | 0.4 / 0.7 | 2.0 / 3.6 |
| Batch fit: Pacejka | 0.8 / 1.4 | 3.7 / 7.7 | 0.4 / 0.9 | 4.0 / 7.8 |
| MLP (no physics) | 1.4 / 4.6 | 2.6 / 10.7 | 1.7 / 5.3 | 3.5 / 14.9 |
| Batch fit: friction circle | 6.5 / 12.9 | 4.6 / 10.4 | 9.2 / 14.0 | 5.5 / 10.9 |
| Batch fit: one friction value | 7.1 / 12.2 | 6.6 / 17.6 | 9.1 / 14.6 | 8.4 / 23.1 |
| PINN without cornering | 6.7 / 14.9 | 6.5 / 19.0 | 9.5 / 28.3 | 9.4 / 30.1 |
<!-- /table -->

On the tyre whose formula it knows, the Pacejka fit is as good as the network. Off that formula it is wrong by up to 7.7 %, and still 4.4 % when its cornering limit is freed; the network stays within 1.8 %. The formula is fitted from four starting points with each equation weighted by its own noise, as the network is. The MLP regresses friction on slip and lateral acceleration with the brake gain from least squares; its worst cases come in hard cornering. Cornering levels stay inside the calibrated range (7 and 6 m/s²).

### 4b. Grip in use, live

Seven live methods see the same four sensors. Each one's settings were tuned on its own by grid search on separate runs, pooled over both tyres (`python -m src.scenarios.tune filters`). Error is the RMSE of the friction coefficient in use, mean of five calibrations × five noise draws.

Textbook tyre:

<!-- table:live_textbook -->
| Condition | Batch fit | EKF, speed only | EKF, wheel torque | MLP | EKF + Pacejka | EKF + Pacejka, free limit | EKF + PINN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nothing unusual | 0.125 | 0.121 | 0.028 | 0.033 | **0.008** | 0.010 | 0.014 |
| Hill (0.08 rad) | 0.137 | 0.133 | 0.063 | 0.033 | **0.008** | 0.009 | 0.012 |
| Headwind (12 m/s) | 0.122 | 0.118 | 0.030 | 0.033 | **0.010** | **0.010** | 0.016 |
| Slow brakes (0.5 s) | 0.061 | 0.057 | 0.017 | 0.015 | **0.009** | 0.010 | 0.011 |
| Cornering (5 m/s²) | 0.098 | 0.094 | 0.023 | 0.026 | 0.012 | **0.010** | 0.012 |
| Slow brakes + cornering | 0.053 | 0.049 | 0.016 | 0.012 | **0.011** | **0.011** | 0.012 |
| Faded pads (−20 %) | 0.109 | 0.105 | 0.055 | 0.121 | **0.008** | 0.009 | 0.012 |
<!-- /table -->

Other tyre:

<!-- table:live_other -->
| Condition | Batch fit | EKF, speed only | EKF, wheel torque | MLP | EKF + Pacejka | EKF + Pacejka, free limit | EKF + PINN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nothing unusual | 0.108 | 0.104 | 0.024 | 0.027 | 0.017 | **0.010** | 0.016 |
| Hill (0.08 rad) | 0.123 | 0.120 | 0.062 | 0.028 | 0.019 | **0.009** | 0.014 |
| Headwind (12 m/s) | 0.105 | 0.101 | 0.027 | 0.027 | 0.016 | **0.010** | 0.018 |
| Slow brakes (0.5 s) | 0.056 | 0.052 | 0.016 | 0.014 | 0.014 | **0.009** | 0.012 |
| Cornering (5 m/s²) | 0.088 | 0.084 | 0.021 | 0.024 | 0.034 | **0.013** | 0.017 |
| Slow brakes + cornering | 0.051 | 0.047 | 0.016 | 0.013 | 0.026 | **0.012** | 0.015 |
| Faded pads (−20 %) | 0.095 | 0.090 | 0.052 | 0.104 | 0.019 | **0.007** | 0.012 |
<!-- /table -->

- **Batch fit** is a least-squares line through the last 0.25 s of speed.
- **EKF, speed only** has the same two states as the EKF of §5, retuned: speed in, random-walk friction.
- **EKF, wheel torque** adds wheel speed and pressure with no tyre model: friction from the torque balance, brake gain allowed to drift.
- **MLP** maps 0.25 s of the four sensors to friction, trained on smoothed deceleration from the calibration runs.
- **EKF + Pacejka**, **EKF + Pacejka, free limit** and **EKF + PINN** put the calibrated tyre inside the filter, with two more states: an unknown deceleration (hill, wind) and the brake gain, which is how a faded pad shows itself (`tests/test_wheel.py` requires it within 6 %). With the brakes off, measured pressure is only noise, so the brake gain holds still.

The formula with a free cornering limit is the best live filter: lowest error in 10 of the 14 rows, with the circle-limited formula taking 4, all on the textbook tyre. The PINN's errors run from 0.011 to 0.018; it beats the circle-limited formula in 6 of 7 rows on the other tyre and in 0 of 7 on the textbook one. The MLP fails on faded pads (0.121 and 0.104), because it learned a fixed relation between pressure and friction.

### 4c. Closing the loop

[`src/control/abs_loop.py`](../src/control/abs_loop.py) runs ABS on the simulated car. Controllers see noisy sensors at 200 Hz; a command reaches the valve 5 ms later and line pressure follows with a 20 ms lag. Slip is never measured. Each stop ends at 2 m/s. Extra distance counts from the press of the pedal, against a car whose tyre sits at its peak from the moment pressure can arrive. Each cell is the mean of ten runs (five calibrations × two noise draws); in brackets, the worst single run and the mean time above 50 % slip.

Textbook tyre:

<!-- table:control_textbook -->
| Stop | No ABS | Rules | Slip PI | PINN control | Supervisor |
|---|---:|---:|---:|---:|---:|
| Gentle stop | **0.5 %** (0.5; 0.00 s) | 0.7 % (0.7; 0.00 s) | 0.6 % (0.7; 0.00 s) | **0.5 %** (0.5; 0.00 s) | **0.5 %** (0.5; 0.00 s) |
| Panic stop | 104.1 % (104.1; 6.44 s) | 6.0 % (7.8; 0.01 s) | 3.1 % (3.4; 0.01 s) | **0.9 %** (1.0; 0.06 s) | **0.9 %** (1.0; 0.06 s) |
| Panic stop in a corner | 105.9 % (105.9; 7.87 s) | 7.5 % (8.7; 0.00 s) | 3.2 % (3.5; 0.02 s) | **0.7 %** (0.8; 0.04 s) | **0.7 %** (0.8; 0.05 s) |
| Corner starts mid-stop | 120.6 % (120.6; 8.35 s) | 7.5 % (8.9; 0.02 s) | 4.5 % (5.0; 0.02 s) | **0.8 %** (0.9; 0.02 s) | **0.8 %** (0.9; 0.02 s) |
| Faded pads, −20 % | 96.6 % (96.6; 6.18 s) | 5.8 % (7.0; 0.02 s) | 2.9 % (3.0; 0.00 s) | **0.9 %** (1.1; 0.08 s) | **0.9 %** (1.1; 0.09 s) |
| Panic stop from 6 m/s | 94.1 % (94.1; 0.88 s) | 41.9 % (48.9; 0.11 s) | 18.6 % (21.3; 0.01 s) | **9.5 %** (15.5; 0.02 s) | **9.5 %** (15.5; 0.02 s) |
| Cruise 8 s, then panic | 104.9 % (104.9; 6.05 s) | 7.0 % (8.7; 0.02 s) | 3.8 % (4.2; 0.01 s) | **1.1 %** (1.4; 0.04 s) | **1.1 %** (1.4; 0.04 s) |
| Pedal lifted and pressed again | 80.9 % (80.9; 6.14 s) | 6.6 % (7.9; 0.03 s) | 3.2 % (3.4; 0.02 s) | **0.9 %** (1.0; 0.04 s) | **0.9 %** (1.0; 0.04 s) |
| Dry to wet at 1.2 s | 191.8 % (191.8; 13.07 s) | 12.5 % (16.2; 0.23 s) | 10.0 % (10.4; 0.08 s) | **2.8 %** (3.2; 0.03 s) | 3.0 % (3.2; 0.03 s) |
| Wet patch, 1.2 to 2.2 s | 101.9 % (101.9; 6.97 s) | 7.9 % (10.0; 0.02 s) | 4.7 % (4.9; 0.02 s) | **2.0 %** (2.2; 0.05 s) | 2.1 % (2.3; 0.05 s) |
| Wet patch, corner, faded pads | 94.2 % (94.2; 7.16 s) | 8.3 % (9.6; 0.04 s) | 3.8 % (4.0; 0.00 s) | **1.8 %** (2.0; 0.07 s) | 2.0 % (2.2; 0.07 s) |
| Onto ice at 0.6 s, from 14 m/s | 39.9 % (39.9; 10.72 s) | 44.0 % (48.4; 0.21 s) | 32.1 % (33.0; 0.35 s) | **25.6 %** (27.2; 0.18 s) | **25.6 %** (27.3; 0.18 s) |
<!-- /table -->

Other tyre:

<!-- table:control_other -->
| Stop | No ABS | Rules | Slip PI | PINN control | Supervisor |
|---|---:|---:|---:|---:|---:|
| Gentle stop | **0.5 %** (0.5; 0.00 s) | 0.6 % (0.7; 0.00 s) | 0.6 % (0.7; 0.00 s) | **0.5 %** (0.5; 0.00 s) | **0.5 %** (0.5; 0.00 s) |
| Panic stop | 52.4 % (52.4; 5.33 s) | 4.9 % (5.8; 0.00 s) | 2.5 % (2.7; 0.00 s) | **0.5 %** (0.6; 0.00 s) | **0.5 %** (0.6; 0.00 s) |
| Panic stop in a corner | 53.2 % (53.2; 6.35 s) | 5.1 % (5.9; 0.00 s) | 2.7 % (2.9; 0.00 s) | **0.4 %** (0.6; 0.00 s) | **0.4 %** (0.6; 0.00 s) |
| Corner starts mid-stop | 61.9 % (61.9; 7.29 s) | 6.7 % (8.5; 0.00 s) | 3.9 % (4.1; 0.01 s) | **0.5 %** (0.6; 0.00 s) | **0.5 %** (0.6; 0.00 s) |
| Faded pads, −20 % | 49.8 % (49.8; 5.19 s) | 5.1 % (6.7; 0.00 s) | 2.1 % (2.3; 0.00 s) | **0.5 %** (0.6; 0.00 s) | **0.5 %** (0.6; 0.00 s) |
| Panic stop from 6 m/s | 48.2 % (48.2; 0.73 s) | 23.0 % (30.5; 0.08 s) | 13.2 % (15.4; 0.00 s) | **2.2 %** (2.6; 0.00 s) | **2.2 %** (2.6; 0.00 s) |
| Cruise 8 s, then panic | 52.9 % (52.9; 5.01 s) | 6.2 % (7.1; 0.00 s) | 3.0 % (3.3; 0.00 s) | **0.8 %** (0.9; 0.00 s) | **0.8 %** (0.9; 0.00 s) |
| Pedal lifted and pressed again | 39.9 % (39.9; 5.10 s) | 5.4 % (6.2; 0.00 s) | 2.6 % (2.8; 0.01 s) | **0.6 %** (0.7; 0.00 s) | **0.6 %** (0.7; 0.00 s) |
| Dry to wet at 1.2 s | 160.0 % (160.0; 12.69 s) | 11.2 % (12.8; 0.25 s) | 8.6 % (9.2; 0.09 s) | **2.3 %** (3.2; 0.04 s) | 2.5 % (3.4; 0.05 s) |
| Wet patch, 1.2 to 2.2 s | 61.0 % (61.0; 5.94 s) | 7.0 % (8.4; 0.01 s) | 3.9 % (4.2; 0.00 s) | **1.3 %** (1.5; 0.00 s) | 1.4 % (1.6; 0.00 s) |
| Wet patch, corner, faded pads | 54.2 % (54.2; 5.91 s) | 6.4 % (8.8; 0.01 s) | 2.8 % (3.0; 0.00 s) | **1.2 %** (1.3; 0.00 s) | 1.4 % (1.5; 0.00 s) |
| Onto ice at 0.6 s, from 14 m/s | **24.1 %** (24.1; 10.43 s) | 38.9 % (45.4; 0.27 s) | 29.8 % (30.9; 0.32 s) | 27.6 % (32.0; 0.14 s) | 27.6 % (32.1; 0.15 s) |
<!-- /table -->

![One stop with a wet patch](../results/abs_loop.png)

- **Rules** dumps pressure when slip is high and rising, holds while the wheel recovers, goes back to most of the pressure that locked it, then builds near that pressure and faster well above it.
- **Slip PI** controls slip computed from the two raw speeds to 0.12.
- **PINN control** commands the pressure that holds peak grip, $p = k\thinspace \mu_{\text{peak}}\thinspace \ell(a_y)\thinspace g\thinspace (Rm + (1-s)I/R)/\hat K_b$, plus speed-scaled feedback on the filtered slip. Its filter carries speed, wheel speed, the brake gain and $k$, the grip of this road against the calibrated one. The wheel equation fixes $k/\hat K_b$, which is what sets the pressure the tyre can take. When the sensors stop fitting the model, only $k$ is opened up: the road can change at once, the pads cannot. With the brakes off there is nothing to learn, and both hold still.
- **Supervisor** passes the pedal through while it asks for less than the tyre can give, runs PINN control at the limit, and falls back to slip PI while $k$ is uncertain.

The supervisor and PINN control agree to within 0.2 points on every stop from 30 m/s: the filter is within 0.1 of a new grip 0.02–0.07 s after the road changes, so slip PI runs for only 5–15 ms each time. On the roads that change, the supervisor's extra distance is at most 3.0 % (textbook) and 2.5 % (other), against 10.0 % and 8.6 % for slip PI. Its worst single run from 30 m/s is 3.4 %, with no wheel lock above 5 m/s.

Two stops show the limits. Below about 5 m/s the wheel responds faster than a 5 ms delay and a 20 ms valve can follow, so slip can't be held at its peak: from 6 m/s the supervisor takes 9.5 % extra on the textbook tyre and up to 15.5 % in one run, against 18.6 % for slip PI. On ice the friction peak lies near a slip of 0.39, far beyond the tyre the network learned, so ABS at the learned slip gives up grip: 25.6 % extra on the textbook tyre against 39.9 % with the wheels locked, and 27.6 % against 24.1 % on the other.

**Random stops.** 240 more, from `abs_loop.random_stop`: 5 to 36 m/s, one to three roads in turn (dry, wet, snow, ice), pads down to 75 %, and one time in three each a later pedal, a lighter pedal or a corner. Extra distance, shared out over the five textbook networks:

<!-- table:random -->
| 240 random stops | No ABS | Rules | Slip PI | PINN control | Supervisor |
|---|---:|---:|---:|---:|---:|
| mean | 84.8 % | 17.6 % | 10.7 % | **7.0 %** | **7.0 %** |
| median | 95.9 % | 12.1 % | 7.3 % | **3.1 %** | 3.2 % |
| 95th percentile | 182.2 % | 44.7 % | 29.4 % | 25.1 % | **24.9 %** |
| worst | 312.5 % | 199.5 % | **53.6 %** | 91.5 % | 91.3 % |
<!-- /table -->

From 10 m/s up the supervisor averages 5.0 % (slip PI 8.5 %) and its worst stop, 30.1 %, is on ice. Its five worst stops all start below 6 m/s; the worst is a 2.2 m stop from 5.1 m/s that runs onto ice before it ends.

The controllers' structure was designed while looking at the twelve stops above. Their gains and the supervisor's threshold come from the search in `tune.py` on eleven others, scored by mean extra distance; where that score is flat to 0.1 point, the middle of the flat range is used. The random stops played no part in either.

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

The NumPy filter spends most of its time on per-call dispatch for 2×2 arrays, so plain Python is the fair baseline. Latency was never the constraint anyway: even the slowest Python EKF step measured here, 34 µs, fits a 100 Hz control budget nearly 300 times over.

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

$$m \frac{dv}{dt} \thickspace =\thickspace  -F_f - F_d \thickspace =\thickspace  -\mu m g \thickspace -\thickspace  \tfrac{1}{2} \rho C_d A v^2 \quad\Longrightarrow\quad \frac{dv}{dt} \thickspace =\thickspace  -\mu g \thickspace -\thickspace  K_{\text{drag}}\thinspace  v^2.$$

`K_DRAG` is defined once in [`src/physics/wheel.py`](../src/physics/wheel.py) as $\tfrac{1}{2}\rho C_d A / m = 0.4 / 1500 = 2.667\times10^{-4}$ m⁻¹. Estimators, training sets, tools and the C++ port use it; the wheel simulator takes the same $k$ and $m$ from the car's parameters. That gives 0.21 m/s² of drag deceleration at 28 m/s against 8.8 m/s² of tire friction: aero drag is a ~2 % correction at road speeds.

### Tire slip model

Slip ratio $s = 1 - R\omega/v$, positive when braking. Two friction models are implemented in [`src/physics/wheel.py`](../src/physics/wheel.py):

- `mu_exponential(s, μ_max, C)` — saturating ablation, $\mu(s) = \mu_{\max}(1 - e^{-Cs})$. Monotone, no peak.
- `mu_pacejka(s, B, C, D, E)` — **default ground truth**. Pacejka 1989 magic formula, rises → peak → falls.

§3a and §3b use a slip schedule. §3c and §4 simulate the wheel in [`src/physics/braking.py`](../src/physics/braking.py): RK4 at 0.5 ms, logged at 100 Hz, stopping at 3 m/s because slip is ill-defined near standstill. [`tests/test_wheel.py`](../tests/test_wheel.py) checks the energy balance, the torque balance, lock-up on either side of the limit and step-size convergence.

### Numerical integration

- RK4 throughout.
- [`tests/test_rk4_order.py`](../tests/test_rk4_order.py) verifies 4th-order convergence against a closed-form solution.
- The slip-aware model uses an **inline** RK4 in `wheel.simulate` rather than the generic helper in `solvers/rk4.py`, because a time-varying slip schedule makes the ODE non-autonomous. Each stage must sample $s(t)$ at $t$, $t + dt/2$ and $t + dt$; the generic autonomous helper samples only at the step start and silently degrades to 1st order.

### Inverse problem

Given observed $v_{\text{obs}}(t)$, recover $\theta = \lbrace \mu \text{ or } (B,C,D,E),\ k_{\text{drag}}\rbrace $ by minimising

$$\mathcal{L}(\theta) \thickspace =\thickspace  \sum_t \big(v_{\text{obs}}(t) - v_{\text{sim}}(t, \theta)\big)^2$$

via Nelder-Mead (Batch), joint state-parameter EKF, FrictionNet, MuNet or PacejkaNet. `WheelPINN` (§3c) solves the two-equation version.

For the EKF the state is $x = [v, \mu]^T$ with μ modelled as a random walk. Only velocity is observed, so $H = [1, 0]$, the innovation covariance $S = P_{00} + R$ is a scalar, and no matrix inverse appears anywhere in the filter; the C++ port specialises identically. μ is observable not from the measurement directly but through the off-diagonal $P_{10}$ that the propagation step builds up via the $-g\thinspace dt$ Jacobian entry, coupling μ to the velocity residual.

---

## Reproducibility

`python reproduce.py --all` regenerates every estimation figure from seeded inputs (about 8 minutes for the wheel study on a 10-core M5) and re-bakes the C++ weights header, so `tools/parity_check.py` stays valid. It asserts nothing, so the guarantees live in CI:

| job | what it catches |
|---|---|
| `test` | ordinary unit regressions, on 3.11 and 3.12 |
| `regression-guards` | `pytest -m slow`. `pytest.ini` deselects slow tests by default, so it needs its own job |
| `cpp-parity` | a stale `pinn_weights.h` against the committed model, any Python ↔ C++ divergence, and any allocator linked into the footprint binary |
| `reproduce` | the end-to-end pipeline still runs, one seed per wheel study (`--all --quick`) |

Latency and binary-size figures are host-dependent and labelled with the machine that produced them; both sides of every benchmark pair are archived under [`benchmarks/`](../benchmarks/).

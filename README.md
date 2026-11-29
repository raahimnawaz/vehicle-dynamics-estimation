# Vehicle Dynamics & Physics-Informed Parameter Estimation

[![CI](https://github.com/raahimnawaz/vehicle-dynamics-estimation/actions/workflows/ci.yml/badge.svg)](https://github.com/raahimnawaz/vehicle-dynamics-estimation/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

Recovers a tyre's friction curve from noisy braking data, compares six estimators when the real car does something their physics leaves out, and runs the Kalman filter in C++ at **7 ns per step with no memory allocation**.

> **Planned for** [parc-ferme](https://github.com/raahimnawaz/parc-ferme), post-session engineering debriefs for 2026 F1, as its tyre and brake models.

![Recovering the tyre curve from noisy braking data](results/pinn_recovery.png)

*Left: a neural network given no formula for the curve finds the tyre's peak grip at (slip 0.127, friction 0.889); the true peak is (0.127, 0.900). Red dots: the noisy data it learned from. Middle: the standard approach, fitting the four constants of a known formula.*

## Results

| | This repo | Compared with |
|---|---:|---|
| Tyre curve with no assumed formula, mean friction error | **0.013** | 0.007 when the formula is known; 0.061 with a wrong shape assumption |
| Tyre curve and cornering loss separated from one signal, mean error | **0.005** / **0.004** | 0.194 on the tyre curve if one constraint is too weak |
| Slow brakes, worst speed error | **3.1 %** with a brake-pressure input | 16.9 % Kalman filter; 1.6 % offline optimiser |
| Hard cornering, worst speed error | **1.9 %** with a lateral-load input | 20.0 % without it; 1.8 % Kalman filter |
| Kalman filter step, C++ | **7 ns** | 289 ns for the same math in plain Python (41×) |
| Python vs C++ agreement, Kalman filter speed estimate | **7.4 × 10⁻⁹** | CI fails if the two drift apart |

Speed errors are RMSE as a share of initial speed. The slow-brakes and cornering rows are not like for like: the networks get cleaner data ([Limits](#limits)).

## How it works

```mermaid
flowchart LR
  truth["Simulated braking<br>known tyre curve"] --> noise["Sensor noise"]
  noise --> est["Six estimators"]
  effect["One effect they don't model:<br>hill, headwind, slow brakes, cornering"] --> truth
  est --> score["Predicted speed<br>vs the truth"]
  est --> cpp["C++ port<br>Kalman filter + network"]
  cpp --> parity["Checked against Python in CI"]
```

A braking car slows by tyre friction and drag:

$$\frac{dv}{dt} = -\mu(s)\,g - K_{\text{drag}}\,v^2$$

Friction $\mu$ depends on **slip** $s$, how much slower the wheel turns than the road passes. It rises to a peak near $s \approx 0.13$ and then falls; past the peak the wheel heads for lock-up, so an ABS controller has to hold it just short of there. Nothing measures $\mu(s)$ directly.

A **physics-informed neural network** (PINN) stands in for the unknown curve. It is trained so that the equation above, with the network as $\mu$, reproduces the measured deceleration:

$$\mathcal{L}(\theta) = \underbrace{\frac{1}{N}\sum_i\Big(\dot v_i + \mu_\theta(s_i)\,g + K_{\text{drag}}\,v_i^2\Big)^2}_{\text{equation of motion}} \;+\; \lambda\,\underbrace{\mu_\theta(0)^2}_{\text{no slip, no force}}$$

The six estimators are a batch optimiser, an extended Kalman filter (EKF), a plain neural network, this PINN, and two versions with a second input: brake pressure (PINN-B) and lateral load (PINN-C).

## The hard parts

**The helpful assumption was the bug.** The network shipped for months with a penalty that kept the curve concave. That sounds safe, but the true curve flattens at high slip, and the penalty punished it for doing so. Every seed put the peak at the edge of the data. With no shape assumption at all, the mean error fell from 0.061 to **0.013** and the peak landed within 0.003 of the true slip on all three seeds. Most of the apparent cost of not assuming a formula had been the cost of assuming a wrong one.

**Splitting one signal into two causes.** While cornering, part of the tyre's grip is already spent, so the network sees only a product:

$$\mu_x(s,n) = \mu(s)\,\sqrt{1-n^2}$$

It has to recover both factors without being told the second one, and many wrong pairs fit the data equally well. One exact fact fixes the answer: with no cornering, nothing is lost. I removed the supports one at a time:

| Change (3 seeds each) | Mean friction error | Peak found |
|---|---:|---|
| **As shipped** | **0.005** | 0.128 (true 0.127) |
| Zero-cornering constraint weighted 2 instead of 50 | 0.194 | no |
| No near-straight braking in the data | 0.208 | no |
| Cornering tied exactly to slip | 0.124 | no |
| Cornering correlated with slip (0.70) | 0.004 | 0.125 |

With the weak constraint, the product still fits to 0.011 while both factors are wrong, so the training loss can't reveal it. In practice, a fleet that only brakes mid-corner can't calibrate its tyres; a few straight stops fix it. I had expected even coverage of the two inputs to matter most, and it didn't.

**A second sensor fixes one problem, not all of them.** Each effect is applied alone, and each cell is the worst of five strengths:

| Worst speed error | Hill | Headwind | Slow brakes | Cornering |
|---|---:|---:|---:|---:|
| Batch optimiser (offline) | 0.8 % | 1.0 % | 1.6 % | 0.5 % |
| EKF | 2.8 % | 2.9 % | 16.9 % | 1.8 % |
| Plain network | 4.8 % | 2.4 % | 21.3 % | 3.0 % |
| PINN | 6.4 % | 1.7 % | 17.9 % | 20.0 % |
| PINN-B, brake pressure | 6.9 % | 2.3 % | **3.1 %** | 19.4 % |
| PINN-C, lateral load | 6.2 % | 1.5 % | 18.2 % | **1.9 %** |

On hills and in corners the EKF beats the basic PINN, because its free friction value absorbs any constant error; the PINN's friction is fixed by slip and has nowhere to put it. Slow brakes change with time, which the EKF can't absorb. So for live tracking, use the EKF, and add a brake-pressure input if slow brakes are a risk.

**A speedup measured against a fair baseline.** The port first looked 3,414× faster. Most of that was NumPy overhead on 2×2 matrices, so I wrote the same filter in plain Python: the gain from C++ is **41×**. The C++ is header-only, with hand-written 2×2 math and weights compiled in. The deployable binary is 33 KB, and CI fails if it links an allocator.

Seven defects found by auditing my own results, including a drag constant 75× too large and a test that required the bug, are written up in [Corrections](docs/CORRECTIONS.md).

## Limits

- **The truth is simulated.** Errors are measured against a known curve. The one real braking clip has no ground truth.
- **The PINNs get cleaner data.** They see slip without noise, and PINN-B and PINN-C also get a noiseless second input; the batch optimiser, EKF and plain network see only noisy speed. Part of their advantage is information, not method.
- **Straight-line braking model.** No steering, yaw or weight transfer, and slip is given rather than estimated.
- **Ablation digits predate a smoothing fix** and weren't re-run. A four-seed check found no directional change ([C7](docs/CORRECTIONS.md#c7--two-inspection-fixes-that-moved-published-numbers)).

## Run it

```bash
git clone https://github.com/raahimnawaz/vehicle-dynamics-estimation && cd vehicle-dynamics-estimation
python -m venv venv && source venv/bin/activate      # venv\Scripts\activate on Windows
pip install -r requirements.txt
python reproduce.py --all        # re-runs the main experiments, seeded
pytest                           # 26 fast tests; add -m slow for the other 4
make -C cpp run-bench            # C++ latency
```

| | |
|---|---|
| [docs/RESULTS.md](docs/RESULTS.md) | Every experiment, table and figure, and the physical model |
| [docs/CORRECTIONS.md](docs/CORRECTIONS.md) | The seven defects: what each moved and how it was found |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Open work, with predictions made in advance |
| [cpp/README.md](cpp/README.md) | The C++ port |

## Roadmap

First, repeat the comparison with equal information: noisy slip, delayed brake pressure and noisy lateral load, until the PINN advantage disappears. Then one network with both extra inputs.

Apache 2.0: see [LICENSE](LICENSE).

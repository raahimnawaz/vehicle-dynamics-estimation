# Vehicle Dynamics & Physics-Informed Parameter Estimation

[![CI](https://github.com/raahimnawaz/vehicle-dynamics-estimation/actions/workflows/ci.yml/badge.svg)](https://github.com/raahimnawaz/vehicle-dynamics-estimation/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

Learns a tyre's friction and cornering limits from four noisy car sensors, with no formula for either, and predicts stops it has never seen to within **1.4 %**, in simulation. The C++ Kalman filter runs in **7 ns per step with no memory allocation**.

> **Planned for** [parc-ferme](https://github.com/raahimnawaz/parc-ferme), post-session engineering debriefs for 2026 F1, as its tyre and brake models.

![One network, two tyres, and the stopping-distance errors](results/wheel_pinn.png)

*Dashed: the true tyre. Coloured: what the network learned, five seeds each. Right: the worst stopping-distance error of six models calibrated on the same data. All in simulation.*

## Results

| | This repo | Compared with |
|---|---:|---|
| Stopping distance under ABS, worst error | **0.9 %** / **1.4 %** | Pacejka formula 1.5 % / 7.5 %; friction circle 12.2 % / 10.3 % |
| Pressure at which the wheels lock, worst error | **0.9 %** / **2.1 %** | Pacejka formula 1.0 % / 7.8 % |
| Tyre curve, mean friction error | **0.005** / **0.005** | Pacejka formula 0.004 / 0.012 |
| Grip in use, live, with a faded brake pad | **0.018** / **0.016** | wheel-torque filter 0.055 / 0.054; speed only 0.098 / 0.086 |
| Kalman filter step, C++ | **7 ns** | 289 ns for the same math in plain Python (41×) |
| Python vs C++ agreement, filter speed estimate | **7.4 × 10⁻⁹** | CI fails if the two drift apart |

Pairs are two simulated tyres: one that follows the textbook formula and one that doesn't. The C++ port covers the repo's basic two-state Kalman filter and a single-curve network, not the new one yet.

## How it works

```mermaid
flowchart LR
  pedal["Brake pressure"] --> wheel["Wheel slows"]
  wheel --> slip["Tyre slips"] --> force["Friction force"] --> car["Car slows"]
  turn["Cornering"] --> force
  car --> sensors["Four noisy sensors<br>speed, wheel speed,<br>pressure, lateral acceleration"]
  wheel --> sensors
  sensors --> net["One network learns<br>tyre curve, cornering loss,<br>brake gain"]
  net --> stop["Predict stops<br>and lock-up"]
  net --> live["Live grip filter"]
```

Pressure brakes the wheel, the slowed wheel slips against the road, and slip makes the force:

$$m\,\dot v = -F - k v^2, \qquad I\,\dot\omega = R F - K_b\,p, \qquad F = m g\;\mu(s)\;\ell(a_y)$$

**Slip** $s$ is how much slower the wheel turns than the road passes. Friction $\mu(s)$ peaks near $s \approx 0.13$ and then falls; past the peak the wheel heads for lock-up, which is what ABS prevents. $\ell(a_y)$ is the share of grip left while cornering. Nothing on the car measures $\mu$, $\ell$, slip or the brake gain $K_b$.

A **physics-informed neural network** (PINN) stands in for the two unknown curves. It is trained so that both equations of motion hold at once on the sensor data:

$$\mathcal{L} = \underbrace{w_c\,\overline{(\dot v + g\mu\ell + K v^2)^2}}_{\text{car}} + \underbrace{w_w\,\overline{\Big(\tfrac{I\dot\omega + K_b p}{mR} - g\mu\ell\Big)^2}}_{\text{wheel}} + \underbrace{2\mu(0)^2 + 50\,(\ell(0)-1)^2}_{\text{exact facts}}$$

For live use, the learned tyre goes inside an extended Kalman filter that also estimates an unknown deceleration (a hill, wind) and the brake gain, which is how it notices a fading pad.

## The hard parts

**Two unknowns, one signal.** Sensors only see the product $\mu\,\ell$, and many wrong pairs fit it equally well. One exact fact settles it: with no cornering, no grip is lost. It has to count in the training loss *and* appear in the data:

| Change (mean of 5 seeds) | Tyre-curve error | Peak slip (true 0.127) |
|---|---:|---:|
| **As shipped** | **0.005** | 0.129 |
| That fact weighted 2 instead of 50 | 0.231 | 0.342 |
| Never brakes in a straight line | 0.191 | 0.304 |
| No cornering input | 0.049 | 0.166 |

The bad fits still match the data, so the training loss doesn't reveal them. A fleet that only brakes mid-corner can't calibrate its tyres; a few straight stops fix it.

**My own headline was wrong, so I rebuilt the study.** An earlier version had a separate brake-aware network that stayed within 3.1 % on slow brakes where the other live methods reached 17–21 %. Merging it with the cornering network exposed why: the simulator scaled friction by brake pressure at a fixed slip, which a real tyre doesn't do, and the network's pressure input was exactly that scale factor. I added wheel dynamics, so that slow brakes delay slip, gave every model the same noisy sensors, and scored them only on unseen runs. All eight defects found so far are written up in [Corrections](docs/CORRECTIONS.md).

**A fair opponent.** The best case for a formula-free network is a tyre the formula doesn't fit, so I tested both kinds. On the textbook tyre the Pacejka formula matches the network, and its live filter is slightly better (0.014 against 0.015 on a hill). On the other tyre its stopping error reaches 7.5 %, and 3.2 % once I free its cornering limit, against 1.4 % for the network. Each live filter was tuned on separate runs, baselines included.

**The helpful assumption was the bug.** An early network carried a penalty that kept its curve concave. The true curve flattens at high slip, and the penalty punished it: every seed put the peak at the edge of the data. With no shape assumption the error fell from 0.061 to **0.013** (one-equation network, slip given).

**A speedup measured against a fair baseline.** The C++ port first looked 3,414× faster. Most of that was NumPy overhead on 2×2 matrices; against the same filter in plain Python it is **41×**. The C++ is header-only with weights compiled in: a 33 KB binary, and CI fails if it links an allocator.

## Limits

- **All simulated.** The tyres, car and sensors are models, and the cornering limit of the second tyre is my own choice. The one real braking clip has no ground truth.
- **Noise matters.** Tyre-curve error is 0.005 at the assumed sensor noise, 0.013 at twice and 0.035 at four times it.
- **The wheel equation doesn't improve the tyre curve.** The car equation is enough (0.004 without it). It adds the brake gain, so lock-up pressure and pad fade.
- **One lumped wheel:** no load transfer, steering or yaw. Mass, inertia and drag are known.

## Run it

```bash
git clone https://github.com/raahimnawaz/vehicle-dynamics-estimation && cd vehicle-dynamics-estimation
python -m venv venv && source venv/bin/activate      # venv\Scripts\activate on Windows
pip install -r requirements.txt
python reproduce.py --all        # every study, seeded (a few minutes; --quick for one seed)
pytest                           # 31 fast tests; add -m slow for the other 7
make -C cpp run-bench            # C++ latency
```

| | |
|---|---|
| [docs/RESULTS.md](docs/RESULTS.md) | Every experiment, table and figure, and the physical model |
| [docs/CORRECTIONS.md](docs/CORRECTIONS.md) | The eight defects: what each moved and how it was found |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Open work, with predictions made in advance |
| [cpp/README.md](cpp/README.md) | The C++ port |

## Roadmap

Real logs from an instrumented car come first. After that: fitting the states and the tyre together, so noise matters less, and porting the new network and filter to C++.

Apache 2.0: see [LICENSE](LICENSE).

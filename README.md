# Vehicle Dynamics & Physics-Informed Parameter Estimation

[![CI](https://github.com/raahimnawaz/vehicle-dynamics-estimation/actions/workflows/ci.yml/badge.svg)](https://github.com/raahimnawaz/vehicle-dynamics-estimation/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

Learns a tyre's friction and cornering limits from four noisy car sensors, with no formula for either, and predicts stops it has never seen to within **1.4 %**, in simulation. The C++ Kalman filter runs in **7 ns per step with no memory allocation**.

> **Planned for** [parc-ferme](https://github.com/raahimnawaz/parc-ferme), post-session engineering debriefs for 2026 F1, as its tyre and brake models.

![One network, two tyres, and the stopping-distance errors](results/wheel_pinn.png)

*Dashed: the true tyre. Coloured: what the network learned, five seeds each. Right: the worst stopping-distance error of six models calibrated on the same data.*

## What it is

How hard a car can brake depends on its tyres, and nothing on the car measures that directly. This project works it out from signals cars already have: speed, wheel speed, brake pressure and lateral acceleration.

It has three parts:

- **A braking simulator** with wheel dynamics, two tyres and noisy sensors.
- **A physics-informed neural network** (PINN) that learns the tyre's friction curve, the grip lost while cornering and the brake gain from those sensors.
- **Kalman filters** that track the grip in use live, with a header-only C++ port of the basic filter.

## Methods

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

**Physics.** Pressure brakes the wheel, the slowed wheel slips against the road, and slip makes the force:

$$m\,\dot v = -F - k v^2, \qquad I\,\dot\omega = R F - K_b\,p, \qquad F = m g\,\mu(s)\,\ell(a_y)$$

Slip $s$ is how much slower the wheel turns than the road passes. Friction $\mu(s)$ peaks near $s \approx 0.13$ and then falls; past the peak the wheel heads for lock-up, which is what ABS prevents. $\ell(a_y)$ is the share of grip left while cornering. Friction, cornering loss, slip and the brake gain $K_b$ are all unknown.

**Network.** Two small networks stand in for the two curves, and $K_b$ is learned with them. Training asks both equations of motion to hold at once on the sensor data:

$$\mathcal{L} = \underbrace{w_c\,\overline{(\dot v + g\mu\ell + K v^2)^2}}_{\text{car}} + \underbrace{w_w\,\overline{\Big(\tfrac{I\dot\omega + K_b p}{mR} - g\mu\ell\Big)^2}}_{\text{wheel}} + \underbrace{2\mu(0)^2 + 50\,(\ell(0)-1)^2}_{\text{exact facts}}$$

Each equation is weighted by its own noise, derivatives come from a Kalman smoother, and slip from the smoothed speeds. The sensors only see the product $\mu\,\ell$, so many wrong pairs would fit. One exact fact separates them: with no cornering, no grip is lost, $\ell(0)=1$.

**Live filter.** The learned tyre goes inside an extended Kalman filter that also estimates an unknown deceleration (a hill, wind) and the brake gain, which is how it notices a fading pad.

**Testing.** Every model is calibrated on the same 24 noisy braking runs and judged on runs it never saw, over five seeds. One simulated tyre follows the textbook Pacejka formula; the other is Burckhardt's wet-asphalt curve with a squarer cornering limit, which the formula doesn't fit. Each live filter is tuned on separate runs.

**C++ port.** The two-state Kalman filter and a single-curve network, in header-only C++17 with weights compiled in and hand-written 2×2 math. CI checks that it matches Python and links no allocator.

## Results

**Predicting a stop** (worst error under ABS, over four cornering levels and five seeds)

| Model | Textbook tyre | Other tyre |
|---|---:|---:|
| **PINN** | **0.9 %** | **1.4 %** |
| Pacejka formula, free cornering limit | 1.2 % | 3.2 % |
| Pacejka formula | 1.5 % | 7.5 % |
| Friction circle | 12.2 % | 10.3 % |
| One friction value | 12.7 % | 17.6 % |
| PINN without cornering | 15.8 % | 19.0 % |

The PINN also predicts the pressure at which the wheels lock to 0.9 % and 2.1 %, recovers the tyre curve to a mean friction error of 0.005 on both tyres, and the brake gain to 0.8 %.

**Tracking grip live** (RMSE of the friction in use, textbook / other tyre)

| Condition | Speed only | Wheel torque | Pacejka formula | PINN |
|---|---:|---:|---:|---:|
| Nothing unusual | 0.111 / 0.097 | 0.036 / 0.031 | **0.015** / 0.020 | 0.018 / **0.016** |
| Hill | 0.127 / 0.117 | 0.059 / 0.057 | **0.014** / 0.021 | 0.015 / **0.014** |
| Slow brakes + cornering | 0.055 / 0.054 | 0.019 / 0.019 | **0.015** / 0.028 | **0.015** / **0.017** |
| Faded brake pads, −20 % | 0.098 / 0.086 | 0.055 / 0.054 | **0.014** / 0.020 | 0.018 / **0.016** |

**What the network needs** (tyre-curve error, textbook tyre, mean of five seeds)

| Case | Error | Peak slip (true 0.127) |
|---|---:|---:|
| **As shipped** | **0.005** | 0.129 |
| 6 calibration runs instead of 24 | 0.007 | 0.132 |
| Sensor noise ×2 / ×4 | 0.013 / 0.035 | 0.128 / 0.134 |
| No cornering input | 0.049 | 0.166 |
| Never brakes in a straight line | 0.191 | 0.304 |
| $\ell(0)=1$ weighted 2 instead of 50 | 0.231 | 0.342 |

The last two still fit the data while getting both factors wrong, so a fleet that only brakes mid-corner can't calibrate its tyres. A few straight stops fix it.

**C++**

| | |
|---|---:|
| Kalman filter step | **7 ns**, against 289 ns for the same math in plain Python (41×) |
| Deployable binary | 33 KB, no memory allocation |
| Largest difference from Python, speed estimate | 7.4 × 10⁻⁹ m/s |

**Scope.** Everything above is simulated, with one lumped wheel and no load transfer or steering; mass, inertia and drag are known. The wheel equation adds the brake gain but doesn't improve the tyre curve (0.004 without it). The second tyre's cornering limit was chosen to fall outside the formula.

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
| [docs/ROADMAP.md](docs/ROADMAP.md) | Open work |
| [cpp/README.md](cpp/README.md) | The C++ port |

Next: real logs from an instrumented car, then a C++ port of the new network and filter.

Apache 2.0: see [LICENSE](LICENSE).

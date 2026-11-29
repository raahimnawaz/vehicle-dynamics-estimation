# Vehicle Dynamics & Physics-Informed Parameter Estimation

[![CI](https://github.com/raahimnawaz/vehicle-dynamics-estimation/actions/workflows/ci.yml/badge.svg)](https://github.com/raahimnawaz/vehicle-dynamics-estimation/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

Learns a tyre's friction from four noisy car sensors, compares batch fits, Kalman filters, plain networks and a physics-informed network on the same data, and uses the learned tyre to run ABS. The network predicts stops it has never seen to within **1.4 %**, and the ABS that uses it stays within **5.1 %** of the shortest possible stop, even when the road turns wet. All in simulation.

> **Planned for** [parc-ferme](https://github.com/raahimnawaz/parc-ferme), post-session engineering debriefs for 2026 F1, as its tyre and brake models.

![One stop with a wet patch: the supervisor changes controller](results/abs_loop.png)

*One ABS stop over a wet patch. The supervisor leaves the learned tyre model when it stops matching the sensors, rescales it to the new grip, and returns to it on dry road.*

## What it is

How hard a car can brake depends on its tyres, and nothing on the car measures that directly. This project works it out from speed, wheel speed, brake pressure and lateral acceleration, then brakes with it.

- **A braking simulator** with wheel dynamics, two tyres and noisy sensors.
- **A range of estimators** that recover the tyre, and the grip in use, from the same data.
- **Four ABS controllers and a supervisor** that picks the right one for the moment.
- **A C++ port** of the basic Kalman filter: 7 ns per step, no memory allocation.

## Methods

**Physics.** Pressure brakes the wheel, the slowed wheel slips against the road, and slip makes the force:

$$m\thinspace \dot v = -F - k v^2, \qquad I\thinspace \dot\omega = R F - K_b\thinspace p, \qquad F = m g\thinspace \mu(s)\thinspace \ell(a_y)$$

Slip $s$ is how much slower the wheel turns than the road passes. Friction $\mu(s)$ peaks near $s \approx 0.13$ and then falls, so past the peak the wheel heads for lock-up. $\ell(a_y)$ is the share of grip left while cornering. Friction, cornering loss, slip and the brake gain $K_b$ are all unknown.

**Estimators**

| Method | How it works | Recovers |
|---|---|---|
| Batch optimiser | Least squares on logged runs: one friction value, a friction circle, or the Pacejka tyre formula | Tyre; live grip from a 0.25 s window |
| Extended Kalman filter (EKF) | Tracks friction as a drifting state, from speed alone or with the wheel's torque balance | Live grip |
| Plain network (MLP) | Regression with no equations of motion | Tyre; live grip from 0.25 s of sensors |
| Physics-informed network (PINN) | Networks for $\mu$ and $\ell$, trained so both equations of motion hold; no tyre formula | Tyre and brake gain |
| EKF + tyre | The fitted formula or the PINN inside the filter, which also estimates hills, wind and fading pads | Live grip, slip, brake gain |

The PINN makes both equations of motion hold at once, averaged over the data, plus two exact facts (no slip, no force; no cornering, no grip lost):

$$r_{\text{car}} = \dot v + g\mu\ell + K v^2, \qquad r_{\text{wheel}} = \frac{I\dot\omega + K_b p}{mR} - g\mu\ell$$

$$\mathcal{L} = w_c\langle r_{\text{car}}^2\rangle + w_w\langle r_{\text{wheel}}^2\rangle + 2\mu(0)^2 + 50(\ell(0)-1)^2$$

The sensors only see the product $\mu\thinspace \ell$; $\ell(0)=1$ separates the two.

**Controllers.** All see noisy sensors at 200 Hz, with a 5 ms delay and a 20 ms valve lag. The supervisor chooses:

| Controller | Used when |
|---|---|
| Driver | The pedal asks for less than the tyre can give |
| PINN control: pressure from the learned limit, plus feedback on filtered slip | At the limit, and the learned tyre explains the sensors |
| Slip PI: feedback on raw slip, no model | The filter's errors show the road has changed |
| PINN control, rescaled | The learned tyre fits again after rescaling its grip |
| Release | The wheel is running away |
| Low speed: a pressure limit with a margin | Below 3 m/s, where slip is too noisy |

The baselines are no ABS at all and a rule-based ABS that dumps and builds pressure on slip thresholds.

**Testing.** Every estimator gets the same 24 noisy calibration runs and is judged on runs it never saw, over five seeds. One tyre follows the Pacejka formula; the other is Burckhardt's wet-asphalt curve with a squarer cornering limit, which the formula doesn't fit. The filters and the controllers' gains are tuned on separate runs.

## Results

**Predicting a stop**, worst error under ABS over four cornering levels:

| Method | Textbook tyre | Other tyre |
|---|---:|---:|
| PINN | **0.9 %** | **1.4 %** |
| Batch fit: Pacejka, free cornering limit | 1.2 % | 3.2 % |
| Batch fit: Pacejka | 1.5 % | 7.5 % |
| MLP (no physics) | 5.0 % | 10.0 % |
| Batch fit: friction circle | 12.2 % | 10.3 % |
| Batch fit: one friction value | 12.7 % | 17.6 % |
| PINN without cornering | 15.8 % | 19.0 % |

**Tracking grip live**, RMSE of the friction in use (textbook / other tyre):

| Condition | Batch fit | EKF, speed only | EKF, wheel torque | MLP | EKF + Pacejka | EKF + PINN |
|---|---:|---:|---:|---:|---:|---:|
| Nothing unusual | 0.122 / 0.105 | 0.111 / 0.097 | 0.036 / 0.031 | 0.028 / 0.027 | **0.015** / 0.020 | 0.017 / **0.016** |
| Hill | 0.134 / 0.121 | 0.127 / 0.117 | 0.060 / 0.058 | 0.029 / 0.029 | **0.014** / 0.021 | 0.015 / **0.014** |
| Slow brakes + cornering | 0.053 / 0.050 | 0.055 / 0.054 | 0.019 / 0.019 | **0.013** / **0.012** | 0.015 / 0.029 | 0.015 / 0.017 |
| Faded pads | 0.106 / 0.092 | 0.098 / 0.087 | 0.055 / 0.054 | 0.126 / 0.103 | **0.014** / 0.020 | 0.017 / **0.016** |

The MLP beats the filters that have no tyre model until something changes that it wasn't trained on: with faded pads its error grows about fourfold. The EKF with a learned tyre estimates the pads and holds.

**Closing the loop**, extra distance over the shortest possible stop from 30 m/s (textbook tyre):

| Stop | No ABS | Rules | Slip PI | PINN control | Supervisor |
|---|---:|---:|---:|---:|---:|
| Gentle stop | **0.4 %** | 0.5 % | 0.5 % | **0.4 %** | **0.4 %** |
| Panic stop | 96.5 % | 8.7 % | 3.6 % | **1.3 %** | 1.4 % |
| Panic stop in a corner | 99.5 % | 10.1 % | 3.1 % | **1.1 %** | 1.2 % |
| Corner starts mid-stop | 113.1 % | 11.3 % | 4.5 % | **1.4 %** | 1.5 % |
| Faded pads, −20 % | 89.6 % | 7.5 % | 3.5 % | **1.4 %** | 1.5 % |
| Dry to wet at 1.2 s | doesn't stop | 15.1 % | 9.5 % | 7.0 % | **4.4 %** |
| Wet patch, 1.2 to 2.2 s | 95.4 % | 25.7 % | 5.1 % | 7.6 % | **3.1 %** |
| Wet patch, corner, faded pads | 90.7 % | 26.4 % | 4.5 % | 5.5 % | **3.2 %** |

The supervisor is best whenever the road changes, and within 0.1 points of PINN control when it doesn't (0.3 on the other tyre, where it is also best on every changing road).

![One network, two tyres, and the stopping-distance errors](results/wheel_pinn.png)

*What the PINN learned (dashed: truth, five seeds each) and the worst stopping-distance error of each method.*

**What the PINN needs** (tyre-curve error, mean of five seeds): 0.005 as shipped, 0.013 and 0.035 at two and four times the sensor noise, 0.191 if the car never brakes in a straight line, and 0.231 if $\ell(0)=1$ is weighted 2 instead of 50.

**C++:** 7 ns per Kalman filter step against 289 ns for the same math in plain Python (41×), in a 33 KB binary with no allocator, matching Python to 7.4 × 10⁻⁹.

**Scope.** One lumped wheel, no load transfer or steering; mass, inertia and drag are known. The wheel equation gives the brake gain but doesn't improve the tyre curve (0.004 without it). The second tyre's cornering limit was chosen to fall outside the formula. The supervisor's logic was designed while looking at these stops; the reported runs use new sensor noise. The C++ port doesn't include the PINN or the controllers.

## Run it

```bash
git clone https://github.com/raahimnawaz/vehicle-dynamics-estimation && cd vehicle-dynamics-estimation
python -m venv venv && source venv/bin/activate      # venv\Scripts\activate on Windows
pip install -r requirements.txt
python reproduce.py --all        # every study, seeded (a few minutes; --quick for one seed)
pytest                           # 41 fast tests; add -m slow for the other 7
make -C cpp run-bench            # C++ latency
```

| | |
|---|---|
| [docs/RESULTS.md](docs/RESULTS.md) | Every experiment, table and figure, and the physical model |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Open work |
| [cpp/README.md](cpp/README.md) | The C++ port |

Next: real logs from an instrumented car, then a C++ port of the new network and filter.

Apache 2.0: see [LICENSE](LICENSE).

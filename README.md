# Vehicle Dynamics & Physics-Informed Parameter Estimation

[![CI](https://github.com/raahimnawaz/vehicle-dynamics-estimation/actions/workflows/ci.yml/badge.svg)](https://github.com/raahimnawaz/vehicle-dynamics-estimation/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

Learns a tyre's friction from four noisy car sensors, compares batch fits, Kalman filters, plain networks and a physics-informed network on the same data, and uses the learned tyre to run ABS. The network predicts stops it has never seen to within **1.8 %**, and the ABS built on it stays within **3.4 %** of the shortest possible stop from 30 m/s, on dry, wet and changing roads. All in simulation.

> **Planned for** [parc-ferme](https://github.com/raahimnawaz/parc-ferme), post-session engineering debriefs for 2026 F1, as its tyre and brake models.

![One stop with a wet patch: the supervisor changes controller](results/abs_loop.png)

*One ABS stop over a wet patch. Within a few hundredths of a second the filter finds the new grip and the learned tyre is rescaled to it; on dry road it goes back.*

## What it is

How hard a car can brake depends on its tyres, and nothing on the car measures that directly. This project works it out from speed, wheel speed, brake pressure and lateral acceleration, then brakes with it.

- **A braking simulator** with wheel dynamics, two tyres and noisy sensors.
- **A range of estimators** that recover the tyre, and the grip in use, from the same data.
- **ABS controllers and a supervisor** that picks the right one for the moment.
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

The PINN makes both equations of motion hold at once, averaged over the data:

$$r_{\text{car}} = \dot v + g\mu\ell + K v^2, \qquad r_{\text{wheel}} = \frac{I\dot\omega + K_b p}{mR} - g\mu\ell$$

$$\mathcal{L} = w_c\langle r_{\text{car}}^2\rangle + w_w\langle r_{\text{wheel}}^2\rangle$$

Two exact facts are built into the network: no slip gives no force, $\mu(0)=0$, and no cornering costs no grip, $\ell(0)=1$. The sensors only see the product $\mu\thinspace \ell$, so the second is what separates the two.

**Controllers.** All see noisy sensors at 200 Hz, with a 5 ms delay and a 20 ms valve lag. *PINN control* sets the pressure from the learned limit and trims it on filtered slip; its filter also estimates how much grip this road has. The supervisor chooses:

| Mode | Used when |
|---|---|
| Driver | The pedal asks for less than the tyre can give, or the car is nearly stopped |
| PINN control | At the limit, on a road like the one the tyre was learned on |
| PINN control, rescaled | At the limit, with the grip the filter has found on this road |
| Slip PI: feedback on raw slip, no model | At the limit, while the filter works out a new grip |

The baselines are no ABS at all, a rule-based ABS that dumps and builds pressure on slip thresholds, and Slip PI on its own.

**Testing.** Every estimator gets the same 24 noisy calibration runs and is judged on runs it never saw, over five seeds. One tyre follows the Pacejka formula; the other is Burckhardt's wet-asphalt curve with a squarer cornering limit, which the formula doesn't fit. Every filter and controller is tuned by a search in the repo, on other runs and another calibration.

## Results

**Predicting a stop**, worst error over four cornering levels and five seeds:

<!-- table:stops -->
| Method | Textbook tyre | Other tyre |
|---|---:|---:|
| PINN | **1.0 %** | **1.8 %** |
| Batch fit: Pacejka, free cornering limit | 1.2 % | 4.4 % |
| Batch fit: Pacejka | 1.4 % | 7.7 % |
| MLP (no physics) | 4.6 % | 10.7 % |
| Batch fit: friction circle | 12.9 % | 10.4 % |
| Batch fit: one friction value | 12.2 % | 17.6 % |
| PINN without cornering | 14.9 % | 19.0 % |
<!-- /table -->

**Tracking grip live**, RMSE of the friction in use (textbook / other tyre):

<!-- table:live -->
| Method | Nothing unusual | Hill | Cornering | Faded pads |
|---|---:|---:|---:|---:|
| Batch fit | 0.125 / 0.108 | 0.137 / 0.123 | 0.098 / 0.088 | 0.109 / 0.095 |
| EKF, speed only | 0.121 / 0.104 | 0.133 / 0.120 | 0.094 / 0.084 | 0.105 / 0.090 |
| EKF, wheel torque | 0.028 / 0.024 | 0.063 / 0.062 | 0.023 / 0.021 | 0.055 / 0.052 |
| MLP | 0.033 / 0.027 | 0.033 / 0.028 | 0.026 / 0.024 | 0.121 / 0.104 |
| EKF + Pacejka | **0.008** / 0.017 | **0.008** / 0.019 | 0.012 / 0.034 | **0.008** / 0.019 |
| EKF + Pacejka, free limit | 0.010 / **0.010** | 0.009 / **0.009** | **0.010** / **0.013** | 0.009 / **0.007** |
| EKF + PINN | 0.014 / 0.016 | 0.012 / 0.014 | 0.012 / 0.017 | 0.012 / 0.012 |
<!-- /table -->

The Pacejka formula with a free cornering limit is the best live filter (0.007–0.013 over every condition). The PINN, with no formula, follows at 0.011–0.018. The MLP keeps up with the filter that has the wheel equation but no tyre (better in 6 of 14 rows) until something changes that it wasn't trained on: with faded pads its error grows almost fourfold, while a filter with a tyre model estimates the pads and holds.

**Closing the loop**, extra distance over the shortest possible stop from the moment the pedal is pressed (textbook tyre, mean of ten runs):

<!-- table:control -->
| Stop | No ABS | Rules | Slip PI | PINN control | Supervisor |
|---|---:|---:|---:|---:|---:|
| Gentle stop | **0.5 %** | 0.7 % | 0.6 % | **0.5 %** | **0.5 %** |
| Panic stop | 104.1 % | 6.0 % | 3.1 % | **0.9 %** | **0.9 %** |
| Panic stop in a corner | 105.9 % | 7.5 % | 3.2 % | **0.7 %** | **0.7 %** |
| Corner starts mid-stop | 120.6 % | 7.5 % | 4.5 % | **0.8 %** | **0.8 %** |
| Faded pads, −20 % | 96.6 % | 5.8 % | 2.9 % | **0.9 %** | **0.9 %** |
| Panic stop from 6 m/s | 94.1 % | 41.9 % | 18.6 % | **9.5 %** | **9.5 %** |
| Cruise 8 s, then panic | 104.9 % | 7.0 % | 3.8 % | **1.1 %** | **1.1 %** |
| Pedal lifted and pressed again | 80.9 % | 6.6 % | 3.2 % | **0.9 %** | **0.9 %** |
| Dry to wet at 1.2 s | 191.8 % | 12.5 % | 10.0 % | **2.8 %** | 3.0 % |
| Wet patch, 1.2 to 2.2 s | 101.9 % | 7.9 % | 4.7 % | **2.0 %** | 2.1 % |
| Wet patch, corner, faded pads | 94.2 % | 8.3 % | 3.8 % | **1.8 %** | 2.0 % |
| Onto ice at 0.6 s, from 14 m/s | 39.9 % | 44.0 % | 32.1 % | **25.6 %** | **25.6 %** |
| 240 random stops | 84.8 % | 17.6 % | 10.7 % | **7.0 %** | **7.0 %** |
<!-- /table -->

The last row is 240 stops drawn at random, which played no part in design or tuning: 5 to 36 m/s, one to three roads from dry to ice, worn pads, corners and light pedals. On the stops from 30 m/s the supervisor is within 0.2 points of PINN control, which it uses nearly all the time at the limit: the filter finds a new grip within a few hundredths of a second, and slip PI covers the gap.

![One network, two tyres, and the stopping-distance errors](results/wheel_pinn.png)

*What the PINN learned (dashed: truth, five seeds each) and the worst stopping-distance error of each method.*

**What the PINN needs** (tyre-curve error, mean of five seeds): 0.006 as shipped, 0.015 and 0.037 at two and four times the sensor noise, 0.325 if the car never brakes in a straight line, and 0.239 if $\ell(0)=1$ isn't imposed.

**C++:** 7 ns per Kalman filter step against 289 ns for the same math in plain Python (41×), in a 33 KB binary with no allocator, matching Python to 7.4 × 10⁻⁹.

**Scope.** One lumped wheel, no load transfer or steering; mass, inertia, drag and rolling radius are known. The wheel equation gives the brake gain but doesn't improve the tyre curve (0.003 without it). The second tyre's cornering limit was chosen to fall outside the formula. Below about 5 m/s the wheel responds faster than the valve, so the loop can't hold peak grip: single stops from 6 m/s take up to 15.5 % extra, and onto ice, where the peak lies at far more slip, 32.1 %. The C++ port covers the two-state filter and a single-curve network, not this PINN or the controllers.

## Run it

```bash
git clone https://github.com/raahimnawaz/vehicle-dynamics-estimation && cd vehicle-dynamics-estimation
python -m venv venv && source venv/bin/activate      # venv\Scripts\activate on Windows
pip install -r requirements.txt
python reproduce.py --all        # every study, seeded (about 10 minutes; --quick for one seed)
pytest                           # 82 fast tests; add -m slow for the other 6
make -C cpp run-bench            # C++ latency
```

| | |
|---|---|
| [docs/RESULTS.md](docs/RESULTS.md) | Every experiment, table and figure, and the physical model |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Open work |
| [cpp/README.md](cpp/README.md) | The C++ port |

Next: real logs from an instrumented car, then a C++ port of the new network and filter.

Apache 2.0: see [LICENSE](LICENSE).

# Roadmap

What is done and what is open (section numbers refer to [RESULTS.md](RESULTS.md)): what each open item involves, the predictions made in advance, and the approach that was tried and rejected.

- [x] First-principles forward model + RK4 solver
- [x] Batch / EKF / NN estimators on synthetic data
- [x] Real-telemetry CSV loader + reproducible pipeline
- [x] Adversarial EKF stress tests: mid-run μ change, dropouts, biased sensor
- [x] Pacejka magic-formula ground truth
- [x] PINN (`MuNet`) — recovers the curve function-free to mean 0.013
- [x] Grey-box PINN (`PacejkaNet`) — recovers $(B,C,D,E)$ to 0.007 mean
- [x] C++ edge port: header-only, 0 deps, 0 allocations, parity to $10^{-9}$
- [x] Single-source drag constant + parity assertion against the C++ port
- [x] Equal-information comparison: every model calibrated on the same noisy logs and tested on held-out runs (§4)
- [x] ~~Augment the EKF state to $[v, \mu, k]$~~ — **tried, and it does not do what it looks like it should.** Prototyped as a 3-state filter: $k$ is effectively unobservable from this data. Starting from the true value it drifts to $1.06\times10^{-3}$ (4× high) with $\sigma_k = 8.1\times10^{-3}$ — the uncertainty is 8× the estimate. Starting from a prior 75× too high it does **not** self-correct, ending at $1.4\times10^{-2}$ with 17.7 % replay RMSE. The reason is in the physics: at road speeds drag is ~2 % of the deceleration, so the velocity innovation carries almost no information about $k$. Mean error over the mismatch sweep moves 3.7 % → 3.6 %, i.e. nothing. Worst-case does improve (16.9 % → 12.7 %, concentrated in the brake-ramp column), but that is the extra parameter acting as a *slack variable* absorbing structural error — the same mechanism that flatters the batch fit — not drag being identified. Not worth shipping a filter that reports a drag coefficient nobody should trust.
- [x] **One network for braking and cornering** (§3c), with pressure in the wheel equation. Coverage, not optimisation, is the hard part: without straight-line braking the curve is wrong by 0.08–0.52 in every seed
- [x] Wheel rotational dynamics, and a filter that estimates slip, an unknown deceleration and the brake gain (§4b)
- [x] Closed ABS loop with a supervisor that picks the controller (§4c)
- [ ] Run the loop on an ESP32: processor-in-the-loop first, then a second board simulating the car over CAN
- [ ] **Gains that change during the stop.** Pressure moves slip at a rate proportional to $1/v$ ($\dot s \approx \frac{R K_b}{I v}\,p$), so Slip PI's fixed gains make a loop three times stronger at 10 m/s than at 30. Three steps, each worth doing only if the last leaves a gap (PINN control's proportional term is already scaled by speed):
  1. Scale both Slip PI gains by $v/v_0$, with a floor, and retune with the same grid search. The target is the gap to PINN control on a known road (3.1 % against 0.9 % on the panic stop).
  2. A lookup table over speed and estimated grip. Needs randomised tuning stops and separate test stops, because 16 numbers would memorise four stops, and a filtered grip estimate, because gains and estimate feed each other.
  3. A small network for the gains, trained by gradient descent through a differentiable simulator on a smooth cost (squared slip error), and judged on stopping distance.
- [ ] **Real logs.** Wheel speed, brake pressure, lateral acceleration and speed from an instrumented car. The calibration needs only those four channels and some straight-line braking
- [ ] **Less noise-sensitive slip.** Fit the states and the tyre together instead of smoothing first; the error at 4× noise is 0.037
- [ ] Port `WheelPINN` and its filter to C++ (the port covers `MuNet` and the two-state EKF)
- [ ] **Lateral dynamics: bicycle model + $F_y(\alpha)$ identification.** ~3 weeks, and the C++ port is what pays for it. The physics is nearly free — `mu_pacejka` transfers to $F_y(\alpha)$ verbatim with $\alpha$ substituted for $s$, and `PacejkaNet` becomes $(B_y, C_y, D_y, E_y)$. The estimation is not. State goes from $[v, \mu]$ to $[v_x, v_y, r, \mu]$; measurements from velocity alone to IMU ($a_x$, $a_y$, yaw rate); and $S = P_{00} + R$ stops collapsing to a scalar, so the filter needs a real inverse and the hand-rolled 2×2 in [`cpp/include/vd/matrix.hpp`](../cpp/include/vd/matrix.hpp), the zero-allocation claim and the 7 ns figure all have to be re-established. Needs a lateral excitation library too (step steer, slalom, skidpad ramp): straight-line braking excites longitudinal slip and nothing else. **Expect a negative result on peak lateral μ.** Cornering stiffness is observable in the linear region, but normal driving rarely exceeds ~0.3 g laterally, so $D_y$ is pure extrapolation — identifying it needs limit-handling data, which makes it a data-collection problem rather than an estimator one. Worth writing up as such either way, in the shape of the augmented-EKF entry above
- [ ] **Full combined-slip Pacejka.** ~6–10 weeks. The $G_{x\alpha}$ / $G_{y\kappa}$ weighting functions of Pacejka (2002) §4.3.2 in place of §3c's lumped cornering factor, plus per-axle normal load transfer — which stops being ignorable the moment longitudinal and lateral demand are both live, since braking shifts load forward and changes each axle's capacity. It is a thesis chapter rather than a weekend
- [ ] Jetson aarch64 benchmarks; NEON / SVE intrinsics; fp16/int8 quantisation
- [ ] Joseph-form covariance update; drop `-ffast-math` for the shipping path

# Roadmap

The full scoping behind the [README](../README.md#roadmap)'s summary (section numbers refer to [RESULTS.md](RESULTS.md)): what each open item involves, the predictions made in advance, and the approach that was tried and rejected.

- [x] First-principles forward model + RK4 solver
- [x] Batch / EKF / NN estimators on synthetic data
- [x] Real-telemetry CSV loader + reproducible pipeline
- [x] Adversarial EKF stress tests: mid-run μ change, dropouts, biased sensor
- [x] Pacejka magic-formula ground truth
- [x] PINN (`MuNet`) — recovers the curve function-free to mean 0.013
- [x] Grey-box PINN (`PacejkaNet`) — recovers $(B,C,D,E)$ to 0.007 mean
- [x] Model-mismatch study with PINN-B and PINN-C, replaced (C8; `archive-v1` tag)
- [x] C++ edge port: header-only, 0 deps, 0 allocations, parity to $10^{-9}$
- [x] Single-source drag constant + parity assertion against the C++ port
- [x] Equal-information comparison: every model calibrated on the same noisy logs and tested on held-out runs (§4). It replaced the mismatch study, which had deeper faults ([C8](CORRECTIONS.md#c8--the-mismatch-study-answered-the-wrong-question))
- [x] ~~Augment the EKF state to $[v, \mu, k]$~~ — **tried, and it does not do what it looks like it should.** Prototyped as a 3-state filter: $k$ is effectively unobservable from this data. Starting from the true value it drifts to $1.06\times10^{-3}$ (4× high) with $\sigma_k = 8.1\times10^{-3}$ — the uncertainty is 8× the estimate. Starting from the old 75×-wrong prior it does **not** self-correct, ending at $1.4\times10^{-2}$ with 17.7 % replay RMSE. The reason is in the physics: at road speeds drag is ~2 % of the deceleration, so the velocity innovation carries almost no information about $k$. Mean error over the mismatch sweep moves 3.7 % → 3.6 %, i.e. nothing. Worst-case does improve (16.9 % → 12.7 %, concentrated in the brake-ramp column), but that is the extra parameter acting as a *slack variable* absorbing structural error — the same mechanism that flatters the batch fit — not drag being identified. Not worth shipping a filter that reports a drag coefficient nobody should trust.
- [x] **One network for braking and cornering** (§3c), with pressure in the wheel equation. The plan here was a three-factor product $\mu(s)\cdot\mathrm{ramp}(p)\cdot\mathrm{ellipse}(n)$. A prototype worked, as predicted, with both anchors weighted to bind; it was dropped because the pressure factor is not physical (C8). The prediction that coverage, not optimisation, is the hard part held: without straight-line braking four seeds of five fail
- [x] Wheel rotational dynamics, and a filter that estimates slip, an unknown deceleration and the brake gain (§4b)
- [ ] **Real logs.** Wheel speed, brake pressure, lateral acceleration and speed from an instrumented car. The calibration needs only those four channels and some straight-line braking
- [ ] **Less noise-sensitive slip.** Fit the states and the tyre together instead of smoothing first; the error at 4× noise is 0.035
- [ ] Port `WheelPINN` and its filter to C++ (the port covers `MuNet` and the two-state EKF)
- [ ] **Lateral dynamics: bicycle model + $F_y(\alpha)$ identification.** ~3 weeks, and the C++ port is what pays for it. The physics is nearly free — `mu_pacejka` transfers to $F_y(\alpha)$ verbatim with $\alpha$ substituted for $s$, and `PacejkaNet` becomes $(B_y, C_y, D_y, E_y)$. The estimation is not. State goes from $[v, \mu]$ to $[v_x, v_y, r, \mu]$; measurements from velocity alone to IMU ($a_x$, $a_y$, yaw rate); and $S = P_{00} + R$ stops collapsing to a scalar, so the filter needs a real inverse and the hand-rolled 2×2 in [`cpp/include/vd/matrix.hpp`](../cpp/include/vd/matrix.hpp), the zero-allocation claim and the 7 ns figure all have to be re-established. Needs a lateral excitation library too (step steer, slalom, skidpad ramp): straight-line braking excites longitudinal slip and nothing else. **Expect a negative result on peak lateral μ.** Cornering stiffness is observable in the linear region, but normal driving rarely exceeds ~0.3 g laterally, so $D_y$ is pure extrapolation — identifying it needs limit-handling data, which makes it a data-collection problem rather than an estimator one. Worth writing up as such either way, in the shape of the augmented-EKF entry above
- [ ] **Full combined-slip Pacejka.** ~6–10 weeks. The $G_{x\alpha}$ / $G_{y\kappa}$ weighting functions of Pacejka (2002) §4.3.2 in place of §3c's lumped cornering factor, plus per-axle normal load transfer — which stops being ignorable the moment longitudinal and lateral demand are both live, since braking shifts load forward and changes each axle's capacity. It is a thesis chapter rather than a weekend
- [ ] Jetson aarch64 benchmarks; NEON / SVE intrinsics; fp16/int8 quantisation
- [ ] Joseph-form covariance update; drop `-ffast-math` for the shipping path

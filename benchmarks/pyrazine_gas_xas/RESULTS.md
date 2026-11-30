# Gas-phase pyrazine transient N-edge XAS

This benchmark tests whether an observable-guided tensor-network cut preserves a two-band transient absorption signal at lower cost than an ordinary state SVD. It uses the same Hamiltonian, primitive basis, numerical precision and optical forward model for both cuts. The experimental comparison uses the gas-phase lineouts at 395.3 and 396.4 eV. The calculations use real64 and complex128 on x86-64 HPC2 compute nodes. [Experimental traces](data/chang_gas_nitrogen_lineouts.tsv) · [Benchmark definition and primary sources](REFERENCE.md)

**Execution status.** The corrected full-molecule production and its convergence runs are in flight on HPC2. This report contains completed controls. The experimental shape score and the BT error–cost comparison await the production data. [Job ledger and continuation steps](results/slurm-jobs.json)

## Hamiltonian verification

The compiler resolves 708 parameter definitions and nine function labels in each input. It reads all 24 electronic states. The absorption calculation retains the ground state, four coupled valence states and two coupled core doublets on the same 24 nuclear coordinates. The following values are for 324.15 K. The first two columns describe the intrinsic ground-to-core transition before decay, instrumental broadening or photon-axis registration.

| Input | Ground-to-X2 mean (eV) | Standard deviation (eV) | S3→S4 population coefficient (fs⁻²) | Ground-to-S3 UV mean (eV) |
|---|---:|---:|---:|---:|
| Literal Freibert | 402.484320 | 0.204016 | 0.010535 | 4.764240 |
| Sala assignments, literal core | 402.484320 | 0.204016 | 0.022607 | 4.767771 |
| Designated primary | 402.384572 | 0.147295 | 0.022607 | 4.767771 |
| Primary with Sala quadratic convention | 402.384572 | 0.147295 | 0.022607 | 4.745543 |

Sala’s Table 5 gives the coefficient of γQ². The archived operators use γQ²/2 for the imported low-valence terms. The last row applies the published coefficient convention at the fixed benchmark frequencies. The original input files are preserved. [Sala, Eqs. 5–8 and Table 5](https://www.researchgate.net/publication/263394575_The_role_of_the_low-lying_dark_np_states_in_the_photophysics_of_pyrazine_a_quantum_dynamics_study) · [Exact moment tables and grid refinements](results/controls.json)

An independent three-mode construction compared an 864-dimensional 24-state Hamiltonian with the 324-dimensional reachable block. The largest element discrepancy across the four variants was 5.69 × 10⁻¹⁴ eV. Coupling to the omitted electronic block was zero. The largest difference between direct propagation with the imaginary core energy and a Hermitian propagation with the scalar lifetime factor was 3.26 × 10⁻¹⁵. Adding four primitive points per mode reduced the primary intrinsic-width error from 3.05 × 10⁻⁵ to 1.78 × 10⁻¹⁰ eV. [Operator results](results/controls.json)

## Preparation and detection

The ground surface starts in a locally purified harmonic Gibbs ensemble. A 266 nm Gaussian pump with 30 fs intensity FWHM and peak intensity 10¹¹ W cm⁻² acts at first and second order. Separate wavepackets carry the zeroth, first and second optical orders. Each permitted valence-to-core transition acts on its own source order. At a delay t, the detected correlation sums the three order pairs whose indices add to two. The valence bra continues through t + u during the probe lag u. This includes temporal overlap, ground-state nuclear coherence and bleach.

A dark-field test rejected an initial implementation that stored all three orders on one electronic MPS site. At rank 16 it transferred nearly unit weight to excited orders before the pump maximum. The production representation keeps those sectors separate and uses exact local unitaries on separable surfaces. At −40 fs the rank-8 calculation gave excited probabilities 7.05024 × 10⁻⁷ and 1.26685 × 10⁻⁴ for the x and y molecular pump axes. Their discrete pulse bounds were 2.70614 × 10⁻⁵ and 2.91138 × 10⁻⁴. Both dark signals were zero. Reducing the intensity by four reduced the excited probabilities and both measured signals by four on each axis. The order-two trace residuals at this rank were −1.80 × 10⁻⁸ and −1.38 × 10⁻⁶. [Full-molecule weak-field controls](results/diagnostics/weak-field.json)

All 15 integrated solver tests passed on HPC2. The largest complex errors against an independent finite-field density calculation were 4.71 × 10⁻¹² for the rotating-wave pump and 6.38 × 10⁻¹² for the carrier-resolved pump. For the separate four-coordinate molecular reference, direct thermal summation includes every retained vibrational occupation. At the 19 measured delays, its 0.25 fs split propagation and its 0.125 fs interaction-picture Runge–Kutta propagation differed by 3.63 × 10⁻⁴ in raw magic-angle relative L2 norm. This is a controlled reduced-molecule calculation. [Integrated regression measurements](results/diagnostics/optics-integrated.xml) · [Dense molecular reference](results/reference/four-mode-split.json) · [Independent time integration](results/reference/four-mode-rk4.json)

The detector uses an 8 fs core population lifetime and a one-sided transform with the physical photon-energy prefactor inside the 0.4 eV FWHM convolution. A single additive registration per core model aligns its calculated pump-off maximum to 398.7 eV. The full molecular polarization contraction yields parallel, perpendicular and magic-angle traces from four Cartesian components. Unknown column density and beam overlap limit the absolute differential-OD comparison. The signed prediction is retained in cm² per molecule.

## Numerical and experimental metrics

The population comparison interpolates the prediction onto each published state’s own figure vertices through 200 fs. The transient score uses the reported delay zero and subtracts the −40 and −30 fs mean separately at each energy. It normalizes the two bands jointly over 30–140 fs. The experimental baselines are +0.000786775 and −0.000998120 OD. The joint measured norm is 0.04328806664 OD. The measured signed normalized contrast at 90 fs is +0.142950. The bars represent the between-scan standard deviations of 12 scan sets. The native scan covariance is unavailable. [Experimental controls](results/experimental.json)

Numerical comparisons retain raw amplitudes. The proposed change targets are a relative L2 change of 1% in the raw two-band vector, a normalized joint RMS change of 0.003 and a maximum normalized change of 0.01. The independent experimental score measures physical agreement. It does not determine ranks, energy shifts, lifetimes or Hamiltonian coefficients.


## Completed population and calibration controls

The vacuum control uses the literal operator and coherent scalar dipoles. It starts with populations 0.085046 in S1 and 0.914954 in S3. Each RMS below uses the full 0–200 fs interval on the corresponding published plotting grid. All rows use the published primitive dimensions and the tree leaf order. The last row concentrates rank on the cuts identified by the independent truncation diagnostic. The losses are retained in the reported populations.

| Bond cap | Step (fs) | S1 RMS | S2 RMS | S3 RMS | S4 RMS | Total population at 200 fs |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 0.50 | 0.32925 | 0.38737 | 0.09823 | 0.00829 | 0.990555 |
| 32 | 0.25 | 0.06614 | 0.12819 | 0.02014 | 0.00314 | 0.708495 |
| 64 | 0.25 | 0.04137 | 0.07485 | 0.02358 | 0.00306 | 0.866884 |
| 128 | 0.25 | 0.03535 | 0.05754 | 0.02568 | 0.00288 | 0.947990 |
| Targeted, maximum 256 | 0.25 | 0.03685 | 0.05762 | 0.02580 | 0.00302 | 0.966223 |

At 105 fs, four cuts accounted for 96% of the discarded squared norm in a rank-32 step. Independent CPU and A800 calculations accounted for the total norm change from their local cuts. The current population residuals still require interpretation against the uniform rank-256, timestep, enlarged-grid and independent two-site runs. The original publisher operator ZIP could not be independently compared to the supplied dissertation transcription. [Trajectories and per-state maximum errors](results/populations/) · [Frozen-state diagnostics](results/diagnostics/)

At 324.15 K, rank 32 and a 0.25 fs step, the calculated unshifted first bright N-edge maxima were 402.350003 eV for the replacement Morse surfaces and 402.432663 eV for the additive surfaces. Registration to 398.7 eV gives shifts of −3.650003 and −3.732663 eV. The rank-8 UV calculations at 298 K and 353 K gave pump-averaged cross sections of 1.819 × 10⁻¹⁷ and 1.767 × 10⁻¹⁷ cm² per molecule. The measured values are 5.721 × 10⁻¹⁸ and 4.998 × 10⁻¹⁸ cm² per molecule. The rank-16 UV refinements are included in the calibration archive. [Calibration spectra](results/calibration/) · [UV comparison](results/figures/calibration/uv-calibration.svg) · [N-edge registration](results/figures/calibration/nedge-calibration.svg)

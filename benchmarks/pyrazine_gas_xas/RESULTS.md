# Gas-phase pyrazine transient N-edge XAS

This benchmark tests whether an observable-guided tensor-network cut preserves a two-band transient absorption signal at lower cost than an ordinary state SVD. It uses the same Hamiltonian, primitive basis, numerical precision and optical forward model for both cuts. The experimental comparison uses the gas-phase lineouts at 395.3 and 396.4 eV. The calculations use real64 and complex128 on x86-64 HPC2 compute nodes. [Experimental traces](data/chang_gas_nitrogen_lineouts.tsv) · [Benchmark definition and primary sources](REFERENCE.md)

**Execution status.** Completed rank-32 spectra place the assigned S₂ absorption maximum at 398.48 eV. In the four-mode control, finer detector sampling increased the loss at the excited-state bond between modes 7 and 5. The preparation, cut losses and held-out spectra are quantified below. The matched rank-64 calculation and a four-mode comparison of pilot and guide ranks are with the HPC2 monitor. [Diagnostic figure](results/figures/marker-diagnosis.svg) · [Job ledger](results/slurm-jobs.json)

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

## What sets the two marker intensities

The primary rank-32 calculation gives a stronger 395.3 eV signal at every scored delay. The parallel intensity ratio ranges from 5.13 to 8.76 after baseline subtraction. Its signed normalized contrast ranges from −0.3494 to −0.1652. Chang’s measured contrast is positive at ten of the twelve delays. It is −0.0138 at 120 fs and −0.0362 at 130 fs. The parallel RMS against Chang is 0.165010 and the magic-angle RMS is 0.164998. At rank 8 the corresponding values are 0.212438 and 0.212419. [Rank-32 traces and scores](results/traces/primary-svd32/scores.json) · [Rank-8 traces and scores](results/traces/primary-svd8/scores.json)

The table resolves the two assigned channels for a molecular y pump and z probe, averaged over 30–140 fs after baseline subtraction. Peak positions are on a 0.01 eV grid after the common −3.650003 eV static registration. The last two columns divide the signed channel value by its own peak.

| Source and core doublet | Mean spectrum peak (eV) | Individual peak range (eV) | 395.3 eV / peak | 396.4 eV / peak |
|---|---:|---:|---:|---:|
| S₁ and S₄ into X₁/X₂ | 395.31 | 395.26–395.36 | 99.95% | 12.74% |
| S₂ into X₃/X₄ | 398.48 | 397.95–398.86 | 0.37% | 3.27% |

At 396.4 eV the wing of the S₁/S₄ band supplies 85.39% of the mean parallel signal. The assigned S₂ channel supplies 16.34%. The y-pumped S₃ channel adds 15.03% and the ground bleach subtracts 16.94%. The x pump supplies the remaining 0.18%. At 90 fs the y pump prepares S₁ and S₂ populations of 0.07638 and 0.08106. Both assigned Condon dipoles are 0.06 a.u. The zero-lag correlations reproduce their dipole-weighted population identities to a relative error of 1.96 × 10⁻¹⁵ across all components. [Resolved spectra and signed contrast](results/figures/marker-diagnosis.svg) · [Component decomposition](results/diagnostics/marker-and-guide.json)

The Hamiltonian already gives a 2.2336 eV separation between the two vertical transition energies at the reference geometry. The observed markers are 1.1 eV apart. Vibronic dynamics and the finite-pulse preparation give a 3.17 eV separation between the two calculated mean channel peaks at rank 32. A common photon-axis shift cancels from either separation. At rank 16 the S₂ peaks are 398.57 eV for the primary, 398.68 eV for the literal operator and 399.01 eV for the Sala quadratic sensitivity. Changing the pump width to 25 or 35 fs, or the temperature to 293 K or zero, also leaves the rank-16 contrast negative at all scored delays. At rank 32 a 0.4 eV bin average gives a parallel RMS of 0.162281 and a contrast between −0.3404 and −0.1638. [Electronic energies](data/freibert_electronic_states.tsv) · [Sensitivity results](results/diagnostics/marker-and-guide.json) · [Energy-bin control](results/traces/primary-svd32/bin0p4/scores.json)

The full-molecule amplitudes still depend on the numerical resolution. The rank-16, 0.5 fs and rank-32, 0.25 fs calculations differ by 36.80% in the baseline-corrected magic-angle signal norm relative to rank 32. At 90 fs the rank-32 y-pump order-two trace is −0.03314, or −18.44% of its excited population. The rank-64 follow-up uses the same 0.25 fs step, static registration and detector as rank 32. It tests the rank dependence of the spectral placement and the amplitudes independently of the step. [Numerical comparisons](results/diagnostics/marker-and-guide.json)

## Why the four-mode rank-4 guide loses accuracy

On the four-mode control, the lossless MPS and explicit thermal trace agree to 2.38 × 10⁻¹² in normalized parallel RMS. The table compares the two rank-4 methods with the dense thermal trace. Relative L2 errors use the baseline-subtracted physical signals at 30–140 fs. Stage times sum the x and y pump task timings on HPC2. [Lossless MPS](results/reference/mps-exact/scores.json) · [Ordinary SVD](results/reference/svd4/scores.json) · [Guided cuts](results/reference/bt4/scores.json)

| Rank-4 method | Parallel RMS | Magic-angle RMS | Parallel relative L2 | Magic-angle relative L2 | Preparation and probe (s) | Guide training (s) |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary SVD | 0.001159 | 0.000538 | 0.586% | 0.266% | 351.2 | 0 |
| BT | 0.024727 | 0.001954 | 12.098% | 1.293% | 308.6 | 439.5 |

The guided valence propagation already distorts the probe launch. At 90 fs it overestimates the x-pumped S₃ population by 33.61% and underestimates the y-pumped S₂ population by 23.86%. Their isolated 396.4 eV responses err by +34.49% and −23.67%. Replacing each exact channel’s zero-lag strength with its guided value while retaining the exact line shape leaves 27.7% of the original parallel error norm unexplained. Parallel polarization weights the x-pump/x-probe error three times more strongly than the y-pump/z-probe error. At the magic angle the two weights are equal and these errors largely cancel. [Zero-lag strengths, channel projections and held-out delays](results/diagnostics/marker-and-guide.json)

The guide was trained with 26 detector samples over 25 fs. The production detector uses 101. Reintegrating the **same dense correlations** on the 1 fs training grid changes the parallel signal by 237.13% in baseline-corrected relative L2, with normalized RMS 0.23646. A 0.5 fs grid gives 8.62% and 0.01695. The 1 fs transform repeats spectral content every 4.136 eV. The two ground-bleach components together account for 102.4% of the signed projection of its parallel quadrature error. Other channels partly cancel it. The rank-3 pilot also fits separate molecular detector outputs at only −10, 60 and 120 fs. The guide retrains below test how this detector-grid error affects the final BT result. [Guide construction](../../tnbt/vibronic_response.py) · [Fixed-wavepacket quadrature control](results/diagnostics/marker-and-guide.json)

## Valence-guide diagnosis on the four-mode control

The frozen valence-only guide reproduces the full guide’s parallel error. Applying the same guide only to the core gives the ordinary SVD result to within 0.000003 in parallel RMS. All production runs below used rank 4 and a 0.25 fs step. The original guide used a 0.5 fs pilot step and 1 fs detector spacing. The half-fs guide changed only the detector spacing. The quarter-fs guide used 0.25 fs for both. [Molecular-channel errors, angular scores and training-delay splits](results/diagnostics/four-mode-guide-errors.json)

| Production cut | Parallel RMS | Magic-angle RMS | Parallel raw relative L2, 30–140 fs |
|---|---:|---:|---:|
| Ordinary SVD | 0.001159 | 0.000538 | 0.586% |
| Original guide, both branches | 0.024727 | 0.001954 | 12.098% |
| Original guide, valence only | 0.024668 | 0.002027 | 12.071% |
| Original guide, core only | 0.001157 | 0.000534 | 0.585% |
| Half-fs guide, both branches | 0.102359 | 0.098857 | 60.739% |
| Quarter-fs guide, both branches | 0.059085 | 0.025534 | 29.547% |

**Where the error enters.** An instrumented replay reproduced every saved excited-state population and signed ground correction at all 19 delays for both pump axes and all four methods below. Exact field-free evolution preserves the first-order excited norm. Each exact optical half-kick transfers equal and opposite weight between that norm and the signed ground correction. These identities separate the numerical losses. The table sums the squared discarded norms at the excited-state TDVP return cuts through 90 fs for the y pump. For each actual tensor, an independent SVD gives the smallest possible squared residual at rank 4. Each row uses the tensors reached by that particular trajectory. [Replay and conservation identities](pump_budget.py) · [Per-delay and per-bond measurements](results/diagnostics/pump-budget/)

| Cut | Field-free excited norm loss | Minimum loss on the same tensors | Actual / minimum | Share of loss at bond before mode 5 |
|---|---:|---:|---:|---:|
| Ordinary SVD | 1.639 × 10⁻⁶ | 1.639 × 10⁻⁶ | 1.00 | 83.64% |
| Original guide | 5.940 × 10⁻⁶ | 4.194 × 10⁻⁶ | 1.42 | 98.42% |
| Half-fs guide | 2.810 × 10⁻⁴ | 4.494 × 10⁻⁵ | 6.25 | 99.42% |
| Quarter-fs guide | 2.652 × 10⁻⁴ | 4.774 × 10⁻⁵ | 5.56 | 95.78% |

The two finer guides lose 47.3 and 44.6 times as much y-pumped excited norm as the original guide during free evolution. Two effects multiply. At fixed input tensors, each finer guide sacrifices more state norm to preserve its measured directions. As the wavepacket evolves, it also reaches tensors whose best possible rank-4 tails are 10.72 and 11.38 times larger than on the original trajectory. The bond between operator modes 7 and 5 accounts for most of the loss. By +30 fs the half- and quarter-fs runs had accumulated 92.9% and 94.3% of their respective 90 fs field-free losses. These free steps account for 99.39% and 99.78% of the y-pump trace defect. On the x axis the fractions are 60.31% and 64.89%. Compression of the excited packet in the optical half-kicks accounts for nearly all the balance. [Half-fs y pump](results/diagnostics/pump-budget/bt4-half-y.json) · [Quarter-fs y pump](results/diagnostics/pump-budget/bt4-quarter-y.json) · [Half-fs x pump](results/diagnostics/pump-budget/bt4-half-x.json) · [Quarter-fs x pump](results/diagnostics/pump-budget/bt4-quarter-x.json)

**Why a more accurate detector grid can give a worse trajectory.** Each local cut minimizes the error in the measured matrix `M W†`, where `M` is the wavepacket tensor at the cut and `W` contains the fitted detector directions. With four guide rows and a rank-4 state cap, the cut can preserve that entire matrix. The relative residual in this objective was about 4 × 10⁻¹⁶ for all three y-pump guides through 90 fs. Changing the lag grid changes the directions represented by those four rows. The measured residual gives no constraint on wavepacket components outside them when all four slots are occupied. Repeated cuts can therefore lose components needed later. The ideal molecular second-order trace vanishes. The measured y-pump trace defects at 90 fs were −2.827 × 10⁻⁴ and −2.658 × 10⁻⁴ for the two refits, larger in magnitude than the exact residual excited population of 1.572 × 10⁻⁴. The y-pumped S₃ population was 5.53 and 1.72 times the exact value. The ground bleach magnitudes were 3.25 and 2.79 times the exact magnitude. At the 60 and 120 fs training delays themselves, the refits’ combined parallel relative errors were 173% and 83%. [Local cut objective](../../tnbt/bt.py) · [Preparation and detector errors](results/diagnostics/four-mode-guide-errors.json)

An independent dense replay also applied each guide once to an identical exact wavepacket. It propagated the resulting perturbation to the two held-out 90 fs markers, including the quadratic excited-state response. At the pump maximum, a single cut of the y-pumped excited packet before mode 5 changed the final raw two-marker vector by 7.18%, 1.16% and 4.71% for the original, half- and quarter-fs guides. The ordinary SVD changed it by 0.18%. These percentages use the norm of the full parallel signal at 90 fs. The half-fs guide improves this single cut even though its full trajectory has the largest error. The dense forward signals agreed with the archived reference to 6.9 × 10⁻¹² relative error. The independently propagated directional derivatives agreed to 1.5 × 10⁻¹². [Dense wavepacket and detector replay](guide_cuts.py) · [Individual cuts, energies and delays](results/diagnostics/four-mode-cut-replay.json)

The remaining mechanism to separate is the effect of rank 3 in the pilot trajectory from the four-row compression of its adjoints. The follow-up uses ordinary core cuts, the same 0.25 fs production and detector grids, and a rank-4 production cap. It compares pilot/guide caps 3/4, 3/12 and 36/4. The four-mode grid has a maximum algebraic Schmidt rank of 36 for the excited packet. The delayed scoring job compares all three against the lossless MPS. [Follow-up manifests and Slurm IDs](results/slurm-jobs.json)

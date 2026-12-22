# What the numerical targets measure

The targets are finite numerical solutions. Checks below compare the same observable on a common grid. Each reported difference is a measured discrepancy. It is not a rigorous bound on the distance to the exact solution. See [the machine-readable ledger](sources.json) for the time of each maximum, analysis grid and record ID.

## FMO populations

Both temperatures use the seven-site Hamiltonian, signed transition dipoles and thermal mode lists in the [Lorenzoni et al. archive](https://doi.org/10.5281/zenodo.16894519) and the corresponding [Science Advances paper](https://doi.org/10.1126/sciadv.ady6751). Each case specifies the polarized pure state. The archived time-zero array has the unnormalized optical intensity. Normalize only that initial array for the DAMPF comparison. Use its positive-time populations as deposited.

| Case | Frozen scoring trajectory | Numerical checks, maximum population difference | Original DAMPF |
| --- | --- | --- | --- |
| 77 K | CCTEMPO with trace constraint, 1 fs, rank 32 | 0.089 percentage points against 2 fs rank 40 on common samples. 0.158 against an operator comb, 4 fs and rank 24, with 1 fs outputs. | 0.400 percentage points vs BD35 |
| 300 K | Thermal Bargmann comb with degree 6, rank 24, 4 fs propagation and 1 fs outputs | 0.148 percentage points against 1 fs propagation at rank 16. 0.130 against a separate CCTEMPO calculation at 4 fs and rank 20 on common samples. | 1.089 percentage points vs BD28 |

Both scored trajectories have 1,001 samples from 0 to 1,000 fs. The temperature labels identify the two deposited models. In particular the 300 K bath includes two negative-frequency terms at zero effective temperature. Do not replace the individual mode temperatures with the nominal label.

At 300 K, the published BD28 trajectory gives a site-1 population of 0.13534 at 1 ps. The rank-24 comb gives 0.12445 and CCTEMPO gives 0.12455. The difference is comparable to the entire scoring tolerance. At 77 K, smaller differences can still reverse marginal passes. Compare values near the threshold with the external archive before claiming a physical accuracy guarantee. The paper's FMO cost plot is a separate comparison against published DAMPF on an 8 fs scoring grid, including coherences.

## Emission from quantum dots

The benchmark follows [Richter and Cygorek, Supplemental Material, Sec. S4](https://arxiv.org/pdf/2610.10259#page=11). All dots start excited. Each sees an independent 4 K GaAs bath. The collective lifetime parameter is 50 ps. The target is the drop in total excited population divided by the bin width. The unit for normalization comes from the exact continuous maximum of the phonon-free Dicke ladder.

| N | Target | Checks on the 28 ps waveform, percentage of Dicke peak |
| --- | --- | --- |
| 4 | Bargmann comb, rank 24, 0.25 ps | 0.195% against rank 16 at 0.5 ps. 0.005% after changing the electronic basis scale. |
| 8 | Bargmann comb, rank 24, 0.25 ps | 0.040% against 0.5 ps. 0.128% after changing the electronic basis scale. |
| 12 | Unmodified [C++ ACE](https://github.com/mcygorek/ACE) CCTEMPO, 0.025 ps, threshold 1e-8 | 0.157% against the rank-36 comb at 0.1 ps. An independent 0.05 ps C++ run at 3e-8 agrees within 0.052% through 27 ps. |

The 12-dot target sums all twelve site occupations in 56 complete half-ps bins. The original 0.01 ps, 1e-7 setting moved the late emission by 1.45% of the Dicke peak relative to the new C++ target. The tighter 0.01 ps, 1e-9 calculation reached 11.83 ps and only checks the early burst. It supplies no late-time reference.

The larger arrays stress size scaling. Their windows and output grids follow available converged or exploratory records. Ranks 48 and 64 for N = 32 differ by 1.83% on the full waveform. Ranks 64 and 80 for N = 40 differ by 0.84%. Only one usable N = 30 trace was available. These sizes are diagnostics with coarser tolerances. We excluded N = 48 and 64 because their archived excitation counts leave the physical range. Comparisons across sizes should include the horizon, resolution and cost per emitted sample.

## Provenance

The public bundle stores the exact input and target arrays. The research checkout also contains the generator [freeze.py](freeze.py), which consumes explicitly named raw archives. The two CCTEMPO checks and the operator-comb calculations use independent numerical representations of the same physical model. Shared modeling errors can persist across representations. The worked solutions only see the physical input and are rerun from source.

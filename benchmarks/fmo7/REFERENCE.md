# Seven-site FMO energy transfer

Use the full complex site density matrix of Lorenzoni et al. as the numerical reference at 77 and 300 K. The target is one BChl *a* excitation in a seven-pigment *Chlorobaculum tepidum* FMO monomer with independent, structured quantum environments. The published dynamics cover 0–1000 fs. The paper treats an isolated antenna, so a site-3 trapping yield requires an additional model. The source deposit and its supporting tables specify both the microscopic spectrum and the finite pseudomode realization used to generate the trajectories. [Lorenzoni et al., Science Advances, DOI 10.1126/sciadv.ady6751](https://doi.org/10.1126/sciadv.ady6751) · [versioned source data](https://doi.org/10.5281/zenodo.16894519) · [local primary paper](../../../FMO/.knowledge/2503.17282_full-microscopic-simulations-uncover-persistent-quantum-effe.md)

## Hamiltonian, initial state and basis

Order sites 1–7 as in Lorenzoni SI Table S1. Use the linked real symmetric one-exciton matrix, in cm⁻¹, with the ground state as energy zero. A common shift of all seven diagonals cancels in a one-exciton density matrix. The author implementation subtracts 11000 cm⁻¹ for propagation. Retain the printed absolute energies for optics. Each oscillator couples to the occupation projector $P_n=\lvert n\rangle\langle n\rvert$. The archived Hamiltonian contains the listed diagonals and the linear oscillator coupling. Adding an extra site counterterm changes this definition. A uniform reorganization shift would be invisible to transfer within this manifold, and visible to optical transitions. [S1 Hamiltonian](reference_data/hamiltonian_table_s1.csv) · [Adolphs and Renger, DOI 10.1529/biophysj.105.079483](https://doi.org/10.1529/biophysj.105.079483) · [local Adolphs–Renger paper](../../../FMO/.knowledge/10-1529-biophysj-105-079483.md)

| Input | Published value or definition |
|---|---|
| Site energies in site order, cm⁻¹ | 12410, 12530, 12210, 12320, 12480, 12630, 12440 |
| Bare exciton energies, ascending, cm⁻¹ | 12179.991, 12291.696, 12365.086, 12454.796, 12469.668, 12577.560, 12681.203 |
| Polarized preparation at both temperatures | $a_n=\boldsymbol\mu_n\cdot(0.25,0.85,0)$, $\rho(0)=aa^\mathsf{T}/(a^\mathsf{T}a)$. Normalizing the polarization first gives the same density. Use the archive’s four-decimal vectors. |
| Selective preparation at 77 K | $\rho(0)=\lvert E_7\rangle\langle E_7\rvert$, the highest eigenstate of Table S1. Its site-6 probability is about 0.764. The filename `Excited_exciton_6` uses zero-based exciton numbering. |
| Environment at excitation | Product of stationary, undisplaced baths, initially uncorrelated with the excitation. |
| Static disorder in the archived polarized/E₇ trajectories | A single fixed Hamiltonian at each temperature. |

The archived dipoles include their signs in the Hamiltonian phase convention. If a site basis vector changes sign, transform its couplings and dipole together. Preserve the complex coherences when transforming to exciton basis, $U^\dagger\rho U$, where columns of $U$ are the ascending eigenvectors. Exciton probabilities and coherence magnitudes are independent of eigenvector sign. Report that sign convention for phase-sensitive coherences. [Site dipoles](reference_data/site_dipoles.csv) · [source programs `mod_parametersdt3.py` and `dampfdt3.py`](https://doi.org/10.5281/zenodo.16894519)

The stronger optical parameterization is SI Table S4. Lorenzoni et al. refitted site energies and couplings by comparing their non-perturbative absorption and circular dichroism to 77 K data. The refined site diagonals are 12598, 12719, 12372, 12515, 12664, 12794 and 12593 cm⁻¹. The off-diagonal changes also matter. For example, $H_{34}$ changes from −53.5 to −99.8 cm⁻¹. Use the matching archived 77 K S4 polarized trajectory when comparing that version. The fit at 77 K supplies no independent 300 K validation. Caycedo-Soler et al. show how vibrational coupling changes the electronic parameters inferred from ultrafast spectra. [S4 Hamiltonian](reference_data/hamiltonian_refined_table_s4.csv) · [Caycedo-Soler et al., DOI 10.1038/s41467-022-30565-4](https://doi.org/10.1038/s41467-022-30565-4) · [local paper](../../../FMO/.knowledge/2106.14286_exact-simulation-of-pigment-protein-complexes-unveils-vibron.md)

## Molecular spectral density and finite reference bath

Use wavenumber $\nu$ in cm⁻¹ and $\kappa=2\pi c=1.88365\times10^{-4}\ \mathrm{rad}\,\mathrm{fs}^{-1}/\mathrm{cm}^{-1}$. Lorenzoni defines $J(\nu)=\sum_k\nu_k^2 S_k\delta(\nu-\nu_k)$, so $\lambda=\int_0^\infty J(\nu)/\nu\,d\nu$. This convention has no additional $1/\pi$ in the reorganization integral. The analytic reference is $J_{\rm AR}+J_L$, shared in shape by the seven independent site baths. [Lorenzoni, Methods Eqs. 4 and 5 and SI Table S3](https://doi.org/10.1126/sciadv.ady6751) · [62 frequency and Huang–Rhys pairs](reference_data/intramolecular_modes.csv) · [Rätsep and Freiberg, fluorescence line narrowing, DOI 10.1016/j.jlumin.2007.02.053](https://doi.org/10.1016/j.jlumin.2007.02.053)

$$
J_{\rm AR}(\nu)=\frac{S_0}{S_1+S_2}\sum_{i=1}^2\frac{S_i\nu^5}{2(7!)\Omega_i^4}e^{-\sqrt{\nu/\Omega_i}},\qquad
J_L(\nu)=\sum_{k=1}^{62}\frac{4\nu_k S_k\gamma_k(\nu_k^2+\gamma_k^2)\nu}{\pi[(\nu+\nu_k)^2+\gamma_k^2][(\nu-\nu_k)^2+\gamma_k^2]}.
$$

Here $S_0=0.29, S_1=0.8, S_2=0.5$. Convert $\Omega_1=0.069$ meV and $\Omega_2=0.24$ meV using 1 meV = 8.06554 cm⁻¹. In Eq. 5 the spectral half-width is $\gamma_k=(1\ \mathrm{ps})^{-1}/\kappa=5.309$ cm⁻¹ when the inverse lifetime is expressed in fs⁻¹. The 62 pairs give $\sum S_k=0.319$ and $\lambda_L=\sum_k\nu_k S_k=209.328$ cm⁻¹. Substitution $x=\sqrt{\nu/\Omega_i}$ gives $\lambda_{\rm AR}=72 S_0(S_1\Omega_1+S_2\Omega_2)/(S_1+S_2)=22.696$ cm⁻¹. The total is 232.024 cm⁻¹. The detailed vibrational pattern was estimated from difference fluorescence line narrowing at 4.5 K. Carrying it to room temperature and assigning the same physical spectral density to every site are scientific assumptions. [Primary model and conventions](https://doi.org/10.1126/sciadv.ady6751) · [line-narrowing paper record](../../../FMO/.knowledge/10-1016-j-jlumin-2007-02-053.md)

For a numerical comparison use the fitted modes in the two CSVs. Each row is one damped pseudomode per site. The signed coefficient is $g_k=\nu_k\sqrt{S_k}$ multiplying $P_n(b_k+b_k^\dagger)$. The rate column is the full Lindblad rate Γ, with terms $\Gamma(\bar n+1)\mathcal D[b]+\Gamma\bar n\mathcal D[b^\dagger]$ and $\mathcal D[A]\rho=A\rho A^\dagger-\{A^\dagger A,\rho\}/2$. The bath correlation therefore decays as $e^{-\kappa\Gamma t/2}$. Compute $\bar n=[\exp(\nu/(0.695035T_{\rm eff}))-1]^{-1}$ for positive-temperature rows and set it to zero for the vacuum rows. The published 77 K fit uses 31 positive-frequency modes per site. The 300 K fit uses 33 modes per site, including −110 and −52.5 cm⁻¹ at effective temperature zero. These are effective thermal-noise modes. Their tabulated local temperatures implement the target correlation. Replacing them by a uniform bath temperature alters it. The physical 62 peaks and the fitted modes are two representations of the same environment. [77 K pseudomodes](reference_data/pseudomodes_77K.csv) · [300 K pseudomodes](reference_data/pseudomodes_300K.csv) · [DAMPF input deposit](https://doi.org/10.5281/zenodo.16894519)

## Reference data and scoring

Both NPZ files preserve the complete complex128 site matrices from `DAMPF_FMO_EET_{77,300}K/output_data/` without rescaling. Each array key equals the original `.npy` basename. `time_fs_half` and `time_fs_one` are derived uniform grids of 2001 and 1001 points. The filename gives the time step. Indices are `[time,site_row,site_column]`. All seven sites and all coherences are present. The main keys are `rhotel_BD_35_dt_0.5_NB_10` at 77 K and `rhotel_BD_28_dt_1.0_NB_161616161614148` at 300 K. The 77 K file also includes the S4 trajectory and the E₇ preparation. [77 K trajectories](reference_data/dampf_site_density_77K.npz) · [300 K trajectories](reference_data/dampf_site_density_300K.npz)

The original code stores the partial trace before normalizing the state at each observation. At $t=0$ it divides the optical outer product by the norm of the preparation vector. The truncated vibrational thermal product also contributes to the stored scale. Consequently the primary 77/300 K optical arrays have initial traces 1.862908 and 1.878484. The E₇ array has initial trace 0.991581. Verify the analytic trace-one initial state against `rho[0]/trace(rho[0])`. Compare **the untouched archived matrices at positive times**. Record trace, Hermiticity and eigenvalue defects separately. For the main optical arrays the largest positive-time trace errors are $1.04\times10^{-4}$ and $3.95\times10^{-4}$. The maximum elementwise Hermiticity residuals are $7.54\times10^{-4}$ and $1.77\times10^{-3}$, respectively. [Source storage and normalization](https://doi.org/10.5281/zenodo.16894519)

Compare predictions on the common native times. Report the maximum population error, maximum complex element error and RMS over entries and times. Also compare the complex excitonic coherences $\rho_{12}$ and $\rho_{36}$ after fixing an eigenvector gauge. Use the following observed differences as finite-reference resolution. They measure the spread between these particular calculations. The first number is the largest matrix element difference and the second is RMS. Both use 1–1000 fs at 1 fs spacing. [77 K source arrays](reference_data/dampf_site_density_77K.npz) · [300 K source arrays](reference_data/dampf_site_density_300K.npz)

| Temperature | Comparison against main optical trajectory | Maximum | RMS |
|---|---|---:|---:|
| 77 K | bond 25, 0.5 fs, same basis | 0.002292 | 0.000400 |
| 77 K | bond 27, 1 fs, same basis | 0.001381 | 0.000318 |
| 77 K | bond 25, 1 fs, enlarged low-mode basis | 0.001532 | 0.000346 |
| 300 K | bond 25, 1 fs, same basis | 0.002699 | 0.000387 |
| 300 K | bond 27, 0.5 fs, smaller local bases | 0.001978 | 0.000342 |
| 300 K | bond 20, 0.5 fs, same basis | 0.005760 | 0.000956 |

The 77 K main calculation uses local Fock dimensions 10 for the first four pseudomodes and 4 for the rest. The 300 K main calculation uses 16, 16, 16, 16, 16, 14, 14, then 8 for the remaining modes. Increase the numerical basis, bond dimension and time resolution independently for a new solver. The paper’s rephasing 2D spectra in Fig. 5 use a dimer with the FMO bath and sum stimulated emission and ground-state bleach. The seven-site records validate transfer, and the paper also calculates seven-site linear absorption and circular dichroism. The independent eight-site channel and FMO optical references have different Hamiltonians, preparations and observables. [Eight-site channel](../fmo8_411/REFERENCE.md) · [FMO 2DES](../fmo7_2des/REFERENCE.md)

The complete Rätsep–Freiberg article was unavailable directly for this audit. It provides the original line-narrowing experiment and extraction of the mode strengths. All 62 benchmark pairs were checked against the complete Lorenzoni SI and its source input. To audit the original sample and line-by-line experimental uncertainties, obtain the Rätsep–Freiberg paper. [Original experiment, DOI 10.1016/j.jlumin.2007.02.053](https://doi.org/10.1016/j.jlumin.2007.02.053) · [Lorenzoni model and supplement](https://doi.org/10.1126/sciadv.ady6751)

## Public benchmark runner

Run one trajectory per command from the refactor checkout. The example uses a sampled full-density guide. Recheck the physical guide horizon, sample count, bath degree, and arm and backbone ranks before assigning a convergence uncertainty.

```bash
python -m benchmarks.fmo7.run --temp 77 --variant s1 --t-max-fs 1000 --dt-fs 4 --dt-out-fs 1 --basis wh --degree 6 --arm-rank 8 --back-rank 16 --observability full --shadows 4 --guide-horizon-fs 1000 --guide-samples 24 --save output/fmo7/s1_77.npz
python -m benchmarks.fmo7.run --temp 300 --variant s1 --t-max-fs 1000 --dt-fs 4 --dt-out-fs 1 --basis wh --degree 6 --arm-rank 8 --back-rank 16 --observability full --shadows 4 --guide-horizon-fs 1000 --guide-samples 24 --save output/fmo7/s1_300.npz
```

Use `--shadows 0` for all 48 orthonormal traceless Hermitian sensors. A positive count uses seeded shadow sensors. Compare the two on a short trajectory and check the scored matrix elements on held-out times. Use `--variant s4` or `--variant e7` at 77 K for the matched secondary records. `--observability trace_only` gives the conserved-trace control. The output stores `times_fs`, the complete complex `rho`, the eigenvectors used for scoring, and JSON metadata under `meta`. Partial snapshots use the same columns and set `complete` to false.

## Single-excitation JAX CCTEMPO

Run our temporal comb with the same cap on the arm and on each backbone charge sector. The integration step and output step are independent. This example uses full memory and all 125 positive 8 fs scoring times.

```bash
python -m benchmarks.cctempo fmo7 --duration-fs 1000 --step-fs 4 --output-step-fs 8 --arm-rank 6 --back-rank 6 --observability full --save output/fmo7/temporal.npz
```

Use `none`, `trace_only`, and `full` for unpinned SVD, trace-pinned SVD, and TNBT. Omit `--memory-lags` for full history. The fitted guide reaches every retained temporal lag. The benchmark writes all complex density matrices and a measurement record with warm wall time, CPU allocation, CPU model, and separate setup, guide, and evolution costs.

# TNBT Benchmark & Ablation Plan

## Principles

1. **Reliable external references & official implementations first**: Anchor every benchmark against converged external trajectories, exact analytical/independent-method solutions, or verified experimental data. Actively search for and use official author codebases and published raw datasets (Zenodo, Dryad, GitHub, supplementary archives) rather than relying on self-reimplemented baselines or figure estimates.
2. **Primary metric — Error vs FLOPs Pareto frontier**: Plot full-horizon `max |rho - rho_ref|` against total FLOPs (using a unified linear-algebra FLOP convention across all methods), with horizontal error-budget reference lines (e.g. `0.01`). Report same-machine walltime and peak RAM as secondary metrics.
3. **Complete trajectories only**: Every point included on a Pareto curve runs to the full target horizon (no truncated prefixes).
4. **Submission priority**: Submit fast internal ablations first; schedule slower external baselines concurrently afterward.

---

## 1. FMO7 (Single-Exciton & $2^7$ Network)

### 1.1 External References (Frozen)
- **Lorenzoni et al. (2025), Zenodo `16894519`** (`DAMPF`, 0–1000 fs, 1 fs grid):
  - `77K_laser`: 31-mode coarse-grained bath, `BD=35, dt=0.5` (converged external `.npy`).
  - `77K_E7` (`Excited_exciton_6`, 0-based index 6 = highest eigenstate $E_7$): 31-mode bath, `BD=27` (external `.npy`).
  - `300K_laser`: 33-mode bath, `BD=20/25/28` (external cross-check; `BD=28` carries `~0.010` truncation error, so Pareto curves also use our converged `a24_b24_dt4` / `dt2` anchor).
  - Dimer 77 K / 300 K: both `DAMPF` and independent `T-TEDOPA` available in the same archive.
- **Official CCTEMPO (`https://github.com/mcygorek/ACE`)**: independent path-integral (PT-MPO) cross-check on the same Lorenzoni bath.

### 1.2 Internal Ablation Matrix (Our Method — Run All to Full 1000 fs, Submit First)
- **Full Cartesian product over core algorithmic axes** (on `77K_laser`, full rank ladder `(4,4), (6,6), (8,8), (10,10), (12,12), (16,16)`):
  - **Local bath basis**: `Thermal Bargmann`, `Wigner–Hermite (WH)`, `Fock`
  - **Propagator**: `TDVP + CBE (k_exp=2)`, `TDVP fixed-rank (k_exp=0)`, `TEBD`
  - **Truncation scheme**: `plain (protect_trace=False)`, `plain (protect_trace=True)`, `full BT (skip_whitening=True)` (plus `local`, `full_noback`, and `full (skip_whitening=False)` on the canonical Bargmann+TDVP+CBE anchor)
- **Full BT-hierarchy Pareto across all 3 FMO7 cases** (`77K_laser`, `77K_E7`, `300K_laser`):
  - `plain (no pin)` / `plain (pin)` / `local (with W)` / `full_noback` / `full (skip_W)` / `full (with W)` × full rank ladder.
- **Discretization & hyperparameter convergence** (all 3 cases):
  - Step size `dt ∈ {16, 12, 8, 4, 2, 1} fs` (with rank sweeps at both `dt = 8` and `dt = 4` so Pareto curves are not masked by Trotter error).
  - Local degree `D ∈ {4, 6, 8}`.
  - BT hyperparameters: `observables`, `stop_tol`, `dual_rank`, `bundle_rank`, `dual_guide` (Primal–Dual $P \leftrightarrow Q$ check; damped FMO7 needs only a hyperparameter check, whereas undamped baths like FMO8 411-mode / QD and 2DES require explicit `dual_guide` ablation), `5 seeds`.
- **$2^7$ full-space MPO FMO7 (`tnbt/manybody.py`)**:
  - `plain` vs `full BT` across backbone/arm ranks to compare directly against CCTEMPO in the identical $2^7$ state space.

### 1.3 External Baselines & "Drop-In BT Upgrade" Demonstration (Submit After Fast Runs)
- **DAMPF (Lorenzoni Fock-space TEBD)**:
  - First audit our `dampf_jax` implementation against Zenodo's verbatim `dampfdt3.py` (or instrument `dampfdt3.py` directly) before reporting any DAMPF FLOPs.
  - Sweep bond dimensions `BD` to place unmodified DAMPF on the same Error–FLOPs Pareto frontier (compared directly against `Fock + BT` from the Cartesian grid).
- **CCTEMPO (Official C++ `mcygorek/ACE`)**:
  - Compile official `ACE` on HPC2 and run on the same Lorenzoni 31-mode bath across compression thresholds (`thr = 1e-3, 3e-4, 1e-4, 3e-5`).
  - Instrument linear-algebra FLOPs (matching the unified GEMM+SVD convention) alongside same-machine walltime and RAM — do not rely solely on the paper's `3–17 h` claim.
  - Demonstrate direct drop-in improvement of adding trace protection + BT to CCTEMPO (building on `FMO/records/T206.md` protected temporal response cuts).

---

## 2. QD Superradiance ($2^N$ Many-Body Waveguide Network)

### 2.1 External References & Official Baseline
- **Exact analytical/ODE Dicke master equation** (no-phonon limit, any $N$, incl. $N=40, 64$).
- **Exact closed-form Independent Boson Model (IBM)** ($N=1$ dephasing $|B(t)|$ and ZPL plateau).
- **Official C++ `mcygorek/ACE` (`CCTEMPO`)**:
  - Compile official `CCTEMPO` binary on HPC2 using the repo's exact parameter generator (`examples/CTEMPO/superradiance/superrad_generate_param.sh`) and verify 1-to-1 spectral density match (`QDPhonon`, `omega_max = 10 rad/ps`, `T = 4 K`).
  - Run official `CCTEMPO` for $N = 4, 8, 12, 16, 20$ ($\gamma^{-1} = 500, 50, 5\text{ ps}$) plus small-$N$ inhomogeneous detuning ($\sigma_\omega > 0$) to generate exact reference trajectories **and measure official FLOPs (instrumented linear algebra) + peak RAM** (with walltime logged as secondary record).

### 2.2 TNBT Runs (Clean Thermal Bargmann, `skip_whitening=True`)
- **Exact CCTEMPO Fig. 4 match**: $N = 4, 8, 12, 16, 20$ × $\gamma^{-1} = 500, 50, 5\text{ ps}$ (4 K), evaluated point-by-point against official `ACE` trajectories.
- **Beyond CCTEMPO's $N=20 / 128\text{ GB}$ wall**: $N = 24, 30, 40, 64$ ($2^{64}$ Hilbert space; with exact Dicke check at $N = 40, 64$ and rank convergence).
- **Inhomogeneous detuning ($\sigma_\omega > 0$, breaking permutation symmetry)**: $N = 16, 30, 40$ at $4\text{ K}$ & $20\text{ K}$ (plus small-$N$ cross-check vs official `ACE`).
- **Focused ablations** (Error vs FLOPs & peak RAM Pareto against official `ACE`):
  - **BT & trace hierarchy**: `plain (no pin)` / `plain (pin)` / `full_noback` / `full (skip_W=True)` / `full + dual_guide` across backbone ranks `B` (at $N = 12, 20, 40$ and $\sigma_\omega > 0$).
  - **CBE ablation**: `TDVP + CBE` vs `TDVP fixed-rank (k_exp=0)` (no TEBD, since collective $\mathcal{D}[\sum_i \sigma_i^-]$ is all-to-all).
  - **Convergence axes**: step size `dt`, local degree `D`, and undamped bath mode count `M` (recurrence-free check).
  - *(No basis sweep on QD; keep QD strictly in clean Thermal Bargmann.)*

---

## Execution Order

1. **Wave 1 (Fast internal runs — submit first)**:
   - FMO7 full core Cartesian ablation (`basis × propagator × BT × rank`) + 3-case BT Pareto (`77K_laser`, `77K_E7`, `300K_laser`) + `dt / D / hyperparameter` convergence + $2^7$ MPO FMO7.
   - QD clean `skip_whitening=True` Fig. 4 suite (`N = 4..20`), beyond-wall (`N = 24, 30, 40, 64`), inhomogeneous detuning, and BT/CBE/convergence ablations.
2. **Wave 2 (External baselines & drop-in BT upgrades — concurrent afterward)**:
   - Audit `dampf_jax` vs verbatim Zenodo `dampfdt3.py` (or instrument `dampfdt3.py` directly) and run unmodified DAMPF `BD` sweep for FMO7 FLOPs Pareto.
   - Compile official C++ `mcygorek/ACE` on HPC2 with unified linear-algebra FLOP instrumentation + peak RAM tracking; run on FMO7 (Lorenzoni 31-mode bath) and QD ($N = 4..20$ + small-$N$ detuning).
   - Run CCTEMPO + trace-protection / BT drop-in upgrade comparison on FMO7.

---

## Deferred (Out of Current Scope)
- FMO8 Borrelli 411-mode single-exciton (`SM-Choi-TFD.zip`).
- FMO7 / FMO8 2DES (both HEOM and Higgins 2021 experiment).

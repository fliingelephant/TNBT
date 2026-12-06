# Paper Alignment: Target Finished State

Declarative specification of the final TNBT manuscript (`/Users/zhou/autoresearch/tnbt-refactor/paper/`). Every figure, table, number, and claim in the finished paper satisfies these standards.

---

## Global Standards

- **Official vs. our-implementation attribution**:
  - Untouched upstream codes are labeled as official external baselines (original Zenodo DAMPF archive; untouched C++ `mcygorek/ACE`).
  - Every port, block-sparse rewrite, trace-pinning extension, or TNBT method is explicitly labeled as ours (e.g., **JAX-ported DAMPF**, **our JAX CCTEMPO [1-ex. / many-body]**).
- **Unified JAX CCTEMPO framework**:
  - One unified JAX CCTEMPO codebase (modeled on CCTEMPO, sharing the same temporal-tooth engine, exact adjoint, and `bt.cut`) supports both single-excitation (FMO7) and many-body $2^N$ (QD) backbones, with zero dependence on legacy `FMO/experiments/*` or patched C++ `ACE_pin`.
- **Matched-setup 3-tier Pareto ablations**:
  - Within every method family (`Comb`, `CCTEMPO`), all three tiers (`SVD` → `SVD, trace-pinned` → `TNBT`) run on the **identical forward setup** (same basis, degree $D$, and `(rank, dt)` sweep grid), taking each tier's lower-left Pareto frontier independently.
  - Each TNBT curve uses **one fixed offline guide rule** across all points (no per-point tuning).
- **Compute & FLOP accounting**:
  - Total FLOPs include all setup, offline guide construction, and online propagation.
  - JAX runs use x64 with `TNBT_COUNT_FLOPS=1` and `opaque_regions == 0`.
  - Wall-clock runtimes exclude JIT compilation.
  - Accounting definitions are consistent across JAX HLO, JAX-ported DAMPF, and C++ ACE (`LD_PRELOAD` MKL).
- **Single-source provenance**:
  - Every figure and quantitative claim in the text derives directly from one pinned commit and one consistent set of verified data files.
- **Visual & writing conventions**:
  - All Pareto plots explicitly label the horizontal $10^{-2}$ reference line (`10^{-2} (1%)`).
  - Use standard scientific terminology throughout (no internal jargon such as `pilot`).

---

## Section 1: Introduction

- Concise, direct prose cadence matching `01_intro.tex`.
- Summary of quantitative results and section roadmap match the finalized Results sections exactly.

---

## Section 2: Method & Fig. 1

- **Observable formulation**:
  - Target physical observables $\{O_j\}$ directly when known.
  - When targeting full $\rho_S(t)$, use a complete orthonormal basis or a stochastic trace (Hutchinson) estimator with isotropic random observables $\mathbb{E}_O[\kket{O}\bbra{O}] = \mathcal{I}_S$ (restricting to traceless Hermitian observables when trace is conserved separately).
- **Trace-preservation rule (first-principles criterion)**:
  - **State compression (next step acts in the full physical space)** — use **action-preserving trace pinning** ($\tilde{M}t = Mt$, Golub–Hoffman–Stewart optimal rank-$r$ cut), since trace conservation only requires the compressed state to retain the exact trace evaluation (e.g., direct gate/MPO steps: all bath/temporal arms and the many-body QD CCTEMPO backbone).
  - **Equation/subspace projection (next step evolves under a Galerkin-projected generator $P\mathcal{L}P$)** — use **subspace trace pinning** ($Pt = t$, i.e. $t \in \operatorname{row}(Q)$), since preserving trace under the projected dynamics requires the trace covector itself to lie in the retained subspace (e.g., TDVP spatial backbones in `Comb` and LH2 `(1,1)` waiting).
- **Notation consistency**:
  - Eq. (7) in `02_method.tex` and Panel (b) of `fig_tnbt.pdf` use the same left/right $Q_A^{1/2}$ transpose convention.
  - Vector schematic `fig_tnbt.pdf` sits cleanly at top of page 2.

---

## Section 3: Results

### 3.1 FMO7 (77 K, 1 ps)

- **Physical system**: Lorenzoni et al. (2025) Table S1 seven-site Hamiltonian, 31-mode 77 K bath per site, **laser-excited dipole superposition (`s1`)**, evolved over $0\text{--}1000\ \mathrm{fs}$.
- **Reference**: Self-converged `CCTEMPO (trace-pinned, dt=2.0 fs, r=40, 1000 fs)` (`max|Tr-1| = 5.27e-12`, self-converged vs `r=32` to `7.7e-4`), with untouched author DAMPF archive (Zenodo `16894519`, `BD=35, dt=0.5 fs, NB=10`, which sits at a `4.87e-3` truncation floor at Site 3, `t = 462 fs`) retained as the official published baseline on the Pareto plot.
- **Error metric & grid**: Full $7\times 7$ complex density-matrix error $\max_t \|\rho(t) - \rho_{\mathrm{ref}}(t)\|_\infty$ scored on the common positive `8 fs` grid (`125` samples, explicitly stated in caption; `1 fs` verified as resolution check).
- **Compared families**:
  - **JAX-ported DAMPF** (verified against Zenodo archive, explicitly labeled) + untouched Zenodo `BD=35` point.
  - **Official C++ ACE** (`mcygorek/ACE`, untouched binary on `s1` via `add_initial_coeff`, `dt ∈ {8, 4, 1} fs`, with spectral-density mapping declared).
  - **Comb (JAX)**: matched 3-tier `SVD` → `SVD, trace-pinned` → `TNBT` strictly on canonical **`Bargmann` ($D = 6$, `krylov_dim=6`)** (never `wh`) across a common `(r, dt)` grid (`arm_rank = back_rank = r ∈ {4, 6, 8, 10, 12, 16, 20}`, `dt ∈ {4, 8} fs`), with one fixed TNBT guide (`horizon = 400 fs`, `samples = 24`, `shadows = 2`, `dual = 6/6`, `bundle = 16/16`, `dual_iters = 0`, `k_exp = 2`).
  - **Our 1-ex. JAX CCTEMPO**: matched 3-tier `SVD` → `SVD, trace-pinned` → `TNBT` (`weight_floor = 0`, canonical adjoint `const_u = (1, √2, 0)/√3`, traceless adjoint backbone `back_exact=None`, no `pad_e0` finite-horizon zero-padding, ACE-faithful sequential ket/bra propagator with common intermediate rank cap across all tiers, full forward memory, single fixed guide `o2_h256_d53_B12`: `H = 256 fs`, 17 uniform lags every `16 fs`, `shadows = 2`, `dual = 5/3`, `bundle = 12`) across `dt ∈ {8, 4, 2} fs`.
- **Figure (`fig_fmo.pdf`)**: 2-panel `figure*` — (a) Pareto frontier with labeled $10^{-2}$ (1%) line (main 6-curve vs 8-curve pending final user sign-off; full 3-tier `SVD → trace-pinned → TNBT` per-`dt` ablation in SI), (b) converged 7-site populations $\rho_{ii}(t)$ (`max|Δpop| < 0.002`, e.g. `CCTEMPO TNBT dt=4 r=16`) against reference.

### 3.2 Quantum-Dot (QD) Superradiance (4 K GaAs Phonons)

- **Physical system**: Richter & Cygorek (`arXiv:2610.10259`, Fig. 4 & SI §S4), $N$ two-level QDs with collective Lindblad decay $L = \sum_i \sigma_i^-$ ($1/\gamma \in \{5, 50, 500\}\ \mathrm{ps}$) and independent 4 K super-Ohmic acoustic-phonon baths (`w_max = 10 rad/ps`, converged continuum-consistent mode discretization with no recurrence in window).
- **Pareto instance (`fig_qd_pareto.pdf`)**:
  - System size **`N = 12`**, $1/\gamma = 50\ \mathrm{ps}$, $T = 4\ \mathrm{K}$, $0\text{--}44.5\ \mathrm{ps}$ (`0–28 ps` cross-checked with trace-logged ACE).
  - **Reference**: Converged high-rank `Comb` (`a16, b48, m168, D6, dt=0.25 ps`, `max|Tr-1| = 6.85e-12`), independently cross-verified against untouched official C++ `ACE` (`t_mem = 25.6 ps`, recording all 12 occupations + `S11 |0><0|` trace + MKL FLOPs) on a 2D `(dt, thr)` convergence matrix:
    - `dt = 0.05 ps`: `thr ∈ {1e-6, 1e-7, 3e-8, 1e-8}`
    - `dt = 0.025 ps`: `thr ∈ {1e-7, 3e-8, 1e-8}` (`dt=0.025, 1e-8` matches Comb to `3.44e-4` across the `10.25 ps` peak)
    - `dt = 0.01 ps`: `thr ∈ {1e-6, 1e-7, 3e-8, 1e-8, 1e-9}` (`1e-9` monotonically approaching Comb, `2.99e-4` through `6.3 ps`; let run past `10.25 ps` peak to close)
    - `dt = 0.005 ps`: `thr ∈ {3e-8, 1e-8}`
  - **Error metric**: Maximum signed interval-emission waveform error on common `0.5 ps` bins normalized by exact Dicke peak $I_D$ ($\max_t |I(t)-I_{\mathrm{ref}}(t)| / I_D$), with per-dot occupation and peak ratio $I^*/I_D$ verified alongside.
  - **Compared families**:
    - **Official C++ ACE** (`CCTEMPO (SVD)`, untouched upstream binary).
    - **Comb (JAX)**: matched 3-tier `SVD` → `SVD, trace-pinned` → `TNBT` on **`Bargmann` ($D = 4$, `arm_rank = 8`, `84` midpoint modes, `gamma = 1.0` Hilbert–Schmidt metric, `krylov_dim = 10`, `k_exp = 4`)** across a common `(B, dt)` grid (`back_rank = B ∈ {8, 12, 16, 24, 36}`, `dt ∈ {0.5, 0.25, 0.1} ps`), with one fixed TNBT guide rule (`horizon = 4.5 ps`, `samples = 10`, `dual_arm = 8`, `dual_back = min(B, 16)`, `bundle = 12/16`, `dual_iters = 0`).
    - **Our many-body JAX CCTEMPO**: matched 3-tier `SVD` → `SVD, trace-pinned` → `TNBT` (ACE-faithful half-step 4th-order Taylor MPO `tol = 1e-6`, canonical L→R/R→L sweep with common intermediate rank cap across all tiers, action-preserving trace pin `(LQ)t = Mt` on backbone & arms, `gamma = 1.0`, `dt = 0.5 ps`, `memory_lags = 9`, `arm_rank = 8`, `back_rank ∈ {8, 12, 16, 20, 24, 32}`, fixed guide `dual = 4/8`, `bundle = 8/12`).
  - Explicit $10^{-2}$ (1%) horizontal line label.
- **Physics & scaling (`fig_qd_physics.pdf`)**:
  - 2-panel `figure*` — (a) scaled superradiant bursts $I(t)/(N\gamma)$ for $N=8\text{--}40$ ($1/\gamma = 50\ \mathrm{ps}$, 4 K vs ideal Dicke), (b) normalized peak ratio $I^*/I_D$ vs $N = 4\text{--}40$ across $1/\gamma = 5, 50, 500\ \mathrm{ps}$, plus converged frequency-disorder comparison ($\sigma_\omega = 0.05\ \mathrm{meV}$).
  - Every plotted burst and its corresponding peak point come from the exact same converged trajectory (same reported FLOPs).

### 3.3 LH2 2DES (Cupellini 293 K, Keil Experimental Comparison)

- **Pinned production commit**: **`63108ba`** on `refactor/unified-bt` (`620dc97 -> 85a3fee -> d3a54d3 -> fd62577 -> 47dfff4 -> ccb0802 -> 69ee96f -> 63108ba`): post-Astra-v2 clean revision with 34/34 local tests + H100 `1001507` gate passed (`18/18` GPU optical tests; 27-site 2-draw ragged `3+1` staged stop-at-20fs/idempotent/resume vs uninterrupted = `0.000e+00` across all 18 pathways + `rho_diag`/`rdm_t1_0`, `opaque_regions=0`, `drift <= 3.5e-14`; `T2=0` `Tr(rdm0) = 1044.836011`, `6.82e-13` vs analytic). H100 forensics `1001202` verified `k_exp=0, trace_only` = `6.30e-15`, `_panel_width` = `0.000e+00`, and `620dc97` self-repeatability = `8.73e-5` (larger than our `5.80e-5` full-path diff).
- **Locked production CLI parameters (48-draw ensemble; draws/GPU & `--t1-batch-size` chosen from measured `a10b26` `2.2 ps` benchmark)**:
  - Model & basis: `--preset cupellini --temp-k 293 --compact-modes 96 --basis bargmann --degree 6` (unmodified Cupellini 2020 27-site Hamiltonian & 96-mode Brownian–Padé bath, canonical $L^2(W_{\mathrm{th}})$ Thermal Bargmann).
  - Grids & stop-anytime horizon: `t1 = t3 = 240 fs`, `--dt 2`, `--sample-stride 4` (saved `dt1 = dt3 = 8 fs`, tails `< 0.17%`), **`--t2-list 0:6100:4 --stop-at-t2 2200 --snapshot-t2 1000,2200 --keep-prepared`** (full Keil horizon structured to stop cleanly at `2200 fs` — giving a `200 fs` guard past `2000 fs` that reduces finite-pulse endpoint truncation error from `38.7%` to `< 0.31%` — and extend losslessly toward `6100 fs` later without repeating preparation), `--guide-wait 0:500:20`.
  - Ranks & solver settings (explicitly passed, zero downgrades): `--arm-rank 10 --back-rank 26 --observability full --dual-iters 1 --bundle-rank 24 --q-samples 24 --t2-pilot-samples 4 --t3-pilot-samples 4 --krylov-dim 8 --k-exp 2` (`--t1-batch-size 31` for 1 draw/GPU; `--t1-batch-size 16 --t2-stage-stride 64` for 2 draws/GPU).
  - Polarizations & ensemble: `--polarization MA AP CP --antithetic --orientation-seed 20261130`, draws `0–47` (`4 × 12` antithetic blocks = 8 complete 6-frame isotropic orientation strata, grouped jackknife SEM over the 4 independent blocks), plus matched 48-draw 1D linear absorption (`--mode linear --antithetic --t1 400 --dt 2`, draws `0–47`, same `D=6, a10b26`).
- **HPC3 execution hygiene & production engineering principles (mandatory)**:
  - **Zero parameter downgrades**: Never reduce `arm_rank`/`back_rank`/`dual_arm_rank`/`dual_back_rank`/`dual_iters` or share guides across draws. Apply ONLY 100% mathematically equivalent compute/memory optimizations verified by unit + GPU parity tests (skip `/simplify` per user waiver).
  - **Batching (`1 draw/GPU` vs `2–4 draws/GPU`)**: Do not blindly assume `1 draw/GPU` from `a8b10 T2=0` timing; choose based on measured `a10b26` `2.2 ps` waiting throughput, H100 80 GB VRAM, GPU-hour cost, and live HPC3 queue slots.
  - **Tier orchestration**: Balance **Medium (`acd_ue`, `3.75 CNY/GPU-h`)** and **High (`emergency_acd`, `6.00 CNY/GPU-h`)** dynamically (roughly half Medium / half High; `Low acd_u = 2.40 CNY/GPU-h`). Always pass `-A hzhou361`, `--exclude=ACD1-56,ACD1-51` (`ACD1-51` has non-writable `/tmp`), `--cpus-per-task=8`, and **per-task isolated `JAX_COMPILATION_CACHE_DIR` + `TMPDIR` under `$OUT/cache/`** (zero `/tmp` dependency, never shared across concurrent Lustre jobs — avoids `SIGBUS`; delete task cache on clean exit), per-draw isolated `--checkpoint`, `#SBATCH --signal=B:USR1@180` forwarded to Python, and explicit per-draw `--out`.
  - **Record everything free to compute + stop-anytime full time scale**:
    - Enable **`TNBT_COUNT_FLOPS=1`** with exact LAPACK FLOP pricing for all 5 CUDA FFI QR/SVD targets (`tnbt_hh_qr_z128`, `tnbt_hh_qr_large_z128`, `tnbt_hh_qr_r_z128`, `tnbt_hh_qr_r_large_z128`, `tnbt_svd_left_z128`) in `benchmarks/runtime.py` so `opaque_regions == 0` with zero runtime overhead and FLOPs strictly exclude JIT.
    - Separate JIT compilation time from wall-clock compute time (`jit_compile_s` via `jax.monitoring` `/jax/core/compile/`, reporting `compute_wall_s = wall_s - jit_compile_s` — never conflate JIT time into compute time).
    - Set `TNBT_REVISION` explicitly and record free live per-phase wall time, GPU VRAM, host RSS, trace/norm conservation, and free microscopic waiting observables (`rho_diag`, `t1=0` `27×27` RDM, `rel_trace_drift_by_t2` in source `sites.csv` order via sibling `-diag.npz`).
    - Keep full waiting time scale (`0:6100:4` stopped cleanly at `2200 fs`) structured so stopping at any committed `T2` yields a complete, scorable 2DES dataset across all `(t1, t3)`.
  - **Active deep inspection & User-Advocate gate**: Always inspect generated data, per-phase speed, and code bottlenecks directly (with parallel subagents as needed) rather than passive polling; run a dedicated skeptical User-Advocate subagent to audit diffs, data, and launch scripts before submitting 48-draw production.
- **Verified single-draw (`draw 0`) convergence & TNBT proof (`T2 = 0`, `W = 240 fs`, `MA/AP/CP`)**:
  - Joint & axis convergence vs `a10b26_t20`: `a8b26 → a10b26` = `MA 1.41% / AP 1.65% / CP 1.74%`; `a10b22 → a10b26` = `MA 1.42% / AP 1.31% / CP 2.63%`; `a8b22 → a10b26` = `MA 1.85% / AP 1.93% / CP 2.98%` (single-pathway `GSB 0.26%`, `ESA 0.50%`); **`D=10 vs D=6` (`a10b26_D10_t20`) = `MA 0.42%` (`GSB+SE 0.04%`, `ESA 0.11%`) / `AP 0.54%` / `CP 0.87%`**.
  - `dual_iters = 1 vs 2` (`a8b18`): `MA 1.13% / AP 1.19% / CP 1.90%`; `dt = 2 vs 1 fs` (`a8b10`): `MA 2.02% / AP 2.27% / CP 2.91%`; `guide_wait = 500 vs 2000 fs` (`a8b10`, 2 ps): `MA 1.17% / AP 1.34% / CP 1.51%`.
  - TNBT bath compression proof vs `a10b26_t20`: `a8b18_trace` (no TNBT, `arm=8`) = `MA 18.26% / CP 30.16%`; `a14b18_trace` (`arm=14`) = `MA 7.37% / CP 12.91%`; `a8b22_full` (TNBT, `arm=8`) = `MA 1.85% / CP 2.98%` (**4×–10×** more accurate at smaller arm rank).
  - Multi-draw vs scalar parity (`a8b10`, `b370dec`): `MA 0.036% / AP 0.043% / CP 0.049%`; `MA = (AP + 2 CP)/3` exact to `1.3e-16`.
- **Experimental comparison protocol (Keil et al. 2026, full Zenodo archive `/Users/zhou/autoresearch/tnbt/benchmarks/external_data/LH2_raw_data.zip`)**:
  - Keep Cupellini's original Hamiltonian untouched (no 2DES fitting). Document its published 1D/model baseline from primary sources: in Cupellini 2020 Fig. 3b (300 K POPC MD, FCE, $\sigma=270/40$, $\lambda_c=140/40$), B850/B800 peak at `~11870 / ~12810 cm⁻¹` (gap `~940 cm⁻¹` vs Keil `814 cm⁻¹`; Fig. 4 shifts bands separately; Fig. 5b shifts `-343 cm⁻¹`), with B800/B850 peak `~0.92` without optical $\omega$ prefactor (`~1.03` peak and `~1.03` band-area ratio with $\omega$, vs Keil 293 K spectrometer `0.78` peak / `0.74` area after far-IR `< 10000 cm⁻¹` baseline subtraction, and Keil LO `0.89`); pure Frenkel model omits B850 CT states (Cupellini 2020 §3.1) and uses lipid-membrane inter-ring couplings (`max |V_inter| = 42 cm⁻¹` vs detergent `32 cm⁻¹`, Kulkarni–Cupellini 2025).
  - Score `T2 ∈ [0, 2000] fs` using `--delays` (retaining the `2100 fs` material guard band during `tail='taper'` finite-pulse convolution + `(33, 55) cm^-1` resolution, zero artificial windowing).
  - Report: (1) full 2D absorptive maps (global 1D-calibrated rigid shift), (2) per-region lineshape correlations for **B850** (aligned to 1D B850 peak, frozen across all `T2`) and **B800** (aligned to 1D B800 peak, frozen across all `T2`) following Keil 2026 & Cupellini 2020 Fig. 4, (3) **B800→B850 cross-peak rise $\tau$** fitted identically over the 37 native MA delays in `100–2000 fs` (Keil 293 K = `0.8955 ps`), and (4) **B850 polarization anisotropy decay $r(T_2) = (\mathrm{AP}-\mathrm{CP})/(\mathrm{AP}+2\mathrm{CP})$** (ensemble-only after averaging full 6-frame strata, using `-1000 fs` baseline from full ZIP; note `2.25×` = `(0.75/0.5)^2` pulse-energy scale factor when comparing raw AP/CP amplitudes to MA).
- **24-draw deep audit & sampling-vs-model separation (verified 2026-12-05)**:
  - **Solver verified bug-free**: Independent from-scratch exact Hilbert-space 2-site 2DES oracle verified all 18 pathways (`R1–R6 × AP/CP/MA`) to `4e-5–6e-4` (Fock truncation residual); on LH2 `d0` at `2000 fs`, `prod (a10b26, dt=2)` vs `dt=1` vs `a8b22` agree to `0.3%` on `AP` (`0.004` on S6 `r`).
  - **Root cause of S6 anisotropy reversal & large block-to-block SEM (`±0.15` on `MA20`, `±0.07` on S6)**: Single-frame stratified sampling (`--orientation-seed 20261130`, 1 of 6 icosahedron axes per draw) has `3.8×` B850 4th-order signal swing between out-of-plane (`frames 0,1`: `0.41`) and in-plane (`frames 2,3`: `1.48`) axes, and a single in-plane frame yields `r ≈ +0.70` on `d0` at `2000 fs` (since `CP` averages one in-plane and one out-of-plane probe). On an exact 351-pair thermalized 2DES check (`96 draws × 6 frames`), `48 × 1-frame` retains RMS error `[0.078, 0.029, 0.070, 0.040]` on S6 `r` (explaining 24-draw single-frame `pt2 = 0.165` vs exact `0.026`), whereas `8 draws (4 antithetic pairs) × 6 frames` (same 48 runs) cuts S6 RMS error `4×` to `[0.018, 0.016, 0.024, 0.013]` (`24 × 6` cuts it `30×` to `±0.004`). Meanwhile `48 × 1-frame` stays optimal for `MA` maps and cross-peak (`MA20` rel-std `3.5%`). **Resolution (Plan A)**: finish 48-draw single-frame for `MA`/B850/cross-peak and complete the missing 5 icosahedron frames (`$PROD/full6_frames/`, 40 runs via zero-code-change orientation seeds) for `d0..d3, d6..d9` (4 antithetic pairs) to get clean 6-frame `AP/CP` anisotropy.
  - **Model-level residuals isolated from sampling**: Even at zero orientational noise (`96 × 6`), unmodified Cupellini 2020 (`sigma_B850 = 270`, `sigma_B800 = 40 cm⁻¹`) yields S6 `[0.183, 0.131, 0.026, 0.085]` vs Keil `[0.094, 0.137, 0.062, 0.158]` because `sigma_B850 = 270 cm⁻¹ > kT` Anderson-localizes the lowest B850 exciton (`~30%` single-site Gibbs occupancy at `2000 fs` in `diag.npz`, pinning red-edge `pt0 ≈ 0.18`) and depresses B850 peak height (`1D B800/B850` jumps `0.73 → 1.08` from `sigma=135 → 270`). At `t2 = 0 fs`, ordered 6-pathway causal convolution halves the zero-delay pulse-overlap peak (`0.542 vs 1.138`), whereas for `t2 = 20–2000 fs` B850 `MA` achieves `r = 0.975–0.990` (`rmse = 0.030–0.045`, peak `1.000→0.610` vs Keil `1.000→0.592`).
- **Figure (`fig_lh2_2des.pdf`)**: Converged 48-draw disorder-averaged Cupellini 293 K absorptive 2DES maps (`0–2 ps`) + regional/dynamical observables (cross-peak $\tau$, B850 anisotropy) vs Keil et al. (2026) experiment.

### 3.4 Rubrene / Holstein Mobility

- Converged Holstein/Rubrene transport results in `03_holstein.tex` meeting the same reference, accounting, and provenance standards.

---

## Appendix A: Local Oscillator Bases

- Pure physics/math definitions and operator representations for Thermal Bargmann, Hilbert–Schmidt Wigner–Hermite, and Orthonormal Hermitian Fock bases in `sections/app_details.tex`, cleanly formatted for two-column layout with zero overflows.
- **Canonical $L^2(W_{\mathrm{th}})$ Thermal Bargmann normalization (strictly enforced in code and Appendix A)**:
  - Use the exact thermal-weighted orthonormal probabilists' Hermite basis $\phi_{m,n}(q,p) = \frac{\operatorname{He}_m(u)\operatorname{He}_n(v)}{\sqrt{m!\,n!}}\,W_{\mathrm{th}}(q,p)$ with $(u,v) = (\sqrt{2}\,q/\sigma, \sqrt{2}\,p/\sigma)$ and $z_1 = \frac{i\sigma}{\sqrt{2}}\xi_q$, $z_2 = \frac{i\sigma}{\sqrt{2}}\xi_p$ (so $\langle W_1, W_2\rangle_{\mathrm{th}} = \iint W_1^* W_2 / W_{\mathrm{th}}\,dq\,dp$ is the Euclidean coordinate inner product).
  - Under this canonical $L^2(W_{\mathrm{th}})$ normalization (no spurious non-unitary $\sqrt{2}^{m+n}$ factor in `mode_gates`, `coherence_rows`, or `brownian_pair_gate`), the trace functional and thermal state remain $e_0$ ($\|t\| = 1$), undamped adjoint coherence/population evolution is strictly norm-preserving ($\|G^\dagger(t) e_0\|_2 = 1$), and forward norms remain $O(1)$ across all temperatures without exponential thermal blow-up.

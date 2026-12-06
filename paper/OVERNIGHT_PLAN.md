# Overnight Execution Plan & Live Ledger

> **Post-compaction rule**: After any context compaction, re-read `paper/ALIGNMENT.md`, this file (`paper/OVERNIGHT_PLAN.md`), and relevant user instructions in `/Users/zhou/.gemini/antigravity-cli/brain/41dd94ed-64eb-44c3-b67e-d91644fc733e/.system_generated/logs/transcript.jsonl` before making decisions or edits.

Governing spec: `paper/ALIGNMENT.md`.
Reference baselines (never silently regress past):
- Legacy FMO7 Comb (`4d1f900`): `tnbt/benchmarks/fmo7/results_wave1/` (`Bargmann D=6`, `r=6`: `0.0101 @ 0.105 T`, `r=8`: `0.0068 @ 0.163 T`)
- Legacy FMO7 CCTEMPO (`4d1f900`): `tnbt/benchmarks/fmo7/results_cctempo_bt_pareto/` (`r=4`: `0.0143 @ 0.0086 T`, `r=6`: `0.0087 @ 0.0309 T`, `r=8`: `0.0068 @ 0.0830 T`)
- Legacy QD Comb (`4d1f900`): `tnbt/benchmarks/qd_superradiance/results_wave1/` (`Bargmann D=4`, `dt=0.5`, `b=16`: `0.68 T`, `b=24`: `1.45 T`)
- Official C++ ACE (`49b151e5`): untouched binary + calibrated `libace_mkl_flops.so`

## Hard Guardrails
1. **Zero heavy local compute** on Mac; all runs on HPC2 (`emergency_cpu`) and HPC3 (`emergency_acd`).
2. **Reference official ACE CCTEMPO directly**: inspect `/hpc2hdd/home/hzhou361/autoresearch/ACE` and mirror how official ACE CCTEMPO works (plus U(1) 1-ex. sparsity for FMO7), without unnecessary baseline tricks (no Householder chains, no TDVP swap-ins); add only clean `trace pinning` and `BT`, with clean inner-product/metric consistency. Scientific hypothesis to test honestly (never rigged): FMO7 favors CCTEMPO over Comb while QD favors Comb over CCTEMPO due to bath/memory physics, with `trace pinning` and `BT` giving systematic gains on both families.
3. **Verify parity before every large sweep**: never launch a formal grid until targeted controls confirm accuracy and cost parity against legacy baselines and exact references.
4. **Update `paper/ALIGNMENT.md`** when finalizing CCTEMPO parameters; keep all final figures/numbers single-source from verified runs.

---

## Track 1: HPC2 Formal Comb Pareto & Official ACE (IN FLIGHT — CRITICAL QD `gamma` FINDING)
- Run dir: `/hpc2hdd/home/hzhou361/runs/tnbt_pareto_comb_382d018` (clean commit `382d018`), pulled locally to `output/pareto_comb_formal/results/`.
- `14260144` `fmo7-comb`: **42/42 COMPLETED (100%)**, zero failures, zero opaque regions, zero warm JIT!
  - `dt=8 fs` `Comb (TNBT)`: `r=4` `0.01695 @ 0.077 T`, `r=6` **`0.00967 @ 0.121 T`** (1% line; +15% vs earliest `wave1` `0.105 T`), `r=8` `0.00701 @ 0.205 T` (+26% vs `wave1` `0.163 T`), `r=12` `0.00593 @ 0.566 T`, `r=16` `0.00548 @ 1.341 T`, `r=20` `0.00533 @ 2.756 T`.
  - `SVD` & `trace-pinned` cross 1% only at `r=12` (`0.00934 @ 0.437 T` / `0.00820 @ 0.463 T`, **3.6–3.8× heavier than TNBT**).
- `14260146` `fmo7-ace`: **10/10 COMPLETED (100%)**! At `dt=8`: `thr=3e-4` `0.04355 @ 20.62 T`, `thr=1e-4` **`0.01758 @ 248.42 T`** (`2052 s`); at `dt=4`: `thr=1e-4` **`0.02107 @ 35.30 T`** (`9480 s`). Even at `248 T`, untouched official C++ ACE still does not cross the 1% line!
- `14260145` `qd12-comb` (default `gamma=1/sqrt(12)`): **45/45 COMPLETED (100%)**, saved as comparison receipt in `results/qd12_comb/`.
- `14261143` `qd12-hs` (true Hilbert-Schmidt `--gamma 1`, clean commit `382d018`): **45/45 COMPLETED (100%)**, zero failures/opaque/warm JIT!
  - **TEXTBOOK 3-TIER PARETO SEPARATION (`dt=0.5 ps`, full `0.5 ps` waveform error vs finest `b=36 dt=0.1`)**:
    - `B=16`: `SVD` **`0.0529`** (`0.65 T`, `tr=3.6e-2`) → `trace-pinned` **`0.0193`** (`0.71 T`, `tr=3e-12`) → **`TNBT` `0.00965`** (`0.90 T`, **crosses 1% line; 5.5× vs SVD / 2.0× vs Pin!**)
    - `B=24`: `SVD` `0.0131` (`1.50 T`) / `trace-pinned` `0.0180` (`1.63 T`) → **`TNBT` `0.00548`** (`1.82 T`, **2.4–3.3× better!**)
    - `B=36`: `SVD` `0.0139` (`3.81 T`, `tr=2.1e-2`) / `trace-pinned` `0.0140` (`4.10 T`) → **`TNBT` `0.00259`** (`4.31 T`, `sp=0.0009`, **5.4× better!**)
    - Neither `SVD` nor `trace-pinned` crosses 1% even at `B=36` (`4.1 T`), whereas **`TNBT` crosses 1% at `B=16` (`0.90 T`) — `> 5×` cheaper than SVD/Pin and `> 40×` cheaper than official ACE!**
- `14259702` `qd12-si-32`: RUNNING (`6h24m`, `1671 / 4451` lines = `t=16.70 ps`, past peak `0.89191`, ETA ~9.5h).
  - **EXACT MATCH TO RICHTER & CYGOREK PUBLISHED `0.8919`**: `inst_peak = 0.89191 @ 10.30 ps`, `bin0.5_peak = 0.89176 @ 10.25 ps`, 12-site `spread = 5.1e-4`!
  - **Exact `N=4` ACE ↔ Comb model proof (`14262425`, `dt=0.05 ps, 0..25 ps`, `ACE thr=1e-8` vs `Comb arm=24 B=32`)**:
    - **`max|dN_ex| = 4.25e-4`, `0.5 ps` emission `max_I = 0.091893 (ACE)` vs `0.091900 (Comb)`, `max|dI| = 5.56e-5` (`~0.05%` of $I_D$)** — proves 100% exact Hamiltonian, bath, constants, and discretization equivalence!
    - **Resolution of `N=12` `0.896` vs `0.8918` (`14261717` + `14261998`)**: `D=4→6` (`6e-5`), `w_max=10→15` (`3e-5`), `dt=0.1→0.02` (`4e-4`), `arm=16 B=36` (`0.8958`) and `arm=24 B=48` (`0.8962`) ALL converge to **`0.896`**, matching `ACE dt=0.05 thr=1e-7` (`0.8962`)! Meanwhile `ACE SI` (`14259702`, `dt=0.01 thr=1e-7`, at `t=16.70 ps`) takes 5× more SVD sweeps at the same `thr=1e-7`, shifting its peak by `~0.004` to `0.8919`.
- `14262673` `qd-phys` (**19/31 COMPLETED**, 10 running, 2 retried as `14263313` with `--xla_cpu_parallel_codegen_split_count=1` to fix Linux `vm.max_map_count=65530` LLVM mmap cap on 723/596-mode `g500` runs):
  - Verified physics already pulled (`output/qd_physics_formal/results/`, all `opaque=0`, `jit_warm=0.0`, `tr ~ 1e-12`):
    - No-phonon exact Dicke (`1.00000`): `N=8` `0.99995`, `N=20` `0.99974`, `N=40` `0.99857`!
    - Frequency disorder (`σ_ω=0.05 meV`): `N=8` `b=24` `0.86044` / `b=36` **`0.86103` (`int=0.86073`, exact match to ACE `0.8607`)**; `N=16` `b=36` `0.80603` / `b=48` **`0.80655`** (`5e-4` converged!).
    - `1/γ=50 ps`: `N=4..24`: `0.94625 → 0.90659 → 0.89393 → 0.88979 → 0.88634 → 0.88319`; `1/γ=5 ps`: `N=4..20`: `0.97788 → 0.95177 → 0.95075 → 0.95626 → 0.96017`.

## Track 2: Unified JAX CCTEMPO — FMO7 + QD (35/36 FMO7 + 17/18 QD PULLED; BT DIAGNOSIS IN FLIGHT)
- **Clean commit landed**: `3c0ae6c`, 40/40 pytest passed.
- **Formal arrays pulled locally** (`output/pareto_cctempo_formal/results/`):
  - `14262629` `fmo7-cct`: **35/36 COMPLETED** (`35` = `r=16 dt=4 full` retried as `14263312` with `--xla_cpu_parallel_codegen_split_count=1`).
    - `dt=4 fs`: clean 3-tier win! `r=10`: `none 0.0153` / `trace 0.0195` → **`full 0.00684` (`0.788 T`, 3.6× cheaper than `none/trace` `r=16` `0.0077 @ 2.81 T`!)**; `r=12`: `0.0115 / 0.0167 → 0.00573`.
    - `dt=8 fs` **DIAGNOSIS TRIGGERED (`14263332`)**: `r=4`: `0.1763 → 0.0354 → 0.01127 (0.0505 T)`, `r=6`: `0.0607 → 0.0130 → 0.01072 (0.0859 T)`, BUT at `r=8, 10, 12`, `trace_only` (`0.00613 @ 0.108 T`, `0.00546 @ 0.426 T`) beat `full` (`0.00901 @ 0.159 T`, `0.00665 @ 0.503 T`)! Likely root cause: `horizon=124` (`992 fs`, 30× heavier offline `0.031 T` vs legacy `0.001 T`) + geometric `quadrature` puts 61% weight on late thermal lags `512..992 fs`, plus `dual_back=3, shadows=2` starving `(3,3)/(3,4)`. Testing uniform `400 fs` (`50` lags) / `256 fs` (`32` lags) + `db/shadows` in `14263332`.
  - `14262631` `qd12-cct`: **17/18 COMPLETED** (`b=32 trace_only` finishing).
    - Converges cleanly with `b`: `b=16`: `none 0.0296 / trace 0.0351 → full 0.0184 (2.66 T)`; `b=32`: `none 0.0164 (19.9 T) → full 0.01234 (20.0 T)`.
    - **Found BT bug in `tnbt/cctempo.py:143`**: on `not half`, first half-step calls `apply_pauli(..., rank, exact)` with `back_bundle=None` (unweighted truncation to `rank` before the BT-weighted second half-step!). Testing `first_cap = 2*rank` in `14263332`.
  - **Physical symmetry confirmed**: `QD12 Comb (TNBT)` (`0.00965 @ 0.90 T`, `0.00259 @ 4.31 T`) decisively beats `QD12 CCTEMPO (TNBT)` (`0.0184 @ 2.66 T`, `0.0123 @ 20.0 T`), while on FMO7 `CCTEMPO` beats `Comb` (`0.121 T` at 1%)!

## Track 3: HPC3 LH2 2DES (MERGED AT `764bb53` — RESUMING 4 LOCK-IN CHECKS ON `acd_ue`)
- Subagent `3b0d7236` completed all deliverables & retired cleanly; merged `perf/lh2-gpu-batch` (`0eba18a`) onto `refactor/unified-bt` at **`764bb53`** (`76 passed, 1 skipped` local CPU; `43/43` H100 GPU with `_gpu_ffi` active):
  1. **Bisect verdict (`1.42%` `cross.R1`)**: Not a bug — 4-ULP perturbation inside unmodified `18e58d7` on `4×4×4` already gives `cross.R4 = 6.30e-3` (98.8% signal cancellation in `cross`). Untruncated 3-site control matches `18e58d7` to `4.58e-13` (parallel) / `3.87e-12` (cross).
  2. **Zero-algorithm-change H100 speedup (`v8b`)**: `(1,1)` guided `6.40 → 1.932 s/step` (**3.31× vs `18e58d7`**), `(1,0)` `~4.3 → 1.069 s/step` (**~4.0×**), `FIT n=64` `12.88 → 3.813 s` (**3.38×**); 6-draw batched `0.62 s/step/draw` at `14.97 GB` VRAM (<< 80 GB).
  3. **Per-probe `18e58d7` checkpoint reuse verified** (6/6 CPU & GPU).
- **Next**: Resubmit `lock-a8b10`, `lock-dt1`, `lock-dual2`, `lock-m512` cleanly on **`acd_ue`** (`src_764bb53`, `--time=12:00:00`) → score vs `lock-base` & Keil 293 K experiment → launch converged `2 ps` multi-draw production.

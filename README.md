# TNBT: Tensor-Network Balanced Truncation for Open Quantum Dynamics

Code, benchmarks, and figure-reproduction scripts accompanying the paper:

> **Tensor-Network Balanced Truncation for Open Quantum Dynamics**  
> Huanhai Zhou, Bo-Rui Jin, and Jin-Guo Liu (2026)  
> Numerical data archive (Zenodo): https://doi.org/10.5281/zenodo.25513008

TNBT replaces standard unweighted local SVD in open-system tensor-network solvers with observability-weighted truncation derived from backward adjoint evolution. Because it modifies only the local truncation metric without changing network topology, it plugs directly into time-local operator combs, hierarchical solvers, and path-integral tensor networks (such as CCTEMPO).

## Installation

Requires Python 3.12+ and JAX (with `float64` / `complex128` enabled automatically on import):

```bash
uv sync
```

or with `pip`:

```bash
pip install -e .
```

## Repository Structure

- `tnbt/` — Core JAX library: observability-weighted truncation (`bt.py`, `observability.py`), local oscillator bases (`basis.py`, `bath.py`), time-local operator combs and Pauli/Lindblad MPOs (`tn/`), single-excitation CCTEMPO (`cctempo.py`), and multidimensional spectroscopy (`optical.py`, `polarization.py`, `spectroscopy.py`).
- `benchmarks/fmo7/`, `benchmarks/qd_superradiance/`, `benchmarks/lh2_2des/` — Microscopic models, drivers, and analysis code for the three main paper benchmarks (FMO-7, waveguide quantum-dot superradiance, and LH2 293 K 2DES).
- `benchmarks/harbor/` — Lightweight, self-contained **Open-Quantum-Dynamics Benchmark** (Appendix E of the paper) covering seven-site FMO excitation transfer ($77\ \mathrm{K}$ and $300\ \mathrm{K}$) and phonon-coupled waveguide quantum-dot superradiance ($4\ \mathrm{K}$, $N = 4, 8, 12$ primary cases plus $N = 16\text{--}40$ scaling diagnostics), with frozen converged references, FLOP metering, and standardized Harbor task packaging. See [`benchmarks/harbor/README.md`](benchmarks/harbor/README.md).
- `benchmarks/sum_vs_endpoint/` — Cumulative vs. terminal-time observability ablation (Appendix B of the paper).
- `scripts/figures/` — Reproduction scripts for the manuscript data figures (Figs. 2–7).
- `tests/` — Unit and regression test suite (`pytest`).

## Reproducing Paper Figures from Zenodo Data

Download and unpack `tnbt_paper_data.tar.gz` from [Zenodo (DOI: 10.5281/zenodo.25513008)](https://doi.org/10.5281/zenodo.25513008), then run (requires `matplotlib`, e.g., `uv run --with matplotlib python ...`):

```bash
DATA=path/to/tnbt_paper_data

# Fig. 2 (FMO-7 Pareto frontier and site populations)
uv run --with matplotlib python scripts/figures/plot_fmo_combined.py --data-dir "$DATA"

# Fig. 3 & Fig. 7 (QD superradiance N = 12 Pareto, N = 4..40 peak scaling, ACE check)
uv run --with matplotlib python scripts/figures/plot_qd.py --data-dir "$DATA"

# Fig. 4 (LH2 293 K 2DES maps and linear absorption; pass --exp-npz to include experimental 2DES row)
uv run --with matplotlib python scripts/figures/plot_lh2_2des.py --data-dir "$DATA"

# Fig. 5 (LH2 293 K B850 and B800->B850 dynamics; pass --exp-npz to overlay experimental symbols)
uv run --with matplotlib python scripts/figures/plot_lh2_dynamics.py --data-dir "$DATA"

# Fig. 6 (Cumulative vs. terminal-time observability Pareto comparison)
uv run --with matplotlib python scripts/figures/plot_sum_vs_endpoint.py --data-dir "$DATA"
```

Figures are written to `output/figures/` by default (override with `--out-dir` or `--out-pdf`/`--out-png`).

## Quick Start: Open-Quantum-Dynamics Benchmark

```bash
cd benchmarks/harbor
./bench cases
./bench try fmo-transfer/starter.py --case fmo77 --t-max 200
./bench try qd-superradiance/starter.py --case qd12 --t-max 5
```

## Running Tests

```bash
uv run pytest
```

## Third-Party Reference Data & Attribution

The Zenodo archive (`10.5281/zenodo.25513008`) stores only TNBT simulation outputs and benchmark packages. This repository additionally includes compact CC-BY 4.0 third-party reference datasets required by the test suite and figure overlays:

- `benchmarks/fmo7/reference_data/dampf_site_density_{77K,300K}.npz` — DAMPF FMO reference trajectories from Lorenzoni *et al.*, *Sci. Adv.* (2025), [Zenodo 10.5281/zenodo.16894519](https://doi.org/10.5281/zenodo.16894519) (CC-BY 4.0).
- `benchmarks/lh2_2des/data/keil_*.csv` — 1D spectrometer linear absorption and extracted 1D traces from Keil *et al.*, *J. Phys. Chem. Lett.* **17**, 2313 (2026), [Zenodo 10.5281/zenodo.17670923](https://doi.org/10.5281/zenodo.17670923) (CC-BY 4.0). Full experimental 2D maps are not redistributed here; download them from Zenodo `17670923` to overlay the experimental panels in Figs. 4 and 5.

## License

Code released under the [MIT License](LICENSE).

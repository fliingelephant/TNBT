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
- `benchmarks/harbor/` — Lightweight, self-contained **Open-Quantum-Dynamics Benchmark** (Appendix E of the paper) covering seven-site FMO excitation transfer ($77\ \mathrm{K}$ and $300\ \mathrm{K}$) and phonon-coupled waveguide quantum-dot superradiance ($4\ \mathrm{K}$, $N = 4, 8, 12$ primary cases plus $N = 16\text{--}40$ scaling diagnostics), with frozen converged references, FLOP metering, and standardized Harbor task packaging. See [`benchmarks/harbor/README.md`](benchmarks/harbor/README.md).
- `benchmarks/sum_vs_endpoint/` — Cumulative vs. terminal-time observability ablation (Appendix B of the paper).
- `scripts/figures/` — Scripts generating the manuscript figures.
- `tests/` — Unit and regression test suite (`pytest`).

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

## License

Released under the [MIT License](LICENSE).

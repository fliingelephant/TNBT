"""Tensor Network Balanced Truncation (TNBT) for open quantum dynamics.

Clean 5-layer decoupled architecture:
  - `tnbt.bt`:          Topology- and solver-independent Balanced Truncation core (pure JAX).
  - `tnbt.bath`:        Bath models, local mode bases (Bargmann/WH/Fock/Brownian), coupled MPOs.
  - `tnbt.bath_design`: Strictly-CPTP coupled dissipative bath synthesis (KYP/Willems/Blaschke).
  - `tnbt.evolve`:      Evolution propagators (`tdvp`, `tebd`), decoupled from BT & TN internals.
  - `tnbt.tn`:          Concrete TN representations (`arm`, `comb_1ex`, `comb_multi`, `comb_pauli`).
  - `tnbt.solve`:       Unified high-level open-quantum-system drivers.
"""
from tnbt import bath, bath_design, bt, evolve, tn
from tnbt.bt import (
    LocalMetric,
    build_observability,
    compress_chain,
    cut,
    dual_map,
    pullback_leg,
    sketch_basis,
)
from tnbt.solve import (
    isotropic_2des,
    isotropic_linear,
    linear_absorption,
    solve,
    solve_2des,
    solve_manybody,
    spectral_maps,
    spectrum_2des,
)

__all__ = [
    # Layer 1: BT Core
    'bt', 'LocalMetric', 'cut', 'dual_map', 'pullback_leg',
    'sketch_basis', 'compress_chain', 'build_observability',
    # Layers 2-4: Bath, Evolution, TN
    'bath', 'bath_design', 'evolve', 'tn',
    # Layer 5: Unified Solvers
    'solve', 'solve_2des', 'solve_manybody', 'linear_absorption',
    'isotropic_linear', 'isotropic_2des', 'spectrum_2des', 'spectral_maps',
]

# Known Issues & Design Trade-offs

## 1. Gauge non-invariance of 1-site TDVP + randomized CBE on rank-deficient padded bonds

- **Status**: Open (accepted trade-off for production speed; no physical accuracy impact).
- **Affected paths**: `tnbt/evolve/tdvp.py` (`orthogonal_expand`), `tnbt/tn/comb_1ex.py`, `tnbt/tn/comb_pauli.py`, `tnbt/tn/comb_multi.py`.

### Root Cause
Two coupled mechanisms on any bond whose active Schmidt rank $r$ is smaller than its static padded capacity $\chi$ (`pad_roots`):

1. **Non-unique tangent projector on rank-deficient padded bonds**:
   Factoring a zero-padded bond yields $Q_L = [U_{\text{phys}},\, U_{\text{null}}]$ and $C = [C_{\text{phys}};\, 0]$. Under an $O(10^{-16})$ floating-point perturbation (e.g., `mode_gates` vs `brownian_pair_gate`, differing by $3.9 \times 10^{-16}$), unsquared SVD resolves $O(10^{-16})$ singular values and arbitrarily rotates the zero-weight complement $U_{\text{null}}$ (leaving the physical state $Q_L C$ exact). Standard 1-site TDVP forms the projector $P_{Q_L} = U_{\text{phys}}U_{\text{phys}}^\dagger + U_{\text{null}}U_{\text{null}}^\dagger$, which treats the arbitrary nullspace slots as active evolution directions (the classical tangent-space singularity of the fixed-rank MPS manifold $\mathcal{M}_\chi$ at $r < \chi$).
2. **Coordinate-dependent randomized CBE sketch**:
   `tdvp.orthogonal_expand` projects the orthogonalized 2-site tangent candidates $P = (I - P_{Q_L}) H_{\text{cand}}$ against a fixed local Gaussian matrix $\Omega$ in virtual-bond coordinates ($Y = P \Omega$), and also injects a random Gaussian `backup` block when $P$ is rank-deficient or zero. Any virtual-bond or arm-bond gauge rotation $U$ rotates the columns of $P$ without rotating $\Omega$, slightly changing the $k_{\text{exp}}$ sampled expansion vectors.

*(Note: `main` exhibited the exact same $9.5 \times 10^{-6}$ drift under `tdvp trace`; it appeared as $6.0 \times 10^{-8}$ under `tdvp full` only because `main`'s normal-equation `eigh(gram)` squared $10^{-16}$ noise to $10^{-32} = 0$, accidentally freezing the nullspace basis while degrading `tebd full` from $6.2 \times 10^{-15}$ to $1.2 \times 10^{-8}$.)*

### Measured Impact
- **Physical accuracy vs converged reference**: **unchanged** (`6.146e-5` for both square-root SVD and `eigh`, and identical to deterministic Masked TDVP).
- **Trace conservation & large-$N$ stability**: **unaffected** (`< 1e-14`, verified up to $N = 64$).
- **Reproducibility under $10^{-16}$ gate/BLAS perturbations**:
  - TEBD (`trace` and `full`): $1.7 \times 10^{-15}$ / $6.2 \times 10^{-15}$ (machine precision).
  - 1-site TDVP + randomized CBE: $\sim 10^{-5}$ (inside TDVP's own $6.1 \times 10^{-5}$ step/truncation error).

### Evaluated Fixes & Why Deferred
1. **Masked active-support TDVP + bidirectional deterministic CBE SVD** (prototyped & benchmarked):
   - Reduces TDVP perturbation diff to $\sim 10^{-11}$, but deterministic SVD on `(rows, w * b)` (e.g. `192 x 48` at $N=12$) costs ~7× more FLOPs than narrow sketch even after bonds saturate, causing **+33–35% wall-time regression** (`50.9 ms` vs `38.3 ms` per warm step on $N=12$) plus symmetric R→L CBE complexity for left-moving wavefronts.
2. **Physical-space TT random probe** (Daas et al., arXiv:2110.04393):
   - Sample-wise gauge-invariant $(RU)(U^\dagger \Omega) = R\Omega$, but low-rank TT probes suffer exponential variance in $N$ (requiring high probe rank / extra right environments at $N=12\text{--}64$), must also contract through every bath arm to survive arm-bond gauge flips, and still require active-support masking + bidirectional CBE.
3. **Zero-filling `backup` in `orthogonal_expand` (evaluated & rejected)**:
   - Replacing the random `backup` block with zeros when `cand == 0` provides zero speedup (identical static tensor shapes) and degrades left-moving wavefront accuracy under 1-sided (L→R only) CBE because empty bonds left of a localized excitation remain unexpanded during the R→L half-step. Retaining `backup` is both simpler and more accurate for 1-sided CBE.

"""Temporal-comb CCTEMPO + Balanced Truncation (`CCTEMPO + BT`), built on T206.

Extends T206's trace-protected anchored temporal-response comb with exact adjoint
backward evolution (T^dag = U_e^dag B^dag) from future system observables O_S (x) e_0^L.

Key mathematical structure:
  - Forward evolution runs verbatim in T206's anchored coordinates
    `c = (G(0), even/sqrt(2), i*odd/sqrt(2))` with `seed = [1, 0, 0]`, so `pin_zero=True`
    guarantees exact trace conservation (`~1e-14`) at every arm and backbone cut.
  - Adjoint evolution runs in the unitary real-Hermitian physical basis `g = T_real @ c`
    (`(G(0), (G(+)+G(-))/sqrt(2), i(G(+)-G(-))/sqrt(2))`), where every readout covector
    `rows_phys[q]` has exact unit norm (`1.0`), `gates_phys[3]` is strictly orthogonal,
    and `gates_phys[q]^H @ e_0 == e_0` identically. Therefore:
      1. The backward dual comb is strictly contractive (no `||R^dag||^k` blowup).
      2. At backward step `k`, lags `>= k` are identically `e_0 = [1, 0, 0]` and need
         not be evolved, enabling full-horizon memory (`memory_lags = -1`) at O(max_lags) cost.
  - Exact dual-primal pairing `<d_phys | T_real^{x L} | c_fwd>` pulls the compressed future
    observability bundle cleanly into T206's trace-protected arm and backbone cuts.

Comparison ladder (all in the identical anchored temporal-response comb):
  - plain   : trace-protected plain-SVD temporal CCTEMPO (verbatim T206 to 1e-15)
  - arm_bt  : trace-protected temporal CCTEMPO + future-observability arm BT
  - full_bt : trace-protected temporal CCTEMPO + future-observability arm + backbone BT
"""
from functools import partial
import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_enable_x64', True)

for _fmo in (
    Path('/hpc2hdd/home/hzhou361/autoresearch/FMO'),
    Path('/data/user/hzhou361/projects/FMO'),
    Path('/Users/zhou/autoresearch/FMO'),
):
    if _fmo.exists() and str(_fmo) not in sys.path:
        sys.path.insert(0, str(_fmo))
        break

from experiments.T175_householder_predictive import electronic, tensor
from experiments.T196_cctempo_aligned import numerical as base
from experiments.T203_cctempo_hermitian import local as hp_local
from experiments.T203_cctempo_hermitian import numerical as hp
from experiments.T206_protected_temporal import local as t206_local
from experiments.T206_protected_temporal import numerical as t206_num

from tnbt import comb, future

UNIT = t206_num.UNIT
SWAP = tensor.SWAP

_SQRT2 = math.sqrt(2.0)
# Exact real transform mapping T206 anchored coords c -> unitary real-Hermitian physical coords g:
#   g_0 = G(0) = c_0
#   g_1 = (G(+) + G(-))/sqrt(2) = sqrt(2) c_0 + 2 c_1
#   g_2 = i (G(+) - G(-))/sqrt(2) = 2 c_2
T_REAL = jnp.asarray([[1.0, 0.0, 0.0], [_SQRT2, 2.0, 0.0], [0.0, 0.0, 2.0]], dtype=jnp.float64)
T_INV = jnp.asarray([[1.0, 0.0, 0.0], [-0.5 * _SQRT2, 0.5, 0.0], [0.0, 0.0, 0.5]], dtype=jnp.float64)


def physical_maps(self_factor, gates_206, rows_206, to_ortho=T_REAL, to_ortho_inv=T_INV):
    """Transform T206 maps into dual frame `g = to_ortho @ c` (default: unitary physical basis)."""
    gates_phys = {
        q: jnp.einsum('ab,lbc,cd->lad', to_ortho, gates_206[q], to_ortho_inv)
        for q in (0, 1, 3)
    }
    gates_phys[0] = gates_phys[0].real
    gates_phys[3] = gates_phys[3].real
    rows_phys = {q: rows_206[q] @ to_ortho_inv for q in (0, 1, 3)}
    rows_phys[0] = rows_phys[0].real
    rows_phys[3] = rows_phys[3].real
    seed_phys = (to_ortho @ jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64)).reshape(1, 3, 1)
    e0_phys = jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64).reshape(1, 3, 1)
    return self_factor, gates_phys, seed_phys, e0_phys, rows_phys


# ---------------------------------------------------------------------------
# 1. Exact weighted cuts (drop-in replacement for T206's Frobenius-only cuts)
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=('cap', 'physical', 'right'))
def weighted_protected_arm(matrix, weight, cap, physical, right):
    left, basis = comb.cut(matrix, cap=cap, weight=weight, pin_zero=True)
    return left, basis.reshape(basis.shape[0], physical, right)


@partial(jax.jit, static_argnames=('cap', 'protected'))
def weighted_backbone_cut(matrix, weight, cap, protected):
    return comb.cut(matrix, cap=cap, weight=weight, pin_zero=protected)


@jax.jit
def _arm_weight_step(b_core_mapped, head, overlap):
    """Contract mapped future arm core `(b_l, 3, b_r)` with right overlap `(b_r, r_arm)`."""
    w = jnp.einsum('ldr,rk->ldk', b_core_mapped, overlap).reshape(b_core_mapped.shape[0], -1)
    return head @ w


@jax.jit
def _arm_overlap_step(b_core_mapped, arm_core, overlap):
    """Update overlap `(b_l, a_l)` across one lag from right to left (`overlap`: `(b_r, a_r)`)."""
    tmp = jnp.einsum('adr,kr->adk', arm_core, overlap)
    return jnp.einsum('bdk,adk->ba', b_core_mapped, tmp)


# ---------------------------------------------------------------------------
# 2. Exact growing-arm adjoint temporal tooth & comb inner product
# ---------------------------------------------------------------------------

@jax.jit
def _forward_branch_adj(center, core, gate):
    """Apply adjoint gate G^H on physical axis `d` of `core (r_l, 3, r_r)` and QR."""
    theta = tensor._contract('al,ldr->adr', center, core)
    theta = tensor._contract('apr,pd->adr', theta, gate.conj())
    q, r = jnp.linalg.qr(theta.reshape(-1, core.shape[-1]), mode='reduced')
    return q.reshape(center.shape[0], theta.shape[1], q.shape[-1]), r


@jax.jit
def _contract_tail_seed(core, seed_vec):
    """Contract tail leg `(r_l, 3, 1)` with `seed_vec (3,)` -> `(r_l, 1)`."""
    return jnp.einsum('ldr,d->lr', core, seed_vec)


@jax.jit
def _prepend_lag0_branch(center, row_conj, sf_conj):
    """Form lag-0 dual branch `(b_q, 3, r_0)` from `center (b_q, r_0)` and `(s_q * r_q)^*`."""
    vec = row_conj * sf_conj
    return tensor._contract('br,d->bdr', center, vec)


def update_tooth_adjoint(root, arm, self_factor, gates, seed, rows, cap, max_len):
    """Exact Hermitian adjoint B_s^dag with dynamic arm growth up to `max_len`.

    Because `gates_phys[q]^H @ e_0 == e_0` and `e_0 . seed_phys == 1`, any trailing
    `e_0` lags beyond `len(arm)` are exact identities and need not be stored until
    the active dual front reaches them.
    """
    L_in = len(arm)
    root, centers = t206_num.enter_arm(root)

    # Apply G_q[lag]^H on active lags 0..L_in-1
    branches = []
    for lag, core in enumerate(arm):
        branch, following = {}, {}
        for charge in sorted(centers):
            branch[charge], following[charge] = _forward_branch_adj(
                centers[charge], core, gates[charge][lag],
            )
        branches.append(branch)
        centers = following

    # If arm is already at max_len, contract tail lag max_len-1 with seed_phys;
    # otherwise the implicit tail was e_0 (with e_0 . seed_phys == 1), so active length grows by 1.
    if L_in >= max_len and L_in > 0:
        seed_vec = seed.reshape(3)
        tail_centers = {}
        for charge in sorted(centers):
            merged = base.merge_matrix(branches[L_in - 1][charge], centers[charge])
            merged_3 = merged.reshape(branches[L_in - 1][charge].shape[0], 3, centers[charge].shape[1])
            tail_centers[charge] = _contract_tail_seed(merged_3, seed_vec)
        centers = tail_centers
        keep_old = L_in - 1
    else:
        keep_old = L_in

    new_arm = [None] * (keep_old + 1)
    for lag in range(keep_old - 1, -1, -1):
        matrices = {charge: base.merge_matrix(branches[lag][charge], centers[charge])
                    for charge in sorted(centers)}
        matrix = hp.real_stack(matrices)
        right = next(iter(centers.values())).shape[1]
        left, basis = comb.cut(matrix, cap=cap, pin_zero=False)
        new_arm[lag + 1] = basis.reshape(basis.shape[0], 3, right)
        following, offset = {}, 0
        for charge in sorted(centers):
            size = branches[lag][charge].shape[0]
            value = base.slice_rows(left, jnp.asarray(offset, dtype=jnp.int32), size)
            offset += size
            if charge == 1:
                imag = base.slice_rows(left, jnp.asarray(offset, dtype=jnp.int32), size)
                value = hp.complex_pair(value, imag)
                offset += size
            following[charge] = value
        centers = following

    # Prepend lag 0 carrying (self_factor[q] * rows[q])^*
    r0 = next(iter(centers.values())).shape[1]
    lag0_mats = {}
    for charge in sorted(centers):
        b0 = _prepend_lag0_branch(centers[charge], rows[charge].conj(), self_factor[charge].conj())
        lag0_mats[charge] = b0.reshape(centers[charge].shape[0], 3 * r0)
    matrix0 = hp.real_stack(lag0_mats)
    left0, basis0 = comb.cut(matrix0, cap=cap, pin_zero=False)
    new_arm[0] = basis0.reshape(basis0.shape[0], 3, r0)
    final_centers, offset = {}, 0
    for charge in sorted(centers):
        size = centers[charge].shape[0]
        value = base.slice_rows(left0, jnp.asarray(offset, dtype=jnp.int32), size)
        offset += size
        if charge == 1:
            imag = base.slice_rows(left0, jnp.asarray(offset, dtype=jnp.int32), size)
            value = hp.complex_pair(value, imag)
            offset += size
        final_centers[charge] = value

    return t206_local.absorb(root, final_centers, 1), new_arm


def comb_inner_product(roots_a, arms_a, roots_b, arms_b, map_matrix=None):
    """Exact Hermitian inner product `<A | M^{x L} | B>` (pads shorter `arms_a` implicitly with e_0)."""
    n = len(roots_a)
    e0 = jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64).reshape(1, 3, 1)
    arm_ov = []
    for s in range(n):
        la, lb = len(arms_a[s]), len(arms_b[s])
        aa = list(arms_a[s]) + [e0] * max(0, lb - la)
        ov = jnp.ones((1, 1), dtype=jnp.float64)
        for ca, cb in zip(reversed(aa[:lb]), reversed(arms_b[s])):
            ca_use = ca if map_matrix is None else jnp.einsum('lpr,pd->ldr', ca, map_matrix)
            ov = _arm_overlap_step(ca_use, cb, ov)
        arm_ov.append(ov)
    env = {0: jnp.ones((1, 1), dtype=jnp.complex128)}
    for s in range(n):
        new_env = {}
        ov_s = arm_ov[s]
        for (l, r), ta in roots_a[s].items():
            if l not in env or (l, r) not in roots_b[s]:
                continue
            tb = roots_b[s][(l, r)]
            tmp = jnp.einsum('ab,aic->bic', env[l], ta.conj())
            tmp = jnp.einsum('bic,ij->bjc', tmp, ov_s)
            contrib = jnp.einsum('bjc,bjd->cd', tmp, tb)
            new_env[r] = contrib if r not in new_env else (new_env[r] + contrib)
        env = new_env
    return env[3][0, 0]


# ---------------------------------------------------------------------------
# 3. Verbatim T206 forward tooth & backbone sweeps with optional BT weights
# ---------------------------------------------------------------------------

def _backbone_site_reading(back_tensors_s, back_heads_s, arm_transfer_s, right_overlap, b_site):
    """Contract future backbone bundle at site `s` with `arm_transfer_s` and `right_overlap`."""
    weights, readings = {}, {}
    for charge in sorted({key[0] for key in b_site} - {2}):
        real_bond = charge in (0, 3)
        sub_flat = {}
        for (l, r), _ in b_site.items():
            if l != charge:
                continue
            bt = back_tensors_s[l, r]
            tmp = comb.contract('lpr,pa->lar', bt, arm_transfer_s)
            contracted = comb.contract('lar,rk->lak', tmp, right_overlap[r])
            sub_flat[l, r] = contracted.reshape(bt.shape[0], -1)
        reading, _, _ = comb._pack(sub_flat, 1, real=real_bond)
        readings[charge] = reading
        weights[charge] = comb.contract('ab,bc->ac', back_heads_s[charge], reading)
    return weights, readings


def _backbone_update_overlap(readings, right_factors):
    """Advance right backbone overlap `{q: (b_l, r_fwd_l)}` after truncating site `s`."""
    nxt = {}
    for charge, reading in readings.items():
        ov = comb.contract('bc,rc->br', reading, right_factors[charge].conj())
        nxt[charge] = ov.real if charge in (0, 3) else ov
        if charge == 1:
            nxt[2] = ov.conj()
    return nxt


def _truncate_left_bt(a, b, cap, suffix_sites, back_weights=None, back_readings=None):
    """T206's protected/free reverse backbone cut, optionally weighted by future backbone bundle."""
    result, passing, right_factors = {}, {}, {}
    for charge in sorted({key[0] for key in b} - {2}):
        blocks = {key: value for key, value in b.items() if key[0] == charge}
        matrix = hp_local.sector_matrix(blocks, 0, charge in (0, 3))
        rotated = charge == 0 and (0, 0) in blocks
        if rotated:
            population_column = 0
            for key in sorted(blocks):
                partner = (SWAP[key[0]], SWAP[key[1]])
                if key > partner:
                    continue
                if key == (0, 3):
                    break
                population_column += blocks[key].shape[1] * blocks[key].shape[2] * (2 if key != partner else 1)
            column = jnp.asarray(population_column, dtype=jnp.int32)
            sites = jnp.asarray(suffix_sites, dtype=jnp.float64)
            matrix = t206_local.rotate_identity(matrix, column, sites, jnp.asarray(1.))
        protected = charge in (0, 3)

        weight = None if back_weights is None else back_weights.get(charge)
        if weight is not None and rotated:
            weight = t206_local.rotate_identity(weight, column, sites, jnp.asarray(1.))

        if weight is not None:
            passing[charge], right = weighted_backbone_cut(matrix, weight, cap, protected)
        else:
            passing[charge], right = (t206_local.protected_right(matrix, cap) if protected
                                      else t206_local.free_right(matrix, cap))
        if rotated:
            right = t206_local.rotate_identity(right, column, sites, jnp.asarray(-1.))
        right_factors[charge] = right
        result.update(hp_local.unpack_root(blocks, right, 0, protected))
    new_overlap = None if back_readings is None else _backbone_update_overlap(back_readings, right_factors)
    return t206_local.absorb(a, passing, 2), result, new_overlap


def _apply_electronic_bt(roots, prepared, cap, back_bundle=None, arm_transfers=None):
    roots = hp_local.apply_phases(roots, prepared['phases'])
    n = len(roots)
    use_back = back_bundle is not None and arm_transfers is not None
    back_tensors, back_heads = back_bundle if use_back else (None, None)

    center = 0
    for pivot, target, operator in prepared['factors']:
        while center < pivot:
            roots[center], roots[center + 1] = t206_local.shift_right(roots[center], roots[center + 1])
            center += 1
        while center > pivot:
            roots[center - 1], roots[center] = t206_local.shift_left(roots[center - 1], roots[center])
            center -= 1
        roots[pivot:target + 1] = hp_local.apply_pair(roots[pivot:target + 1], operator)
        for site in range(pivot, target):
            roots[site], roots[site + 1] = t206_local.shift_right(roots[site], roots[site + 1])
        if use_back:
            ov = {3: jnp.ones((1, 1), dtype=jnp.float64)}
            for s in range(n - 1, target, -1):
                nxt = {}
                for charge in sorted({key[0] for key in roots[s]} - {2}):
                    real_bond = charge in (0, 3)
                    acc = None
                    for (l, r), val in roots[s].items():
                        if l != charge:
                            continue
                        bt = back_tensors[s][l, r]
                        tmp = comb.contract('lpr,pa->lar', bt, arm_transfers[s])
                        tmp = comb.contract('lar,rk->lak', tmp, ov[r])
                        c = comb.contract('lak,dak->ld', tmp, val.conj())
                        acc = c if acc is None else (acc + c)
                    nxt[charge] = acc.real if real_bond else acc
                    if charge == 1:
                        nxt[2] = acc.conj()
                ov = nxt
            for site in range(target, pivot, -1):
                bw, br = _backbone_site_reading(
                    back_tensors[site], back_heads[site], arm_transfers[site], ov, roots[site],
                )
                roots[site - 1], roots[site], ov = _truncate_left_bt(
                    roots[site - 1], roots[site], cap, n - site,
                    back_weights=bw, back_readings=br,
                )
        else:
            for site in range(target, pivot, -1):
                roots[site - 1], roots[site], _ = _truncate_left_bt(
                    roots[site - 1], roots[site], cap, n - site,
                )
        center = pivot
    while center > 0:
        roots[center - 1], roots[center] = t206_local.shift_left(roots[center - 1], roots[center])
        center -= 1
    return roots


def update_tooth_bt(
    root, arm, self_factor, gates, seed, rows, cap, remaining, memory,
    arm_bundle_mapped=None, arm_heads=None, tail_e0=None,
):
    """Verbatim T206 anchored tooth update, optionally weighted on lags `0..L_fut-1` by BT bundle."""
    root = t206_local.consume(root, arm[0], self_factor, rows)
    arm = list(arm[1:])
    if len(arm) < min(memory, remaining):
        arm.append(seed)
    root, centers = t206_num.enter_arm(root)
    L = len(arm)
    if L == 0:
        # Final step: no remaining future lags -> arm transfer is tail_e0[0] (shape (b_0, 1))
        tr = tail_e0[0] if tail_e0 is not None else None
        return t206_local.absorb(root, centers, 1), arm, tr

    branches = []
    for lag, core in enumerate(arm):
        branch, following = {}, {}
        for charge in sorted(centers):
            branch[charge], following[charge] = t206_local.forward_branch(
                centers[charge], core, gates[charge], jnp.asarray(lag, dtype=jnp.int32),
            )
        branches.append(branch)
        centers = following

    L_fut = len(arm_bundle_mapped) if arm_bundle_mapped is not None else 0
    overlap = None
    if L_fut > 0 and L <= L_fut:
        overlap = tail_e0[L]  # (b_L, 1)

    for lag in range(L - 1, -1, -1):
        matrices = {charge: base.merge_matrix(branches[lag][charge], centers[charge])
                    for charge in sorted(centers)}
        matrix = hp.real_stack(matrices)
        right = next(iter(centers.values())).shape[1]
        if L_fut > 0 and lag < L_fut:
            if overlap is None:
                # Entering active BT region from far-future right-canonical lags:
                # exact contraction of e_0^{L - L_fut} with right-canonical T206 arm is e_0!
                overlap = jnp.zeros((1, right), dtype=jnp.float64).at[0, 0].set(1.0)
            weight = _arm_weight_step(arm_bundle_mapped[lag], arm_heads[lag], overlap)
            left, arm[lag] = weighted_protected_arm(matrix, weight, cap, arm[lag].shape[1], right)
            overlap = _arm_overlap_step(arm_bundle_mapped[lag], arm[lag], overlap)
        else:
            left, arm[lag] = t206_local.protected_arm(matrix, cap, arm[lag].shape[1], right)
        following, offset = {}, 0
        for charge in sorted(centers):
            size = branches[lag][charge].shape[0]
            value = base.slice_rows(left, jnp.asarray(offset, dtype=jnp.int32), size)
            offset += size
            if charge == 1:
                imag = base.slice_rows(left, jnp.asarray(offset, dtype=jnp.int32), size)
                value = hp.complex_pair(value, imag)
                offset += size
            following[charge] = value
        centers = following
    return t206_local.absorb(root, centers, 1), arm, (overlap if L_fut > 0 else None)


# ---------------------------------------------------------------------------
# 4. Backward dual future builder (unitary physical basis, growing dual arm)
# ---------------------------------------------------------------------------

def _shadow_observable_matrix(n_sites, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n_sites, n_sites)) + 1j * rng.standard_normal((n_sites, n_sites))
    h = 0.5 * (a + a.conj().T)
    h -= np.trace(h).real / n_sites * np.eye(n_sites)
    h /= max(np.linalg.norm(h, 'fro'), 1e-12)
    return jnp.asarray(h, dtype=jnp.complex128)


def _root_arm_grams(roots):
    """Exact site-wise arm Gram matrices `(a_s, a_s)` of a comb root (tracing out backbone)."""
    n = len(roots)
    left_env = [{0: jnp.ones((1, 1), dtype=jnp.complex128)}]
    for s in range(n - 1):
        nxt = {}
        for (l, r), t in roots[s].items():
            if l not in left_env[-1]:
                continue
            tmp = jnp.einsum('ab,aic->bic', left_env[-1][l], t.conj())
            c = jnp.einsum('bic,bid->cd', tmp, t)
            nxt[r] = c if r not in nxt else (nxt[r] + c)
        left_env.append(nxt)
    right_env = [None] * n
    right_env[-1] = {3: jnp.ones((1, 1), dtype=jnp.complex128)}
    for s in range(n - 1, 0, -1):
        nxt = {}
        for (l, r), t in roots[s].items():
            if r not in right_env[s]:
                continue
            tmp = jnp.einsum('aic,cd->aid', t, right_env[s][r])
            c = jnp.einsum('aid,bid->ab', tmp, t.conj())
            nxt[l] = c if l not in nxt else (nxt[l] + c)
        right_env[s - 1] = nxt

    grams = []
    for s in range(n):
        a_dim = next(iter(roots[s].values())).shape[1]
        g = jnp.zeros((a_dim, a_dim), dtype=jnp.float64)
        for (l, r), t in roots[s].items():
            if l not in left_env[s] or r not in right_env[s]:
                continue
            tmp = jnp.einsum('ab,bic->aic', left_env[s][l], t)
            tmp = jnp.einsum('aic,cd->aid', tmp, right_env[s][r])
            g = g + jnp.einsum('aid,ajd->ij', tmp, t.conj()).real
        grams.append(0.5 * (g + g.T))
    return grams


def _compress_temporal_bundle(terms_arms, terms_grams, L_fut, cap, seed_vec, head_mode='full'):
    """Compress variable-length physical-basis dual arms into length-`L_fut` `(bundle, heads, ov)`."""
    n_terms = len(terms_arms)
    e0 = jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64).reshape(1, 3, 1)
    full_arms = [list(arm) + [e0] * (L_fut - len(arm)) for arm in terms_arms]

    max_r = [max(arm[lag].shape[0] for arm in full_arms) for lag in range(L_fut)] + [1]
    padded_arms, padded_grams = [], []
    for arm, g in zip(full_arms, terms_grams):
        pa = []
        for lag in range(L_fut):
            c = arm[lag]
            pa.append(jnp.pad(c, ((0, max_r[lag] - c.shape[0]), (0, 0), (0, max_r[lag + 1] - c.shape[2]))))
        padded_arms.append(pa)
        padded_grams.append(jnp.pad(g, ((0, max_r[0] - g.shape[0]), (0, max_r[0] - g.shape[1]))))

    stacked_arms = [jnp.stack([pa[lag] for pa in padded_arms], axis=0) for lag in range(L_fut)]
    # Left environment Grams for subspace selection (full physical metric)
    left_grams = [jnp.stack(padded_grams, axis=0)]
    for lag in range(L_fut - 1):
        tmp = jnp.einsum('tab,tbdr->tadr', left_grams[-1], stacked_arms[lag])
        nxt = jnp.einsum('tadr,tads->trs', stacked_arms[lag], tmp)
        left_grams.append(0.5 * (nxt + jnp.swapaxes(nxt, 1, 2)))

    bundle = [None] * L_fut
    heads = [None] * L_fut
    overlap = jnp.ones((n_terms, 1, 1), dtype=jnp.float64)
    for lag in range(L_fut - 1, -1, -1):
        b_r = overlap.shape[2]
        tails = jnp.einsum('tldr,trk->tldk', stacked_arms[lag], overlap).reshape(n_terms, max_r[lag], 3 * b_r)
        weighted = jnp.einsum('tab,tbc->tac', left_grams[lag], tails)
        gram_c = jnp.einsum('tac,tad->cd', tails, weighted)
        gram_c = 0.5 * (gram_c + gram_c.T)
        vals, vecs = jnp.linalg.eigh(gram_c)
        rank = min(cap, gram_c.shape[0])
        top = vecs[:, ::-1][:, :rank]
        basis = top.T
        ov = jnp.einsum('tac,ck->tak', tails, top)
        if head_mode == 'full':
            h_gram = jnp.einsum('tak,tal->kl', ov, jnp.einsum('tab,tbl->tal', left_grams[lag], ov))
            h_gram = 0.5 * (h_gram + h_gram.T)
            h_vals, h_vecs = jnp.linalg.eigh(h_gram)
            heads[lag] = jnp.sqrt(jnp.clip(h_vals, 0.0))[:, None] * h_vecs.T
        bundle[lag] = basis.reshape(rank, 3, b_r)
        overlap = ov

    if head_mode == 'seed':
        # Propagate root Gram rightward along forward vacuum seed_phys = S @ e_0
        # (exact analogue of mode-space tnbt.future.bundle_heads!)
        gram0 = jnp.einsum('tak,tal->kl', overlap, jnp.einsum('tab,tbl->tal', left_grams[0], overlap))
        gram = 0.5 * (gram0 + gram0.T)
        for lag in range(L_fut):
            h_vals, h_vecs = jnp.linalg.eigh(gram)
            heads[lag] = jnp.sqrt(jnp.clip(h_vals, 0.0))[:, None] * h_vecs.T
            if lag < L_fut - 1:
                sc = jnp.einsum('ldr,d->lr', bundle[lag], seed_vec)
                gram = sc.T @ gram @ sc
                gram = 0.5 * (gram + gram.T)
    elif head_mode != 'full':
        raise ValueError(f'Unknown head_mode: {head_mode}')

    return tuple(bundle), tuple(heads), overlap


def _project_temporal_root(root, arm_ov, left_dims, right_dims):
    """Project dual root `(b_l, a_d, b_r)` onto orthonormal arm bundle `(b_l, bundle_rank, b_r)`."""
    out = {}
    for (l, r), val in root.items():
        b_arm = val.shape[1]
        proj = comb.contract('aib,ik->akb', val, arm_ov[:b_arm, :])
        out[l, r] = jnp.pad(
            proj,
            ((0, left_dims[l] - proj.shape[0]), (0, 0), (0, right_dims[r] - proj.shape[2])),
        )
    return out


def build_temporal_future(
    hamiltonian, bath, dt_fs, memory, *,
    observables=2, max_lags=40, stop_tol=2e-3,
    dual_arm_cap=8, dual_back_cap=8, bundle_rank=16,
    backbone_bt=True, backbone_bundle_rank=16,
    head_mode='full', elec_bt=False, seed=0,
    dual_metric='biorthogonal', dual_transform=None,
):
    """Evolve shadow observables backward under exact growing-arm T^dag.

    `dual_metric`:
      - 'biorthogonal' (default): evolve & compress dual comb in orthonormal physical basis
        `g = to_ortho @ c` (default `T_REAL`, contractive), then pull bundle back via `to_ortho`.
      - 'euclidean': naive coordinate transpose in T206 anchored coords (`to_ortho = I_3`).
    """
    if dual_metric not in ('biorthogonal', 'euclidean'):
        raise ValueError(f"dual_metric must be 'biorthogonal' or 'euclidean', got {dual_metric!r}.")
    if dual_transform is not None:
        to_ortho, to_ortho_inv = dual_transform
    elif dual_metric == 'biorthogonal':
        to_ortho, to_ortho_inv = T_REAL, T_INV
    else:
        eye3 = jnp.eye(3, dtype=jnp.float64)
        to_ortho, to_ortho_inv = eye3, eye3

    n_sites = hamiltonian.shape[0]
    L_cap = min(memory, max_lags)
    self_f, gates_206, _, rows_206, _ = t206_num.influence(
        *[jnp.asarray(bath[k]) for k in ('freq', 'rate', 'hr', 'temp')],
        dt_fs * UNIT, L_cap,
    )
    self_f, gates_phys, seed_phys, _, rows_phys = physical_maps(
        self_f, gates_206, rows_206, to_ortho=to_ortho, to_ortho_inv=to_ortho_inv,
    )

    u_adj = base.exact_unitaries(jnp.asarray(-hamiltonian), jnp.asarray([dt_fs * UNIT]))[0]
    prep_adj = electronic.prepare(u_adj, dt_fs)

    with_backbone = backbone_bt and n_sites > 1
    arm_terms = [[] for _ in range(n_sites)]
    gram_terms = [[] for _ in range(n_sites)]
    root_terms_post = [[] for _ in range(n_sites)] if with_backbone else None
    root_terms_pre = [[] for _ in range(n_sites)] if (with_backbone and elec_bt) else None
    lags_used = []

    for idx in range(observables):
        o_mat = _shadow_observable_matrix(n_sites, seed + 97 * idx)
        roots = tensor.matrix_network(o_mat)
        for s in range(n_sites - 1):
            roots[s], roots[s + 1] = t206_local.shift_right(roots[s], roots[s + 1])
        for s in range(n_sites - 1, 0, -1):
            roots[s - 1], roots[s] = t206_local.shift_left(roots[s - 1], roots[s])
        # Start with empty active dual arm (implicit e_0 tail!)
        arms = [[] for _ in range(n_sites)]

        cum, quiet, used = 0.0, 0, 0
        for step in range(max_lags):
            for s in range(n_sites):
                roots[s], arms[s] = update_tooth_adjoint(
                    roots[s], arms[s], self_f, gates_phys, seed_phys, rows_phys, dual_arm_cap, L_cap,
                )
                if s < n_sites - 1:
                    roots[s], roots[s + 1] = t206_local.shift_right(roots[s], roots[s + 1])
            for s in range(n_sites - 1, 0, -1):
                roots[s - 1], roots[s], _ = _truncate_left_bt(
                    roots[s - 1], roots[s], dual_back_cap, n_sites - s,
                )
            roots_pre = list(roots) if (with_backbone and elec_bt) else None
            roots = _apply_electronic_bt(roots, prep_adj, dual_back_cap)

            grams = _root_arm_grams(roots)
            step_norm = sum(float(jnp.trace(g)) for g in grams)
            if not math.isfinite(step_norm) or step_norm <= 0.0:
                break
            for s in range(n_sites):
                arm_terms[s].append(list(arms[s]))
                gram_terms[s].append(grams[s])
                if with_backbone:
                    root_terms_post[s].append(roots[s])
                    if elec_bt:
                        root_terms_pre[s].append(roots_pre[s])
            used += 1
            cum += step_norm
            if used >= 4 and step_norm < stop_tol * cum:
                quiet += 1
                if quiet >= 2:
                    break
            else:
                quiet = 0
        lags_used.append(used)

    L_fut = max(len(arm) for arm in arm_terms[0])
    bundles_mapped = []

    def _pack_proj(root_list, arm_ovs):
        bdims = [{0: 1}] + [{} for _ in range(n_sites - 1)] + [{3: 1}]
        for s in range(n_sites - 1):
            for r_t in root_list[s]:
                for (_, r), v in r_t.items():
                    bdims[s + 1][r] = max(bdims[s + 1].get(r, 0), v.shape[2])
        proj_roots = []
        for s in range(n_sites):
            projected = [
                _project_temporal_root(r_t, arm_ovs[s][t], bdims[s], bdims[s + 1])
                for t, r_t in enumerate(root_list[s])
            ]
            proj_roots.append({
                k: jnp.stack([item[k] for item in projected], axis=0)
                for k in projected[0]
            })
        return future.compress_backbone(proj_roots, backbone_bundle_rank, seed=seed)

    arm_ovs = []
    seed_v = seed_phys.reshape(3)
    for s in range(n_sites):
        b_phys, h_arm, arm_ov = _compress_temporal_bundle(
            arm_terms[s], gram_terms[s], L_fut, bundle_rank, seed_v, head_mode=head_mode,
        )
        b_mapped = tuple(jnp.einsum('lpr,pd->ldr', core, to_ortho) for core in b_phys)
        # Precompute suffix e_0 (= c_0) contractions for shrinking forward arms L < L_fut
        tail_e0 = [None] * (L_fut + 1)
        tail_e0[L_fut] = jnp.ones((1, 1), dtype=jnp.float64)
        for lag in range(L_fut - 1, -1, -1):
            tail_e0[lag] = b_mapped[lag][:, 0, :] @ tail_e0[lag + 1]
        bundles_mapped.append((b_mapped, h_arm, tuple(tail_e0)))
        arm_ovs.append(arm_ov)

    back_bundle = _pack_proj(root_terms_post, arm_ovs) if with_backbone else None
    back_bundle_pre = _pack_proj(root_terms_pre, arm_ovs) if (with_backbone and elec_bt) else None
    return dict(
        bundles=tuple(bundles_mapped),
        back_bundle=back_bundle,
        back_bundle_pre=back_bundle_pre,
        lags_used=lags_used,
        L_fut=L_fut,
        dual_metric=dual_metric,
    )


# ---------------------------------------------------------------------------
# 5. Unified solver: plain (verbatim T206) vs arm_bt vs full_bt
# ---------------------------------------------------------------------------

def solve(
    case, emit, *,
    arm_cap=8, backbone_cap=8, memory_lags=-1,
    metric='full_bt', observables=2, max_lags=40, stop_tol=2e-3,
    dual_arm_cap=8, dual_back_cap=8, bundle_rank=16, backbone_bundle_rank=16,
    head_mode='full', elec_bt=False, seed=0, future_bundle=None,
    dual_metric='biorthogonal', dual_transform=None,
):
    """Run temporal-response CCTEMPO with `plain` (verbatim T206), `arm_bt`, or `full_bt`."""
    if metric not in ('plain', 'arm_bt', 'full_bt'):
        raise ValueError(f'Unknown metric: {metric}')
    steps = int(round(case.t_max / case.dt_out))
    memory = steps - 1 if memory_lags == -1 else min(memory_lags, steps - 1)
    self_factor, gates, seed_core, rows, _ = t206_num.influence(
        *[jnp.asarray(case.bath[k]) for k in ('freq', 'rate', 'hr', 'temp')],
        case.dt_out * UNIT, memory,
    )

    fut = None
    if metric in ('arm_bt', 'full_bt'):
        if future_bundle is not None:
            fut = future_bundle
        else:
            fut = build_temporal_future(
                np.asarray(case.hamiltonian, dtype=np.float64), case.bath,
                float(case.dt_out), memory,
                observables=observables, max_lags=max_lags, stop_tol=stop_tol,
                dual_arm_cap=dual_arm_cap, dual_back_cap=dual_back_cap,
                bundle_rank=bundle_rank,
                backbone_bt=(metric == 'full_bt'),
                backbone_bundle_rank=backbone_bundle_rank,
                head_mode=head_mode, elec_bt=elec_bt, seed=seed,
                dual_metric=dual_metric, dual_transform=dual_transform,
            )

    roots = tensor.matrix_network(jnp.asarray(case.rho0, dtype=jnp.complex128))
    for s in range(case.n_sites - 1):
        roots[s], roots[s + 1] = t206_local.shift_right(roots[s], roots[s + 1])
    for s in range(case.n_sites - 1, 0, -1):
        roots[s - 1], roots[s] = t206_local.shift_left(roots[s - 1], roots[s])

    matrices = base.exact_unitaries(
        jnp.asarray(case.hamiltonian),
        jnp.asarray([case.dt_out * UNIT / 2, case.dt_out * UNIT]),
    )
    half = matrices[0]
    prepared = [electronic.prepare(matrices[i], case.dt_out / (2 if i == 0 else 1)) for i in range(2)]
    arms = [[seed_core] * min(steps, memory + 1) for _ in roots]

    back_bundle = fut['back_bundle'] if (fut is not None and metric == 'full_bt') else None
    back_bundle_pre = fut.get('back_bundle_pre') if (fut is not None and metric == 'full_bt' and elec_bt) else None
    arm_transfers = None
    if back_bundle_pre is not None:
        arm_transfers = [fut['bundles'][s][2][0] for s in range(case.n_sites)]

    emit(0.0, t206_local.density(roots))

    for step in range(1, steps + 1):
        roots = _apply_electronic_bt(
            roots, prepared[int(step > 1)], backbone_cap,
            back_bundle=back_bundle_pre, arm_transfers=arm_transfers,
        )
        new_transfers = [] if back_bundle is not None else None
        for s in range(case.n_sites):
            b_arm, h_arm, t_e0 = fut['bundles'][s] if fut is not None else (None, None, None)
            roots[s], arms[s], tr = update_tooth_bt(
                roots[s], arms[s], self_factor, gates, seed_core, rows, arm_cap,
                steps - step, memory,
                arm_bundle_mapped=b_arm, arm_heads=h_arm, tail_e0=t_e0,
            )
            if new_transfers is not None:
                new_transfers.append(tr)
            if s < case.n_sites - 1:
                roots[s], roots[s + 1] = t206_local.shift_right(roots[s], roots[s + 1])
        arm_transfers = new_transfers

        if back_bundle is not None:
            back_tensors, back_heads = back_bundle
            ov = {3: jnp.ones((1, 1), dtype=jnp.float64)}
            for s in range(case.n_sites - 1, 0, -1):
                bw, br = _backbone_site_reading(
                    back_tensors[s], back_heads[s], arm_transfers[s], ov, roots[s],
                )
                roots[s - 1], roots[s], ov = _truncate_left_bt(
                    roots[s - 1], roots[s], backbone_cap, case.n_sites - s,
                    back_weights=bw, back_readings=br,
                )
        else:
            for s in range(case.n_sites - 1, 0, -1):
                roots[s - 1], roots[s], _ = _truncate_left_bt(
                    roots[s - 1], roots[s], backbone_cap, case.n_sites - s,
                )
        rho = base.rotate_density(t206_local.density(roots), half)
        emit(step * case.dt_out, rho)

    return dict(
        metric=metric, memory=memory,
        lags_used=fut['lags_used'] if fut else None,
        L_fut=fut['L_fut'] if fut else None,
    )

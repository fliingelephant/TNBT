"""Symmetric 2nd-order swap-network TEBD backbone propagator for Hermitian combs.

Plugs directly into `tnbt.solver.solve(..., propagator=tebd.make_propagator(H))`
and `tnbt.future.build_future(...)`. Supports any dense N x N real-symmetric
electronic Hamiltonian via an exact N-layer odd-even swap network (forward half-step
reversing [0..N-1] -> [N-1..0], followed by reverse half-step restoring [0..N-1]),
preserving exact Hermiticity, optional trace pinning, and optional Backbone BT.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import comb, tdvp
from tnbt.gaussian import CM_TO_RAD_FS

jax.config.update('jax_enable_x64', True)


@jax.jit
def _apply_onsite_phase(root, phase):
    """Apply diagonal phase exp(-i h_s t) to ket and exp(+i h_s t) to bra of one root."""
    out = {}
    phase_c = phase.conj()
    for (l, r), val in root.items():
        ket_here = ((l >> 1) == 0) and ((r >> 1) == 1)
        bra_here = ((l & 1) == 0) and ((r & 1) == 1)
        if ket_here and not bra_here:
            out[l, r] = val * phase
        elif bra_here and not ket_here:
            out[l, r] = val * phase_c
        else:
            out[l, r] = val
    return out


@partial(jax.jit, static_argnames=('cap', 'protect_trace', 'center_right'))
def _pair_gate_swap(root_l, root_r, phi, cap, protect_trace, center_right, prefix_sites, suffix_sites):
    """Exact 2-site unitary exp(-i phi (|A><B|+|B><A|)) composed with site SWAP, then split.

    Input (root_l, root_r) holds sites (A, B) with orthogonality center on either
    root_l or root_r. Output holds swapped sites (B, A) with orthogonality center on
    root_r when center_right=True else root_l.
    """
    c = jnp.cos(phi)
    s = jnp.sin(phi)
    c2, s2, cs = c * c, s * s, c * s
    is_ = 1j * s

    # Form 2-site tensor blocks keyed by (l, m, r) of shape (b_l, a_A, a_B, b_r)
    raw = {}
    for (l, m), vl in root_l.items():
        for (m2, r), vr in root_r.items():
            if m != m2:
                continue
            raw[l, m, r] = comb.contract('lia,ajr->lijr', vl, vr)

    # Apply U = [[c, -i s], [-i s, c]] (ket) and U^* (bra), then SWAP (A <-> B)
    # After SWAP: axes (1, 2) transpose (a_A, a_B) -> (a_B, a_A), and site labels swap.
    swapped = {}

    def _sw(t):
        return jnp.swapaxes(t, 1, 2)

    # Outside-pair sectors: U = I, pure SWAP
    for q in (0, 1, 3):
        if (q, q, q) in raw:
            swapped[q, q, q] = _sw(raw[q, q, q])
    if (1, 1, 1) in swapped:
        swapped[2, 2, 2] = swapped[1, 1, 1].conj()

    # Single bra inside {A, B}: (l, r) = (0, 1), internal m=1 (bra on A), m=0 (bra on B) -> U^* = [[c, +is], [+is, c]]
    if (0, 1, 1) in raw or (0, 0, 1) in raw:
        t_a = raw[0, 1, 1]
        t_b = raw[0, 0, 1]
        new_a = c * t_a + is_ * t_b
        new_b = is_ * t_a + c * t_b
        # After swap, site B is on the left (m=1) and site A is on the right (m=0)
        swapped[0, 1, 1] = _sw(new_b)
        swapped[0, 0, 1] = _sw(new_a)
        swapped[0, 2, 2] = swapped[0, 1, 1].conj()
        swapped[0, 0, 2] = swapped[0, 0, 1].conj()

    # Single ket inside {A, B}: (l, r) = (1, 3), internal m=3 (ket on A), m=1 (ket on B) -> U = [[c, -is], [-is, c]]
    if (1, 3, 3) in raw or (1, 1, 3) in raw:
        t_a = raw[1, 3, 3]
        t_b = raw[1, 1, 3]
        new_a = c * t_a - is_ * t_b
        new_b = -is_ * t_a + c * t_b
        swapped[1, 3, 3] = _sw(new_b)
        swapped[1, 1, 3] = _sw(new_a)
        swapped[2, 3, 3] = swapped[1, 3, 3].conj()
        swapped[2, 2, 3] = swapped[1, 1, 3].conj()

    # Both ket and bra inside {A, B}: (l, r) = (0, 3)
    # m=3: |A><A|, m=0: |B><B|, m=1: |B><A| (bra on A, ket on B), m=2: |A><B| = conj(|B><A|)
    if (0, 3, 3) in raw:
        t_aa = raw[0, 3, 3]
        t_bb = raw[0, 0, 3]
        t_ba = raw[0, 1, 3]
        t_ab = t_ba.conj()
        imag_ba = t_ba.imag
        new_aa = c2 * t_aa + s2 * t_bb + 2.0 * cs * imag_ba
        new_bb = s2 * t_aa + c2 * t_bb - 2.0 * cs * imag_ba
        new_ab = 1j * cs * (t_aa - t_bb) + c2 * t_ab + s2 * t_ba
        # After SWAP: left is B, right is A -> |left><left| = new_bb, |right><right| = new_aa,
        # |right><left| (m=1) = |A><B| = new_ab
        swapped[0, 3, 3] = _sw(new_bb)
        swapped[0, 0, 3] = _sw(new_aa)
        swapped[0, 1, 3] = _sw(new_ab)
        swapped[0, 2, 3] = swapped[0, 1, 3].conj()

    # Group by middle charge m in {0, 1, 3} and split via SVD / trace-pinned cut
    new_l, new_r = {}, {}
    for m in (0, 1, 3):
        left_keys = sorted({l for (l, mm, _) in swapped if mm == m})
        right_keys = sorted({r for (_, mm, r) in swapped if mm == m})
        if not left_keys or not right_keys:
            continue
        real_bond = m in (0, 3)
        # Build block matrix M[(l, a_B), (a_A, r)]
        # Pack rows by l, cols by r (Hermitian real packing when m in (0, 3))
        b_l_dims = {l: swapped[l, m, right_keys[0]].shape[0] for l in left_keys}
        b_r_dims = {r: swapped[left_keys[0], m, r].shape[3] for r in right_keys}
        a_left = swapped[left_keys[0], m, right_keys[0]].shape[1]
        a_right = swapped[left_keys[0], m, right_keys[0]].shape[2]

        # Build full matrix over (l, a_left) x (a_right, r)
        # Note: for m=0, left_keys=[0] (real), right_keys subset of {0,1,2,3} (Hermitian-paired 1<->2);
        # for m=3, left_keys subset of {0,1,2,3} (Hermitian-paired 1<->2), right_keys=[3] (real);
        # for m=1, left_keys subset of {0,1}, right_keys subset of {1,3} (complex).
        if m == 0:
            # Rows: (0, b_l, a_left) strictly real; Cols: packed over (0, r) with (0,1)<->(0,2) paired -> real matrix
            cols_blocks = {
                (0, r): swapped[0, 0, r].reshape(b_l_dims[0] * a_left, a_right * b_r_dims[r])
                for r in right_keys
            }
            mat, col_layout, col_inv = comb._pack(cols_blocks, 1, real=True)
            if center_right:
                if protect_trace:
                    r_t, q_lt = comb.cut(mat.T, cap=cap, pin_zero=True)
                    q_l, r_fac = q_lt.T, r_t.T
                else:
                    r_t, q_lt = comb.svd_right(mat.T, cap)
                    q_l, r_fac = q_lt.T, r_t.T
            else:
                rotate_trace = protect_trace and ((0, 0) in cols_blocks) and ((0, 3) in cols_blocks)
                if rotate_trace:
                    offset = 0
                    for rk, sz, pr in col_layout:
                        if rk == (0, 3):
                            pop_col = offset
                        offset += sz * (2 if pr else 1)
                    sites_f = jnp.asarray(suffix_sites, dtype=jnp.float64)
                    sine = jnp.sqrt(1.0 / sites_f)
                    cosine = jnp.sqrt((sites_f - 1.0) / sites_f)
                    mat = comb._givens(mat, pop_col, cosine, sine, 1)
                if protect_trace:
                    q_l, r_fac = comb.cut(mat, cap=cap, pin_zero=True)
                else:
                    q_l, r_fac = comb.svd_right(mat, cap)
                if rotate_trace:
                    r_fac = comb._givens(r_fac, pop_col, cosine, -sine, 1)
            rank = q_l.shape[1]
            new_l[0, 0] = q_l.reshape(b_l_dims[0], a_left, rank)
            for (_, r), blk in comb._unpack(r_fac, col_layout, 1, col_inv).items():
                blk3 = blk.reshape(rank, a_right, b_r_dims[r])
                new_r[0, r] = blk3
                if r == 1:
                    new_r[0, 2] = blk3.conj()

        elif m == 3:
            # Rows: packed over (l, 3) with (1,3)<->(2,3) paired -> real matrix; Cols: (a_right, b_r) strictly real
            rows_blocks = {
                (l, 3): swapped[l, 3, 3].reshape(b_l_dims[l] * a_left, a_right * b_r_dims[3])
                for l in left_keys
            }
            mat, row_layout, row_inv = comb._pack(rows_blocks, 0, real=True)
            if center_right:
                rotate_trace = protect_trace and ((0, 3) in rows_blocks) and ((3, 3) in rows_blocks)
                if rotate_trace:
                    offset = 0
                    for lk, sz, pr in row_layout:
                        if lk == (3, 3):
                            prefix_row = offset
                        offset += sz * (2 if pr else 1)
                    sites_f = jnp.asarray(prefix_sites, dtype=jnp.float64)
                    sine = jnp.sqrt(1.0 / sites_f)
                    cosine = jnp.sqrt((sites_f - 1.0) / sites_f)
                    mat = comb._givens(mat, prefix_row, sine, cosine, 0)
                if protect_trace:
                    r_t, q_lt = comb.cut(mat.T, cap=cap, pin_zero=True)
                    q_l, r_fac = q_lt.T, r_t.T
                else:
                    r_t, q_lt = comb.svd_right(mat.T, cap)
                    q_l, r_fac = q_lt.T, r_t.T
                if rotate_trace:
                    q_l = comb._givens(q_l, prefix_row, sine, -cosine, 0)
            else:
                if protect_trace:
                    q_l, r_fac = comb.cut(mat, cap=cap, pin_zero=True)
                else:
                    q_l, r_fac = comb.svd_right(mat, cap)
            rank = q_l.shape[1]
            for (l, _), blk in comb._unpack(q_l, row_layout, 0, row_inv).items():
                blk3 = blk.reshape(b_l_dims[l], a_left, rank)
                new_l[l, 3] = blk3
                if l == 1:
                    new_l[2, 3] = blk3.conj()
            new_r[3, 3] = r_fac.reshape(rank, a_right, b_r_dims[3])

        else:
            # m == 1 (complex; m == 2 is exact conjugate)
            row_offsets, row_list = [], []
            for l in left_keys:
                row_blocks = [
                    swapped[l, 1, r].reshape(b_l_dims[l] * a_left, a_right * b_r_dims[r])
                    for r in right_keys
                ]
                row_list.append(jnp.concatenate(row_blocks, axis=1))
                row_offsets.append((l, b_l_dims[l] * a_left))
            mat = jnp.concatenate(row_list, axis=0)
            if center_right:
                r_t, q_lt = comb.svd_right(mat.T.conj(), cap)
                q_l, r_fac = q_lt.T.conj(), r_t.T.conj()
            else:
                q_l, r_fac = comb.svd_right(mat, cap)
            rank = q_l.shape[1]
            off = 0
            for l, sz in row_offsets:
                blk = q_l[off:off + sz].reshape(b_l_dims[l], a_left, rank)
                new_l[l, 1] = blk
                new_l[comb.SWAP[l], 2] = blk.conj()
                off += sz
            off = 0
            for r in right_keys:
                sz = a_right * b_r_dims[r]
                blk = r_fac[:, off:off + sz].reshape(rank, a_right, b_r_dims[r])
                new_r[1, r] = blk
                new_r[2, comb.SWAP[r]] = blk.conj()
                off += sz

    return new_l, new_r


def _odd_even_swap_schedule(n):
    """Return N layers of adjacent pairs that reverse [0..N-1] -> [N-1..0], touching every pair once."""
    perm = list(range(n))
    layers = []
    for layer in range(n):
        start = layer % 2
        pairs = []
        for s in range(start, n - 1, 2):
            i, j = perm[s], perm[s + 1]
            pairs.append((s, i, j))
            perm[s], perm[s + 1] = j, i
        layers.append(tuple(pairs))
    assert perm == list(range(n - 1, -1, -1))
    return tuple(layers)


def make_propagator(
    hamiltonian,
    *,
    n_substeps=1,
    protect_trace=True,
    bt_slack=2,
):
    """Build a pluggable 2nd-order swap-network TEBD backbone propagator for `hamiltonian` (cm^-1).

    When `back_bundle` and `arm_transfers` are passed, uses `cap + bt_slack` during the
    permuted swap layers and compresses every canonical bond back to `cap` via exact
    Backbone Balanced Truncation on the final R->L sweep.
    """
    h = np.asarray(hamiltonian, dtype=np.float64)
    n = h.shape[0]
    h_shift = h - (np.trace(h) / n) * np.eye(n, dtype=np.float64)
    diag_rad = h_shift.diagonal() * CM_TO_RAD_FS
    off_rad = h_shift * CM_TO_RAD_FS
    fwd_layers = _odd_even_swap_schedule(n)
    bwd_layers = tuple(
        tuple((s, j, i) for (s, i, j) in reversed(layer))
        for layer in reversed(fwd_layers)
    )
    idx_arr = [jnp.asarray(i, dtype=jnp.int64) for i in range(n + 1)]

    def _move_center(roots, cur, target):
        while cur < target:
            roots[cur], roots[cur + 1] = comb.shift_right(
                roots[cur], roots[cur + 1], protect_trace=protect_trace, prefix_sites=idx_arr[cur + 1],
            )
            cur += 1
        while cur > target:
            roots[cur - 1], roots[cur] = comb.shift_left(
                roots[cur - 1], roots[cur], protect_trace=protect_trace, suffix_sites=idx_arr[n - cur],
            )
            cur -= 1
        return cur

    def propagate(roots, duration_fs, center, cap, *, back_bundle=None, arm_transfers=None):
        roots = list(roots)
        if n == 1:
            return roots
        use_bt = back_bundle is not None and arm_transfers is not None
        back_tensors, back_heads = back_bundle if use_bt else (None, None)
        swap_cap = cap + bt_slack if use_bt else cap

        sub_dt = float(duration_fs) / float(n_substeps)
        half_dt = 0.5 * sub_dt
        half_phases = [jnp.exp(-1j * jnp.asarray(diag_rad[s] * half_dt, dtype=jnp.float64)) for s in range(n)]

        cur = center
        for _ in range(n_substeps):
            for s in range(n):
                roots[s] = _apply_onsite_phase(roots[s], half_phases[s])

            # Forward odd-even swap network: [0..N-1] -> [N-1..0] (L->R sweeps)
            for layer in fwd_layers:
                for s, i, j in layer:
                    cur = _move_center(roots, cur, s)
                    phi = jnp.asarray(off_rad[i, j] * half_dt, dtype=jnp.float64)
                    roots[s], roots[s + 1] = _pair_gate_swap(
                        roots[s], roots[s + 1], phi, swap_cap, protect_trace, True,
                        idx_arr[s + 1], idx_arr[n - (s + 1)],
                    )
                    cur = s + 1

            # Reverse odd-even swap network: [N-1..0] -> [0..N-1] (R->L sweeps)
            for layer in bwd_layers:
                for s, i, j in layer:
                    cur = _move_center(roots, cur, s + 1)
                    phi = jnp.asarray(off_rad[i, j] * half_dt, dtype=jnp.float64)
                    roots[s], roots[s + 1] = _pair_gate_swap(
                        roots[s], roots[s + 1], phi, swap_cap, protect_trace, False,
                        idx_arr[s + 1], idx_arr[n - (s + 1)],
                    )
                    cur = s

            for s in range(n):
                roots[s] = _apply_onsite_phase(roots[s], half_phases[s])

            if use_bt:
                cur = _move_center(roots, cur, n - 1)
                transfer_back = {3: jnp.ones((1, 1), dtype=jnp.float64)}
                for s in range(n - 1, 0, -1):
                    reading, weights = tdvp._backbone_step_prep(
                        back_tensors[s], back_heads[s], arm_transfers[s], transfer_back,
                    )
                    bond, roots[s] = comb.split_left(
                        roots[s], cap=cap, protect_trace=protect_trace,
                        suffix_sites=idx_arr[n - s], weights=weights,
                    )
                    transfer_back = tdvp._backbone_carry(reading, roots[s])
                    roots[s - 1] = comb.absorb_right(roots[s - 1], bond)
                cur = 0
            else:
                cur = _move_center(roots, cur, 0)

        return roots

    return propagate

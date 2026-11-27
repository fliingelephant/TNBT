"""Topology-independent 2nd-order odd-even swap-network TEBD driver.

Zero imports from `tnbt.tn.*`: concrete TN representations (such as `comb_1ex`) supply
local phase/pair-swap and canonicalization hooks into `make_swap_propagator`.
"""
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)


def odd_even_swap_schedule(n):
    """Return `n` odd-even adjacent-pair layers reversing `(0..n-1)` so every pair meets once."""
    perm = list(range(n))
    layers = []
    for layer in range(n):
        pairs = []
        for s in range(layer % 2, n - 1, 2):
            i, j = perm[s], perm[s + 1]
            pairs.append((s, i, j))
            perm[s], perm[s + 1] = j, i
        layers.append(tuple(pairs))
    assert perm == list(range(n - 1, -1, -1))
    return tuple(layers)


def coupling_layers(n, off_rad):
    """Build minimal `(fwd_layers, bwd_layers, uses_swap)` from the non-zero off-diagonal coupling graph."""
    if n <= 1:
        return (), (), False
    off = abs(off_rad)
    has_nn = any(float(off[s, s + 1]) > 0.0 or float(off[s + 1, s]) > 0.0 for s in range(n - 1))
    has_lr = any(
        float(off[i, j]) > 0.0
        for i in range(n) for j in range(n) if abs(i - j) > 1
    )
    if not has_nn and not has_lr:
        return (), (), False
    if not has_lr:
        even = tuple((s, s, s + 1) for s in range(0, n - 1, 2) if float(off[s, s + 1]) > 0.0 or float(off[s + 1, s]) > 0.0)
        odd = tuple((s, s, s + 1) for s in range(1, n - 1, 2) if float(off[s, s + 1]) > 0.0 or float(off[s + 1, s]) > 0.0)
        fwd = tuple(layer for layer in (even, odd) if layer)
        bwd = tuple(tuple(reversed(layer)) for layer in reversed(fwd))
        return fwd, bwd, False
    fwd = odd_even_swap_schedule(n)
    bwd = tuple(tuple((s, j, i) for (s, i, j) in reversed(layer)) for layer in reversed(fwd))
    return fwd, bwd, True


def make_swap_propagator(
    n_sites,
    *,
    diag_rad,
    off_rad,
    apply_onsite,
    apply_pair,
    shift_right,
    shift_left,
    split_left,
    absorb_right,
    backbone_prep,
    backbone_carry,
    init_back_carry_fn=None,
    n_substeps=1,
    slack=2,
):
    """Build a 2nd-order TEBD propagator using minimal coupling-graph layers (diagonal / NN / swap)."""
    fwd_layers, bwd_layers, uses_swap = coupling_layers(n_sites, off_rad)
    idx_arr = [jnp.asarray(i, dtype=jnp.int64) for i in range(n_sites + 1)]

    def _move_center(roots, cur, target, exact):
        while cur < target:
            roots[cur], roots[cur + 1] = shift_right(
                roots[cur], roots[cur + 1], exact=exact, prefix_sites=idx_arr[cur + 1],
            )
            cur += 1
        while cur > target:
            roots[cur - 1], roots[cur] = shift_left(
                roots[cur - 1], roots[cur], exact=exact, suffix_sites=idx_arr[n_sites - cur],
            )
            cur -= 1
        return cur

    def propagate(roots, duration_fs, center, cap, *, exact='e0', back_bundle=None, arm_transfers=None):
        roots = list(roots)
        if n_sites == 1:
            return roots
        use_bt = back_bundle is not None and arm_transfers is not None
        back_tensors, back_heads = back_bundle if use_bt else (None, None)
        swap_cap = cap + slack

        sub_dt = float(duration_fs) / float(n_substeps)
        half_dt = 0.5 * sub_dt
        half_phases = [
            jnp.exp(-1j * jnp.asarray(diag_rad[s] * half_dt, dtype=jnp.float64))
            for s in range(n_sites)
        ]

        cur = center
        for _ in range(n_substeps):
            for s in range(n_sites):
                roots[s] = apply_onsite(roots[s], half_phases[s])
            for layer in fwd_layers:
                for s, i, j in layer:
                    cur = _move_center(roots, cur, s, exact)
                    phi = jnp.asarray(off_rad[i, j] * half_dt)
                    roots[s], roots[s + 1] = apply_pair(
                        roots[s], roots[s + 1], phi, swap_cap, exact, True,
                        idx_arr[s + 1], idx_arr[n_sites - (s + 1)], uses_swap,
                    )
                    cur = s + 1
            for layer in bwd_layers:
                for s, i, j in layer:
                    cur = _move_center(roots, cur, s + 1, exact)
                    phi = jnp.asarray(off_rad[i, j] * half_dt)
                    roots[s], roots[s + 1] = apply_pair(
                        roots[s], roots[s + 1], phi, swap_cap, exact, False,
                        idx_arr[s + 1], idx_arr[n_sites - (s + 1)], uses_swap,
                    )
                    cur = s
            for s in range(n_sites):
                roots[s] = apply_onsite(roots[s], half_phases[s])

            if fwd_layers and (use_bt or slack > 0):
                cur = _move_center(roots, cur, n_sites - 1, exact)
                transfer_back = init_back_carry_fn() if use_bt else None
                for s in range(n_sites - 1, 0, -1):
                    if use_bt:
                        reading, weights = backbone_prep(
                            back_tensors[s], back_heads[s], arm_transfers[s], transfer_back,
                        )
                    else:
                        weights = None
                    bond, roots[s] = split_left(
                        roots[s], cap=cap, exact=exact,
                        suffix_sites=idx_arr[n_sites - s], weights=weights,
                    )
                    if use_bt:
                        transfer_back = backbone_carry(reading, roots[s])
                    roots[s - 1] = absorb_right(roots[s - 1], bond)
                cur = 0
            elif fwd_layers:
                cur = _move_center(roots, cur, 0, exact)

        return roots

    return propagate

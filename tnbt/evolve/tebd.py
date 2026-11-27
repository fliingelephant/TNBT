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


def sweep_swap(
    roots,
    duration_fs,
    center,
    cap,
    *,
    diag_rad,
    off_rad,
    fwd_layers,
    bwd_layers,
    uses_swap,
    apply_onsite_fn,
    apply_pair_fn,
    shift_right_fn,
    shift_left_fn,
    split_left_fn,
    absorb_right_fn,
    init_back_carry_fn=None,
    prep_weight_fn=None,
    carry_back_fn=None,
    n_substeps=1,
    slack=2,
):
    """Topology-independent 2nd-order TEBD sweep using minimal coupling-graph layers.

    Always leaves the orthogonality center at site 0.
    """
    n_sites = len(roots)
    roots = list(roots)
    if n_sites == 1:
        phase = jnp.exp(-1j * jnp.asarray(diag_rad[0] * float(duration_fs), dtype=jnp.float64))
        roots[0] = apply_onsite_fn(roots[0], phase)
        return roots

    def _move_center(cur, target):
        while cur < target:
            roots[cur], roots[cur + 1] = shift_right_fn(cur, roots[cur], roots[cur + 1])
            cur += 1
        while cur > target:
            roots[cur - 1], roots[cur] = shift_left_fn(cur, roots[cur - 1], roots[cur])
            cur -= 1
        return cur

    use_bt = prep_weight_fn is not None and carry_back_fn is not None and init_back_carry_fn is not None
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
            roots[s] = apply_onsite_fn(roots[s], half_phases[s])
        for layer in fwd_layers:
            for s, i, j in layer:
                cur = _move_center(cur, s)
                phi = jnp.asarray(off_rad[i, j] * half_dt)
                roots[s], roots[s + 1] = apply_pair_fn(
                    s, roots[s], roots[s + 1], phi, swap_cap, True, uses_swap,
                )
                cur = s + 1
        for layer in bwd_layers:
            for s, i, j in layer:
                cur = _move_center(cur, s + 1)
                phi = jnp.asarray(off_rad[i, j] * half_dt)
                roots[s], roots[s + 1] = apply_pair_fn(
                    s, roots[s], roots[s + 1], phi, swap_cap, False, uses_swap,
                )
                cur = s
        for s in range(n_sites):
            roots[s] = apply_onsite_fn(roots[s], half_phases[s])

        if fwd_layers and (use_bt or slack > 0):
            cur = _move_center(cur, n_sites - 1)
            transfer_back = init_back_carry_fn() if use_bt else None
            for s in range(n_sites - 1, 0, -1):
                if use_bt:
                    reading, weights = prep_weight_fn(s, transfer_back)
                else:
                    weights = None
                bond, roots[s] = split_left_fn(s, roots[s], cap, weights)
                if use_bt:
                    transfer_back = carry_back_fn(reading, roots[s])
                roots[s - 1] = absorb_right_fn(roots[s - 1], bond)
            cur = 0
        else:
            cur = _move_center(cur, 0)

    return roots

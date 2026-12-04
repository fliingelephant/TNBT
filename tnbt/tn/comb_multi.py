"""Multi-exciton `(nk, nb)` complex comb TN, 1-site TDVP+CBE, BT, and 2DES spectroscopy."""
from functools import lru_cache, partial
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from tnbt import bath as bath_mod, bt
from tnbt.basis import normalized_maps
from tnbt.optical_memory import balanced_ranges, tree_nbytes
from tnbt.tn import arm as arm_ops, comb, sector_sweep
from tnbt.tn.comb import bond_storage as _bond_storage


def _embed(array, shape):
    """Reserve trailing dimensions without dropping pulse support or changing leading batch axes."""
    tail = tuple((0, max(0, n - m)) for n, m in zip(shape, array.shape[-len(shape):]))
    return jnp.pad(array, ((0, 0),) * (array.ndim - len(shape)) + tail) if any(p[1] for p in tail) else array


def _local_charge(l, r):
    return 2 * (r[0] - l[0]) + (r[1] - l[1])


# ---------------------------------------------------------------------------
# 1. Sector state builders, dipole kicks, and canonicalization
# ---------------------------------------------------------------------------

def vacuum_network(n_sites, value=1.0, *, dtype=None):
    dtype = jnp.result_type(value, 0j) if dtype is None else dtype
    one = jnp.ones((1, 1, 1), dtype=dtype)
    val = jnp.asarray(value, dtype=dtype).reshape(1, 1, 1)
    return [{((0, 0), (0, 0)): (val if s == 0 else one)} for s in range(n_sites)]


def identity_network(n_sites, n_ex=1, *, dtype=complex):
    one = jnp.ones((1, 1, 1), dtype=dtype)
    roots = []
    for s in range(n_sites):
        root = {}
        rem = n_sites - 1 - s
        for k in range(max(0, n_ex - rem - 1), min(n_ex, s) + 1):
            if k <= n_ex and n_ex - k <= rem:
                root[(k, k), (k, k)] = one
            if k + 1 <= n_ex and n_ex - (k + 1) <= rem:
                root[(k, k), (k + 1, k + 1)] = one
        roots.append(root)
    return roots


def initial_arms(site_dims, init_vec=None):
    return arm_ops.initial_arms(site_dims, len(site_dims), init_vec=init_vec, stacked=True)


def adjoint_roots(roots):
    return [
        {((l[1], l[0]), (r[1], r[0])): val.conj() for (l, r), val in root.items()}
        for root in roots
    ]


def adjoint_state(roots, arms):
    return adjoint_roots(roots), [arm.conj() for arm in arms]


@partial(jax.jit, static_argnames=('layout',))
def _kick_site(root, amplitude, *, layout):
    result = {}
    for key, shape, entries in layout:
        source = root[entries[0][0]]
        block = jnp.zeros(source.shape[:-3] + shape, dtype=jnp.result_type(source, amplitude))
        for old, left, right, acted in entries:
            value = root[old]
            if acted:
                value = amplitude * value
            size_l, _, size_r = value.shape[-3:]
            block = block.at[..., left:left + size_l, :, right:right + size_r].set(value)
        result[key] = block
    return result


def _kick(roots, mu, create=True, *, leg):
    """Apply a hard-core dipole MPO; its two virtual states count pulse insertion."""
    n = len(roots)
    delta = 1 if create else -1
    target = next(iter(roots[-1]))[1][leg] + delta
    if target < 0:
        raise ValueError('Cannot lower an empty excitation sector.')
    mu = jnp.asarray(mu)
    amplitude = mu if create == (leg == 0) else mu.conj()

    support = [{(0, 0): 1}]
    support += [{r: core.shape[-1] for (_, r), core in site.items()} for site in roots]
    offsets, widths = [], []
    for site, bond in enumerate(support):
        locations, sizes = {}, {}
        insertions = (0,) if site == 0 else ((1,) if site == n else (0, 1))
        for inserted in insertions:
            for q, dim in sorted(bond.items()):
                count = q[leg] + inserted * delta
                if max(0, target - (n - site)) <= count <= min(target, site):
                    out = (q[0], count) if leg else (count, q[1])
                    offset = sizes.get(out, 0)
                    locations[inserted, q] = (out, offset)
                    sizes[out] = offset + dim
        offsets.append(locations)
        widths.append(sizes)

    result = []
    for s, site in enumerate(roots):
        blocks = {}
        dim = next(iter(site.values())).shape[-2]
        for key in site:
            l, r = key
            for before, after in ((0, 0), (1, 1), (0, 1)):
                left, right = offsets[s].get((before, l)), offsets[s + 1].get((after, r))
                if left is None or right is None:
                    continue
                ql, ol = left
                qr, org = right
                if qr[leg] - ql[leg] in (0, 1):
                    blocks.setdefault((ql, qr), []).append((key, ol, org, before != after))
        layout = tuple((k, (widths[s][k[0]], dim, widths[s + 1][k[1]]), tuple(entries))
                       for k, entries in sorted(blocks.items()))
        result.append(_kick_site(site, amplitude[s], layout=layout))
    return result


kick_ket = partial(_kick, leg=0)
kick_bra = partial(_kick, leg=1)


@lru_cache(maxsize=64)
def _identity_weights(n, n_ex):
    """One Schmidt direction per diagonal charge of the restricted sector identity.

    On a side of length L containing k excitations, the empty and occupied
    parent blocks have amplitudes sqrt((L-k)/L) and sqrt(k/L). Every parent
    stores its own normalized partial identity in its first live coordinate.
    """
    k = np.arange(n_ex + 1)
    occupied = np.minimum(k / np.arange(1, n + 1)[:, None], 1.)
    return np.sqrt(np.stack((1 - occupied, occupied), axis=-1))


@jax.jit
def _identity_leg(row, weights, live):
    live = live & jnp.any(row != 0, axis=-1)
    return live, weights[..., None] * (row * live[..., None])[..., None, None, :]


@jax.jit
def _identity_cuts(rows, weights):
    left, right = [], []
    prefix = suffix = True
    for s in range(len(rows)):
        # split_right factors Mᴴ and split_left factors M.
        prefix, l = _identity_leg(rows[s].conj(), weights[s], prefix)
        suffix, r = _identity_leg(rows[-1-s], weights[s, ::-1], suffix)
        left.append(l)
        right.append(r)
    return tuple(zip(left, reversed(right)))


def ensure_sectors(roots):
    n = len(roots)
    n_k = max(r[0] for _, r in roots[-1])
    n_b = max(r[1] for _, r in roots[-1])
    bonds = []
    for s in range(n + 1):
        rem = n - s
        bd = {}
        for nk in range(max(0, n_k - rem), min(n_k, s) + 1):
            for nb in range(max(0, n_b - rem), min(n_b, s) + 1):
                bd[nk, nb] = 1
        bonds.append(bd)
    for s in range(n):
        for (l, r), v in roots[s].items():
            if l in bonds[s] and r in bonds[s + 1]:
                bonds[s][l] = max(bonds[s][l], v.shape[-3])
                bonds[s + 1][r] = max(bonds[s + 1][r], v.shape[-1])
    out = []
    for s in range(n):
        sample = next(iter(roots[s].values()))
        b_arm = sample.shape[-2]
        root = {}
        for l, dl in bonds[s].items():
            for r, dr in bonds[s + 1].items():
                if r[0] - l[0] in (0, 1) and r[1] - l[1] in (0, 1):
                    if (l, r) in roots[s]:
                        v = roots[s][l, r]
                        root[l, r] = _embed(v, (dl, b_arm, dr))
                    else:
                        root[l, r] = jnp.zeros((*sample.shape[:-3], dl, b_arm, dr), dtype=sample.dtype)
        out.append(root)
    return out


def arm_widths(roots):
    """Physical row dimensions of the fixed arm maps at an electronic step."""
    return tuple(next(iter(site.values())).shape[-2] for site in roots)


@lru_cache(maxsize=None)
def _physical_plan(widths, sector, budget):
    """Compute shared cut geometry from the active rows of the current bath isometries."""
    def plan(arms):
        masks = tuple(mask[:w] for w, mask in zip(widths, comb.arm_support(arms)))
        ambient = tuple(min(w, a.shape[-2] ** len(a)) for w, a in zip(widths, arms))
        return comb.physical_sides(ambient, masks, sector, budget)
    return jax.jit(jax.vmap(plan))


def canonicalize(roots, cap=math.inf, *, storage=(), arm_dims=None, identities=None):
    """Admit a pulse losslessly at site zero. Unoccupied static slots are zero."""
    panel, cuts = jax.tree.map(lambda x: jnp.asarray(x)[None], (roots, identities))
    packed = sector_sweep.canonicalize(panel, cuts, cap=cap, storage=storage, arm_dims=arm_dims)
    return jax.tree.map(lambda a: a[0], packed.unpack())


@partial(jax.jit, static_argnames=('charges',))
def enter_arm(root, charges):
    factors, centers = {}, []
    for ch in charges:
        keys = sorted(k for k in root if _local_charge(*k) == ch)
        pieces = [root[k].transpose(0, 2, 1).reshape(-1, root[k].shape[1]) for k in keys]
        q_mat, r_mat = bt.qr(jnp.concatenate(pieces, axis=0))
        off = 0
        for k, piece in zip(keys, pieces):
            nr = piece.shape[0]
            factors[k] = q_mat[off:off + nr]
            off += nr
        centers.append(r_mat)
    return factors, tuple(centers)


@partial(jax.jit, static_argnames=('charges',))
def leave_arm(root, factors, centers, charges, population=None):
    cur = dict(zip(charges, centers))
    out = {}
    for k, factor in factors.items():
        cen = cur[_local_charge(*k)]
        mat = factor @ cen
        if population is not None and _local_charge(*k) in (0, 3):
            # On a diagonal branch the physical trace is unchanged by the gate.
            # Assemble its dependent coefficient directly in the outgoing arm
            # frame; passing this small action through the entrance QR loses it.
            (before, old_scale), (after, new_scale) = population
            row = after[:cen.shape[1]]
            pivot = jnp.argmax(bt._component_size(row))
            active = row[pivot] != 0
            value = jnp.einsum('aib,i->ab', root[k], before[:root[k].shape[1]]).ravel()
            value = _restore_scale(value, jnp.where(active, old_scale - new_scale, 0.))
            rest = mat @ row.at[pivot].set(0)
            dependent = (value - rest) / jnp.where(active, row[pivot], 1.)
            mat = mat.at[:, pivot].set(jnp.where(active, dependent, mat[:, pivot]))
        live = jnp.any(root[k] != 0, axis=1, keepdims=True)
        out[k] = jnp.where(live, mat.reshape(root[k].shape[0], root[k].shape[2], cen.shape[-1]).transpose(0, 2, 1), 0)
    return out


def _gate_arm(root, arm, gates, bundle, heads, trace, s, si, identity, *, cap, mode, charges):
    factors, centers = enter_arm(root, charges)
    centers, cores, transfer, _ = arm_ops._advance_gaussian_arm_jit(
        centers, arm, gates, charges, cap, bundle, heads, mode, trace, s, si, hermitian=False,
    )
    target = _arm_trace_row(cores, identity[1]) if identity is not None else None
    population = (identity[0], target) if identity is not None and identity[0] is not None else None
    return leave_arm(root, factors, centers, charges, population), cores, transfer, target


def update_arm(root, arm, gates, cap=16, *, bundle=None, heads=None,
               exact='e0', metric=None, batched=False, identity=None):
    charges = tuple(sorted({_local_charge(l, r) for l, r in root}))
    mode, vec = arm_ops._split_exact_arg(exact)
    s, si = normalized_maps(metric, arm.shape[-4])
    operation = _kernel(_gate_arm, batched, (0, 0, None, None, None, None, None, None,
                                              None if identity is None else (0, None)),
                        cap=cap, mode=mode, charges=charges)
    return operation(root, arm, gates, bundle, heads, vec, s, si, identity)


# ---------------------------------------------------------------------------
# 2. Complex MPO & 1-site TDVP + square-root CBE (delegated to `evolve.tdvp`)
# ---------------------------------------------------------------------------

def build_mpo(hamiltonian, tol=None, *, site_energy_shifts=None):
    """Share the hopping automaton across draws with distinct onsite coefficients."""
    h = np.asarray(hamiltonian)
    shifts = None if site_energy_shifts is None else jnp.asarray(site_energy_shifts)
    energy_dtype = np.result_type(h, 1.) if shifts is None else np.result_type(h, shifts.dtype, 1.)
    h = h.astype(energy_dtype, copy=False)
    n = h.shape[0]
    onsite = jnp.asarray(h.diagonal())
    if shifts is not None:
        onsite = onsite + shifts
    onsite = onsite * bath_mod.CM_TO_RAD_FS
    one = jnp.ones((1, 1), dtype=energy_dtype)
    factors = comb.hopping_mpo_factors(h * bath_mod.CM_TO_RAD_FS, tol=tol)
    width = max(right for _, right, *_ in factors)
    sites = []
    for s, (r_prev, r_next, start, passed, finish) in enumerate(factors):
        w = {}
        if s < n - 1:
            w[0, 0] = one
        if s > 0:
            w[3, 3] = one
        w[0, 3] = onsite[..., s, None, None]
        if r_prev > 0:
            end = jnp.asarray(np.pad(finish, ((0, width - r_prev), (0, 0))), dtype=energy_dtype)
            w[2, 3], w[1, 3] = end, end.conj()
        if r_next > 0:
            begin = jnp.asarray(np.pad(start, ((0, 0), (0, width - r_next))), dtype=energy_dtype)
            w[0, 2], w[0, 1] = begin, begin.conj()
            if r_prev > 0:
                middle = jnp.asarray(np.pad(passed, ((0, width - r_prev), (0, width - r_next))), dtype=energy_dtype)
                w[2, 2], w[1, 1] = middle, middle.conj()
        sites.append(w)
    return tuple(sites)


@jax.jit
def _arm_trace_row(chain, covector):
    """Physical evaluation row in the incoming arm coordinates, with its log norm."""
    dtype = jnp.result_type(chain, *jax.tree.leaves(covector))
    tip = jnp.eye(1, chain.shape[-1], dtype=dtype)[0]
    initial = (tip, jnp.zeros((), tip.real.dtype))
    if not len(chain):
        return initial
    rows = None if covector is None else jnp.broadcast_to(covector.conj(), chain.shape[:1] + chain.shape[2:3])

    def contract(carry, pair):
        v, exponent = carry
        core, row = pair
        v = core[:, 0] @ v if row is None else (core @ v) @ row
        unit, norm = bt.unit_norm(v)
        return (unit, exponent + jnp.log(norm)), None

    return lax.scan(contract, initial, (chain, rows), reverse=True)[0]


@lru_cache(maxsize=None)
def _kernel(fn, batched, axes, out_axes=0, **options):
    """Lift over independent states. Each numerical kernel owns its JIT so a
    charge layout never recompiles the linear algebra inside an entire sweep."""
    operation = partial(fn, **options)
    return jax.vmap(operation, in_axes=axes, out_axes=out_axes, axis_name='trajectory') if batched else operation


def apply_tdvp(roots, mpo, duration_fs, center, cap=16, *, probes, k_exp=2, krylov_dim=6,
               back_bundle=None, arm_transfers=None, batched=False, spaces=None, identities=None):
    """Advance a sector from its external charge blocks."""
    if not batched:
        roots, spaces, identities, arm_transfers = jax.tree.map(
            lambda x: jnp.asarray(x)[None], (roots, spaces, identities, arm_transfers))
    state = sector_sweep.Backbone.pack(roots)
    prepared = sector_sweep.prepare(mpo, probes, back_bundle, sector=state.sector)
    state = sector_sweep.apply(state, mpo, duration_fs, center, cap, probes=probes, k_exp=k_exp,
                               krylov_dim=krylov_dim, spaces=spaces, identities=identities,
                               overlaps=arm_transfers, prepared=prepared)
    result = state.unpack()
    return result if batched else jax.tree.map(lambda x: x[0], result)


def _restore_scale(value, log_scale):
    """Combine the physical exponent with the magnitude before exponentiating."""
    size = bt._component_size(value)
    unit = value / jnp.where(size == 0, 1, size)
    return unit * jnp.exp(jnp.log(size) + log_scale)


@jax.jit
def _scaled_arm_overlap(bra_arm, ket_arm, metric_mats, log_scale):
    ov = jnp.zeros((bra_arm.shape[1], ket_arm.shape[1]), dtype=jnp.result_type(bra_arm, ket_arm)).at[0, 0].set(1)
    log_scale = jnp.asarray(log_scale, ov.real.dtype)
    if not len(bra_arm):
        return ov, log_scale
    if metric_mats is not None:
        sub = 'pq,mlqr->mlpr' if metric_mats.ndim == 2 else 'mpq,mlqr->mlpr'
        ket_arm = jnp.einsum(sub, metric_mats, ket_arm)

    def step(carry, data):
        env, exponent = carry
        bra, ket = data
        bra, bscale = bt.scale_factors(bra)
        ket, kscale = bt.scale_factors(ket)
        val = jnp.einsum('bdk,adk->ba', bra.conj(), jnp.einsum('adr,kr->adk', ket, env))
        val, scale = bt.scale_factors(val)
        return (val, exponent + jnp.log(bscale) + jnp.log(kscale) + jnp.log(scale)), None

    return lax.scan(step, (ov, log_scale), (bra_arm, ket_arm), reverse=True)[0]


def _arm_overlap(bra_arm, ket_arm, metric_mats=None, log_scale=0.):
    return _restore_scale(*_scaled_arm_overlap(bra_arm, ket_arm, metric_mats, log_scale))


@jax.jit
def _root_overlap(env, bra_root, ket_root, arm_ov):
    bra_root, bscale = bt.scale_factors(bra_root)
    ket_root, kscale = bt.scale_factors(ket_root)
    nxt = {}
    for (l, r), ket in ket_root.items():
        if l in env and (l, r) in bra_root:
            bra = bra_root[l, r]
            value = jnp.einsum('ba,aic->bic', env[l], ket)
            value = jnp.einsum('ji,bic->bjc', arm_ov, value)
            value = jnp.einsum('bjd,bjc->dc', bra.conj(), value)
            nxt[r] = nxt.get(r, 0) + value
    if not nxt:
        return nxt, jnp.zeros_like(bscale)
    nxt, scale = bt.scale_factors(nxt)
    return nxt, jnp.log(bscale) + jnp.log(kscale) + jnp.log(scale)


def _inner(bra_roots, bra_arms, ket_roots, ket_arms, mats, scales, *,
           detector_batch=False, ket_batch=False, ensemble_size=1):
    arm_kernel = _kernel(_kernel(_scaled_arm_overlap, detector_batch, (0, None, None, None)),
                         ket_batch, (None, 0, None, None))
    root_kernel = _kernel(_kernel(_root_overlap, detector_batch, (0, 0, None, 0)),
                          ket_batch, (0, None, 0, 0))
    n_sites = len(bra_roots)
    arm_ovs = [None] * n_sites
    arm_logs = [None] * n_sites

    def eval_site(i):
        arm_ovs[i], arm_logs[i] = arm_kernel(
            bra_arms[i], ket_arms[i], None if mats is None else mats[i],
            0. if scales is None else scales[i])

    groups = {}
    for i in range(n_sites):
        ba, ka = bra_arms[i], ket_arms[i]
        m = None if mats is None else mats[i]
        if not ba.shape[-4]:
            eval_site(i)
            continue
        mkey = None if m is None else (m.shape, m.dtype)
        groups.setdefault((ba.shape, ka.shape, ba.dtype, ka.dtype, mkey), []).append(i)
    for gkey, site_ids in groups.items():
        ba0, ka0 = bra_arms[site_ids[0]], ket_arms[site_ids[0]]
        per_site = max(1, ensemble_size * tree_nbytes((ba0, ka0)))
        max_sites = max(1, int(1_000_000_000 // per_site))
        if len(site_ids) == 1 or max_sites == 1:
            for i in site_ids:
                eval_site(i)
            continue
        has_mat = gkey[4] is not None
        has_scales = scales is not None
        site_vmap = _kernel(arm_kernel, True, (0, 0, 0 if has_mat else None, 0 if has_scales else None))
        real_dtype = jnp.finfo(jnp.result_type(ba0.dtype, ka0.dtype)).dtype
        for start, stop in balanced_ranges(len(site_ids), max_sites):
            chunk = site_ids[start:stop]
            if len(chunk) == 1:
                eval_site(chunk[0])
                continue
            ba_stack = jnp.stack([bra_arms[i] for i in chunk])
            ka_stack = jnp.stack([ket_arms[i] for i in chunk])
            m_stack = jnp.stack([mats[i] for i in chunk]) if has_mat else None
            s_stack = jnp.stack([jnp.asarray(scales[i], dtype=real_dtype) for i in chunk]) if has_scales else 0.
            ovs, logs = site_vmap(ba_stack, ka_stack, m_stack, s_stack)
            del ba_stack, ka_stack, m_stack, s_stack
            for k, i in enumerate(chunk):
                arm_ovs[i], arm_logs[i] = ovs[k], logs[k]
    local = next(iter(ket_roots[0].values()))
    shape = local.shape[:-3] + ((bra_arms[0].shape[0],) if detector_batch else ())
    env = {(0, 0): jnp.ones(shape + (1, 1), dtype=local.dtype)}
    log_scale = jnp.zeros(shape, dtype=jnp.finfo(local.dtype).dtype)
    for i, (bra, ket) in enumerate(zip(bra_roots, ket_roots, strict=True)):
        ov, arm_log = arm_ovs[i], arm_logs[i]
        env, root_log = root_kernel(env, bra, ket, ov[..., :next(iter(bra.values())).shape[-2],
                                                     :next(iter(ket.values())).shape[-2]])
        log_scale = log_scale + arm_log + root_log
    total = sum((v[..., 0, 0] for v in env.values()), jnp.zeros(shape, dtype=local.dtype))
    return _restore_scale(total, log_scale)


def comb_inner(bra_roots, bra_arms, ket_roots, ket_arms, pair_mats=None, log_scales=None, *, ensemble_size=1):
    return _inner(bra_roots, bra_arms, ket_roots, ket_arms, pair_mats, log_scales, ensemble_size=ensemble_size)


def stack_states(states, arm_rank=1, *, back_rank=0):
    """Pack states without changing their gauge. Evolution admits the pulse once."""
    n = len(states[0][0])
    bonds = [{(0, 0): 1}] + [{} for _ in range(n)]
    physical = tuple(map(max, zip(*(arm_widths(r) for r, _ in states))))
    widths = tuple(max(arm_rank if len(site[0]) else 1, *(max(a.shape[-3], a.shape[-1]) for a in site))
                   for site in zip(*(arms for _, arms in states)))
    storage = ()
    if back_rank:
        physical = tuple(max(d, min(w, a.shape[2] ** len(a))) for d, w, a in zip(physical, widths, states[0][1]))
        storage = _bond_storage(physical, next(iter(states[0][0][-1]))[1], back_rank)
    for roots, arms in states:
        for s, root in enumerate(roots):
            for (l, r), core in root.items():
                bonds[s][l] = max(bonds[s].get(l, storage[s] if storage else 0), core.shape[0])
                bonds[s + 1][r] = max(bonds[s + 1].get(r, storage[s + 1] if storage else 0), core.shape[2])

    packed_roots, packed_arms = [], []
    for s, width in enumerate(widths):
        packed = {}
        for l, r in sorted(set.union(*(set(roots[s]) for roots, _ in states))):
            shape = (bonds[s][l], physical[s], bonds[s + 1][r])
            blocks = []
            for roots, _ in states:
                core = roots[s].get((l, r))
                if core is None:
                    blocks.append(jnp.zeros(shape, dtype=next(iter(roots[s].values())).dtype))
                else:
                    blocks.append(_embed(core, shape))
            packed[l, r] = jnp.stack(blocks)
        packed_roots.append(packed)
        packed_arms.append(jnp.stack([bt.pad_chain(a[s], width) for _, a in states]))
    return packed_roots, tuple(packed_arms)


def prepare_bra_batch(states, pair_mats=None, log_scales=None):
    """Save detectors in the evaluation frame once for all pump delays."""
    roots, arms = stack_states(states)
    if pair_mats is not None:
        arms = tuple(
            a if metric is None else jnp.einsum('...pq,b...lpr->b...lqr', metric.conj(), a)
            for a, metric in zip(arms, pair_mats)
        )
    scales = (0.0,) * len(arms) if log_scales is None else log_scales
    return roots, arms, scales


def pack_host_bra_batch(states, log_scales, *, ensemble_shape, dtype=None):
    """Pack orthonormal-metric host detector frames directly in NumPy (1x host RAM, zero GPU traffic)."""
    e_ndim = len(ensemble_shape)
    n_t3 = len(states)
    n_sites = len(states[0][0])
    lead = (slice(None),) * e_ndim
    physical = tuple(
        max((core.shape[-2] for r, _ in states for core in r[s].values()), default=1)
        for s in range(n_sites)
    )
    widths = tuple(
        max(1, *(max(a[s].shape[-3], a[s].shape[-1]) for _, a in states))
        for s in range(n_sites)
    )
    bonds = [{(0, 0): 1}] + [{} for _ in range(n_sites)]
    for roots, _ in states:
        for s, root in enumerate(roots):
            for (l, r), core in root.items():
                bonds[s][l] = max(bonds[s].get(l, 0), core.shape[-3])
                bonds[s + 1][r] = max(bonds[s + 1].get(r, 0), core.shape[-1])
    packed_roots, packed_arms = [], []
    for s in range(n_sites):
        packed = {}
        keys = sorted(set.union(*(set(roots[s]) for roots, _ in states)))
        for l, r in keys:
            target = (bonds[s][l], physical[s], bonds[s + 1][r])
            present = [roots[s][l, r] for roots, _ in states if (l, r) in roots[s]]
            block_dtype = np.result_type(*(c.dtype for c in present)) if present else dtype
            full = len(present) == n_t3 and all(c.shape[-3:] == target for c in present)
            buf = (np.empty if full else np.zeros)((*ensemble_shape, n_t3, *target), dtype=block_dtype)
            for t, (roots, _) in enumerate(states):
                core = roots[s].get((l, r))
                if core is not None:
                    buf[(*lead, t, slice(None, core.shape[-3]), slice(None, core.shape[-2]),
                         slice(None, core.shape[-1]))] = core
            packed[l, r] = buf
        packed_roots.append(packed)
        a0 = states[0][1][s]
        w = widths[s]
        arm_dtype = np.result_type(*(arms[s].dtype for _, arms in states))
        shape = (*ensemble_shape, n_t3, a0.shape[-4], w, a0.shape[-2], w)
        if a0.shape[-4] == 0:
            abuf = np.empty(shape, dtype=arm_dtype)
        else:
            full = all(arms[s].shape[-3] == w and arms[s].shape[-1] == w for _, arms in states)
            abuf = (np.empty if full else np.zeros)(shape, dtype=arm_dtype)
            for t, (_, arms) in enumerate(states):
                a = arms[s]
                abuf[(*lead, t, slice(None), slice(None, a.shape[-3]),
                      slice(None), slice(None, a.shape[-1]))] = a
        packed_arms.append(abuf)
    scales = tuple(np.broadcast_to(np.asarray(sc), ensemble_shape).copy() for sc in log_scales)
    return packed_roots, tuple(packed_arms), scales


@jax.jit
def _blas3_arm_overlap(bra_arm, ket_arm, log_scale):
    """Contract (T3, M, l_b, d, r_b) bra arm against (K, M, l_k, d, r_k) ket arm via BLAS-3 GEMMs."""
    n_t3, n_m, l_b, d, r_b = bra_arm.shape
    n_k, _, l_k, _, r_k = ket_arm.shape
    dtype = jnp.result_type(bra_arm, ket_arm)
    ov = jnp.zeros((n_t3, n_k, r_b, r_k), dtype=dtype).at[:, :, 0, 0].set(1)
    exponent = jnp.broadcast_to(jnp.asarray(log_scale, ov.real.dtype), (n_t3, n_k))
    if not n_m:
        return ov, exponent
    hi = lax.Precision.HIGHEST
    bra_seq = jnp.moveaxis(bra_arm, 1, 0)
    ket_seq = jnp.moveaxis(ket_arm, 1, 0)

    def step(carry, data):
        env, exp_acc = carry
        bra, ket = data
        bra, bscale = jax.vmap(bt.scale_factors)(bra)
        ket, kscale = jax.vmap(bt.scale_factors)(ket)
        # Step 1: sum over r_k -> (K, l_k * d, T3 * r_b)
        ket_2d = ket.reshape(n_k, l_k * d, r_k)
        env_2d = env.transpose(1, 3, 0, 2).reshape(n_k, r_k, n_t3 * r_b)
        tmp = jnp.matmul(ket_2d, env_2d, precision=hi)
        # Step 2: sum over (d, r_b) -> (T3, l_b, K * l_k) -> (T3, K, l_b, l_k)
        tmp_t = tmp.reshape(n_k, l_k, d, n_t3, r_b).transpose(3, 2, 4, 0, 1).reshape(n_t3, d * r_b, n_k * l_k)
        bra_2d = bra.conj().reshape(n_t3, l_b, d * r_b)
        val = jnp.matmul(bra_2d, tmp_t, precision=hi).reshape(n_t3, l_b, n_k, l_k).transpose(0, 2, 1, 3)
        val, scale = jax.vmap(jax.vmap(bt.scale_factors))(val)
        return (val, exp_acc + jnp.log(bscale)[:, None] + jnp.log(kscale)[None, :] + jnp.log(scale)), None

    return lax.scan(step, (ov, exponent), (bra_seq, ket_seq), reverse=True)[0]


def detector_inner_many(detectors, items, *, batched=False, ensemble_size=1):
    """Contract one detector bank against multiple (ket_roots, ket_arms, conj_ket) items via BLAS-3 GEMMs."""
    bra_roots, bra_arms, scales = detectors
    if not items:
        return []
    n_sites = len(bra_roots)
    n_t3 = bra_arms[0].shape[0] if bra_arms[0].ndim >= 5 else next(iter(bra_roots[0].values())).shape[0]
    counts = []
    for k_roots, _, _ in items:
        counts.append(next(iter(k_roots[0].values())).shape[0] if batched else 1)
    offsets = []
    pos = 0
    for c in counts:
        offsets.append((pos, pos + c))
        pos += c
    arm_ovs = [None] * n_sites
    arm_logs = [None] * n_sites
    for i in range(n_sites):
        ba = bra_arms[i]
        sc = 0. if scales is None else scales[i]
        pieces = []
        max_w = 1
        for _, k_arms, conj_ket in items:
            ka = k_arms[i]
            if not batched:
                ka = ka[None]
            if conj_ket:
                ka = ka.conj()
            if ka.shape[-4]:
                max_w = max(max_w, ka.shape[-3], ka.shape[-1])
            pieces.append(ka)
        if not ba.shape[-4]:
            ka_cat = jnp.concatenate(pieces, axis=0)
        else:
            padded = [ka if (ka.shape[-3] == max_w and ka.shape[-1] == max_w)
                      else jax.vmap(bt.pad_chain, in_axes=(0, None))(ka, max_w) for ka in pieces]
            ka_cat = jnp.concatenate(padded, axis=0)
        arm_ovs[i], arm_logs[i] = _blas3_arm_overlap(ba, ka_cat, sc)

    root_kernel = _kernel(_kernel(_root_overlap, True, (0, 0, None, 0)), batched, (0, None, 0, 0))
    results = []
    for (k_roots, _, _), (lo, hi) in zip(items, offsets, strict=True):
        local = next(iter(k_roots[0].values()))
        shape = local.shape[:-3] + (n_t3,)
        env = {(0, 0): jnp.ones(shape + (1, 1), dtype=local.dtype)}
        log_scale = jnp.zeros(shape, dtype=jnp.finfo(local.dtype).dtype)
        for i, (bra, ket) in enumerate(zip(bra_roots, k_roots, strict=True)):
            ov = arm_ovs[i][:, lo:hi]
            alog = arm_logs[i][:, lo:hi]
            if batched:
                ov = jnp.swapaxes(ov, 0, 1)
                alog = jnp.swapaxes(alog, 0, 1)
            else:
                ov = ov[:, 0]
                alog = alog[:, 0]
            env, root_log = root_kernel(
                env, bra, ket,
                ov[..., :next(iter(bra.values())).shape[-2], :next(iter(ket.values())).shape[-2]],
            )
            log_scale = log_scale + alog + root_log
        total = sum((v[..., 0, 0] for v in env.values()), jnp.zeros(shape, dtype=local.dtype))
        results.append(_restore_scale(total, log_scale))
    return results


def _contract_pulled_frames(roots, pulled):
    """Contract each (1,1) site root with its precomputed bath trace vector (zero bath ops)."""
    frames = []
    total_log = 0.0
    for root, (unit_row, log_norm) in zip(roots, pulled, strict=True):
        site_frame = {}
        for key, core in root.items():
            w = core.shape[-2]
            site_frame[key] = jnp.einsum('...aib,...i->...ab', core, unit_row[..., :w])
        frames.append(site_frame)
        total_log = total_log + log_norm
    return frames, total_log


def site_populations_from_pulled(roots, pulled, *, batched=False):
    """Exact (1,1) site diagonal populations rho_{ss} using precomputed bath trace pullbacks."""
    frames, total_log = _contract_pulled_frames(roots, pulled)
    n = len(frames)
    c0, c3 = (0, 0), (1, 1)
    sample = next(iter(frames[0].values()))
    lead = sample.shape[:-2]
    dtype = sample.dtype
    left = [None] * n
    cur = jnp.ones((*lead, 1), dtype=dtype)
    for s in range(n):
        left[s] = cur
        if (c0, c0) in frames[s]:
            cur = jnp.einsum('...a,...ab->...b', cur, frames[s][c0, c0])
        else:
            cur = jnp.zeros((*lead, 0), dtype=dtype)
    right = [None] * n
    cur = jnp.ones((*lead, 1), dtype=dtype)
    for s in range(n - 1, -1, -1):
        right[s] = cur
        if (c3, c3) in frames[s]:
            cur = jnp.einsum('...ab,...b->...a', frames[s][c3, c3], cur)
        else:
            cur = jnp.zeros((*lead, 0), dtype=dtype)
    diag = []
    for s in range(n):
        if (c0, c3) in frames[s]:
            val = jnp.einsum('...a,...ab,...b->...', left[s], frames[s][c0, c3], right[s])
        else:
            val = jnp.zeros(lead, dtype=dtype)
        diag.append(val)
    raw = jnp.stack(diag, axis=-1)
    return _restore_scale(raw, total_log[..., None])


def rdm_from_pulled(roots, pulled):
    """Exact unbatched (1,1) full N x N electronic RDM using precomputed bath trace pullbacks."""
    frames, total_log = _contract_pulled_frames(roots, pulled)
    n = len(frames)
    c0, c1, c2, c3 = (0, 0), (0, 1), (1, 0), (1, 1)
    sample = next(iter(frames[0].values()))
    dtype = sample.dtype
    max_b = max((max(m.shape) for site in frames for m in site.values()), default=1)
    empty = jnp.zeros((max_b, max_b), dtype=dtype)

    def channel(l, r):
        blocks = []
        for site in frames:
            m = site.get((l, r))
            if m is None:
                blocks.append(empty)
            elif m.shape == (max_b, max_b):
                blocks.append(m)
            else:
                blocks.append(jnp.pad(m, ((0, max_b - m.shape[0]), (0, max_b - m.shape[1]))))
        return jnp.stack(blocks)

    left = comb.prefixes(channel(c0, c0))
    right = comb.prefixes(channel(c3, c3).swapaxes(1, 2), reverse=True)
    diagonal = jnp.einsum('sa,sab,sb->s', left, channel(c0, c3), right)

    def coherence(q):
        starts = jnp.einsum('sa,sab->sb', left, channel(c0, q))
        ends = jnp.einsum('sab,sb->sa', channel(q, c3), right)
        return comb.coherences(starts, channel(q, q), ends)

    # q=(1,0): ket at i < j, bra at j -> |i><j| = rho[i, j] (upper triangle).
    # q=(0,1): bra at i < j, ket at j -> |j><i| = rho[j, i] (lower triangle).
    rho = jnp.diag(diagonal).astype(jnp.result_type(diagonal, 0j)) + coherence(c2) + coherence(c1).T
    return _restore_scale(rho, total_log)


def detector_inner(detectors, ket_roots, ket_arms, *, batched=False, ensemble_size=1, conj_ket=False):
    """Contract all detectors against one ket or a batch of pump-delay kets."""
    if jax.default_backend() == 'gpu':
        return detector_inner_many(detectors, [(ket_roots, ket_arms, conj_ket)],
                                   batched=batched, ensemble_size=ensemble_size)[0]
    roots, arms, scales = detectors
    if conj_ket:
        ket_arms = tuple(a.conj() for a in ket_arms)
    return _inner(roots, arms, ket_roots, ket_arms, None, scales,
                  detector_batch=True, ket_batch=batched, ensemble_size=ensemble_size)


@jax.jit
def _backbone_left_step_buckets(left_list, site_blocks_list):
    raw = []
    for left_factors, site_blocks in zip(left_list, site_blocks_list):
        pieces = {}
        for (l, r), core in site_blocks.items():
            if l not in left_factors:
                continue
            terms = core.shape[0]
            moved = jnp.einsum('tab,tbpc->tapc', left_factors[l], core).reshape(terms, -1, core.shape[3])
            pieces.setdefault(r, []).append(moved)
        nxt = {}
        for r, plist in pieces.items():
            stacked = plist[0] if len(plist) == 1 else jnp.concatenate(plist, axis=1)
            nxt[r] = jax.vmap(bt.qr_r)(stacked)
        raw.append(nxt)
    return bt.unit_factors(tuple(raw))


def _backbone_left_factor_step_complex(left_factors, site_blocks):
    return _backbone_left_step_buckets((left_factors,), (site_blocks,))[0]


@partial(jax.jit, static_argnames=('cap',))
def _compress_backbone_site_buckets(site_blocks_list, left_list, right_list, cap):
    all_keys = sorted(set().union(*(sb.keys() for sb in site_blocks_list)))
    tensors, heads = {}, {}
    next_overlaps = [{} for _ in site_blocks_list]
    for q in sorted({k[0] for k in all_keys}):
        sub_keys = [k for k in all_keys if k[0] == q and any(k[1] in r_ov for r_ov in right_list)]
        if not sub_keys:
            continue
        sub_shapes = {}
        dtypes = []
        for k in sub_keys:
            phys = next(sb[k].shape[2] for sb in site_blocks_list if k in sb)
            cap_r = next(r_ov[k[1]].shape[2] for r_ov in right_list if k[1] in r_ov)
            sub_shapes[k] = (phys, cap_r)
            dtypes.extend(sb[k].dtype for sb in site_blocks_list if k in sb)
            dtypes.extend(r_ov[k[1]].dtype for r_ov in right_list if k[1] in r_ov)
        dtypes.extend(lf[q].dtype for lf in left_list if q in lf)
        dtype = jnp.result_type(*dtypes)

        bucket_tails, x_blocks = {}, []
        for g, (sb, lf, r_ov) in enumerate(zip(site_blocks_list, left_list, right_list)):
            if q not in lf:
                continue
            terms, d_l = lf[q].shape[0], lf[q].shape[2]
            pieces = []
            for k in sub_keys:
                phys, cap_r = sub_shapes[k]
                if k in sb and k[1] in r_ov:
                    contracted = jnp.einsum('tlpu,tuk->tlpk', sb[k], r_ov[k[1]])
                    pieces.append(contracted.reshape(terms, d_l, phys * cap_r))
                else:
                    pieces.append(jnp.zeros((terms, d_l, phys * cap_r), dtype=dtype))
            tails = pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces, axis=2)
            bucket_tails[g] = tails
            x_blocks.append(jnp.einsum('tab,tbc->tac', lf[q], tails).reshape(-1, tails.shape[2]))
        if not x_blocks:
            continue

        x_mat = x_blocks[0] if len(x_blocks) == 1 else jnp.concatenate(x_blocks, axis=0)
        cols = x_mat.shape[1]
        basis, heads[q] = bt.exact_right_basis(x_mat, cap)
        rank = basis.shape[0]

        off = 0
        for k in sub_keys:
            phys, cap_r = sub_shapes[k]
            nc = phys * cap_r
            tensors[k] = basis[:, off:off + nc].reshape(rank, phys, cap_r)
            off += nc
        for g, tails in bucket_tails.items():
            next_overlaps[g][q] = tails if cols <= cap else jnp.einsum('tac,kc->tak', tails, basis.conj())
    return tensors, heads, tuple(next_overlaps)


def _compress_backbone_buckets(roots, overlaps, cap):
    """Compress sector-packed roots by bond-dimension class, streaming one site at a time."""
    n_sites = len(roots)
    n_terms = len(roots[0])
    bucket_map = {}
    for t in range(n_terms):
        max_b = max(max(v.shape[0], v.shape[2]) for s in range(n_sites) for v in roots[s][t].values())
        bucket_map.setdefault((max_b - 1).bit_length() if max_b > 1 else 0, []).append(t)
    buckets = tuple(bucket_map[k] for k in sorted(bucket_map))
    single = len(buckets) == 1
    bucket_idx = () if single else tuple(jnp.asarray(idxs, dtype=np.int32) for idxs in buckets)

    def load_site(s, *, release=False):
        terms_s, ov_s = roots[s], overlaps[s]
        width_s = None if ov_s is not None else max(v.shape[1] for r in terms_s for v in r.values())
        out = []
        for g, idxs in enumerate(buckets):
            b_terms = terms_s if single else [terms_s[i] for i in idxs]
            b_ov = None if ov_s is None else (ov_s if single else ov_s[bucket_idx[g]])
            out.append(comb.project_sector_site(b_terms, b_ov, width=width_s))
        if release and isinstance(roots, list):
            roots[s] = None
        return tuple(out)

    site0 = load_site(0, release=True)
    dtype = jnp.result_type(*(v.dtype for sb in site0 for v in sb.values()))
    final = next(k[1] for r in roots[-1] for k in r) if n_sites > 1 else next(iter(site0[0]))[1]
    factors = [tuple({(0, 0): jnp.ones((len(idxs), 1, 1), dtype=dtype)} for idxs in buckets)]
    for s in range(n_sites - 1):
        cores_s = site0 if s == 0 else load_site(s, release=False)
        if s == 0:
            site0 = None
        factors.append(_backbone_left_step_buckets(factors[-1], cores_s))
        del cores_s

    right = tuple({final: jnp.ones((len(idxs), 1, 1), dtype=dtype)} for idxs in buckets)
    tensors = [None] * n_sites
    heads = [None] * n_sites
    for s in range(n_sites - 1, 0, -1):
        cores_s = load_site(s, release=True)
        tensors[s], heads[s], right = _compress_backbone_site_buckets(cores_s, factors[s], right, cap)
        del cores_s
        factors[s] = None
    return tuple(tensors), tuple(heads)


@partial(jax.jit, static_argnames=('root_width',))
def _reortho_arm_ortho(arm, root_width):
    """Right QR with explicit bath boundary width and an unpadded root center."""
    modes, capacity, d, _ = arm.shape
    carry = jnp.eye(capacity, 1, dtype=arm.dtype)
    tip = []
    s = modes - 1
    while s > 0 and carry.shape[1] < capacity:
        width = carry.shape[1]
        block = (arm[s] @ carry).reshape(capacity, d * width)
        q, r = bt.qr(block.conj().T)
        rows = q.shape[1]
        tip.append(jnp.pad(q.conj().T.reshape(rows, d, width),
                           ((0, capacity - rows), (0, 0), (0, capacity - width))))
        carry = r.conj().T
        s -= 1

    def bulk(c, tensor):
        q, r = bt.qr((tensor @ c).reshape(capacity, -1).conj().T)
        return r.conj().T, q.conj().T.reshape(capacity, d, capacity)

    suffix = []
    if s:
        carry, cores = lax.scan(bulk, carry, arm[1:s+1], reverse=True)
        suffix.append(cores)
    if tip:
        suffix.append(jnp.stack(tip[::-1]))
    block = (arm[0, :root_width] @ carry).reshape(root_width, -1)
    center, q = bt.cut(block, math.inf, active=True)
    rows = q.shape[0]
    root = jnp.pad(q.reshape(rows, d, carry.shape[1]),
                   ((0, capacity - rows), (0, 0), (0, capacity - carry.shape[1])))
    return center, jnp.concatenate((root[None], *suffix))


def reorthogonalize_arms(roots, arms, *, leg_metrics=None, primal=False):
    """Restore right-orthonormality of bath arms in physical-HS coordinates, absorbing `R0` into `roots`."""
    new_roots = [dict(r_s) for r_s in roots]
    new_arms = []
    for s, arm in enumerate(arms):
        if arm.shape[0] == 0:
            new_arms.append(arm)
            continue
        arm = bt.pad_chain(arm, max(arm.shape[-3], arm.shape[-1]))
        lm = None if leg_metrics is None else leg_metrics[s]
        need_metric = primal and lm is not None and not lm.is_ortho
        width = next(iter(new_roots[s].values())).shape[1]
        if need_metric:
            s_arr, si_arr = normalized_maps(lm, arm.shape[0])
            arm_work = jnp.einsum('mqp,mlpr->mlqr', s_arr, arm)
            r0, q_work = _reortho_arm_ortho(arm_work, width)
            q_arm = jnp.einsum('mqp,mlpr->mlqr', si_arr, q_work)
        else:
            r0, q_arm = _reortho_arm_ortho(arm, width)
        new_arms.append(q_arm)
        new_roots[s] = {k: jnp.einsum('aib,ij->ajb', v, r0) for k, v in new_roots[s].items()}
    return new_roots, tuple(new_arms)


def build_observability_from_states(
    state_list, mode_counts, *, observability='full', bundle_rank=16, backbone_bt=True,
    backbone_bundle_rank=16, leg_metrics=None, adjoint_guide=False, seed=0, weights=None,
):
    if observability != 'full' or not state_list:
        return dict(bundles=None, back_bundle=None, bundle_rank=None)
    width = max(a.shape[1] for _, chains in state_list for a in chains)
    if weights is None:
        weights = [1.] * len(state_list)
    samples = ((state, comb.sector_marginals(state[0], width, real=False), weight)
               for state, weight in zip(state_list, weights, strict=True))
    return comb.fit_samples(samples, len(mode_counts), bundle_rank, lambda roots, overlaps:
        _compress_backbone_buckets(roots, overlaps, backbone_bundle_rank),
        arm_bt=True, backbone_bt=backbone_bt, metrics=leg_metrics,
        primal=adjoint_guide, seed=seed)


def prepare_propagator(hamiltonian, bath, step_fs, degree=6, basis='bargmann', *,
                       custom_metric=None, site_energy_shifts=None, dtype=None):
    gf, gb, leg_metrics, free_gates = bath_mod.compile_local_bath(
        bath, len(hamiltonian), step_fs, degree, basis, custom_metric=custom_metric,
    )
    mode_counts = [len(g) for g in gf]
    site_dims = tuple((g.shape[-1],) * len(g) for g in gf)
    mpo = build_mpo(hamiltonian, site_energy_shifts=site_energy_shifts)
    active_metrics = [m for m, count in zip(leg_metrics, mode_counts) if count]
    dtype = jnp.result_type(mpo[0][0, 3], *(g for g in gf if len(g)),
                            *jax.tree.leaves(active_metrics), 0j if dtype is None else dtype)
    pair_mats = None if all(lm.is_ortho for lm in leg_metrics) else [lm.to_ortho for lm in leg_metrics]
    log_scales = tuple(lm.log_scale(m) for lm, m in zip(leg_metrics, mode_counts))
    boundaries = tuple(
        tuple(arm_ops.product_arm(dims, v, stacked=True, dtype=dtype)
              for dims, v in zip(site_dims, vectors))
        for vectors in ([m.init_vec for m in leg_metrics], [m.dual_init_vec for m in leg_metrics])
    )
    constraints = tuple(
        tuple('e0' if t is None else t for t in traces)
        for traces in ([m.trace_vec for m in leg_metrics], [m.dual_trace_vec for m in leg_metrics])
    )
    return dict(
        free_gates=free_gates, boundaries=boundaries, constraints=constraints, mpo=mpo,
        mpo_axes=jax.tree.map(lambda block: 0 if block.ndim == 3 else None, mpo), gates_fwd=gf, gates_bwd=gb, mode_counts=mode_counts,
        site_dims=site_dims,
        basis=basis, degree=degree, leg_metrics=leg_metrics,
        pair_mats=pair_mats, log_scales=log_scales,
    )


def _panel_width(lanes, *, batched=True, ensemble=False):
    """Use CPU pairs, panel=1 for unbatched GPU ensembles, and zero-pad-waste GPU batches >= 4."""
    if jax.default_backend() != 'gpu':
        return 2
    if ensemble and not batched:
        return 1
    if batched and lanes >= 4:
        return lanes
    return 4 * ((lanes + 3) // 4)


def stream_state(roots, arms, prep, n_steps, step_fs, *, save_steps, cursor_steps=(), arm_rank=16, back_rank=16,
                 k_exp=2, krylov_dim=6, adjoint=False, fut=None, exact='auto', batched=False,
                 canonical_arms=False, ensemble=False, resume=None):
    """Map optical histories onto compute panels and expose only their physical lanes."""
    if fut is not None and jax.default_backend() == 'gpu':
        fut = comb.transfer_guide(fut, jax.device_put)
    comb.validate_guide(fut)
    axis = int(ensemble)
    width = next(iter(roots[0].values())).shape[axis] if batched else 1
    panel = _panel_width(width, batched=batched, ensemble=ensemble)
    sector = next(iter(roots[-1]))[1]
    backbone = (fut or {}).get('back_bundle')

    @lru_cache(maxsize=1)
    def prepare(shapes, dtype):
        probes = (sector_sweep.bond_probes(shapes, arms, back_rank, k_exp, dtype, arm_rank=arm_rank)
                  if k_exp and len(shapes) > 1 else None)
        pack = partial(sector_sweep.prepare, sector=sector)
        if ensemble:
            pack = jax.vmap(pack, in_axes=(prep['mpo_axes'], None, 0), axis_name='draw')
        return probes, pack(prep['mpo'], probes, backbone)

    options = dict(arm_rank=arm_rank, back_rank=back_rank, k_exp=k_exp, krylov_dim=krylov_dim,
                   adjoint=adjoint, fut=fut, exact=exact, save_steps=frozenset(save_steps),
                   cursor_steps=frozenset(cursor_steps),
                   prepare=prepare, canonical_arms=canonical_arms, ensemble=ensemble)
    if batched and width == panel:
        gen = _stream_panel(roots, arms, prep, n_steps, step_fs, resume=resume, **options)
        roots = resume = None
        yield from gen
        return

    def select(a, indices):
        if width == 1:
            shape = a.shape[:axis] + (panel,) + a.shape[axis+int(batched):]
            return jnp.broadcast_to(a if batched else jnp.expand_dims(a, axis), shape)
        return jnp.take(a, indices, axis=axis, mode='clip')

    def join(*blocks):
        if not batched:
            return lax.index_in_dim(blocks[0], 0, axis=axis, keepdims=False)
        x = blocks[0] if len(blocks) == 1 else jnp.concatenate(blocks, axis=axis)
        return lax.slice_in_dim(x, 0, width, axis=axis) if width % panel else x

    panels = []
    for first in range(0, width, panel):
        indices = None if width == 1 else jnp.arange(first, first + panel, dtype=jnp.int32)
        local = partial(select, indices=indices)
        r, a = jax.tree.map(local, (roots, arms))
        cursor = (resume[0], jax.tree.map(local, resume[1])) if resume is not None else None
        panels.append(_stream_panel(r, a, prep, n_steps, step_fs, resume=cursor, **options))
    roots = resume = None
    for records in zip(*panels, strict=True):
        step = records[0][0]
        open_roots, saved_arms, pulled, transfers = jax.tree.map(join, *(cursor[1] for _, _, cursor in records))
        closed_state = (None if records[0][1] is None else
                        (jax.tree.map(join, *(state[0] for _, state, _ in records)), saved_arms))
        yield step, closed_state, (step, (open_roots, saved_arms, pulled, transfers))


def _stream_panel(roots, arms, prep, n_steps, step_fs, *, prepare, save_steps, cursor_steps, arm_rank, back_rank,
                  k_exp, krylov_dim, adjoint, fut, exact,
                  canonical_arms=False, ensemble=False, resume=None):
    """Yield (step, physical state, open Strang cursor) at the requested observations.

    A cursor contains the state immediately after the bath sweep, including the
    physical trace and guide coordinates. Closing an observation never changes it.
    Resumption skips the already committed observation and uses the same pulse seed.
    """
    def mapped(fn, axes):
        return jax.vmap(fn, in_axes=axes, axis_name='draw') if ensemble else fn

    if n_steps and not canonical_arms:
        normalize = partial(reorthogonalize_arms, leg_metrics=prep['leg_metrics'], primal=not adjoint)
        roots, arms = mapped(jax.vmap(normalize), (0, 0))(roots, arms)
    sector = next(iter(roots[-1]))[1]
    widths = tuple(max(arm_rank if a.shape[-4] else 1, a.shape[-3], a.shape[-1]) for a in arms)
    physical = tuple(max(d, min(w, a.shape[-2] ** a.shape[-4])) for d, w, a in zip(arm_widths(roots), widths, arms))
    storage = _bond_storage(physical, sector, back_rank) if n_steps else ()
    arms = tuple(bt.pad_chain(a, w) for a, w in zip(arms, widths))
    automatic = isinstance(exact, str) and exact == 'auto'
    specs = prep['constraints'][adjoint] if automatic else [exact] * len(arms)
    gates = prep['gates_bwd' if adjoint else 'gates_fwd']
    dt = -step_fs if adjoint else step_fs
    bundles = (fut or {}).get('bundles') or [None] * len(arms)
    backbone = (fut or {}).get('back_bundle')
    if backbone:
        bases = fut['back_arm_bases']
        bundles = [pair or (basis, None) for pair, basis in zip(bundles, bases)]

    pullbacks = None
    weights = None
    if n_steps and exact is not None and sector[0] == sector[1]:
        # The adjoint transports the physical identity S⁻ᴴt. Its independent
        # arm-cut action can still involve the reference preparation Sv₀.
        covectors = ([a[:, 0, :, 0] for a in prep['boundaries'][1]] if adjoint else
                     [None if isinstance(t, str) else t for t in specs])
        evaluate = mapped(_kernel(_arm_trace_row, True, (0, None)), (0, None))
        pullbacks = tuple(evaluate(a, t) for a, t in zip(arms, covectors))
        weights = jnp.asarray(_identity_weights(len(roots), sector[0]), dtype=pullbacks[0][0].real.dtype)
    cuts = _identity_cuts([v for v, _ in pullbacks], weights) if pullbacks is not None else None

    admit = partial(sector_sweep.canonicalize, storage=storage, arm_dims=physical if storage else None)
    state = mapped(admit, (0, 0))(ensure_sectors(roots), cuts)
    roots = None
    probes, prepared = prepare(state.shapes, state.blocks[0].dtype) if n_steps else (None, None)
    transfers = None
    if backbone and resume is None:
        overlap = mapped(_kernel(arm_ops.bundle_overlap, True, (None, 0)), (0, 0))
        transfers = tuple(overlap(b, a)[..., :site[0][1][1]]
                          for b, a, site in zip(bases, arms, state.shapes))

    start = 0
    if resume is not None:
        start, carry = resume
        roots, arms, pullbacks, transfers = jax.tree.map(jnp.asarray, carry)
        state = sector_sweep.Backbone.pack(roots)
        roots = carry = resume = None
        cuts = _identity_cuts([v for v, _ in pullbacks], weights) if pullbacks is not None else None

    def electronic(state, mpo, spaces, identities, overlaps, model, duration, center):
        return sector_sweep.apply(state, mpo, duration, center, back_rank, probes=probes, k_exp=k_exp,
                                  krylov_dim=krylov_dim, spaces=spaces, identities=identities,
                                  overlaps=overlaps, prepared=model)

    advance_electronic = mapped(electronic, (0, prep['mpo_axes'], 0, 0, 0, 0, None, None))
    geometry = mapped(_physical_plan(physical, sector, back_rank), (0,)) if k_exp and n_steps else None
    arm_width = max(physical)

    def advance_arms(state, a, rows, overlaps, guides):
        shapes = list(state.shapes)
        width = max(max(l, r) for site in shapes for _, (l, _, r) in site)
        width = max(max(storage), width + int(rows is not None))
        blocks, a = list(state.resized(width, arm_width)), list(a)
        rows = list(rows) if rows is not None else None
        overlaps = list(overlaps) if overlaps is not None else None
        live, prefix = True, None
        for s, count in enumerate(prep['mode_counts']):
            if s:
                sector_sweep.gauge_move(blocks, shapes, s-1, prefix, sector=sector, right=True, storage=storage[s])
            if count:
                bundle, heads = guides[s] or (None, None)
                identity = None if rows is None else (rows[s] if automatic and not adjoint else None, covectors[s])
                root, = sector_sweep.unpack_roots((blocks[s],), sector=sector, shapes=(shapes[s],))
                root, a[s], transfer, target = update_arm(
                    root, a[s], gates[s], arm_rank, bundle=bundle, heads=heads, exact=specs[s],
                    metric=None if adjoint else prep['leg_metrics'][s], batched=True, identity=identity,
                )
                blocks[s], = sector_sweep.pack_roots((root,), sector=sector, width=width, arm=arm_width)
                shapes[s], = sector_sweep.root_shapes((root,))
                if rows is not None:
                    rows[s] = target
                if overlaps is not None:
                    overlaps[s] = transfer
            if rows is not None:
                live, prefix = _identity_leg(rows[s][0].conj(), weights[s], live)
        return (sector_sweep.Backbone(tuple(blocks), tuple(shapes)), tuple(a),
                tuple(rows) if rows is not None else None, tuple(overlaps) if overlaps is not None else None)

    advance_bath = mapped(advance_arms, (0, 0, 0, 0, 0))
    center = len(state.blocks)-1 if start else 0
    spaces = geometry(arms) if geometry is not None else None
    if not start and resume is None and (0 in save_steps or 0 in cursor_steps):
        roots = state.unpack()
        closed_state = (roots, arms) if 0 in save_steps else None
        yield 0, closed_state, (0, (roots, arms, pullbacks, transfers))
        roots = closed_state = None
    for step in range(start + 1, n_steps + 1):
        state = advance_electronic(state, prep['mpo'], spaces, cuts, transfers, prepared,
                                   dt / 2 if step == 1 else dt, center)
        state, arms, pullbacks, transfers = advance_bath(state, arms, pullbacks, transfers, bundles)
        cuts = _identity_cuts([v for v, _ in pullbacks], weights) if pullbacks is not None else None
        spaces = geometry(arms) if geometry is not None else None
        center = len(state.blocks)-1
        if step in save_steps or step in cursor_steps:
            closed_state = (
                (advance_electronic(state, prep['mpo'], spaces, cuts, transfers, prepared, dt / 2, center).unpack(), arms)
                if step in save_steps else None
            )
            yield step, closed_state, (step, (state.unpack(), arms, pullbacks, transfers))
            closed_state = None


def evolve_state(roots0, arms0, hamiltonian, bath, n_steps, step_fs, *,
                 degree=6, arm_rank=16, back_rank=16, k_exp=2, krylov_dim=6,
                 adjoint=False, fut=None, save_steps=None, on_save=None, prebuilt=None,
                 basis='bargmann', exact='auto', custom_metric=None, batched=False, canonical_arms=False):
    """Propagate a sector state, collecting selected snapshots or emitting them immediately."""
    prep = prebuilt if prebuilt is not None else prepare_propagator(
        hamiltonian, bath, step_fs, degree=degree, basis=basis, custom_metric=custom_metric,
    )
    history = stream_state(roots0, arms0, prep, n_steps, step_fs,
                           save_steps={n_steps} if save_steps is None else save_steps, arm_rank=arm_rank,
                           back_rank=back_rank, k_exp=k_exp, krylov_dim=krylov_dim, adjoint=adjoint,
                           fut=fut, exact=exact, batched=batched,
                           canonical_arms=canonical_arms)
    if on_save is None:
        states = {step: state for step, state, _ in history}
        return states[n_steps] if save_steps is None else states
    for step, state, _ in history:
        on_save(step, *state)

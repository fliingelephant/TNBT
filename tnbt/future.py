"""Future-half backward comb, mode marginals, whitening, and MPS arm bundles."""
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import solve_triangular

from tnbt import comb, gaussian, tdvp

jax.config.update('jax_enable_x64', True)

_OVERSAMPLE = 8


@jax.jit
def _gram_left_step(env, frame_site):
    nxt = {}
    for (l, r), f in frame_site.items():
        if l not in env:
            continue
        tmp = comb.contract('ac,cd->ad', env[l], f)
        val = comb.contract('ab,ad->bd', f.conj(), tmp)
        nxt[r] = nxt[r] + val if r in nxt else val
    return nxt


@jax.jit
def _gram_right_step(env, frame_site):
    nxt = {}
    for (l, r), f in frame_site.items():
        if r not in env:
            continue
        tmp = comb.contract('ab,bd->ad', f, env[r])
        val = comb.contract('ad,cd->ac', tmp, f.conj())
        nxt[l] = nxt[l] + val if l in nxt else val
    return nxt


@partial(jax.jit, static_argnames=('pad_bond',))
def _gram_site(root_site, el_site, er_site, pad_bond):
    b = next(iter(root_site.values())).shape[1]
    g = jnp.zeros((b, b), dtype=jnp.float64)
    vac_act = jnp.asarray(0.0, dtype=jnp.float64)
    for (l, r), core in root_site.items():
        tmp = comb.contract('ac,cjb->ajb', el_site[l], core)
        tmp = comb.contract('ajb,bd->ajd', tmp, er_site[r])
        contrib = comb.contract('aid,ajd->ij', core.conj(), tmp).real
        g = g + contrib
        if l != r:
            vac_act = vac_act + contrib[0, 0]
    extra = pad_bond - b
    return jnp.pad(g, ((0, extra), (0, extra))), vac_act


def root_grams(roots, pad_bond, return_active=False):
    """Exact real Gram matrices G_s[i, j] = Re sum_{p,q} Z_s[i,p,q]* Z_s[j,p,q] for all sites.

    Uses per-site JIT kernels (O(1) compilation independent of N) to compute every
    site's padded (pad_bond, pad_bond) Gram matrix in O(N B^3) total.
    """
    frame = comb.output_frame(roots)
    n = len(roots)
    left_env = [{0: jnp.ones((1, 1), dtype=jnp.float64)}]
    for s in range(n - 1):
        left_env.append(_gram_left_step(left_env[-1], frame[s]))
    right_env = [None] * n
    right_env[-1] = {3: jnp.ones((1, 1), dtype=jnp.float64)}
    for s in range(n - 1, 0, -1):
        right_env[s - 1] = _gram_right_step(right_env[s], frame[s])
    grams, active_vacs = [], []
    for s in range(n):
        g, va = _gram_site(roots[s], left_env[s], right_env[s], pad_bond)
        grams.append(g)
        active_vacs.append(va)
    if return_active:
        return tuple(grams), tuple(active_vacs)
    return tuple(grams)


def pad_arm(arm, bond):
    """Stack an arm to (modes, bond, d, bond) zero-padded on virtual bonds."""
    return jnp.stack([
        jnp.pad(core, ((0, bond - core.shape[0]), (0, 0), (0, bond - core.shape[2])))
        for core in arm
    ])


@jax.jit
def mode_marginals(padded, gram):
    """One-mode marginals (modes, d, d) for one backward arm evaluated at vacuum e_0 on other modes."""
    scalar, bond = padded[:, :, 0, :], padded.shape[1]
    _, prefix = lax.scan(lambda m, p: (m @ p, m), jnp.eye(bond, dtype=padded.dtype), scalar)
    e0 = jnp.zeros((bond,), dtype=padded.dtype).at[0].set(1.0)
    _, suffix = lax.scan(lambda v, p: (p @ v, v), e0, scalar, reverse=True)
    vectors = jnp.einsum('mil,mlak,mk->mai', prefix, padded, suffix)
    return jnp.einsum('maj,mbj->mab', jnp.einsum('mai,ij->maj', vectors, gram), vectors)


@jax.jit
def whiten_metric(metric, reg=1e-4):
    """Upper-triangular Cholesky whitening W on memory coords [1:, 1:] with W[0, 0] = 1.

    Applies a single global spectral floor `reg` relative to vacuum (W[0, 0] = 1),
    guaranteeing cond(W_m) <= sqrt(max(1, ||M_m||) / reg) for every mode without
    amplifying weak high-frequency modes.
    """
    dim = metric.shape[-1]
    memory = 0.5 * (metric[:, 1:, 1:] + metric[:, 1:, 1:].swapaxes(-1, -2))
    vals, vecs = jnp.linalg.eigh(memory)
    psd = jnp.einsum('mik,mk,mjk->mij', vecs, jnp.maximum(vals, 0.0), vecs)
    eye_mem = jnp.eye(dim - 1, dtype=jnp.float64)
    reg_mem = psd + reg * eye_mem[None]
    upper = jnp.linalg.cholesky(reg_mem).swapaxes(-1, -2)
    identity = jnp.broadcast_to(eye_mem, upper.shape)
    inv_u = jax.vmap(lambda a, b: solve_triangular(a, b, lower=False))(upper, identity)
    eye_full = jnp.broadcast_to(jnp.eye(dim, dtype=jnp.float64), metric.shape)
    whitening = eye_full.at[:, 1:, 1:].set(upper)
    inverse = eye_full.at[:, 1:, 1:].set(inv_u)
    min_eig = jnp.maximum(vals[:, 0], 0.0) + reg
    finite = (jnp.all(jnp.isfinite(whitening), axis=(-2, -1))
              & jnp.all(jnp.isfinite(inverse), axis=(-2, -1)))
    return whitening, inverse, finite & (min_eig > 0.0), min_eig


@partial(jax.jit, static_argnames=('cap',))
def compress_bundle(arms, grams, tests, cap):
    """Compress backward-comb arm terms into an orthonormal MPS bundle of bond dim `cap`.

    arms  (modes, terms, bond, d, bond)
    grams (terms, bond, bond)  root Gram matrices (scalar index 0 is zeroed out)
    tests (modes, d * cap, sketch)  random Gaussian test matrices
    """
    _, terms, bond, dim, _ = arms.shape
    grams = grams.at[:, 0, :].set(0.0).at[:, :, 0].set(0.0)

    def left_scan(gram, tensors):
        moved = jnp.einsum('tij,tjps->tips', gram, tensors)
        return jnp.einsum('tipr,tips->trs', tensors, moved), gram

    _, lefts = lax.scan(left_scan, grams, arms)

    def right_sweep(overlap, data):
        tensors, gram, test = data
        tails = jnp.einsum('tipr,trk->tipk', tensors, overlap).reshape(terms, bond, dim * cap)
        weighted = jnp.einsum('tij,tjc->tic', gram, tails)
        sketch = jnp.einsum('tic,tiq->cq', tails, jnp.einsum('tic,cq->tiq', weighted, test))
        frame, _ = comb.qr(sketch)
        reduced = jnp.einsum('tic,cq->tiq', tails, frame)
        core = jnp.einsum('tiq,tis->qs', reduced, jnp.einsum('tij,tjs->tis', gram, reduced))
        _, vectors = jnp.linalg.eigh(core)
        top = vectors[:, ::-1][:, :cap]
        basis = (frame @ top).T.reshape(cap, dim, cap)
        return jnp.einsum('tiq,qk->tik', reduced, top), basis

    start = jnp.zeros((terms, bond, cap), dtype=arms.dtype).at[:, 0, 0].set(1.0)
    overlap, tensors = lax.scan(right_sweep, start, (arms, lefts, tests), reverse=True)
    weight = jnp.einsum('tik,til->kl', overlap, jnp.einsum('tij,tjl->til', grams, overlap))
    return tensors, weight, overlap


@jax.jit
def bundle_heads(tensors, weight, scale=1.0):
    """Square-root head factors R_m (modes, cap, cap) at each arm bond."""
    def step(gram, tensor):
        values, vectors = jnp.linalg.eigh(gram)
        factor = jnp.sqrt(jnp.clip(values, 0.0))[:, None] * vectors.T
        scalar = scale * tensor[:, 0, :]
        return scalar.T @ gram @ scalar, factor

    _, factors = lax.scan(step, weight, tensors)
    return factors


@jax.jit
def change_coordinates(tensors, inverse):
    """Pull a compressed bundle into whitened coordinates x' = W x via W^-1."""
    return jnp.einsum('mlnk,mnp->mlpk', tensors, inverse)


def _pad_and_project_root(root, arm_overlap, left_dims, right_dims):
    """Project one backward site root onto (e_0, arm_bundle) and pad per-charge bonds."""
    out = {}
    for (l, r), val in root.items():
        b_arm = val.shape[1]
        vac = val[:, :1, :]
        if b_arm > 1:
            mem = comb.contract('aib,ik->akb', val[:, 1:, :], arm_overlap[1:b_arm, :])
        else:
            mem = jnp.zeros((val.shape[0], arm_overlap.shape[1], val.shape[2]), dtype=val.dtype)
        proj = jnp.concatenate((vac, mem), axis=1)
        out[l, r] = jnp.pad(
            proj,
            ((0, left_dims[l] - proj.shape[0]), (0, 0), (0, right_dims[r] - proj.shape[2])),
        )
    return out


@partial(jax.jit, static_argnames=('cap',))
def _compress_backbone_site(site_blocks, left_grams, right_overlap, site, cap, seed):
    """Compress one backbone site across all backward terms via factorized TN sketching."""
    tensors = {}
    heads = {}
    next_overlap = {}
    for q in sorted({k[0] for k in site_blocks} - {2}):
        real_bond = q in (0, 3)
        sub_flat, sub_shapes = {}, {}
        for (l, r), core in site_blocks.items():
            if l != q:
                continue
            # core: (terms, b_l, p, b_r), right_overlap[r]: (terms, b_r, cap_r)
            contracted = comb.contract('tlpu,tuk->tlpk', core, right_overlap[r])
            sub_shapes[l, r] = (contracted.shape[2], contracted.shape[3])
            sub_flat[l, r] = contracted.reshape(contracted.shape[0], contracted.shape[1], -1)
        tails, layout, inverse = comb._pack(sub_flat, 2, real=real_bond)
        cols = tails.shape[2]
        rank = min(cap, cols)
        gram_l = left_grams[q]
        if cols <= cap:
            basis = jnp.eye(cols, dtype=tails.dtype)
            ov = tails
        else:
            sketch_dim = min(cols, rank + _OVERSAMPLE)
            key = jax.random.PRNGKey(seed + 31 * site + q)
            if real_bond:
                omega = jax.random.normal(key, (cols, sketch_dim), dtype=jnp.float64)
            else:
                rw = jax.random.normal(key, (2, cols, sketch_dim), dtype=jnp.float64)
                omega = lax.complex(rw[0], rw[1])
            weighted = jnp.einsum('tab,tbc->tac', gram_l, tails)
            sketch = jnp.einsum('tac,taq->cq', tails.conj(), jnp.einsum('tac,cq->taq', weighted, omega))
            frame, _ = comb.qr(sketch)
            reduced = jnp.einsum('tac,cq->taq', tails, frame)
            core_mat = jnp.einsum('taq,tas->qs', reduced.conj(),
                                  jnp.einsum('tab,tbs->tas', gram_l, reduced))
            _, vecs = jnp.linalg.eigh(core_mat)
            top = vecs[:, ::-1][:, :rank]
            basis = (frame @ top).conj().T  # (rank, cols), orthonormal rows
            ov = jnp.einsum('taq,qk->tak', reduced, top)

        h_gram = jnp.einsum('tak,tal->kl', ov.conj(), jnp.einsum('tab,tbl->tal', gram_l, ov))
        vals, vecs = jnp.linalg.eigh(h_gram)
        heads[q] = jnp.sqrt(jnp.clip(vals, 0.0))[:, None] * vecs.conj().T

        for k, block in comb._unpack(basis, layout, 1, inverse).items():
            block = block.reshape(rank, *sub_shapes[k])
            tensors[k] = block
            partner = (comb.SWAP[k[0]], comb.SWAP[k[1]])
            if k != partner:
                tensors[partner] = block.conj()

        next_overlap[q] = ov
        if q == 1:
            next_overlap[2] = ov.conj()
    return tensors, heads, next_overlap


@jax.jit
def _backbone_left_gram_step(left_grams, site_blocks):
    """Advance exact per-term left backbone Gramians across one site (orthonormal arm channels)."""
    nxt = {}
    for (l, r), core in site_blocks.items():
        if l not in left_grams:
            continue
        tmp = comb.contract('tab,tbpc->tapc', left_grams[l], core)
        val = comb.contract('tapd,tapc->tdc', core.conj(), tmp)
        nxt[r] = nxt[r] + val if r in nxt else val
    for r in (0, 3):
        if r in nxt:
            nxt[r] = nxt[r].real
    return nxt


def compress_backbone(proj_roots, cap, seed=0):
    """Compress projected backward backbone MPSs into a right-canonical future backbone bundle."""
    n = len(proj_roots)
    terms = next(iter(proj_roots[0].values())).shape[0]
    left_grams = [{0: jnp.ones((terms, 1, 1), dtype=jnp.float64)}]
    for s in range(n - 1):
        left_grams.append(_backbone_left_gram_step(left_grams[-1], proj_roots[s]))

    back_tensors = [None] * n
    back_heads = [None] * n
    overlap = {3: jnp.ones((terms, 1, 1), dtype=jnp.float64)}
    seed_arr = jnp.asarray(seed, dtype=jnp.int64)
    for s in range(n - 1, 0, -1):
        back_tensors[s], back_heads[s], overlap = _compress_backbone_site(
            proj_roots[s], left_grams[s], overlap, jnp.asarray(s, dtype=jnp.int64), cap, seed_arr,
        )
    return tuple(back_tensors), tuple(back_heads)


def build_future(
    hamiltonian,
    site_params,
    shared_bath,
    step_fs,
    degree=6,
    metric='full',
    observables=2,
    max_lags=75,
    stop_tol=2e-3,
    dual_arm_rank=6,
    dual_back_rank=6,
    bundle_rank=16,
    backbone_bt=True,
    backbone_bundle_rank=16,
    observable=comb.shadow_observable_network,
    propagator=None,
    k_exp=2,
    krylov_dim=6,
    expander=tdvp.expand_bond_cbe,
    seed=0,
    adjoint=True,
    initial=None,
    guide=None,
    guard_ratio=2.0,
    basis='bargmann',
    custom_gates=None,
    skip_whitening=False,
    dual_metric='biorthogonal',
    dual_transform=None,
):
    """Build per-site whitening, arm bundles, and (optionally) backbone bundle from the future comb.

    `dual_metric` selects how the adjoint pass treats non-orthogonal forward bases `c = S^-1 g`:
      - 'biorthogonal' (default): evolve & compress the dual comb in the orthonormal physical frame
        `g = S c` (`G_dual = (S G_fwd S^-1)^H`, with `S[0, :] = e_0^T`), then pull back via `S`.
      - 'euclidean': naive coordinate transpose `G_fwd^H` in `c` (`S = I`).
    """
    n_sites = hamiltonian.shape[0]
    if dual_metric not in ('biorthogonal', 'euclidean'):
        raise ValueError(f"dual_metric must be 'biorthogonal' or 'euclidean', got {dual_metric!r}.")
    if custom_gates is not None:
        cg = custom_gates[1] if adjoint else custom_gates[0]
        raw_list = [cg] * n_sites if isinstance(cg, jnp.ndarray) else list(cg)
        mode_counts = [int(g.shape[0]) for g in raw_list]
        dim = int(raw_list[0].shape[-1])
    else:
        raw_list = None
        dim = degree * degree if basis == 'fock' else (degree + 1) * (degree + 2) // 2
        mode_counts = [site_params[0].shape[0]] * n_sites if shared_bath else [p.shape[0] for p in site_params]
    if metric == 'plain':
        return dict(whitening=None, inverse=None, bundles=None, back_bundle=None,
                    info=dict(metric='plain', basis=basis, dual_metric=dual_metric))
    if metric not in ('local', 'full'):
        raise ValueError(f"metric must be 'plain', 'local', or 'full', got {metric!r}.")
    if basis == 'wh' and metric == 'local':
        raise ValueError("metric='local' is Bargmann-only; basis='wh' is already orthonormal.")

    use_wh = basis == 'wh'
    if use_wh:
        t_vec = gaussian.wh_trace_vector(degree)
        t_norm = float(jnp.linalg.norm(t_vec))
        init_vec = (t_vec / t_norm) if adjoint else None
        trace_vec = (jnp.zeros((dim,), dtype=jnp.float64).at[0].set(t_norm) if adjoint else t_vec)
        gate_fn = gaussian.wh_mode_gates
    elif basis == 'fock':
        t_norm, init_vec, trace_vec = 1.0, None, None
        gate_fn = gaussian.fock_mode_gates
    else:
        t_norm, init_vec, trace_vec = 1.0, None, None
        gate_fn = gaussian.mode_gates

    # Resolve optional non-orthogonal basis transform (S, S_inv) with S[0, :] = e_0^T for biorthogonal adjoint
    to_ortho_list, to_ortho_inv_list = None, None
    if adjoint and dual_metric == 'biorthogonal':
        if dual_transform is not None:
            s_arg, si_arg = dual_transform
            to_ortho_list = [s_arg] * n_sites if isinstance(s_arg, jnp.ndarray) else list(s_arg)
            to_ortho_inv_list = [si_arg] * n_sites if isinstance(si_arg, jnp.ndarray) else list(si_arg)
        elif basis == 'fock' and raw_list is None:
            if shared_bath:
                s0, si0 = gaussian.fock_to_ortho(site_params[0], degree)
                to_ortho_list, to_ortho_inv_list = [s0] * n_sites, [si0] * n_sites
            else:
                pairs = [gaussian.fock_to_ortho(p, degree) for p in site_params]
                to_ortho_list = [p[0] for p in pairs]
                to_ortho_inv_list = [p[1] for p in pairs]

    use_guide_w = guide is not None and guide['whitening'] is not None and to_ortho_list is None
    raw_shared = None
    if raw_list is None and shared_bath:
        if to_ortho_list is not None:
            fwd_shared = gate_fn(site_params[0], jnp.asarray(step_fs), degree, adjoint=False)
            raw_shared = gaussian.dual_basis_maps(fwd_shared, to_ortho_list[0], to_ortho_inv_list[0])
        else:
            raw_shared = gate_fn(site_params[0], jnp.asarray(step_fs), degree, adjoint=adjoint)
    step_gates = []
    for site in range(n_sites):
        if raw_list is not None:
            raw_g = (gaussian.dual_basis_maps(custom_gates[0] if isinstance(custom_gates[0], jnp.ndarray) else custom_gates[0][site],
                                              to_ortho_list[site], to_ortho_inv_list[site])
                     if to_ortho_list is not None else raw_list[site])
        elif shared_bath:
            raw_g = raw_shared
        elif to_ortho_list is not None:
            fwd_g = gate_fn(site_params[site], jnp.asarray(step_fs), degree, adjoint=False)
            raw_g = gaussian.dual_basis_maps(fwd_g, to_ortho_list[site], to_ortho_inv_list[site])
        else:
            raw_g = gate_fn(site_params[site], jnp.asarray(step_fs), degree, adjoint=adjoint)
        if use_guide_w:
            w_g, wi_g = guide['whitening'][site], guide['inverse'][site]
            raw_g = w_g[:, None] @ (raw_g @ wi_g[:, None])
        step_gates.append(tuple(raw_g[k] for k in range(raw_g.shape[0])))
    if propagator is None:
        propagator = tdvp.make_propagator(
            hamiltonian, k_exp=k_exp, krylov_dim=krylov_dim, expander=expander,
        )
    site_dims = tuple(tuple(dim for _ in range(m)) for m in mode_counts)
    g_bundles = guide['bundles'] if guide is not None else None
    if g_bundles is not None and to_ortho_list is not None:
        mapped_g = []
        for site in range(n_sites):
            b_t, b_h = g_bundles[site]
            s_t = to_ortho_list[site].swapaxes(-1, -2)
            map_m = guide['whitening'][site] @ s_t if guide['whitening'] is not None else s_t
            b_mapped = tuple(jnp.einsum('lnk,np->lpk', core, map_m[k]) for k, core in enumerate(b_t))
            mapped_g.append((b_mapped, b_h))
        g_bundles = mapped_g
    g_back = guide['back_bundle'] if guide is not None else None
    dt_signed = -step_fs if adjoint else step_fs

    total = None if use_wh else [jnp.zeros((m, dim, dim), dtype=jnp.float64) for m in mode_counts]
    active_vac = None if use_wh else [jnp.asarray(0.0, dtype=jnp.float64) for _ in mode_counts]
    with_bundles = metric == 'full'
    with_backbone = with_bundles and backbone_bt and n_sites > 1
    terms = [([], []) for _ in range(n_sites)] if with_bundles else None
    root_terms = [[] for _ in range(n_sites)] if with_backbone else None
    lags_used = []
    init_nets = (list(initial) if initial is not None
                 else [observable(jax.random.PRNGKey(seed + idx), n_sites) for idx in range(observables)])

    site_idx = [jnp.asarray(s, dtype=jnp.int64) for s in range(n_sites)]
    for net0 in init_nets:
        roots = comb.canonicalize(net0, protect_trace=True)
        arms = comb.initial_arms(site_dims, n_sites, init_vec=init_vec, bond=dual_arm_rank)
        roots = comb.pad_roots(roots, dual_arm_rank, dual_back_rank, site_dims, protect_trace=True)
        arm_transfers = (
            [jnp.zeros((guide['info']['bundle_rank'], arms[s][0].shape[0]), dtype=jnp.float64)
             for s in range(n_sites)]
            if g_back is not None else None
        )
        cum_mem, quiet = 0.0, 0
        used, av_init = 0, 0.0
        for lag in range(max_lags):
            for site in range(n_sites):
                if site:
                    roots[site - 1], roots[site] = comb.shift_right(
                        roots[site - 1], roots[site], protect_trace=True, prefix_sites=site_idx[site],
                    )
                if g_bundles is not None:
                    roots[site], arms[site], tr = comb.update_arm(
                        roots[site], arms[site], step_gates[site], dual_arm_rank, *g_bundles[site],
                        trace_vec=trace_vec, bundle_scale=t_norm, pad_arm=True,
                    )
                    if arm_transfers is not None:
                        arm_transfers[site] = tr
                else:
                    roots[site], arms[site], _ = comb.update_arm(
                        roots[site], arms[site], step_gates[site], dual_arm_rank,
                        trace_vec=trace_vec, bundle_scale=t_norm, pad_arm=True,
                    )
            roots = propagator(
                roots, dt_signed, n_sites - 1, dual_back_rank,
                back_bundle=g_back, arm_transfers=arm_transfers,
            )
            grams, av = root_grams(roots, dual_arm_rank, return_active=True)
            av_sum = sum(float(x) for x in av)
            if lag == 0:
                av_init = av_sum
            elif adjoint and guard_ratio > 0.0 and used >= 3 and av_init > 0.0 and av_sum > guard_ratio * av_init:
                break
            lag_mem = 0.0
            for site in range(n_sites):
                padded = pad_arm(arms[site], dual_arm_rank)
                if not use_wh:
                    marg_arm = (jnp.einsum('mlnr,mnp->mlpr', padded, to_ortho_list[site])
                                if to_ortho_list is not None else padded)
                    marginal = mode_marginals(marg_arm, grams[site])
                    total[site] = total[site] + marginal
                    active_vac[site] = active_vac[site] + av[site]
                    if stop_tol > 0.0:
                        lag_mem += float(jnp.sum(jnp.diagonal(marginal[:, 1:, 1:], axis1=-2, axis2=-1)))
                elif stop_tol > 0.0:
                    lag_mem += float(jnp.sum(jnp.diagonal(grams[site])[1:]))
                if with_bundles:
                    terms[site][0].append(padded)
                    terms[site][1].append(grams[site])
                if with_backbone:
                    root_terms[site].append(roots[site])
            used = lag + 1
            if stop_tol > 0.0:
                cum_mem += lag_mem
                quiet = quiet + 1 if (used >= 3 and cum_mem > 0.0 and lag_mem <= stop_tol * cum_mem) else 0
                if quiet >= 2:
                    break
        lags_used.append(used)

    if use_wh or skip_whitening:
        whitening, inverse = None, None
        min_eigs = [1.0]
    else:
        whitening, inverse = [], []
        min_eigs = []
        for site in range(n_sites):
            site_total = total[site]
            if use_guide_w:
                wi_g = guide['inverse'][site]
                site_total = jnp.einsum('mia,mab,mjb->mij', wi_g, site_total, wi_g)
            vac = jnp.maximum(active_vac[site], 1e-30)
            site_metric = site_total / vac
            w, w_inv, ready, min_eig = whiten_metric(site_metric)
            if not bool(jnp.all(ready)):
                raise RuntimeError(f'Future metric whitening failed on site {site}.')
            whitening.append(w)
            inverse.append(w_inv)
            min_eigs.append(float(jnp.min(min_eig)))

    bundles = None
    back_bundle = None
    if with_bundles:
        bundles = []
        bond_dims = None
        if with_backbone:
            bond_dims = [{0: 1}] + [{} for _ in range(n_sites - 1)] + [{3: 1}]
            for site in range(n_sites - 1):
                for r_t in root_terms[site]:
                    for (_, r), v in r_t.items():
                        bond_dims[site + 1][r] = max(bond_dims[site + 1].get(r, 0), v.shape[2])
        proj_roots = [] if with_backbone else None
        for site in range(n_sites):
            padded_list, gram_list = terms[site]
            m = mode_counts[site]
            tests = jax.random.normal(
                jax.random.PRNGKey(seed + site),
                (m, dim * bundle_rank, bundle_rank + _OVERSAMPLE),
            )
            arms_arr = jnp.stack(padded_list, axis=1)
            if use_guide_w:
                # Undo pilot whitening W_P before compression so bundle truncation never gets
                # amplified by (W_P^-T)^M when pulled into W_Q coordinates.
                arms_arr = jnp.einsum('mtink,mpn->mtipk', arms_arr, guide['inverse'][site])
            tensors, weight, arm_overlap = compress_bundle(
                arms_arr, jnp.stack(gram_list), tests, bundle_rank,
            )
            terms[site] = None
            if to_ortho_list is not None:
                # Pull orthonormal dual bundle back into forward coords `c` via `S`
                tensors = change_coordinates(tensors, to_ortho_list[site])
            factors = bundle_heads(tensors, weight, scale=t_norm)
            if inverse is not None:
                tensors = change_coordinates(tensors, inverse[site])
            bundles.append((
                tuple(tensors[k] for k in range(m - 1)) + (tensors[-1][:, :, :1],),
                tuple(factors[k] for k in range(m)),
            ))
            if with_backbone:
                projected = [
                    _pad_and_project_root(r_t, arm_overlap[t], bond_dims[site], bond_dims[site + 1])
                    for t, r_t in enumerate(root_terms[site])
                ]
                root_terms[site] = None
                proj_roots.append({
                    k: jnp.stack([item[k] for item in projected], axis=0)
                    for k in projected[0]
                })
        if with_backbone:
            back_bundle = compress_backbone(proj_roots, backbone_bundle_rank, seed=seed)

    info = dict(
        metric=metric,
        basis=basis,
        dual_metric=dual_metric,
        observables=len(init_nets),
        lags_used=lags_used,
        min_scaled_eigenvalue=min(min_eigs),
        bundle_rank=bundle_rank if with_bundles else None,
        backbone_bt=with_backbone,
        backbone_bundle_rank=backbone_bundle_rank if with_backbone else None,
        bundle_terms_per_site=sum(lags_used) if with_bundles else 0,
    )
    return dict(whitening=whitening, inverse=inverse, bundles=bundles,
                back_bundle=back_bundle, info=info)

"""Sequential ket/bra one-exciton electronic channel on a Hermitian charge-packed comb.

Mirrors official ACE (`MPO_Propagator.cpp`: `H_to_L_forward`, `H_to_L_backward`):
applies the exact single-excitation ket MPO `U` (bond dim <= min(s, N-s) + 2)
and bra MPO `U*` sequentially, pinning the exact pulled-back trace covector
across the intermediate cut and re-entering Hermitian-packed `comb_1ex` gauge.
"""
from functools import partial
import math

import jax
import jax.numpy as jnp

from tnbt import bt
from tnbt.tn import comb_1ex as ex


def _prepare_ket(unitary):
    """Exact QR-compressed single-excitation ket MPO with charges (0, 1, 2, 3)."""
    n = unitary.shape[0]
    one = jnp.ones((1, 1), dtype=unitary.dtype)
    ops = []
    tails = [jnp.zeros((0, n), dtype=unitary.dtype) for _ in range(2)]
    for s in range(n):
        op = {(0, 3): unitary[s:s + 1, s:s + 1]}
        if s:
            op[3, 3] = one
        if s + 1 < n:
            op[0, 0] = one
        for i, (charge, values) in enumerate(((2, unitary), (1, unitary.T))):
            tail = tails[i]
            if s:
                op[charge, 3] = tail[:, :1]
            if s + 1 < n:
                q, tails[i] = bt.qr(jnp.concatenate((tail[:, 1:], values[s:s + 1, s + 1:])))
                op[0, charge] = q[-1:]
                if s:
                    op[charge, charge] = q[:-1]
        ops.append(op)
    return tuple(ops)


def _site_transitions(ket_op, *, on_bra):
    """Lift a ket MPO site onto ket (`on_bra=False`) or bra (`on_bra=True`) charge bits."""
    out = {}
    for (kl, kr), w in ket_op.items():
        gate = w.conj() if on_bra else w
        olk, ilk = divmod(kl, 2)
        ork, irk = divmod(kr, 2)
        for lb in (0, 1):
            for rb in (0, 1):
                if on_bra:
                    ol, or_, il, ir = 2 * lb + olk, 2 * rb + ork, 2 * lb + ilk, 2 * rb + irk
                else:
                    ol, or_, il, ir = 2 * olk + lb, 2 * ork + rb, 2 * ilk + lb, 2 * irk + rb
                out[ol, or_, il, ir] = gate
    return out


@jax.jit
def prepare(unitary):
    """Build exact sequential (ket, bra) MPO pairs for `U rho U†` and its adjoint `U† O U`."""
    def pair(u):
        ket_ops = _prepare_ket(u)
        return (tuple(_site_transitions(k, on_bra=False) for k in ket_ops),
                tuple(_site_transitions(k, on_bra=True) for k in ket_ops))
    return pair(unitary), pair(unitary.conj().T)


@jax.jit
def _join(root, site_ops, carry):
    arm = next(iter(root.values())).shape[1]
    wl = {l: v.shape[0] for (l, _), v in root.items()}
    wr = {r: v.shape[2] for (_, r), v in root.items()}
    dl = {(ol, il): w.shape[0] for (ol, _, il, _), w in site_ops.items() if il in wl}
    dr = {(or_, ir): w.shape[1] for (_, or_, _, ir), w in site_ops.items() if ir in wr}
    off_l, off_r = {}, {}
    for ol in sorted({ol for ol, _ in dl}):
        pos, slices = 0, {}
        for il in sorted(wl):
            if (ol, il) in dl:
                mw = dl[ol, il]
                slices[il] = (slice(pos, pos + wl[il] * mw), mw)
                pos += wl[il] * mw
        off_l[ol] = slices
    for or_ in sorted({or_ for or_, _ in dr}):
        pos, slices = 0, {}
        for ir in sorted(wr):
            if (or_, ir) in dr:
                nw = dr[or_, ir]
                slices[ir] = (slice(pos, pos + wr[ir] * nw), nw)
                pos += wr[ir] * nw
        off_r[or_] = slices
    dtype = jnp.result_type(*carry.values(), *root.values(), *site_ops.values())
    joined = {}
    for ol, gl in off_l.items():
        if ol not in carry:
            continue
        cl = carry[ol]
        for or_, gr in off_r.items():
            if not any((ol, or_, il, ir) in site_ops and (il, ir) in root for il in gl for ir in gr):
                continue
            cols = []
            for ir, (_, nw) in gr.items():
                block = None
                for il, (seg, mw) in gl.items():
                    key = (ol, or_, il, ir)
                    if key not in site_ops or (il, ir) not in root:
                        continue
                    v = root[il, ir]
                    gate = site_ops[key]
                    old, end = v.shape[0], v.shape[2]
                    c = cl[:, seg].reshape(cl.shape[0], old, mw)
                    if old * nw * (mw + arm * end) <= mw * arm * end * (old + nw):
                        val = jnp.einsum('kaw,ahb->khbw', jnp.einsum('kam,mw->kaw', c, gate), v)
                    else:
                        val = jnp.einsum('kmhb,mw->khbw', jnp.einsum('kam,ahb->kmhb', c, v), gate)
                    block = val if block is None else block + val
                if block is None:
                    block = jnp.zeros((cl.shape[0], arm, wr[ir], nw), dtype=dtype)
                cols.append(block.reshape(cl.shape[0], arm, -1))
            joined[ol, or_] = jnp.concatenate(cols, axis=-1)
    return joined


@jax.jit
def _left_qr(root):
    carry, iso = {}, {}
    arm = next(iter(root.values())).shape[1]
    for q in sorted({r for _, r in root}):
        keys = sorted(k for k in root if k[1] == q)
        mats = [root[k].reshape(-1, root[k].shape[2]) for k in keys]
        qmat, rmat = bt.qr(jnp.concatenate(mats, axis=0))
        carry[q] = rmat
        off = 0
        for k, m in zip(keys, mats):
            iso[k] = qmat[off:off + m.shape[0]].reshape(root[k].shape[0], arm, qmat.shape[1])
            off += m.shape[0]
    return iso, carry


@partial(jax.jit, static_argnames=('cap',))
def _split_left_with_trace(site, cap, trace_ops, trace_right):
    """R->L SVD cut of a general complex 1-ex site, optionally pinning pulled-back trace rows."""
    arm = next(iter(site.values())).shape[1]
    rows_by_il, exact_rows = {}, {}
    if trace_right is not None:
        for (ol, or_, il, ir), w in trace_ops.items():
            if ol in (0, 3) and or_ in (0, 3) and (il, ir) in site and (or_, ir) in trace_right:
                rows_by_il.setdefault((ol, il), []).append((ir, w @ trace_right[or_, ir]))
        for il in sorted({l for l, _ in site}):
            keys = sorted(k for k in site if k[0] == il)
            offsets, pos = {}, 0
            for (_, ir) in keys:
                br = site[il, ir].shape[2]
                offsets[ir] = (pos, br)
                pos += arm * br
            blocks = []
            for ol in (0, 3):
                if (ol, il) not in rows_by_il:
                    continue
                entries = rows_by_il[ol, il]
                mw = entries[0][1].shape[0]
                mat = jnp.zeros((mw, pos), dtype=entries[0][1].dtype)
                for ir, vec in entries:
                    off, br = offsets[ir]
                    # Trace evaluates arm=0; bt._cut pins mat @ E^H, so E carries vec*.
                    mat = mat.at[:, off:off + br].add(vec.conj())
                blocks.append(mat)
            if blocks:
                exact_rows[il] = jnp.concatenate(blocks, axis=0)
    bond, out = {}, {}
    for q in sorted({l for l, _ in site}):
        keys = sorted(k for k in site if k[0] == q)
        cols = [site[k].reshape(site[k].shape[0], -1) for k in keys]
        lf, rf = bt._cut(jnp.concatenate(cols, axis=1), cap, exact=exact_rows.get(q), active=True)
        bond[q] = lf
        off = 0
        for k, c in zip(keys, cols):
            out[k] = rf[:, off:off + c.shape[1]].reshape(rf.shape[0], site[k].shape[1], site[k].shape[2])
            off += c.shape[1]
    next_trace = None
    if trace_right is not None:
        next_trace = {}
        for (ol, il), entries in rows_by_il.items():
            acc = None
            for ir, vec in entries:
                term = vec @ out[il, ir][:, 0, :].T
                acc = term if acc is None else acc + term
            next_trace[ol, il] = acc
    return bond, out, next_trace


@jax.jit
def _absorb_right(site, bond):
    return {k: jnp.einsum('ahb,bc->ahc', v, bond[k[1]]) for k, v in site.items() if k[1] in bond}


@partial(jax.jit, static_argnames=('site_idx', 'n_sites'))
def _hermitianize_site(rt, site_idx, n_sites):
    """Direct-sum 0.5*(Y + Y†) site core transformed into real-Hermitian `comb_1ex` gauge."""
    s2 = 1.0 / math.sqrt(2.0)
    arm = next(iter(rt.values())).shape[1]
    dtype = jnp.result_type(*rt.values(), 0j)
    wl = {l: v.shape[0] for (l, _), v in rt.items()}
    wr = {r: v.shape[2] for (_, r), v in rt.items()}
    keys_all = set(rt.keys()) | {(ex.SWAP[l], ex.SWAP[r]) for l, r in rt.keys()}
    site = {}
    for l, r in sorted(keys_all):
        pl, pr = ex.SWAP[l], ex.SWAP[r]
        if (l, r) > (pl, pr):
            continue
        l1, r1, l2, r2 = wl.get(l, 0), wr.get(r, 0), wl.get(pl, 0), wr.get(pr, 0)
        v1 = rt.get((l, r), jnp.zeros((l1, arm, r1), dtype=dtype))
        v2 = rt[(pl, pr)].conj() if (pl, pr) in rt else jnp.zeros((l2, arm, r2), dtype=dtype)
        if site_idx == 0:
            v1, v2 = 0.5 * v1, 0.5 * v2
        if site_idx == 0 and n_sites == 1:
            ten = (v1 + v2).real
        elif site_idx == 0:
            ten = (jnp.concatenate((s2 * (v1 + v2), s2 * 1j * (v1 - v2)), axis=2).real
                   if r in (0, 3) else jnp.concatenate((v1, v2), axis=2))
        elif site_idx == n_sites - 1:
            ten = (jnp.concatenate((s2 * (v1 + v2), -1j * s2 * (v1 - v2)), axis=0).real
                   if l in (0, 3) else jnp.concatenate((v1, v2), axis=0))
        elif l in (0, 3) and r in (0, 3):
            a, b = 0.5 * (v1 + v2).real, 0.5 * (1j * (v1 - v2)).real
            ten = jnp.concatenate((jnp.concatenate((a, b), axis=2),
                                   jnp.concatenate((-b, a), axis=2)), axis=0)
        elif l in (0, 3):
            ten = jnp.concatenate((jnp.concatenate((s2 * v1, s2 * v2), axis=2),
                                   jnp.concatenate((-1j * s2 * v1, 1j * s2 * v2), axis=2)), axis=0)
        elif r in (0, 3):
            ten = jnp.concatenate((jnp.concatenate((s2 * v1, 1j * s2 * v1), axis=2),
                                   jnp.concatenate((s2 * v2, -1j * s2 * v2), axis=2)), axis=0)
        else:
            z12 = jnp.zeros((l1, arm, r2), dtype=dtype)
            z21 = jnp.zeros((l2, arm, r1), dtype=dtype)
            ten = jnp.concatenate((jnp.concatenate((v1, z12), axis=2),
                                   jnp.concatenate((z21, v2), axis=2)), axis=0)
        site[l, r] = ten
        if (l, r) != (pl, pr):
            site[pl, pr] = ten.conj()
    return site


def _apply_half(roots, half_ops, cap, trace_ops):
    n = len(roots)
    dtype = jnp.result_type(*roots[0].values(), *half_ops[0].values())
    edge = jnp.ones((1, 1), dtype=dtype)
    carry = {0: edge}
    state = []
    for s in range(n):
        center = _join(roots[s], half_ops[s], carry)
        if s + 1 < n:
            center, carry = _left_qr(center)
        state.append(center)
    trace_right = {(3, 3): edge} if trace_ops is not None else None
    for s in range(n - 1, 0, -1):
        t_op = None if trace_ops is None else trace_ops[s]
        bond, state[s], trace_right = _split_left_with_trace(state[s], cap, t_op, trace_right)
        state[s - 1] = _absorb_right(state[s - 1], bond)
    return state


def apply(roots, channel, cap, exact, *, back_bundle=None, arm_transfers=None):
    """Apply `U rho U†` via sequential ket `U` + bra `U*` and return Hermitian-packed `comb_1ex`."""
    ket_ops, bra_ops = channel
    n = len(roots)
    # Keep intermediate rank feasible for the exact U† trace pullback (<= min(s, N-s) rows),
    # shared identically across SVD, trace-pinned, and TNBT tiers before final compression.
    cap_mid = max(cap + 2, n // 2) if n > 1 else cap
    mid = _apply_half(roots, ket_ops, cap_mid, bra_ops if exact is not None else None)
    one = jnp.ones((1, 1), dtype=next(iter(mid[0].values())).real.dtype)
    id_ops = ({(0, 0, 0, 0): one, (0, 3, 0, 3): one, (3, 3, 3, 3): one},) * n
    out = _apply_half(mid, bra_ops, cap_mid, id_ops if exact is not None else None)
    state = [_hermitianize_site(rt, s, n) for s, rt in enumerate(out)]
    for i in range(n - 1):
        state[i:i + 2] = ex.shift_right(*state[i:i + 2], exact=exact, prefix_sites=i + 1)
    edge = jnp.ones((1, 1), dtype=next(iter(state[0].values())).real.dtype)
    right = {3: edge}
    for i in range(n - 1, 0, -1):
        weights = None
        if back_bundle is not None:
            reading, weights = ex.backbone_step_prep(
                back_bundle[0][i], back_bundle[1][i], arm_transfers[i], right)
        bond, state[i] = ex.split_left(
            state[i], cap=cap, exact=exact, weights=weights, suffix_sites=n - i)
        state[i - 1] = ex.absorb_right(state[i - 1], bond)
        if back_bundle is not None:
            right = ex.backbone_carry(reading, state[i])
    return state

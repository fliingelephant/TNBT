"""Fixed-charge, finite-Fock comb for equilibrium current correlations.

Electronic and bond roots alternate on an open tensor backbone. The closing
hopping term of a physical ring follows that backbone as a finite-state MPO.
Each root has an independent oscillator tooth. A mode stores the two Fock
indices of a Hilbert--Schmidt amplitude as one physical index; a conditional
oscillator exponential acts on each index separately. Energies are meV.
"""
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cached_property, lru_cache
import logging
from time import perf_counter

import numpy as np
import jax
from scipy.linalg import qr, svd

from tnbt import bt
from tnbt.checkpoint import Checkpoint
from tnbt.observability import provenance, quadrature
from tnbt.tn import comb, comb_multi

HBAR_MEV_FS = 658.2119569509067
KB_MEV_K = .08617333262145178
ZERO = (0, 0)
ONE = (1, 1)
I2 = np.eye(2)
OCC = np.diag([0., 1.])
EMPTY = I2 - OCC
RAISE = np.array([[0., 0.], [1., 0.]])
LOWER = RAISE.T
_weighted_cut = jax.jit(bt.cut, static_argnames=('cap',))


@dataclass(frozen=True)
class VibronicChain:
    """One hole with signed nearest-neighbour hopping and independent modes.

    Each local or bond mode is (energy_meV, signed_coupling_meV, Fock_dimension).
    The hopping coefficient multiplies |n+1><n| plus its adjoint.
    """

    n_sites: int
    hopping_mev: float
    local_modes: tuple
    bond_modes: tuple = ()
    periodic: bool = True

    def __post_init__(self):
        if int(self.n_sites) != self.n_sites or self.n_sites < (3 if self.periodic else 2):
            raise ValueError('A periodic chain needs at least three sites; an open chain needs two.')
        if not np.isfinite(self.hopping_mev):
            raise ValueError('The hopping integral must be finite.')
        for field in ('local_modes', 'bond_modes'):
            modes = []
            for energy, coupling, dim in getattr(self, field):
                if not np.isfinite([energy, coupling]).all() or energy <= 0 or dim < 1 or int(dim) != dim:
                    raise ValueError('Each mode needs positive energy, finite coupling and a positive Fock dimension.')
                modes.append((float(energy), float(coupling), int(dim)))
            object.__setattr__(self, field, tuple(modes))
        object.__setattr__(self, 'n_sites', int(self.n_sites))
        object.__setattr__(self, 'hopping_mev', float(self.hopping_mev))

    @cached_property
    def bonds(self):
        return tuple((i, (i+1) % self.n_sites) for i in range(self.n_sites - int(not self.periodic)))


@lru_cache(maxsize=256)
def _force(dim):
    b = np.diag(np.sqrt(np.arange(1, dim)), 1)
    return b + b.T


@lru_cache(maxsize=2048)
def _interval(mode, charge, z):
    energy, coupling, dim = mode
    if charge == 0 or coupling == 0:
        return np.diag(np.exp(z * energy * np.arange(dim)))
    energy, vectors = _spectrum(mode, charge)
    return (vectors * np.exp(z * energy)) @ vectors.T


@lru_cache(maxsize=256)
def _spectrum(mode, charge):
    energy, coupling, dim = mode
    return np.linalg.eigh(np.diag(energy * np.arange(dim)) + charge * coupling * _force(dim))


def _identity(model):
    roots, arms = [], []
    n = model.n_sites
    for i in range(n):
        block = {}
        if i+1 < n:
            block[ZERO, ZERO] = np.ones((1, 1, 1))
        if i:
            block[ONE, ONE] = np.ones((1, 1, 1))
        block[ZERO, ONE] = np.ones((1, 1, 1))
        roots.append(block)
        arms.append(model.local_modes)
        if model.bond_modes and i < len(model.bonds):
            roots.append({(r, r): np.ones((1, 1, 1)) for r in {r for _, r in block}})
            arms.append(model.bond_modes)
    log_dimension = np.log(n) + sum(np.log(m[2]) for tooth in arms for m in tooth)
    arms = [[(np.eye(m[2]) / np.sqrt(m[2])).reshape(1, -1, 1) for m in tooth]
            for tooth in arms]
    roots[0] = {k: v / np.sqrt(n) for k, v in roots[0].items()}
    state = _State(roots, arms)
    for i in range(len(roots)-1, 0, -1):
        state.split(i, False)
    return state, log_dimension


def _row_qr(matrix):
    # Finite-state MPO channels can be exactly dependent. Pivot before
    # transporting them, so a lossless gauge move retains numerical support.
    if matrix.shape[1] == 1:
        return matrix, np.ones((1, 1), matrix.dtype)
    q, r, piv = qr(matrix.conj().T, mode='economic', pivoting=True, check_finite=False)
    diagonal = np.abs(r.diagonal())
    tol = max(matrix.shape) * np.finfo(float).eps * diagonal[0]
    k = max(1, np.count_nonzero(diagonal > tol))
    factor = np.empty((matrix.shape[0], k), matrix.dtype)
    factor[piv] = r[:k].conj().T
    return factor, q[:, :k].conj().T


def _cut(matrix, cap, weight=None, audit=None, exact=None):
    """Right-isometric cut. Drop only numerical null rows when the cap fits."""
    rows, cols = matrix.shape
    if cap is None or cap >= min(rows, cols):
        return _row_qr(matrix)
    if exact is not None and np.any(exact):
        _, fixed = _row_qr(exact)
        # Only a half-completed conjugation can need more rows than requested:
        # its exact trace detector is U, whereas the completed gate has I.
        if audit is not None:
            audit[2] = max(audit[2], len(fixed)-cap)
        cap = max(cap, len(fixed))
        exact = fixed[0].conj() if len(fixed) == 1 else fixed
    else:
        exact = None
    if weight is not None or exact is not None:
        left, right = (np.asarray(x) for x in _weighted_cut(matrix, cap=cap, weight=weight, exact=exact))
        if audit is not None:
            total = np.vdot(matrix, matrix).real
            retained = np.vdot(left, left).real
            audit[0] += 1
            audit[1] = max(audit[1], max(0., 1-retained/total) if total else 0.)
        return left, right
    # Factor the short side before the SVD of wide Fock-coordinate panels.
    if matrix.shape[1] > 2 * matrix.shape[0]:
        small, basis = _row_qr(matrix)
    else:
        small, basis = matrix, None
    try:
        u, s, vh = svd(small, full_matrices=False, check_finite=False, lapack_driver='gesdd')
    except np.linalg.LinAlgError:
        # Retry the same panel with QR iteration when divide-and-conquer fails.
        u, s, vh = svd(small, full_matrices=False, check_finite=True, lapack_driver='gesvd')
        logging.getLogger(__name__).warning('gesvd recovered a %s SVD of shape %s after gesdd failed.',
                                            small.dtype, small.shape)
    count = max(1, min(cap, np.count_nonzero(s > s[0] * max(matrix.shape) * np.finfo(float).eps)))
    right = vh[:count] if basis is None else vh[:count] @ basis
    if audit is not None:
        total = np.dot(s, s)
        audit[0] += 1
        audit[1] = max(audit[1], np.dot(s[count:], s[count:])/total if total else 0.)
    return u[:, :count] * s[:count], right


def _arm_overlap(bra, ket, *, conjugate=True):
    overlap = np.ones((1, 1), complex)
    for a, b in zip(reversed(bra), reversed(ket), strict=True):
        overlap = np.einsum('apc,bpc->ab', a.conj() if conjugate else a, np.einsum('bpd,cd->bpc', b, overlap))
    return overlap


class _State:
    def __init__(self, roots, arms, center=0, audit=None):
        self.roots, self.arms, self.center = roots, arms, center
        self.audit = audit if audit is not None else {'arm': [0, 0., 0], 'backbone': [0, 0., 0]}

    def copy(self):
        # Every update replaces whole tensors. Stored detector and pilot states share safely.
        return _State(self.roots.copy(), self.arms.copy(), self.center)

    def inner(self, other, *, conjugate=True):
        env = {ZERO: np.ones((1, 1), complex)}
        for x, y, a, b in zip(self.roots, other.roots, self.arms, other.arms, strict=True):
            overlap = _arm_overlap(a, b, conjugate=conjugate)
            nxt = {}
            for (l, r), left in x.items():
                if l in env and (l, r) in y:
                    right = np.einsum('ab,bjr->ajr', env[l], y[l, r])
                    right = np.einsum('ij,ajr->air', overlap, right)
                    left = left.conj() if conjugate else left
                    v = left.reshape(-1, left.shape[-1]).T @ right.reshape(-1, right.shape[-1])
                    nxt[r] = v if r not in nxt else nxt[r] + v
            env = nxt
        return env[ONE].item()

    def normalize(self):
        root = self.roots[self.center]
        norm = np.sqrt(sum(np.vdot(a, a).real for a in root.values()))
        self.roots[self.center] = {k: v/norm for k, v in root.items()}
        return norm

    def split(self, site, forward, cap=None, readings=None, heads=None, pinned=None):
        root = self.roots[site]
        suffix = {} if readings is not None else None
        pin_suffix = {} if pinned is not None else None
        factors, out = {}, {}
        for q in sorted({k[int(forward)] for k in root}):
            keys = sorted(k for k in root if k[int(forward)] == q)
            blocks = [root[k].reshape(-1, root[k].shape[-1]).T if forward
                      else root[k].reshape(root[k].shape[0], -1) for k in keys]
            matrix = np.concatenate(blocks, axis=1)
            weight = None
            if readings is not None and q in heads:
                slices = [readings[k].reshape(heads[q].shape[-1], -1) if k in readings
                          else np.zeros((heads[q].shape[-1], b.shape[1]), complex)
                          for k, b in zip(keys, blocks)]
                reading = np.concatenate(slices, axis=1)
                weight = heads[q] @ reading
            exact = None
            if pinned is not None:
                height = next((pinned[k].shape[0] for k in keys if k in pinned), 0)
                if height:
                    exact = np.concatenate([pinned[k].reshape(height, -1) if k in pinned
                                            else np.zeros((height, b.shape[1]), complex)
                                            for k, b in zip(keys, blocks)], axis=1)
            factor, iso = _cut(matrix, cap, weight, self.audit['backbone'], exact)
            if exact is not None:
                pin_suffix[q] = exact @ iso.conj().T
            if suffix is not None and weight is not None:
                suffix[q] = reading @ iso.conj().T
            factors[q] = factor
            start = 0
            for k, b in zip(keys, blocks):
                piece = iso[:, start:start+b.shape[1]]
                v = root[k]
                out[k] = (piece.T.reshape(v.shape[0], v.shape[1], -1) if forward else
                          piece.reshape(-1, v.shape[1], v.shape[2]))
                start += b.shape[1]
        self.roots[site] = out
        step = 1 if forward else -1
        adjacent = self.roots[site+step]
        if forward:
            self.roots[site+1] = {k: (factors[k[0]].T @ v.reshape(v.shape[0], -1)).reshape(-1, *v.shape[1:])
                                  for k, v in adjacent.items() if k[0] in factors}
        else:
            self.roots[site-1] = {k: (v.reshape(-1, v.shape[-1]) @ factors[k[1]]).reshape(*v.shape[:2], -1)
                                  for k, v in adjacent.items() if k[1] in factors}
        self.center = site + step
        return suffix, pin_suffix

    def move(self, site):
        while self.center != site:
            self.split(self.center, self.center < site)

    def reduce_arm(self, site, cap, bundle, pinned=None):
        arm = self.arms[site]
        if not arm:
            return
        root = self.roots[site]
        keys = sorted(root)
        panels = [root[k].transpose(0, 2, 1).reshape(-1, root[k].shape[1]) for k in keys]
        q, center = qr(np.concatenate(panels), mode='economic', check_finite=False)
        cores = []
        for a in arm:
            v = (center @ a.reshape(a.shape[0], -1)).reshape(center.shape[0], *a.shape[1:])
            iso, center = qr(v.reshape(-1, v.shape[-1]), mode='economic', check_finite=False)
            cores.append(iso.reshape(v.shape[0], v.shape[1], -1))
        transfer = np.ones((1, 1), complex)
        pin_transfer = transfer
        for j in range(len(cores)-1, -1, -1):
            core = cores[j] @ center
            reading = weight = None
            if bundle is not None:
                reading = (bundle[0][j] @ transfer).reshape(bundle[0][j].shape[0], -1)
                weight = bundle[1][j] @ reading
            exact = ((pinned[j] @ pin_transfer).reshape(pinned[j].shape[0], -1)
                     if pinned is not None else None)
            center, rows = _cut(core.reshape(core.shape[0], -1), cap, weight, self.audit['arm'], exact)
            if exact is not None:
                pin_transfer = exact @ rows.conj().T
            cores[j] = rows.reshape(-1, core.shape[1], core.shape[-1])
            if reading is not None:
                transfer = reading @ rows.conj().T
        self.arms[site] = cores
        z = q @ center
        start = 0
        out = {}
        for k, p in zip(keys, panels):
            left, _, right = root[k].shape
            out[k] = z[start:start+len(p)].reshape(left, right, -1).transpose(0, 2, 1)
            start += len(p)
        self.roots[site] = out


# A product word has one scalar and a sorted support of electronic operators
# or an oscillator product on one tooth. All local electronic words have
# definite charge transfer, so each active MPO channel carries a definite charge.
def _terms(model, section, index, side, z=None, component=None):
    stride = 2 if model.bond_modes else 1
    a = index * stride
    if section == 'local':
        return [(1., {a: (side, electronic, 'mode', model.local_modes, q, z)})
                for q, electronic in ((0, EMPTY), (1, OCC))]
    i, j = model.bonds[index]
    a, b = i*stride, j*stride
    bath_site = a + 1
    hops = ((LOWER, RAISE, -1j), (RAISE, LOWER, 1j))
    def word(left, right, action=None):
        out = {a: (side, left, None), b: (side, right, None)}
        if action is not None:
            out[bath_site] = (side, I2, *action)
        return out
    if component is not None:
        result = []
        for left, right, phase in hops:
            if component != 'p' and model.hopping_mev:
                result.append((phase * model.hopping_mev, word(left, right)))
            if component != 'e':
                for m, (_, g, _) in enumerate(model.bond_modes):
                    if g:
                        result.append((phase * g, word(left, right, ('current', model.bond_modes, m))))
        return result
    if not model.bond_modes:
        diagonal = np.cosh(z * model.hopping_mev) - 1
        hop = np.sinh(z * model.hopping_mev)
        return [(1., word(I2, I2)), (diagonal, word(OCC, I2)), (diagonal, word(I2, OCC)),
                (hop, word(LOWER, RAISE)), (hop, word(RAISE, LOWER))]
    # Eigenvalues of T=A+A† are 0 and ±1. Exactly evolve the free and
    # displaced oscillators, including t*T, within each eigenspace.
    zero = ('mode', model.bond_modes, 0, z)
    if len(model.bond_modes) == 1:
        # Share the even and odd conditional amplitudes. This reduces the
        # active MPO width of a periodic bond from nine product words to five.
        even = ('even', model.bond_modes, model.hopping_mev, z)
        odd = ('odd', model.bond_modes, model.hopping_mev, z)
        return [(1., word(I2, I2, zero)), (1., word(OCC, I2, even)), (1., word(I2, OCC, even)),
                (1., word(LOWER, RAISE, odd)), (1., word(RAISE, LOWER, odd))]
    result = [(1., word(EMPTY, EMPTY, zero))]
    for sign in (-1, 1):
        action = ('mode', model.bond_modes, sign, z)
        value = .5 * np.exp(z * sign * model.hopping_mev)
        result.extend([(value, word(OCC, EMPTY, action)), (value, word(EMPTY, OCC, action)),
                       (sign*value, word(LOWER, RAISE, action)), (sign*value, word(RAISE, LOWER, action))])
    return result


@lru_cache(maxsize=512)
def _bond_interval(kind, mode, hopping, z):
    plus = np.exp(z*hopping)*_interval(mode, 1, z)
    minus = np.exp(-z*hopping)*_interval(mode, -1, z)
    return (plus-minus)/2 if kind == 'odd' else (plus+minus)/2 - _interval(mode, 0, z)


def _arm_basis(arm, actions):
    """Right-isometric union of the transformed teeth, with no numerical truncation."""
    identity = (None,)
    if all(op == identity for op in actions):
        return arm, {identity: None}
    tensors, old = [], {key: np.ones((1, 1), dtype=arm[0].dtype) for key in actions}
    for j in range(len(arm)-1, -1, -1):
        a = arm[j]
        dim = int(np.sqrt(a.shape[1]))
        pieces = []
        for op in actions:
            v = a
            if op != identity:
                side, kind, modes, k, *duration = op
                u = (_interval(modes[j], k, duration[0]) if kind == 'mode' else
                     _bond_interval(kind, modes[j], k, duration[0]) if kind in ('even', 'odd') else
                     _force(dim) if j == k else None)
                if u is not None:
                    t = a.reshape(a.shape[0], dim, dim, a.shape[-1])
                    # Right-H action is multiplication by the transpose on
                    # the ancillary index; all local H and displacement matrices are real symmetric.
                    if kind == 'mode' and (k == 0 or modes[j][1] == 0):
                        shape = (1, dim, 1, 1) if side == 0 else (1, 1, dim, 1)
                        v = (np.diag(u).reshape(shape) * t).reshape(a.shape)
                    elif side == 0:
                        v = np.einsum('ip,lpqr->liqr', u, t, optimize=True).reshape(a.shape)
                    else:
                        v = np.einsum('iq,lpqr->lpir', u, t, optimize=True).reshape(a.shape)
            pieces.append((v @ old[op]).reshape(a.shape[0], -1))
        c, rows = _row_qr(np.concatenate(pieces))
        tensors.append(rows.reshape(rows.shape[0], a.shape[1], -1))
        old = {op: c[k*a.shape[0]:(k+1)*a.shape[0]] for k, op in enumerate(actions)}
    return list(reversed(tensors)), old


def _path_delta(action):
    side, matrix = action[:2]
    shift = 1 if matrix is RAISE else -1 if matrix is LOWER else 0
    return (shift, 0) if side == 0 else (0, shift)


def _read_rows(site, state, target_arm, target_root, suffix):
    ov = _arm_overlap(state.arms[site], target_arm).T
    return {k: np.einsum('iap,ab,pc->ibc', g, ov, suffix[k[1]], optimize=True)
            for k, g in target_root.items() if k in state.roots[site] and k[1] in suffix}


def _reading(site, state, guide, suffix):
    bases, (tensors, heads) = guide
    arm = bases[site][0] if bases[site] else ()
    return _read_rows(site, state, arm, tensors[site], suffix), heads[site]


def _suffix(state, first, *, guide=None, pinned=None):
    suffix = {ONE: np.ones((1, 1), complex)}
    for s in range(len(state.roots)-1, first-1, -1):
        reading = (_reading(s, state, guide, suffix)[0] if guide is not None else
                   _read_rows(s, state, pinned.arms[s], pinned.roots[s], suffix))
        nxt = {}
        for (l, r), a in reading.items():
            v = a.reshape(a.shape[0], -1) @ state.roots[s][l, r].reshape(-1, a.shape[1]*a.shape[2]).conj().T
            nxt[l] = v if l not in nxt else nxt[l] + v
        suffix = nxt
    return suffix


def _apply(state, terms, ranks, guide=None, pinned=None):
    """Apply a finite sum of product operators along its minimal backbone interval."""
    terms = [(c, word) for c, word in terms if c != 0]
    if not terms:
        s = state.center
        state.roots[s] = {k: np.zeros_like(v) for k, v in state.roots[s].items()}
        return
    coefficient_dtype = np.result_type(*(c for c, _ in terms))
    bounds = [(min(w), max(w)) for _, w in terms]
    left, right = min(v[0] for v in bounds), max(v[1] for v in bounds)
    if state.center < left or state.center > right:
        state.move(min(right, max(left, state.center)))
    shifts = []
    for _, word in terms:
        sums, q = {}, ZERO
        for s in range(min(word), max(word)):
            dk, db = _path_delta(word[s]) if s in word else ZERO
            q = q[0] + dk, q[1] + db
            sums[s] = q
        shifts.append(sums)
    # A channel opens at the first operator and merges into the shared
    # completed channel at the last. A sum of currents has constant MPO
    # width on a ring, including its one wrapping bond.
    begin, end = -1, -2
    edges = []
    for s in range(left-1, right+1):
        if s < left:
            paths, sizes = [begin], {q: v.shape[0] for (q, _), v in state.roots[left].items()}
        else:
            paths = ([begin] if any(a > s for a, _ in bounds) else []) + (
                [end] if any(b <= s for _, b in bounds) else []) + [
                k for k, (a, b) in enumerate(bounds) if a <= s < b]
            sizes = {q: v.shape[-1] for (_, q), v in state.roots[s].items()}
        layout, totals = {}, {}
        for p in paths:
            dk, db = shifts[p][s] if p >= 0 else ZERO
            for q, size in sizes.items():
                out = q[0] + dk, q[1] + db
                if min(out) < 0 or max(out) > 1:
                    continue
                offset = totals.get(out, 0)
                layout[p, q] = out, slice(offset, offset+size)
                totals[out] = offset+size
        edges.append((layout, totals))
    changed = set()
    for s in range(left, right+1):
        trans = []
        if any(a > s for a, _ in bounds):
            trans.append((begin, begin, 1., None))
        if any(b < s for _, b in bounds):
            trans.append((end, end, 1., None))
        for k, ((coef, word), (a, b)) in enumerate(zip(terms, bounds)):
            if a <= s <= b:
                trans.append((begin if s == a else k, end if s == b else k,
                              coef if a == s else 1., word.get(s)))
        actions = [((op[0], *op[2:]) if op is not None and op[2] is not None else (None,))
                   for _, _, _, op in trans]
        arm, maps = _arm_basis(state.arms[s], tuple(dict.fromkeys(actions)))
        state.arms[s] = arm
        if any(k != (None,) for k in maps):
            changed.add(s)
        l_edge, l_dims = edges[s-left]
        r_edge, r_dims = edges[s-left+1]
        root, out = state.roots[s], {}
        # Imaginary-time Gibbs amplitudes stay real. A current insertion or
        # a real-time interval introduces the first complex128 coefficients.
        dtype = np.result_type(coefficient_dtype, *(v.dtype for v in root.values()),
                               *(f.dtype for f in maps.values() if f is not None))
        transformed = {}
        for (pp, pn, c, op), akey in zip(trans, actions):
            for key, block in root.items():
                l, r = key
                if (pp, l) not in l_edge or (pn, r) not in r_edge:
                    continue
                ql, xs = l_edge[pp, l]
                qr_, ys = r_edge[pn, r]
                delta = qr_[0] - ql[0], qr_[1] - ql[1]
                if min(delta) < 0 or max(delta) > 1:
                    continue
                val = c
                if op is not None:
                    side, matrix = op[:2]
                    val *= matrix[delta[side], r[side]-l[side]]
                if val == 0:
                    continue
                frame = maps[akey]
                if frame is None:
                    data = block
                else:
                    name = key, akey
                    if name not in transformed:
                        transformed[name] = np.einsum('lar,ab->lbr', block, frame, optimize=True)
                    data = transformed[name]
                k = ql, qr_
                if k not in out:
                    out[k] = np.zeros((l_dims[ql], data.shape[1], r_dims[qr_]), dtype)
                out[k][xs, :, ys] += val * data
        state.roots[s] = out
    for s in range(left, right):
        state.split(s, True)
    state.center = right
    suffix = _suffix(state, right+1, guide=guide) if guide is not None and right > left else None
    pin_suffix = _suffix(state, right+1, pinned=pinned) if pinned is not None and right > left else None
    for s in range(right, left-1, -1):
        if s in changed:
            state.reduce_arm(s, ranks[0], None if guide is None else guide[0][s],
                             None if pinned is None else pinned.arms[s])
        if s > left:
            reading, heads = _reading(s, state, guide, suffix) if guide is not None else (None, None)
            fix = (_read_rows(s, state, pinned.arms[s], pinned.roots[s], pin_suffix)
                   if pinned is not None else None)
            suffix, pin_suffix = state.split(s, False, ranks[1], reading, heads, fix)


def _schedule(model):
    layers = []
    if model.local_modes:
        layers.append([('local', i) for i in range(model.n_sites)])
    colors, occupied = [], []
    for i, ends in enumerate(model.bonds):
        if not model.hopping_mev and not model.bond_modes:
            break
        k = next((j for j, used in enumerate(occupied) if used.isdisjoint(ends)), len(colors))
        if k == len(colors):
            colors.append([])
            occupied.append(set())
        colors[k].append(('bond', i))
        occupied[k].update(ends)
    layers += colors
    if not layers:
        return ()
    return tuple((group, scale) for group, scale in (
        [(g, .5) for g in layers[:-1]] + [(layers[-1], 1.)] +
        [(g[::-1], .5) for g in layers[-2::-1]]))


def _step(state, model, schedule, z, ranks, guide=None, *, thermal=False, trace_targets=None):
    for group, scale in schedule:
        for section, i in group:
            left = _terms(model, section, i, 0, z*scale)
            midway = identity = None
            if trace_targets is not None:
                # ⟨I, U Y U†⟩=⟨U, U Y⟩=⟨I,Y⟩. The exact intermediate
                # detector is a small-rank local unitary on the normalized
                # identity. Pin its actual suffix span at both types of cut.
                identity, bank = trace_targets
                key = section, i, z*scale
                if key not in bank:
                    target = identity.copy()
                    _apply(target, left, (None, None))
                    bank[key] = target
                midway = bank[key]
            _apply(state, left, ranks, guide, midway)
            if not thermal:
                _apply(state, _terms(model, section, i, 1, z.conjugate()*scale), ranks, guide, identity)


def _detector(thermal, model, component, ranks):
    state = thermal.copy()
    terms = [op for i in range(len(model.bonds)) for op in _terms(model, 'bond', i, 0, component=component)]
    _apply(state, terms, ranks)
    return state


def _fit(pilots, weights, rank):
    """Build shared square-root observability factors on the physical comb cuts."""
    import jax.numpy as jnp
    n = len(pilots[0].roots)
    width = max(v.shape[1] for x in pilots for r in x.roots for v in r.values())
    def samples():
        for state, w in zip(pilots, weights):
            roots = jax.tree.map(jnp.asarray, state.roots)
            arms = jax.tree.map(jnp.asarray, state.arms)
            yield (roots, arms), comb.sector_marginals(roots, width, real=False), w
    fitted = comb.fit_samples(samples(), n, rank, lambda r, o: comb_multi._compress_backbone_complex(
        comb.project_sectors(r, o), rank), arm_bt=True, backbone_bt=True, compress_arm=comb.compress_coupled_arm)
    return jax.tree.map(np.asarray, (fitted['bundles'] or [None]*n, fitted['back_bundle']))


def _thermal_occupations(state):
    state = state.copy()
    values = []
    for s, tooth in enumerate(state.arms):
        state.move(s)
        metric = sum(b.transpose(0, 2, 1).reshape(-1, b.shape[1]).conj().T @
                     b.transpose(0, 2, 1).reshape(-1, b.shape[1]) for b in state.roots[s].values())
        site_values = []
        for core in tooth:
            d = int(np.sqrt(core.shape[1]))
            x = core.reshape(core.shape[0], d, d, -1)[:, -1].reshape(core.shape[0], -1)
            site_values.append(float(np.vdot(x, metric @ x).real))
            temp = (metric @ core.reshape(core.shape[0], -1)).reshape(core.shape)
            metric = core.reshape(-1, core.shape[-1]).conj().T @ temp.reshape(-1, temp.shape[-1])
        values.append(site_values)
    return values


def _energy_expectation(state, model):
    """Measure H on the physical copy directly, without applying or truncating an MPO."""
    prefix = [{ZERO: np.ones((1, 1), complex)}]
    for root in state.roots:
        following = {}
        for (l, r), t in root.items():
            if l in prefix[-1]:
                v = np.einsum('aib,ac,cid->bd', t.conj(), prefix[-1][l], t, optimize=True)
                following[r] = v if r not in following else following[r]+v
        prefix.append(following)
    suffix = [{ONE: np.ones((1, 1), complex)}]
    for root in reversed(state.roots):
        following = {}
        for (l, r), t in root.items():
            if r in suffix[-1]:
                v = np.einsum('aib,bd,cid->ac', t.conj(), suffix[-1][r], t, optimize=True)
                following[l] = v if l not in following else following[l]+v
        suffix.append(following)
    suffix.reverse()

    @lru_cache(None)
    def oscillator(site, mode, force):
        tooth = state.arms[site]
        copy = tooth.copy()
        a = tooth[mode]
        dim = int(np.sqrt(a.shape[1]))
        t = a.reshape(a.shape[0], dim, dim, a.shape[-1])
        y = (np.einsum('ip,lpqr->liqr', _force(dim), t, optimize=True) if force else
             t * np.arange(dim)[None, :, None, None])
        copy[mode] = y.reshape(a.shape)
        return _arm_overlap(tooth, copy)

    def measure(word):
        a, b = min(word), max(word)
        env = prefix[a]
        shift = 0
        for site in range(a, b+1):
            root = state.roots[site]
            op, moment = word.get(site, (I2, None))
            after = shift + (1 if op is RAISE else -1 if op is LOWER else 0)
            nxt = {}
            for (l, r), x in root.items():
                left, right = (l[0]+shift, l[1]), (r[0]+after, r[1])
                if l not in env or (left, right) not in root:
                    continue
                coeff = op[right[0]-left[0], r[0]-l[0]]
                if not coeff:
                    continue
                z = np.einsum('ab,bjr->ajr', env[l], x, optimize=True)
                if moment is not None:
                    z = np.einsum('ij,ajr->air', moment, z, optimize=True)
                y = root[left, right]
                value = coeff * (y.reshape(-1, y.shape[-1]).conj().T @ z.reshape(-1, z.shape[-1]))
                nxt[r] = value if r not in nxt else nxt[r]+value
            shift, env = after, nxt
        return sum(np.sum(e*suffix[b+1][q]) for q, e in env.items() if q in suffix[b+1]).real

    stride = 2 if model.bond_modes else 1
    free = local = hopping = assisted = 0.
    for site in range(len(state.roots)):
        local_site = site % stride == 0
        modes = model.local_modes if local_site else model.bond_modes
        for m, (energy, g, _) in enumerate(modes):
            free += energy * measure({site: (I2, oscillator(site, m, False))})
            if local_site and g:
                local += g * measure({site: (OCC, oscillator(site, m, True))})
    for i, j in model.bonds:
        hop = {i*stride: (LOWER, None), j*stride: (RAISE, None)}
        hopping += 2*model.hopping_mev*measure(hop)
        for m, (_, g, _) in enumerate(model.bond_modes):
            if g:
                site = i*stride+1
                assisted += 2*g*measure({**hop, site: (I2, oscillator(site, m, True))})
    return dict(electronic=hopping, phonon=free, holstein=local, peierls=assisted)


def _packed(state):
    return state.roots, state.arms, state.center, state.audit


def _localized_thermal_amplitude(model, temperature, initial_site):
    roots, arms = [], []
    stride = 2 if model.bond_modes else 1
    origin = stride*initial_site
    for s in range(model.n_sites + (len(model.bonds) if model.bond_modes else 0)):
        left, right = (ZERO if s <= origin else ONE), (ZERO if s < origin else ONE)
        roots.append({(left, right): np.ones((1, 1, 1), complex)})
        modes = model.local_modes if s % stride == 0 else model.bond_modes
        tooth = []
        for energy, _, dim in modes:
            weights = np.exp(-energy*np.arange(dim)/(2*KB_MEV_K*temperature))
            tooth.append(np.diag(weights/np.linalg.norm(weights)).astype(complex).reshape(1, -1, 1))
        arms.append(tooth)
    # Every branch is initially a normalized product. Its center can be
    # placed at the occupied root without sweeping the entire lattice.
    return _State(roots, arms, origin)


def _rotate_tooth(arm, modes, z, occupation):
    """Apply the free ancillary phase and an optional definite physical occupation."""
    moved = []
    for a, mode in zip(arm, modes, strict=True):
        dim = mode[2]
        phase = np.diag(_interval(mode, 0, z))
        t = a.reshape(a.shape[0], dim, dim, a.shape[-1])
        if occupation == 0 or (occupation == 1 and mode[1] == 0):
            # Compute only the energy difference. Every diagonal of a thermal
            # amplitude is exactly fixed by conjugation with the free mode.
            difference = phase[:, None]*phase.conj()[None, :]
            np.fill_diagonal(difference, 1.)
            t = t * difference[None, :, :, None]
        else:
            if occupation == 1:
                t = np.einsum('ip,lpqr->liqr', _interval(mode, 1, z), t, optimize=True)
            t = t * phase.conj()[None, None, :, None]
        moved.append(t.reshape(a.shape))
    return moved


def _localized_step(state, model, schedule, z, ranks, touched):
    stride = 2 if model.bond_modes else 1
    for group, scale in schedule:
        interval = z*scale
        for section, i in group:
            site = i*stride
            if section == 'local':
                modes = model.local_modes
                possible = {r[0]-l[0] for l, r in state.roots[site]}
                charge = next(iter(possible)) if len(possible) == 1 else None
                driven = 1 in possible
                bath_site = site
            else:
                a, b = model.bonds[i]
                driven = any(r[0]>l[0] for e in (a*stride, b*stride) for l, r in state.roots[e])
                modes = model.bond_modes
                bath_site = site+1 if modes else None
                charge = None if driven else 0
            if modes:
                # A genuinely untouched tooth in a structurally empty region
                # stays in sqrt(rho_free). An arm visited earlier still needs
                # its free two-sided evolution even after the charge departs.
                coupled = any(m[1] for m in modes)
                if coupled and driven:
                    touched[bath_site] = True
                if touched[bath_site] or (section == 'bond' and driven):
                    state.arms[bath_site] = _rotate_tooth(state.arms[bath_site], modes, interval, charge)
            if section == 'local' and (charge is not None or not coupled):
                continue
            if section == 'bond' and not driven:
                continue
            _apply(state, _terms(model, section, i, 0, interval), ranks)


def _probabilities(state, model):
    """Compute raw ||P_n X||² in one traversal of the canonical backbone."""
    stride = 2 if model.bond_modes else 1
    p = np.zeros(model.n_sites)
    initial = state.center
    occupied = [s for s in range(0, len(state.roots), stride)
                if any(r[0]>l[0] for l, r in state.roots[s])]
    for direction in (-1, 1):
        scan = state.copy()
        sites = (range(initial, min(initial, occupied[0])-1, -1) if direction < 0 else
                 range(initial+1, occupied[-1]+1))
        for site in sites:
            if site != initial:
                scan.split(site-direction, direction > 0)
            if site % stride == 0:
                p[site//stride] = sum(np.vdot(v, v).real for (l, r), v in scan.roots[site].items() if r[0]>l[0])
    norm_sq = sum(np.vdot(v, v).real for v in state.roots[initial].values())
    return p, norm_sq


def localized_populations(model, temperature_k, times_fs, *, initial_site, step_fs, arm_rank=12,
                          back_rank=16, checkpoint=None, checkpoint_every=8, emit=None):
    """Propagate a finite-Fock thermofield amplitude from a localized carrier.

    X(0)=|i><i|⊗sqrt(rho_B) and X(t)=exp(-iHt/ℏ)X(0)exp(+iH_B t/ℏ).
    The right free-bath rotation preserves the reduced density X X†. The
    fixed auxiliary electron stays at i. Output populations and norm² retain
    every truncation loss. Emit receives (time_fs, raw_populations).
    """
    times = np.asarray(times_fs, dtype=np.float64)
    if not (np.isfinite(temperature_k) and temperature_k > 0 and np.isfinite(step_fs) and step_fs > 0):
        raise ValueError('Temperature and time step must be finite and positive.')
    if (np.ndim(initial_site) or int(initial_site) != initial_site or not 0 <= initial_site < model.n_sites or
            any(int(n) != n or n < 1 for n in (arm_rank, back_rank, checkpoint_every))):
        raise ValueError('Use a valid initial site, positive ranks and a positive checkpoint interval.')
    if (times.ndim != 1 or not len(times) or times[0] != 0 or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError('Output times must start at zero and increase.')
    steps = np.rint(times/step_fs).astype(int)
    if not np.allclose(steps*step_fs, times, atol=1e-9, rtol=1e-12) or np.any(np.diff(steps) <= 0):
        raise ValueError('Output times must lie on the integration grid.')
    key = provenance('finite-fock-localized/v1', (model.n_sites, model.hopping_mev, model.local_modes,
                     model.bond_modes, model.periodic), temperature_k, int(initial_site), times,
                     step_fs, arm_rank, back_rank)
    disk = Checkpoint(checkpoint, key) if checkpoint else None
    ranks = arm_rank, back_rank
    schedule = _schedule(model)
    requested = frozenset(steps)
    with disk.locked() if disk is not None else nullcontext():
        saved = disk.load() if disk is not None else None
        if saved and 'result' in saved:
            return saved['result']
        if saved:
            state = _State(*saved['state'])
            touched = saved['touched']
            raw, norms = list(saved['raw']), list(saved['norms'])
            timing, readout_s = list(saved['timing']), saved['readout_s']
            resume_steps, writes = saved['resume_steps']+[saved['index']], saved['writes']
            first = saved['index']+1
        else:
            state = _localized_thermal_amplitude(model, temperature_k, initial_site)
            touched = [False]*len(state.roots)
            raw, norms, timing, readout_s = [], [], [0.], 0.
            resume_steps, writes, first = [], 0, 0
        for k in range(first, int(steps[-1])+1):
            if k:
                started = perf_counter()
                _localized_step(state, model, schedule, -1j*step_fs/HBAR_MEV_FS, ranks, touched)
                timing.append(perf_counter()-started)
            if k in requested:
                started = perf_counter()
                p, norm_sq = _probabilities(state, model)
                raw.append(p)
                norms.append(norm_sq)
                readout_s += perf_counter()-started
            if disk is not None and (k % checkpoint_every == 0 or k == steps[-1]):
                writes += 1
                disk.save(dict(index=k, state=_packed(state), touched=touched, raw=np.asarray(raw),
                               norms=np.asarray(norms), timing=np.asarray(timing), readout_s=readout_s,
                               resume_steps=resume_steps, writes=writes))
            if emit is not None and k in requested:
                emit(times[len(raw)-1], p.copy())
        raw, norms = np.asarray(raw), np.asarray(norms)
        diag = dict(arm_rank=arm_rank, back_rank=back_rank, step_fs=step_fs, steps=int(steps[-1]),
                    initial_site=int(initial_site), readout_s=readout_s, active_teeth=sum(touched),
                    max_norm_loss=float(np.max(1.-norms, initial=0.)),
                    max_norm_gain=float(np.max(norms-1., initial=0.)),
                    max_population_sum_vs_norm_squared=float(np.max(np.abs(raw.sum(axis=1)-norms))),
                    cut_audit=state.audit, resume_steps=resume_steps, checkpoint_writes=writes+int(disk is not None))
        result = dict(times_fs=times, raw_populations=raw, norm_squared=norms,
                      step_wall_s=np.asarray(timing), diagnostics=diag)
        if disk is not None:
            disk.save(dict(result=result))
        return result


def equilibrium_current(model, temperature_k, times_fs, *, step_fs, thermal_steps,
                        arm_rank=12, back_rank=16, observability='none', guide_samples=6,
                        guide_rank=8, dual_arm_rank=6, dual_back_rank=8, components=False,
                        thermal_arm_rank=None, thermal_back_rank=None, readout='direct',
                        checkpoint=None, checkpoint_every=8, emit=None):
    """Return the signed unsymmetrized equilibrium correlation of j/(ea/ℏ), in meV².

    Source Y=j exp(-βH/2)/√Z is a complex Hilbert--Schmidt amplitude.
    Real time evolves H_L−H_R. The detector is Y, so C(t)=⟨Y|Y(t)⟩.
    The symmetric readout uses the real Hamiltonian and imaginary sources:
    C_ab(t+s) = -Y_a(t)^T Y_b(s). Adjacent steps supply odd output lags.
    Independent bond coordinates enter both current insertions. Both readouts
    train a full guide against the same adjoint detectors over the requested
    physical lag horizon. A checkpoint commits each cursor before its callback.
    """
    times = np.asarray(times_fs, dtype=np.float64)
    if not (np.isfinite(temperature_k) and temperature_k > 0 and np.isfinite(step_fs) and step_fs > 0):
        raise ValueError('Temperature and time step must be finite and positive.')
    if (times.ndim != 1 or not len(times) or times[0] != 0 or not np.all(np.isfinite(times))
            or np.any(np.diff(times) <= 0)):
        raise ValueError('Output times must start at zero and increase.')
    steps = np.rint(times/step_fs).astype(int)
    if not np.allclose(steps*step_fs, times, atol=1e-9, rtol=1e-12) or np.any(np.diff(steps) <= 0):
        raise ValueError('Output times must lie on the integration grid.')
    if readout not in ('direct', 'symmetric'):
        raise ValueError('readout must be direct or symmetric.')
    dual = dual_arm_rank, dual_back_rank
    thermal_ranks = (arm_rank if thermal_arm_rank is None else thermal_arm_rank,
                     back_rank if thermal_back_rank is None else thermal_back_rank)
    if (observability not in ('none', 'trace_only', 'full') or
            any(int(k) != k or k <= 0 for k in (thermal_steps, arm_rank, back_rank, guide_samples,
                                                   guide_rank, *dual, *thermal_ranks, checkpoint_every))):
        raise ValueError('Time-step counts and ranks must be positive integers; observability must be none, trace_only or full.')
    ranks = arm_rank, back_rank
    protocol = 'finite-fock-current/v4' if readout == 'direct' else 'finite-fock-symmetric-current/v1'
    experiment = provenance(protocol, (model.n_sites, model.hopping_mev, model.local_modes,
                            model.bond_modes, model.periodic), temperature_k, times, step_fs, thermal_steps,
                            ranks, observability, guide_samples, guide_rank, dual, thermal_ranks, components)
    disk = Checkpoint(checkpoint, experiment) if checkpoint else None
    schedule = _schedule(model)
    identity, _ = _identity(model)
    trace_targets = (identity, {}) if observability != 'none' else None
    def put(**payload):
        if disk is not None:
            disk.save(payload)
    with disk.locked() if disk is not None else nullcontext():
        saved = disk.load() if disk is not None else None
        stats = dict(thermal_s=0., stationarity_s=0., source_s=0., guide_propagation_s=0., guide_fit_s=0., realtime_s=0.)
        if saved:
            stats.update(saved['stats'])
            if saved['stage'] == 'done':
                return saved['result']
        beta = 1/(KB_MEV_K*temperature_k)
        names = ('e', 'p') if components else ('total',)
        if not saved or saved['stage'] == 'thermal':
            origin = perf_counter()
            if saved:
                thermal, log_z, start = _State(*saved['thermal']), saved['log_z'], saved['index']
            else:
                thermal, log_z = _identity(model)
                start = 0
            for k in range(start, thermal_steps):
                _step(thermal, model, schedule, -beta/(2*thermal_steps), thermal_ranks, thermal=True)
                last_norm = thermal.normalize()
                log_z += 2*np.log(last_norm)
                if disk is not None and (k+1) % checkpoint_every == 0 and k+1 < thermal_steps:
                    stats['thermal_s'] += perf_counter()-origin
                    put(stage='thermal', index=k+1, thermal=_packed(thermal), log_z=log_z, stats=stats)
                    origin = perf_counter()
            top = _thermal_occupations(thermal)
            energies = _energy_expectation(thermal, model)
            diagnostics = dict(thermal_energy_mev=sum(energies.values()), thermal_energy_parts_mev=energies,
                               thermal_arm_rank=thermal_ranks[0], thermal_back_rank=thermal_ranks[1],
                               thermal_top_occupation=top, thermal_last_step_energy_mev=-2*thermal_steps/beta*np.log(last_norm),
                               thermal_cut_audit=thermal.audit)
            stats['thermal_s'] += perf_counter()-origin
            origin = perf_counter()
            stationary = thermal.copy()
            _step(stationary, model, schedule, -1j*step_fs/HBAR_MEV_FS, ranks)
            distance_sq = stationary.inner(stationary).real + thermal.inner(thermal).real - 2*thermal.inner(stationary).real
            diagnostics['thermal_stationarity_one_step_hs'] = float(np.sqrt(max(0., distance_sq)))
            stats['stationarity_s'] += perf_counter()-origin
            origin = perf_counter()
            detectors = {name: _detector(thermal, model, name, ranks) for name in names}
            stats['source_s'] += perf_counter()-origin
        else:
            log_z, diagnostics = saved['log_z'], saved['diagnostics']
            detectors = {k: _State(*v) for k, v in saved['detectors'].items()}

        if saved and saved['stage'] == 'real':
            guide = saved['guide']
            states = {k: _State(*v) for k, v in saved['states'].items()}
            samples, resume_step = saved['samples'], saved['index']
        else:
            guide = None
            if observability == 'full':
                if saved and saved['stage'] == 'guide':
                    pilot = {k: _State(*v) for k, v in saved['pilot'].items()}
                    frames = [_State(*v) for v in saved['frames']]
                    weights, first = saved['weights'], saved['index']+1
                else:
                    pilot = {n: x.copy() for n, x in detectors.items() if x.inner(x).real > 0}
                    frames, weights, first = [], [], 0
                mass = quadrature(np.arange(steps[-1]+1), guide_samples)
                origin = perf_counter()
                for k in range(first, steps[-1]+1):
                    if k:
                        for x in pilot.values():
                            _step(x, model, schedule, 1j*step_fs/HBAR_MEV_FS, dual, trace_targets=trace_targets)
                    if k in mass:
                        frames.extend(x.copy() for x in pilot.values())
                        weights.extend([mass[k]] * len(pilot))
                    if disk is not None and (k % checkpoint_every == 0 or k == steps[-1]):
                        stats['guide_propagation_s'] += perf_counter()-origin
                        put(stage='guide', index=k, detectors={n: _packed(x) for n, x in detectors.items()},
                            pilot={n: _packed(x) for n, x in pilot.items()}, frames=[_packed(x) for x in frames],
                            weights=weights, log_z=log_z, diagnostics=diagnostics, stats=stats)
                        origin = perf_counter()
                stats['guide_propagation_s'] += perf_counter()-origin
                origin = perf_counter()
                guide = _fit(frames, weights, guide_rank) if frames else None
                stats['guide_fit_s'] += perf_counter()-origin
            states = {key: value.copy() for key, value in detectors.items()}
            samples = {a+b: [] for a in names for b in names}
            resume_step = -1
        # Two consecutive physical lags can share one propagation step. Store
        # the sample count as well as that step so an interrupted odd-lag
        # callback can resume its even sibling without repeating evolution.
        output_steps = {}
        for sample, lag in enumerate(steps):
            k = int(lag) if readout == 'direct' else (int(lag)+1)//2
            output_steps.setdefault(k, []).append(sample)
        last_step = max(output_steps)
        norm0 = {k: v.inner(v).real for k, v in detectors.items()}
        live = [k for k in names if norm0[k] > 0]
        origin = perf_counter()
        def save_real(k):
            nonlocal origin
            stats['realtime_s'] += perf_counter()-origin
            put(stage='real', index=k, detectors={n: _packed(x) for n, x in detectors.items()},
                states={n: _packed(x) for n, x in states.items()}, samples=samples, log_z=log_z,
                diagnostics=diagnostics, stats=stats, guide=guide)
            origin = perf_counter()
        for k in range(max(0, resume_step), last_step+1):
            first = len(next(iter(samples.values())))
            events = [j for j in output_steps.get(k, ()) if j >= first]
            previous = None
            if k > max(0, resume_step):
                if readout == 'symmetric' and any(steps[j] % 2 for j in events):
                    previous = {n: s.copy() for n, s in states.items()}
                for name in live:
                    _step(states[name], model, schedule, -1j*step_fs/HBAR_MEV_FS, ranks, guide, trace_targets=trace_targets)
            due = disk is not None and (k % checkpoint_every == 0 or k == last_step)
            for j in events:
                if readout == 'direct':
                    bra = detectors
                else:
                    bra = previous if steps[j] % 2 else states
                for a in names:
                    for b in names:
                        value = 0j
                        if a in live and b in live:
                            value = (bra[a].inner(states[b]) if readout == 'direct' else
                                     -bra[a].inner(states[b], conjugate=False))
                        samples[a+b].append(value)
                if due and (emit is not None or j == events[-1]):
                    save_real(k)
                if emit is not None:
                    emit(times[j], sum(v[-1] for v in samples.values()))
            if due and not events and k != resume_step:
                save_real(k)
        stats['realtime_s'] += perf_counter()-origin
        pieces = {k: np.asarray(v, dtype=np.complex128) for k, v in samples.items()}
        diagnostics.update(thermal_steps=thermal_steps, arm_rank=arm_rank, back_rank=back_rank,
                           step_fs=step_fs, observability=observability, guide_samples=guide_samples,
                           norm_drift={k: states[k].inner(states[k]).real/norm0[k]-1 for k in live},
                           normalized_hilbert_trace_drift={k: abs(identity.inner(states[k])-identity.inner(detectors[k]))
                                                          for k in live},
                           guide_rank=guide_rank, dual_arm_rank=dual_arm_rank, dual_back_rank=dual_back_rank,
                           real_cut_audit={k: states[k].audit for k in live},
                           final_arm_width={k: max((max(a.shape[0], a.shape[-1]) for tooth in states[k].arms for a in tooth),
                                                  default=1) for k in live},
                           final_backbone_sector_width={k: max(max(v.shape[0], v.shape[-1]) for root in states[k].roots
                                                              for v in root.values()) for k in live},
                           cut_audit_fields=('rank_limited_blocks', 'largest_relative_discarded_squared_norm',
                                             'largest_intermediate_trace_rank_above_cap'),
                           readout=readout, steps=last_step, physical_lag_steps=int(steps[-1]),
                           forward_updates=last_step*len(live), forward_horizon_fs=last_step*step_fs,
                           guide_horizon_fs=float(times[-1]) if observability == 'full' else 0.,
                           guide_updates=int(steps[-1])*len(live) if observability == 'full' else 0.,
                           timings=stats)
        result = dict(times_fs=times, correlation_mev2=sum(pieces.values()), log_z=float(log_z),
                      diagnostics=diagnostics)
        if components:
            result['components_mev2'] = pieces
        put(stage='done', stats=stats, result=result)
        return result

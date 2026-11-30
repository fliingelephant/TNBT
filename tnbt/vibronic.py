"""Shared-mode vibronic Hamiltonians and observable-weighted wavepacket TDVP.

All energies are in eV and all times in fs. A wavepacket is a tuple of complex128
MPS cores with an electronic site first. A mode site has a physical oscillator
index and an optional passive ancilla index, fused in that order. Public state
operations return the orthogonality center at the electronic site.
"""
from functools import lru_cache, partial
from operator import index
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import bt
from tnbt.evolve import tdvp

HBAR_EV_FS = 0.6582119569509067


class _Electronic(NamedTuple):
    operators: object


class _Mode(NamedTuple):
    diagonal_channels: object
    diagonals: object
    dense_channels: object
    matrices: object


def product_state(electronic, modes):
    """Make a product wavepacket from local vectors or physical-by-ancilla matrices."""
    center = jnp.asarray(electronic, dtype=jnp.complex128).reshape(1, -1, 1)
    cores = []
    for mode in modes:
        vector = jnp.asarray(mode, dtype=jnp.complex128).ravel()
        unit, norm = bt.unit_norm(vector)
        cores.append(unit.reshape(1, -1, 1))
        center = center * norm
    return (center, *cores)


def electronic_apply(state, matrix):
    """Apply a rectangular transition on the electronic site."""
    matrix = jnp.asarray(matrix, dtype=jnp.complex128)
    return (jnp.einsum('ij,ljr->lir', matrix, state[0]), *state[1:])


def inner(bra, ket):
    """Hilbert inner product between packets on the same physical sites."""
    if all(b is k for b, k in zip(bra[1:], ket[1:], strict=True)):
        return jnp.vdot(bra[0], ket[0])
    overlap = jnp.ones((1, 1), dtype=jnp.complex128)
    for b, k in zip(bra, ket, strict=True):
        overlap = _overlap_left(overlap, b, k)
    return overlap[0, 0]


@jax.jit
def _physical_gate(core, gate):
    left, fused, right = core.shape
    physical = len(gate)
    data = core.reshape(left, physical, fused // physical, right)
    return jnp.einsum('qp,lpar->lqar', gate, data).reshape(core.shape)


@jax.jit
def _overlap_left(left, bra, ket):
    return jnp.einsum('apb,apd->bd', bra.conj(), jnp.einsum('ac,cpd->apd', left, ket))


def electronic_density(state):
    """Reduced electronic density for a packet centered on the electronic site."""
    electronic = state[0][0]
    return electronic @ electronic.conj().T


@jax.jit
def _left_split(core):
    left, physical, right = core.shape
    q, r = bt.qr(core.reshape(left * physical, right))
    return q.reshape(left, physical, -1), r


@jax.jit
def _absorb_left(bond, right):
    return jnp.einsum('ab,bpc->apc', bond, right)


@jax.jit
def _absorb_right(left, bond):
    return jnp.einsum('apb,bc->apc', left, bond)


@jax.jit
def _reading(core, head, transfer):
    reading = jnp.einsum('gps,sr->gpr', core, transfer)
    return reading, head @ reading.reshape(reading.shape[0], -1)


@jax.jit
def _carry(reading, right):
    return jnp.einsum('gpr,bpr->gb', reading, right.conj())


@partial(jax.jit, static_argnames=('cap',))
def _right_split(core, cap, weight):
    left, physical, right = core.shape
    # Guide factors are checked once where the guide is built.
    bond, iso = bt._cut(core.reshape(left, physical * right), cap, weight=weight)
    return bond, iso.reshape(-1, physical, right)


def bond_ranks(rank, count):
    """Return the cap after each of the first count sites, electronic site first."""
    if isinstance(rank, (int, np.integer)):
        if rank < 1:
            raise ValueError('Bond ranks must be positive integers.')
        return (int(rank),) * count
    caps = tuple(index(cap) for cap in rank)
    if len(caps) != count or any(cap < 1 for cap in caps):
        raise ValueError(f'Supply {count} positive bond ranks in chain order.')
    return caps


def combine(states, coefficients, rank, *, guide=None):
    """Compress a coherent sum of packets. The coefficients can be complex."""
    if len(states) != len(coefficients) or not states:
        raise ValueError('Supply one coefficient per packet.')
    first = states[0]
    caps = bond_ranks(rank, len(first) - 1)
    if all(all(a is b for a, b in zip(first[1:], state[1:], strict=True)) for state in states):
        cores = [sum(c * state[0] for state, c in zip(states, coefficients)), *first[1:]]
        if all(core.shape[-1] <= cap for core, cap in zip(cores[:-1], caps, strict=True)):
            return tuple(cores)
    else:
        cores = [jnp.concatenate([c * state[0] for c, state in zip(coefficients, states)], axis=2)]
        for block in zip(*(state[1:-1] for state in states), strict=True):
            left = sum(core.shape[0] for core in block)
            right = sum(core.shape[2] for core in block)
            core_sum = jnp.zeros((left, block[0].shape[1], right), dtype=jnp.complex128)
            left = right = 0
            for core in block:
                nl, _, nr = core.shape
                core_sum = core_sum.at[left:left + nl, :, right:right + nr].set(core)
                left += nl
                right += nr
            cores.append(core_sum)
        cores.append(jnp.concatenate([state[-1] for state in states], axis=0))
    for j in range(len(cores) - 1):
        cores[j], bond = _left_split(cores[j])
        cores[j + 1] = _absorb_left(bond, cores[j + 1])
    transfer = jnp.ones((1, 1), dtype=jnp.complex128)
    for j in reversed(range(1, len(cores))):
        reading, weight = _reading(guide[0][j], guide[1][j], transfer) if guide is not None else (None, None)
        bond, cores[j] = _right_split(cores[j], caps[j-1], weight)
        cores[j - 1] = _absorb_right(cores[j - 1], bond)
        if reading is not None:
            transfer = _carry(reading, cores[j])
    return tuple(cores)


def fit_guide(states, weights, rank):
    """Fit square roots of right-cut marginals of weighted detector wavepackets."""
    weights = np.asarray(weights, dtype=np.float64)
    if (rank < 1 or weights.shape != (len(states),) or not np.all(np.isfinite(weights) & (weights >= 0))
            or not np.any(weights)):
        raise ValueError('A detector ensemble needs a positive rank, finite nonnegative weights and positive total mass.')
    packed = []
    for site in zip(*states, strict=True):
        left = max(core.shape[0] for core in site)
        right = max(core.shape[-1] for core in site)
        packed.append(jnp.stack([jnp.pad(core, ((0, left-core.shape[0]), (0, 0), (0, right-core.shape[2])))
                                 for core in site]))
    boundary = jnp.sqrt(jnp.asarray(weights))[:, None, None]
    cores, heads, _ = bt.compress_chain(packed, None, rank, left_factor=boundary)
    bt.require_finite_weights((cores, heads))
    return tuple(cores), tuple(heads)


def _mode_action(site, block, matrices, *, diagonal):
    """Apply one physical matrix per selected channel, leaving its ancilla untouched."""
    count, left, fused, right = block.shape
    size = site.diagonals.shape[-1]
    local = block.reshape(count, left, size, fused // size, right)
    if diagonal:
        value = matrices[:, None, :, None, None] * local
    else:
        value = bt.contract('wqp,wlpab->wlqab', matrices, local)
    return value.reshape(count, left, fused, right)


def _left_open(site, left, core):
    """MPO action through this site, exposing its right operator index."""
    if isinstance(site, _Electronic):
        value = jnp.einsum('bc,cpr->bpr', left[0], core)
        return bt.contract('wqp,lpr->wlqr', site.operators, value)
    opened = jnp.einsum('wij,jpr->wipr', left, core)
    completed = opened[0]
    for channels, matrices, diag in ((site.diagonal_channels, site.diagonals, True),
                                     (site.dense_channels, site.matrices, False)):
        if len(channels):
            completed = completed + _mode_action(site, opened[channels], matrices, diagonal=diag).sum(axis=0)
    return opened.at[0].set(completed)


def _right_open(site, right, core):
    """MPO action through a nuclear site, exposing its left operator index."""
    opened = jnp.einsum('lps,wrs->wlpr', core, right)
    identity = opened[0]
    for channels, matrices, diag in ((site.diagonal_channels, site.diagonals, True),
                                     (site.dense_channels, site.matrices, False)):
        if len(channels):
            block = jnp.broadcast_to(identity, (len(channels), *identity.shape))
            opened = opened.at[channels].add(_mode_action(site, block, matrices, diagonal=diag))
    return opened


@jax.jit
def _left_environment(site, left, core):
    return jnp.einsum('apc,wapb->wcb', core.conj(), _left_open(site, left, core))


@jax.jit
def _right_environment(site, right, core):
    return jnp.einsum('apc,wbpc->wab', core.conj(), _right_open(site, right, core))


@partial(jax.jit, static_argnames=('krylov',))
def _evolve_site(site, core, left, right, dt, krylov):
    def action(x):
        return jnp.einsum('wlps,wrs->lpr', _left_open(site, left, x), right)
    return tdvp.lanczos_hermitian_expm(action, core, dt, min(core.size, krylov))


@partial(jax.jit, static_argnames=('krylov',))
def _evolve_bond(bond, left, right, dt, krylov):
    def action(x):
        return jnp.einsum('wls,wrs->lr', left @ x, right)
    return tdvp.lanczos_hermitian_expm(action, bond, dt, min(bond.size, krylov))


@partial(jax.jit, static_argnames=('capacity',))
def _enrich_suffix(site, core, right, capacity):
    """Expand the right Schmidt space with the open MPO action on the current center.

    A long-range interaction can have zero expectation in the current electronic
    prefix while its nuclear action points outside the occupied space. Keeping
    the operator channel open admits this direction from a product wavepacket.
    """
    left, physical, bond = core.shape
    matrix = core.reshape(left, physical * bond)
    available = matrix.shape[1]
    width = min(available, max(min(matrix.shape), capacity))
    if width == available:
        return matrix, jnp.eye(width, dtype=core.dtype).reshape(width, physical, bond)
    frame, r = bt.qr(matrix.conj().T)
    extra = width - frame.shape[1]
    if not extra:
        return r.conj().T, frame.conj().T.reshape(-1, physical, bond)
    candidates = _right_open(site, right, core).reshape(-1, available).conj().T
    sample = partial(jax.random.normal, jax.random.key(17))
    new = tdvp.orthogonal_expand(frame, candidates, extra, sample)
    # A null generator direction has zero wavepacket amplitude. Complete the
    # trial frame isometrically so each subsequent local exponential is unitary.
    frame, _ = bt.qr(jnp.concatenate((frame, new), axis=1))
    return matrix @ frame, frame.conj().T.reshape(width, physical, bond)


@partial(jax.jit, static_argnames=('krylov',))
def _evolve_pair(first, second, theta, left, right, dt, krylov):
    l, p, q, r = theta.shape

    def action(x):
        opened = _left_open(first, left, x.reshape(l, p, q*r)).reshape(-1, l*p, q, r)
        # The second site is nuclear. Completed and through channels transport I.
        out = jnp.einsum('wlps,wrs->lpr', opened, right)
        for channels, matrices, diag in ((second.diagonal_channels, second.diagonals, True),
                                         (second.dense_channels, second.matrices, False)):
            if len(channels):
                value = _mode_action(second, opened[channels], matrices, diagonal=diag).sum(axis=0)
                out = out + jnp.einsum('lps,rs->lpr', value, right[0])
        return out.reshape(theta.shape)
    return tdvp.lanczos_hermitian_expm(action, theta, dt, min(theta.size, krylov))


@partial(jax.jit, static_argnames=('cap', 'forward'))
def _split_pair(theta, cap, forward, weight):
    left, p, q, right = theta.shape
    matrix = theta.reshape(left*p, q*right)
    if forward:
        l, r = bt._cut_left(matrix, cap, weight=weight)
    else:
        l, r = bt._cut(matrix, cap, weight=weight)
    return l.reshape(left, p, -1), r.reshape(-1, q, right)


class VibronicHamiltonian:
    """One electronic matrix and a sum of electronic-matrix × single-mode terms.

    Each element of local_ops is the sequence of (electronic, oscillator) Hermitian
    matrix pairs for one shared coordinate. A physical operator acts as identity
    on this mode's ancillary dimension. Equal electronic channels are compiled
    once. The sparse MPO carries only open electronic factors and a completed sum.
    """

    def __init__(self, electronic, local_ops, ancillas=None):
        def hermitian(matrix):
            matrix = np.asarray(matrix)
            if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or
                    not np.allclose(matrix, matrix.conj().T, rtol=1e-13, atol=1e-14)):
                raise ValueError('Supply square Hermitian electronic and oscillator matrices.')
            return matrix.astype(np.complex128 if np.iscomplexobj(matrix) else np.float64)

        onsite = hermitian(electronic)
        modes = [[(hermitian(e), hermitian(b)) for e, b in terms] for terms in local_ops]
        self.dimensions = tuple(terms[0][1].shape[0] for terms in modes)
        self.ancillas = (1,) * len(modes) if ancillas is None else tuple(ancillas)
        if len(self.ancillas) != len(modes) or any(a < 1 or int(a) != a for a in self.ancillas):
            raise ValueError('Supply one positive ancillary dimension per mode.')
        for terms, d in zip(modes, self.dimensions):
            if any(e.shape != onsite.shape or b.shape != (d, d) for e, b in terms):
                raise ValueError('Term dimensions must match the electronic and mode sites.')
        eldim = onsite.shape[0]
        operators = [e for terms in modes for e, _ in terms]
        eye = np.eye(eldim, dtype=np.float64)
        # Coefficients of I, independent diagonal projectors and the real/imaginary
        # Hermitian transitions form an exact decomposition. Equal coefficient
        # rows merge repeated electronic blocks, e.g. optical perturbation orders.
        channels = {}
        if operators:
            data = np.stack(operators)
            def register(coefficients, matrix):
                key = tuple(coefficients)
                if np.any(coefficients):
                    channels[key] = channels.get(key, 0) + matrix
            register(data[:, 0, 0].real, eye)
            for i in range(eldim):
                if i:
                    register((data[:, i, i] - data[:, 0, 0]).real, np.outer(eye[i], eye[i]))
                for k in range(i+1, eldim):
                    transition = np.outer(eye[i], eye[k])
                    register(data[:, i, k].real, transition + transition.T)
                    register(data[:, i, k].imag, 1j * (transition - transition.T))
        self.sites = [_Electronic(jnp.asarray(np.stack([onsite, *channels.values()])))]
        free_electronic = onsite
        free_local = []
        factors = tuple(channels.values())
        offset = 0
        for terms, d in zip(modes, self.dimensions):
            free_mode = np.zeros((d, d))

            diagonals, matrices, diag_ids, dense_ids = [], [], [], []
            for index, coeffs in enumerate(channels, 1):
                coeffs = coeffs[offset:offset+len(terms)]
                values = [c*b for c, (_, b) in zip(coeffs, terms) if c]
                if not values:
                    continue
                value = sum(values)
                if free_local is not None:
                    factor = factors[index-1]
                    if np.array_equal(factor, factor[0,0] * eye):
                        free_mode = free_mode + factor[0,0] * value
                    elif np.array_equal(value, value[0,0] * np.eye(d)):
                        free_electronic = free_electronic + value[0,0] * factor
                    else:
                        free_local = None
                diagonal = np.diag(value)
                if np.array_equal(value, np.diag(diagonal)):
                    if np.any(diagonal):
                        diagonals.append(diagonal)
                        diag_ids.append(index)
                else:
                    matrices.append(value)
                    dense_ids.append(index)
            self.sites.append(_Mode(jnp.asarray(diag_ids, dtype=jnp.int32),
                                    jnp.asarray(np.asarray(diagonals).reshape(-1, d)),
                                    jnp.asarray(dense_ids, dtype=jnp.int32),
                                    jnp.asarray(np.asarray(matrices).reshape(-1, d, d))))
            offset += len(terms)
            if free_local is not None:
                free_local.append(free_mode)
        self.sites = tuple(self.sites)
        self._spectra = None
        if free_local is not None:
            self._spectra = tuple(tuple(map(jnp.asarray, np.linalg.eigh(matrix)))
                                  for matrix in (free_electronic, *free_local))
            self._cached_gates = lru_cache(maxsize=4)(self._product_gates)

    def _product_gates(self, dt_fs):
        return tuple((vectors * jnp.exp((-1j * dt_fs / HBAR_EV_FS) * values)) @ vectors.conj().T
                     for values, vectors in self._spectra)

    @property
    def width(self):
        return len(self.sites[0].operators)

    def step(self, state, dt_fs, rank, *, guide=None, expansion=4, krylov=8, method='one-site'):
        """Take one symmetric TDVP step and return the center to the electronic site.

        A scalar rank bounds every bond. A sequence bounds the cuts immediately
        before each mode in chain order. The one-site sweep expands each nuclear
        suffix to its cap + expansion and truncates to its cap on the return.
        The two-site sweep performs ordinary two-site projector splitting.
        A separable Hamiltonian evolves by its exact product of local unitaries.
        Only an incoming bond above the requested cap requires compression.
        """
        caps = bond_ranks(rank, len(self.sites) - 1)
        if expansion < 0 or krylov < 1 or method not in ('one-site', 'two-site'):
            raise ValueError('Use a positive Krylov dimension, nonnegative expansion, and a TDVP method.')
        if (len(state) != len(self.sites) or state[0].shape[1] != self.sites[0].operators.shape[-1]
                or any(c.shape[1] != d*a for c, d, a in zip(state[1:], self.dimensions, self.ancillas))):
            raise ValueError('Wavepacket site dimensions differ from the Hamiltonian.')
        if self._spectra is not None:
            gates = (self._product_gates(dt_fs) if isinstance(dt_fs, jax.core.Tracer)
                     else self._cached_gates(float(dt_fs)))
            evolved = tuple(_physical_gate(core, gate) for core, gate in zip(state, gates, strict=True))
            if any(core.shape[-1] > cap for core, cap in zip(evolved[:-1],caps,strict=True)):
                return combine((evolved,), (1.,), caps, guide=guide)
            return evolved
        op = self.sites
        dt = jnp.asarray(dt_fs, dtype=jnp.float64) / HBAR_EV_FS
        edge = jnp.zeros((self.width, 1, 1), dtype=jnp.complex128).at[0].set(1)
        tip = jnp.ones((1, 1), dtype=jnp.complex128)
        def measure(j, transfer, _):
            return _reading(guide[0][j], guide[1][j], transfer)

        def one(j, x, left, right, duration):
            return _evolve_site(op[j], x, left, right, duration, krylov)
        update_left = lambda j, env, core: _left_environment(op[j], env, core)
        update_right = lambda j, env, core: _right_environment(op[j], env, core)
        if method == 'two-site':
            suffix = [None] * len(state)
            if guide is not None:
                transfer = tip
                for j in reversed(range(1, len(state))):
                    suffix[j] = transfer
                    reading, _ = measure(j, transfer, None)
                    transfer = _carry(reading, state[j])
            def split(j, x, transfer, forward):
                reading, weight = measure(j+1, suffix[j+1] if forward else transfer, None) if guide is not None else (None, None)
                l, r = _split_pair(x, caps[j], forward, weight)
                return l, r, _carry(reading, r) if reading is not None and not forward else None
            return tuple(tdvp.sweep_2site(state, dt, init_left_env=edge, init_right_env=edge,
                update_left_env_fn=update_left, update_right_env_fn=update_right,
                merge_two_site_fn=lambda a, b: jnp.einsum('apb,bqc->apqc', a, b),
                evolve_two_site_fn=lambda j, x, l, r, t: _evolve_pair(op[j], op[j+1], x, l, r, t, krylov),
                evolve_one_site_fn=one, split_lr_fn=partial(split, forward=True),
                split_rl_fn=partial(split, forward=False), init_rl_state=tip))
        capacities = [1]
        for core, cap in zip(state[:-1], caps, strict=True):
            capacities.append(min(cap + expansion, capacities[-1] * core.shape[1]))
        def shift_right(_, l, r):
            iso, bond = _left_split(l)
            return iso, _absorb_left(bond, r)
        def enrich(j, _, center, left_env, right_env):
            return _enrich_suffix(op[j], center, right_env, capacities[j])
        sweep = tdvp.make_1site_sweep(shift_left_fn=None,
            update_left_env_fn=update_left, update_right_env_fn=update_right, evolve_site_fn=one,
            split_or_expand_right_fn=lambda j, x, r, le, re: _left_split(x),
            evolve_bond_fn=lambda j, b, l, r, t: _evolve_bond(b, l, r, t, krylov),
            absorb_left_fn=_absorb_left, absorb_right_fn=_absorb_right,
            return_cut_fn=lambda j, l, x, w, le, re: _right_split(x, caps[j-1], w),
            prep_weight_fn=measure if guide is not None else None,
            carry_back_fn=_carry, shift_right_fn=shift_right,
            pre_expand_left_fn=enrich, fuse_updates=False)
        return tuple(sweep(state, dt, 0, edge=edge, transfer=tip))

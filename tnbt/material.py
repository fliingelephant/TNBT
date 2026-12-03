"""Hard-core Frenkel material operations for optical response experiments."""
from copy import copy, deepcopy
from functools import cached_property, lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from tnbt.observability import exact_constraint, provenance
from tnbt.tn import comb as comb_base, comb_multi as comb


class FrenkelMaterial:
    """Propagate and measure complex sector states in the physical bath metric.

    The outer axis, when present, enumerates independent disorder realizations.
    An optional inner batch enumerates source histories for a single realization.
    """

    def __init__(self, hamiltonian, bath, step_fs, *, degree=6, basis='bargmann', frame_freq=None,
                 custom_metric=None, site_energy_shifts=None, dtype=None, k_exp=2, krylov_dim=6):
        h = np.asarray(hamiltonian)
        shifts = None if site_energy_shifts is None else np.array(site_energy_shifts, copy=True)
        self.n_sites = len(h)
        if shifts is not None and (shifts.ndim != 2 or not len(shifts)
                                   or shifts.shape[1] != self.n_sites or np.iscomplexobj(shifts)):
            raise ValueError('site_energy_shifts must have shape (draws, sites) and real entries.')
        energy_dtype = np.result_type(h, 1., *(x.dtype for x in (shifts,) if x is not None),
                                     *(() if dtype is None else (np.empty((), dtype=dtype).real.dtype,)))
        self.frame = float(np.trace(h).real / self.n_sites) if frame_freq is None else float(frame_freq)
        self.h = h.astype(energy_dtype, copy=False) - self.frame * np.eye(self.n_sites, dtype=energy_dtype)
        # Freeze the same physical declaration for preparing gates and identifying restarts.
        self.bath, custom_metric = deepcopy((bath, custom_metric))
        self.step_fs, self.basis = step_fs, basis
        self.shifts = shifts
        self.ensemble_shape = () if shifts is None else shifts.shape[:1]
        self.exact = 'auto'
        self.options = dict(degree=degree, basis=basis, k_exp=k_exp, krylov_dim=krylov_dim)
        self.prep = comb.prepare_propagator(self.h, self.bath, step_fs, degree=degree, basis=basis,
                                            custom_metric=custom_metric, site_energy_shifts=shifts, dtype=dtype)
        self.dtype = self.prep['boundaries'][0][0].dtype
        self._free = lru_cache(maxsize=2)(self.prep['free_gates'])
        self._dual_dagger = {
            s: m.from_ortho.conj().swapaxes(-1, -2) @ m.to_ortho.swapaxes(-1, -2)
            for s, m in enumerate(self.prep['leg_metrics'])
            if self.prep['mode_counts'][s] and not m.is_ortho and jnp.iscomplexobj(m.to_ortho)
        }

    @cached_property
    def fingerprint(self):
        return provenance('frenkel-comb/v2', self.h, self.bath, self.shifts, self.frame, self.prep['leg_metrics'],
                          self.step_fs, str(self.dtype), self.options)

    def with_observability(self, mode):
        """Bind the conservation policy for this response and share the prepared model."""
        exact = 'auto' if exact_constraint(mode) is not None else None
        if exact == self.exact:
            return self
        material = copy(self)
        material.exact = exact
        return material

    restore_array = staticmethod(jax.device_put)

    def _draws(self, fn, *args, axes=0):
        return jax.vmap(fn, in_axes=axes, axis_name='draw')(*args) if self.ensemble_shape else fn(*args)

    def supports_sector(self, ket, bra):
        return 0 <= ket <= self.n_sites and 0 <= bra <= self.n_sites

    def boundary(self, n=0, *, adjoint=False):
        roots = comb.identity_network(self.n_sites, n, dtype=self.dtype) if n else comb.vacuum_network(
            self.n_sites, dtype=self.dtype)
        state = roots, self.prep['boundaries'][adjoint]
        if self.ensemble_shape:
            state = jax.tree.map(lambda x: jnp.broadcast_to(x, self.ensemble_shape + x.shape), state)
        return state

    def apply(self, state, operator, dipole, *, adjoint=False):
        roots, arms = state
        kick = comb.kick_ket if operator.side == 'ket' else comb.kick_bra
        create = operator.raise_excitation != adjoint
        if np.ndim(dipole) == 2:
            roots = self._draws(lambda r, mu: kick(r, mu, create=create), roots, dipole)
        else:
            roots = kick(roots, dipole, create=create)
        return roots, arms

    def dagger(self, state, *, adjoint=False):
        r, a = comb.adjoint_state(*state)
        if adjoint:
            for site, transform in self._dual_dagger.items():
                a[site] = jnp.einsum('...pq,...lqr->...lpr', transform, a[site])
        return r, a

    def pack(self, states):
        return self._draws(comb.stack_states, states)

    def unpack(self, state, count):
        axis = len(self.ensemble_shape)
        if any(x.shape[axis] != count for x in jax.tree.leaves(state)):
            raise ValueError(f'Packed state batch width does not match expected count {count}.')
        lead = (slice(None),) * axis
        return [jax.tree.map(lambda x: x[(*lead, i)], state) for i in range(count)]

    def evolve(self, state, steps, ranks, *, adjoint=False, guide=None, batched=False):
        return {step: frame for step, frame, _ in self.stream(
            state, steps, ranks, adjoint=adjoint, guide=guide, batched=batched)}

    def stream(self, state, steps, ranks, *, adjoint=False, guide=None, batched=False, resume=None):
        steps = tuple(steps)
        return comb.stream_state(*state, self.prep, max(steps), self.step_fs, save_steps=steps,
            arm_rank=ranks[0], back_rank=ranks[1], k_exp=self.options['k_exp'], krylov_dim=self.options['krylov_dim'],
            adjoint=adjoint, fut=guide, exact=self.exact, batched=batched,
            ensemble=bool(self.ensemble_shape),
            canonical_arms=True, resume=resume)

    def ground(self, state, step, *, adjoint=False, orthogonalize=False):
        roots, initial = state
        arms = list(initial)
        if step:
            for s, gate in self._free(step * self.step_fs, adjoint=adjoint).items():
                arms[s] = jnp.einsum('mpq,...mlqr->...mlpr', gate, arms[s])
        if orthogonalize:
            return self._draws(lambda r, a: comb.reorthogonalize_arms(
                r, a, leg_metrics=self.prep['leg_metrics'], primal=not adjoint), roots, arms)
        return roots, tuple(arms)

    def fit(self, states, weights, bundle_rank, *, backbone_bt=True, adjoint_guide=False):
        def _fit_one(xs):
            res = comb.build_observability_from_states(
                xs, self.prep['mode_counts'], weights=weights, bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                backbone_bundle_rank=bundle_rank, leg_metrics=self.prep['leg_metrics'], adjoint_guide=adjoint_guide)
            # Avoid duplicating shared arm bases across vmap outputs; restored below.
            if self.ensemble_shape and res.get('bundles') is not None and res.get('back_arm_bases') is not None:
                res['back_arm_bases'] = None
            return res

        def _restore_bases(guide):
            if (guide.get('bundles') is not None and guide.get('back_bundle') is not None
                    and guide.get('back_arm_bases') is None):
                guide['back_arm_bases'] = [None if b is None else b[0] for b in guide['bundles']]
            return guide

        if jax.default_backend() != 'gpu':
            return _restore_bases(self._draws(_fit_one, states))
        if not self.ensemble_shape:
            return comb_base.transfer_guide(_fit_one(states), comb_base.to_host)
        n_draws = self.ensemble_shape[0]
        per_draw_bytes = sum(getattr(x, 'nbytes', 0) for x in jax.tree.leaves(states)) // max(1, n_draws)
        # Bound simultaneous GPU working memory by both sample count and actual byte footprint.
        max_chunk = max(1, min(192 // max(1, len(states)), int(4.0e9 // max(1, per_draw_bytes))))
        if n_draws <= max_chunk:
            return _restore_bases(comb_base.to_host(self._draws(_fit_one, jax.device_put(states))))
        gpu = jax.devices()[0]
        n_chunks = (n_draws + max_chunk - 1) // max_chunk
        step = (n_draws + n_chunks - 1) // n_chunks
        parts = []
        for start in range(0, n_draws, step):
            stop = min(n_draws, start + step)
            chunk = jax.tree.map(lambda x: jax.device_put(x[start:stop], gpu), states)
            parts.append(comb_base.to_host(jax.vmap(_fit_one, in_axes=0, axis_name='draw')(chunk)))
            del chunk
        merged = jax.tree.map(
            lambda *xs: np.concatenate(xs, axis=0) if isinstance(xs[0], np.ndarray) and xs[0].ndim else xs[0],
            *parts)
        return _restore_bases(merged)

    def detectors(self, states):
        if not self.ensemble_shape or jax.default_backend() != 'gpu':
            return self._draws(lambda xs: comb.prepare_bra_batch(
                xs, self.prep['pair_mats'], self.prep['log_scales']), states)
        n_draws = self.ensemble_shape[0]
        per_draw_bytes = sum(getattr(x, 'nbytes', 0) for x in jax.tree.leaves(states)) // max(1, n_draws)
        max_chunk = max(1, int(3.0e9 // max(1, per_draw_bytes)))
        fn = lambda xs: comb.prepare_bra_batch(xs, self.prep['pair_mats'], self.prep['log_scales'])
        if n_draws <= max_chunk:
            return comb_base.to_host(self._draws(fn, jax.device_put(states)))
        gpu = jax.devices()[0]
        n_chunks = (n_draws + max_chunk - 1) // max_chunk
        step = (n_draws + n_chunks - 1) // n_chunks
        parts = []
        for start in range(0, n_draws, step):
            stop = min(n_draws, start + step)
            chunk = jax.tree.map(lambda x: jax.device_put(x[start:stop], gpu), states)
            parts.append(comb_base.to_host(jax.vmap(fn, in_axes=0, axis_name='draw')(chunk)))
            del chunk
        return jax.tree.map(
            lambda *xs: np.concatenate(xs, axis=0) if isinstance(xs[0], np.ndarray) and xs[0].ndim else xs[0],
            *parts)

    def read(self, detectors, state, *, batched=False):
        return self._draws(lambda b, x: comb.detector_inner(b, *x, batched=batched), detectors, state)

    def inner(self, detector, state):
        return self._draws(lambda b, x: comb.comb_inner(
            *b, *x, self.prep['pair_mats'], self.prep['log_scales']), detector, state)

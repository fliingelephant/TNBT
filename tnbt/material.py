"""Hard-core Frenkel material operations for optical response experiments."""
from copy import copy, deepcopy
from functools import cached_property, lru_cache
import math

import jax
import jax.numpy as jnp
import numpy as np

from tnbt.observability import exact_constraint, provenance
from tnbt.optical_memory import balanced_ranges, tree_nbytes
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
    supports_cursor_steps = True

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

    def dagger_roots(self, state):
        """Conjugate only electronic roots (zero arm copy; pair with conj_ket=True in read_many)."""
        roots, arms = state
        return comb.adjoint_roots(roots), arms

    def state_max_bond(self, state):
        roots, _ = state
        return max((max(c.shape[-3], c.shape[-1]) for site in roots for c in site.values()), default=1)

    def pilot_workspace_bytes(self, state, target_ranks):
        """Structural Step-1 GPU workspace bytes for one pilot lane across active draws."""
        target_arm, target_back = target_ranks
        roots, arms = state
        n_sites = len(roots)
        n_draws = math.prod(self.ensemble_shape)
        arm_bytes = 0
        for arm in arms:
            if arm.shape[-4]:
                scale = max(1.0, target_arm / max(1, arm.shape[-3])) * max(1.0, target_arm / max(1, arm.shape[-1]))
                arm_bytes += int(arm.nbytes * scale)
            else:
                arm_bytes += int(arm.nbytes)
        sector = next(iter(roots[-1]))[1] if roots and roots[-1] else (0, 0)
        n_legs = int(sector[0] > 0) + int(sector[1] > 0)
        protected = 2 * int(sector[0] == sector[1] and self.exact is not None)
        width = max(target_back + self.options['k_exp'], self.state_max_bond(state) + protected)
        max_arm = max([target_arm if arm.shape[-4] else 1 for arm in arms]
                      + [core.shape[-2] for site in roots for core in site.values()])
        charges, edges = comb.sector_sweep.electronic.charge_edges(sector)
        n_charges, n_edges = len(charges), len(edges)
        h_max = max(max(a.shape[-2:]) for w in self.prep['mpo'] for a in w.values())
        itemsize = np.dtype(self.dtype).itemsize
        # Backbone.pack pads every site and charge edge densely to (width, max_arm, width).
        # Each electronic leg environment has shape (4, n_charges, width, h_max, width).
        site_bytes = n_edges * width * max_arm * width * itemsize
        packed = n_sites * site_bytes
        envs = 4 * 2 * n_sites * n_legs * n_charges * h_max * width * width * itemsize
        krylov = self.options['krylov_dim'] * site_bytes
        cbe = 0
        if self.options['k_exp'] and n_legs:
            pdeg = comb.sector_sweep.cut._cut_indices(sector, True)[0].shape[1]
            cdeg = comb.sector_sweep.cut._cut_indices(sector, False)[0].shape[1]
            # Exact peak intermediates in sector_cut._factors + expand: prefix, suffix, lhs (raw+masked), rhs.
            pre_suf = 2 * 4 * site_bytes * h_max
            lhs_rhs = (2 * pdeg + cdeg) * n_charges * (2 * n_legs) * width * max_arm * h_max * width * itemsize
            cbe = pre_suf + lhs_rhs
        # arm_bytes already includes n_draws via arm.nbytes; backbone/sweep terms are per draw.
        return max(1, 2 * arm_bytes + n_draws * (2 * packed + envs + max(krylov, cbe)))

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
        # Always copy host NumPy slices into owned C-order buffers so single-draw
        # or thinned lanes never pin the full K-wide packed parent array.
        def take(x, i):
            part = x[(*lead, i)]
            return np.array(part, order='C', copy=True) if isinstance(x, np.ndarray) else part
        return [jax.tree.map(lambda x, i=i: take(x, i), state) for i in range(count)]

    def state_bytes(self, state, target_ranks):
        """Estimate evolved byte footprint of one Frenkel state at target (arm_rank, back_rank)."""
        target_arm, target_back = target_ranks
        roots, arms = state
        n_sites = len(roots)
        arm_bytes = 0
        for arm in arms:
            if arm.shape[-4]:
                scale = max(1.0, target_arm / max(1, arm.shape[-3])) * max(1.0, target_arm / max(1, arm.shape[-1]))
                arm_bytes += int(arm.nbytes * scale)
            else:
                arm_bytes += int(arm.nbytes)
        root_bytes = 0
        for s, (site, arm) in enumerate(zip(roots, arms)):
            has_modes = bool(arm.shape[-4])
            l_cap = 1 if s == 0 else target_back
            r_cap = 1 if s == n_sites - 1 else target_back
            for core in site.values():
                scale = (max(1.0, l_cap / max(1, core.shape[-3]))
                         * (max(1.0, target_arm / max(1, core.shape[-2])) if has_modes else 1.0)
                         * max(1.0, r_cap / max(1, core.shape[-1])))
                root_bytes += int(core.nbytes * scale)
        return max(1, arm_bytes + root_bytes)

    def detectors_len(self, detectors):
        roots, arms, _ = detectors
        e_ndim = len(self.ensemble_shape)
        for arm in arms:
            if arm.ndim > e_ndim:
                return int(arm.shape[e_ndim])
        for site in roots:
            if site:
                return int(next(iter(site.values())).shape[e_ndim])
        return 0

    def slice_detectors(self, detectors, start, stop):
        roots, arms, scales = detectors
        e_ndim = len(self.ensemble_shape)
        lead = (slice(None),) * e_ndim + (slice(start, stop),)
        cut = lambda x: x[lead]
        return (jax.tree.map(cut, roots), jax.tree.map(cut, arms), scales)

    def evolve(self, state, steps, ranks, *, adjoint=False, guide=None, batched=False):
        return {step: frame for step, frame, _ in self.stream(
            state, steps, ranks, adjoint=adjoint, guide=guide, batched=batched)}

    def stream(self, state, steps, ranks, *, adjoint=False, guide=None, batched=False, resume=None, cursor_steps=()):
        steps = tuple(steps)
        cursors = tuple(cursor_steps)
        horizon = max((*steps, *cursors))
        return comb.stream_state(*state, self.prep, horizon, self.step_fs, save_steps=steps,
            cursor_steps=cursors, arm_rank=ranks[0], back_rank=ranks[1], k_exp=self.options['k_exp'],
            krylov_dim=self.options['krylov_dim'], adjoint=adjoint, fut=guide, exact=self.exact,
            batched=batched, ensemble=bool(self.ensemble_shape), canonical_arms=True, resume=resume)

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
        # Keep sample arms on host and stream one draw at a time through the site-chunked GPU fitter.
        n_draws = self.ensemble_shape[0]
        merged = None
        for d in range(n_draws):
            draw_states = [jax.tree.map(lambda x, idx=d: x[idx], st) for st in states]
            guide = comb_base.to_host(_fit_one(draw_states))
            del draw_states
            if merged is None:
                merged = jax.tree.map(
                    lambda x: np.empty((n_draws, *x.shape), dtype=x.dtype) if isinstance(x, np.ndarray) else x,
                    guide)
            for dst, src in zip(jax.tree.leaves(merged), jax.tree.leaves(guide), strict=True):
                if isinstance(dst, np.ndarray):
                    dst[d] = src
            del guide
        return _restore_bases(merged)

    def detectors(self, states):
        # For orthonormal leg metrics (e.g. Bargmann/WH) with host-staged states,
        # pack directly in NumPy using 1x host RAM and zero GPU VRAM/PCIe traffic.
        first_leaf = next((v for r in states[0][0] for v in r.values()), None) if states else None
        if isinstance(first_leaf, np.ndarray) and self.prep['pair_mats'] is None and (
                jax.default_backend() == 'gpu' or self.ensemble_shape):
            return comb.pack_host_bra_batch(
                states, self.prep['log_scales'], ensemble_shape=self.ensemble_shape, dtype=self.dtype)
        fn = lambda xs: comb.prepare_bra_batch(xs, self.prep['pair_mats'], self.prep['log_scales'])
        if not self.ensemble_shape or jax.default_backend() != 'gpu':
            return self._draws(fn, states)
        n_draws = self.ensemble_shape[0]
        per_draw_bytes = tree_nbytes(states) // max(1, n_draws)
        max_chunk = max(1, int(3.0e9 // max(1, per_draw_bytes)))
        if n_draws <= max_chunk:
            return comb_base.to_host(self._draws(fn, jax.device_put(states)))
        gpu = jax.devices()[0]
        out = None
        for start, stop in balanced_ranges(n_draws, max_chunk):
            chunk = jax.tree.map(lambda x: jax.device_put(x[start:stop], gpu), states)
            part = comb_base.to_host(jax.vmap(fn, in_axes=0, axis_name='draw')(chunk))
            del chunk
            if out is None:
                out = jax.tree.map(
                    lambda x: np.empty((n_draws, *x.shape[1:]), dtype=x.dtype)
                    if isinstance(x, np.ndarray) and x.ndim else x,
                    part)
            for dst, src in zip(jax.tree.leaves(out), jax.tree.leaves(part), strict=True):
                if isinstance(dst, np.ndarray) and dst.ndim:
                    dst[start:stop] = src
            del part
        return out

    def read(self, detectors, state, *, batched=False, conj_ket=False):
        n_draws = math.prod(self.ensemble_shape)
        return self._draws(
            lambda b, x: comb.detector_inner(b, *x, batched=batched, ensemble_size=n_draws, conj_ket=conj_ket),
            detectors, state)

    def read_many(self, detectors, items, *, batched=False):
        """Evaluate multiple (ket_roots, ket_arms, conj_ket) items against one detector bank."""
        n_draws = math.prod(self.ensemble_shape)
        states = tuple((r, a) for r, a, _ in items)
        conjs = tuple(bool(c) for _, _, c in items)
        return self._draws(
            lambda b, xs: tuple(comb.detector_inner_many(
                b, [(x[0], x[1], c) for x, c in zip(xs, conjs, strict=True)],
                batched=batched, ensemble_size=n_draws)),
            detectors, states)

    def waiting_observables(self, population, cursor, *, batched=False, width=None, rdm_index=0):
        """Extract free (1,1) site populations rho_diag and optional t1=0 full RDM from cursor pullbacks."""
        if population is None or cursor is None:
            return None
        carry = cursor[1]
        if carry is None or len(carry) < 3 or carry[2] is None:
            return None
        roots, _ = population
        pulled = carry[2]
        if roots and next(iter(roots[-1]))[1] != (1, 1):
            return None
        rho_diag = self._draws(
            lambda r, p: comb.site_populations_from_pulled(r, p, batched=batched), roots, pulled)
        rho_diag = rho_diag[..., :width, :] if batched else rho_diag[..., None, :]
        rdm0 = None
        if rdm_index is not None:
            if batched:
                axis = len(self.ensemble_shape)
                take0 = lambda x: x[(slice(None),) * axis + (rdm_index,)]
                r0, p0 = jax.tree.map(take0, (roots, pulled))
            else:
                r0, p0 = roots, pulled
            rdm0 = self._draws(comb.rdm_from_pulled, r0, p0)
        return np.asarray(rho_diag), (None if rdm0 is None else np.asarray(rdm0))

    def inner(self, detector, state):
        n_draws = math.prod(self.ensemble_shape)
        return self._draws(lambda b, x: comb.comb_inner(
            *b, *x, self.prep['pair_mats'], self.prep['log_scales'], ensemble_size=n_draws), detector, state)

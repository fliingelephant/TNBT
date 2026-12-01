"""Comb TEMPO for independent baths coupled to two-level site occupations.

The time-local state contains a spatial electronic backbone and one MPS of
future influence factors per site. All ranks below include the protected
direction. A single-excitation backbone applies its cap per charge sector.
"""
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import bt
from tnbt.observability import exact_constraint, quadrature
from tnbt.solve import spectral_maps
from tnbt.tn import comb, comb_1ex, comb_pauli, temporal, temporal_backbone


@dataclass(frozen=True)
class SingleExcitation:
    """One-exciton Hamiltonian in cm⁻¹ and initial site density matrix."""
    hamiltonian: object
    rho0: object


@dataclass(frozen=True)
class Superradiance:
    """All emitters excited. The collective rate is in fs⁻¹ and detunings are in rad/fs."""
    n_sites: int
    rate_per_fs: float
    detunings: object = None
    channel_tolerance: float = 1e-7


@partial(jax.jit, static_argnames=('single', 'cap', 'pinned', 'adjoint'))
def _advance_site(root, tooth, maps, guide, remaining, *, single, cap, pinned, adjoint):
    if single:
        factors, centers = comb_1ex.enter_arm(root)
        charges = tuple(sorted({r - l for l, r in root} - {2}))
    else:
        factors, centers = comb_pauli.enter_arm(root)
        charges = (0, 3, 1)
    centers, tooth, transfer = temporal.advance(
        centers, tooth, maps, charges=charges, rank=cap, pin_trace=pinned,
        adjoint=adjoint, guide=guide, hermitian=True, remaining=remaining)
    root = (comb_1ex.leave_arm(root, factors, centers) if single else
            comb_pauli.leave_arm((root.shape[0], root.shape[-1]), factors, centers))
    return root, tooth, transfer


@jax.jit
def _trace_tooth(root, tooth):
    functional = temporal.closure(tooth)
    return jax.tree.map(lambda v: jnp.einsum('...ar,a->...r', v, functional), root)


class CCTEMPO:
    """Prepare one experiment. Its electronic channel and influence maps are shared by all tiers."""

    def __init__(self, system, bath, *, step_fs, t_max_fs, memory_lags=None):
        if step_fs <= 0 or t_max_fs <= 0:
            raise ValueError('The integration step and duration must be positive.')
        self.step_fs = step_fs
        self.steps = round(t_max_fs / step_fs)
        if not np.isclose(self.steps * step_fs, t_max_fs, rtol=0, atol=1e-9):
            raise ValueError('The duration must end on an integration step.')
        self.memory = self.steps - 1 if memory_lags is None else memory_lags
        if self.memory < 0 or self.memory >= self.steps:
            raise ValueError('Memory must be between zero and the number of steps minus one.')
        self.has_bath = bath is not None
        self._guide_frame = object()
        if not self.has_bath:
            self.memory = 0
        self.single = isinstance(system, SingleExcitation)
        if self.single:
            h, rho = jnp.asarray(system.hamiltonian), jnp.asarray(system.rho0)
            if h.ndim != 2 or h.shape[0] != h.shape[1] or rho.shape != h.shape:
                raise ValueError('Supply square Hamiltonian and initial density arrays of equal size.')
            self.n = len(h)
            half, full = spectral_maps(h, jnp.asarray([step_fs / 2, step_fs]))
            self.half = half
            self.electronic = (temporal_backbone.unitary_factors(half), temporal_backbone.unitary_factors(full))
            self.initial = comb_1ex.matrix_network(rho)
        elif isinstance(system, Superradiance):
            from tnbt.tn import collective_channel
            self.n = system.n_sites
            self.electronic = collective_channel.prepare(self.n, system.rate_per_fs, step_fs,
                                                         system.detunings, tol=system.channel_tolerance)
            self.adjoint = tuple(tuple(w.swapaxes(-1, -2) for w in channel) for channel in self.electronic)
            self.half = self.electronic[0]
            self.identity = (jnp.eye(4)[None, None],) * self.n
            self.initial = [jnp.asarray([1., 0., 0., 1.])[None, :, None, None]] * self.n
        else:
            raise TypeError('Supply a SingleExcitation or Superradiance system.')
        sources = bath if isinstance(bath, (tuple, list)) else (bath,)
        if len(sources) not in (1, self.n):
            raise ValueError('Supply one shared bath specification or one per site.')
        maps = tuple(temporal.influence_maps(temporal.influence_coefficients(b, step_fs, self.memory))
                     for b in sources)
        self.maps = maps * self.n if len(maps) == 1 else maps

    def _roots(self, initial, arm_cap, back_cap, exact):
        backend = comb_1ex if self.single else comb_pauli
        return backend.canonicalize(initial, cap=back_cap, exact=exact, arm_dims=(arm_cap,) * self.n)

    def _electronic(self, roots, half, adjoint, rank, exact, back_bundle=None, transfers=None):
        index = 0 if half else 1
        if self.single:
            return temporal_backbone.rotate_exciton(roots, self.electronic[index], rank, exact,
                                                    adjoint=adjoint, back_bundle=back_bundle, arm_transfers=transfers)
        channel = self.adjoint if adjoint else self.electronic
        return temporal_backbone.apply_pauli(roots, channel[index], rank, exact,
                                             back_bundle=back_bundle, arm_transfers=transfers)

    def _bath(self, roots, teeth, maps, arm_cap, back_cap, exact, adjoint, guide, remaining=None):
        if not self.has_bath:
            return roots, teeth, None
        roots, teeth = list(roots), list(teeth)
        transfers = []
        for s in range(self.n):
            arm_guide = guide['bundles'][s] if guide is not None and self.memory else None
            roots[s], teeth[s], overlap = _advance_site(
                roots[s], teeth[s], maps[s], arm_guide, remaining, single=self.single,
                cap=arm_cap, pinned=exact is not None, adjoint=adjoint)
            transfers.append(overlap)
            if s + 1 < self.n:
                if self.single:
                    roots[s:s + 2] = comb_1ex.shift_right(*roots[s:s + 2], exact=exact, prefix_sites=s + 1)
                else:
                    roots[s:s + 2] = comb_pauli.shift_right(*roots[s:s + 2], exact=exact)
        backend = comb_1ex if self.single else comb_pauli
        edge = jnp.ones((1, 1))
        right = {3: edge} if self.single else edge
        for s in range(self.n - 1, 0, -1):
            weight = None
            if guide is not None:
                bases, heads = guide['back_bundle']
                prepare = comb_1ex.backbone_step_prep if self.single else comb_pauli._backbone_step_prep
                reading, weight = prepare(bases[s], heads[s], transfers[s] if self.memory else edge, right)
            if self.single:
                bond, roots[s] = comb_1ex.split_left(
                    roots[s], cap=back_cap, exact=exact, weights=weight, suffix_sites=self.n - s)
            else:
                bond, roots[s] = comb_pauli.split_left(roots[s], cap=back_cap, exact=exact, weight=weight)
            roots[s - 1] = backend.absorb_right(roots[s - 1], bond)
            if guide is not None:
                carry = comb_1ex.backbone_carry if self.single else comb_pauli._backbone_carry
                right = carry(reading, roots[s])
        return roots, teeth, transfers if guide is not None and self.memory else None

    def observability(self, *, observables=None, shadows=2, seed=0, max_lags=None,
                      samples=16, dual_arm_rank=8, dual_back_rank=12,
                      bundle_rank=16, backbone_bundle_rank=16):
        """Fit temporal and spatial covectors in orthonormal physical history coordinates."""
        horizon = (self.memory or self.steps - 1) if max_lags is None else max_lags
        if not self.memory <= horizon <= self.steps or samples < 1 or (horizon and samples < 2):
            raise ValueError('Guide samples must include zero and reach every retained memory lag.')
        if min(dual_arm_rank, dual_back_rank, bundle_rank, backbone_bundle_rank) < 1:
            raise ValueError('Guide ranks must be positive.')
        if self.single:
            if observables is None:
                if shadows < 1:
                    raise ValueError('Specify a positive shadow count or explicit observables.')
                targets = comb_1ex.shadow_observables(self.n, shadows, seed)
                for net in targets:
                    net[0] = jax.tree.map(lambda v: v / np.sqrt(shadows), net[0])
            else:
                targets = [comb_1ex.matrix_network(jnp.asarray(o) - jnp.trace(o) * jnp.eye(self.n) / self.n)
                           for o in observables]
            def fit_back(roots, overlaps):
                return comb_1ex.compress_backbone(comb.project_sectors(roots, overlaps), backbone_bundle_rank, seed)
        else:
            if observables is None:
                observables = [comb_pauli.excitation_number_roots(self.n), comb_pauli.collective_intensity_roots(self.n)]
            targets = [net for _, net in comb_pauli.normalized_ensemble(observables, True)]
            def fit_back(roots, overlaps):
                return comb_pauli._project_and_compress_backbone(
                    roots, overlaps, backbone_bundle_rank, self.n, seed, True, gamma=1.)
        if not targets:
            raise ValueError('At least one nonzero observable is required.')
        measure = quadrature(range(horizon + 1), samples)
        arm_cap = dual_arm_rank if self.memory else 1
        vacuum = temporal.initial_tooth(self.memory, arm_cap)
        depths = [min(self.memory, 1 << k.bit_length()) for k in range(horizon + 1)]
        unique = {}
        for m in self.maps:
            if id(m) not in unique:
                unique[id(m)] = temporal.physical_maps(m)
        physical = tuple(unique[id(m)] for m in self.maps)
        prefix_maps = {d: tuple(m._replace(gates=m.gates[:d]) for m in physical) for d in set(depths)}
        pre_roots = [[] for _ in range(self.n)]
        pre_arms = [[] for _ in range(self.n)]
        backend = comb_1ex if self.single else comb_pauli

        def sampled_state(roots, teeth):
            # The adjoint has product e₀ support beyond its reached lag. Every sample
            # is fitted in the same forward coordinate space, including its suffix.
            depth = len(teeth[0])
            complete = ([jnp.concatenate((a, vacuum[depth:])) for a in teeth]
                        if depth < self.memory else teeth)
            return backend.strip_global_identity(roots, complete, [None] * self.n), complete

        def snapshots():
            for target in targets:
                roots = self._roots(target, arm_cap, dual_back_rank, None)
                teeth = [vacuum[:0]] * self.n
                # A physical output ends with a half electronic step after the stored bath state.
                roots = self._electronic(roots, True, True, dual_back_rank, None)
                for lag in range(horizon + 1):
                    if lag in measure:
                        measured, complete = sampled_state(roots, teeth)
                        grams = backend.root_grams(measured, arm_cap)
                        yield (measured, complete), grams if self.single else grams[0], measure[lag]
                    if lag < horizon or (self.has_bath and self.n > 1):
                        depth = depths[lag]
                        if depth > len(teeth[0]):
                            tail = vacuum[len(teeth[0]):depth]
                            teeth = [jnp.concatenate((a, tail)) for a in teeth]
                        roots, teeth, _ = self._bath(roots, teeth, prefix_maps[depth], arm_cap,
                                                    dual_back_rank, None, True, None)
                        if lag in measure and self.has_bath and self.n > 1:
                            # Immediately after the forward electronic operator the future
                            # covector is B†O. Reuse this actual stage of the dual trajectory.
                            measured, complete = sampled_state(roots, teeth)
                            measured[0] = jax.tree.map(lambda x: x * np.sqrt(measure[lag]), measured[0])
                            for s in range(self.n):
                                pre_roots[s].append(measured[s])
                                pre_arms[s].append(complete[s])
                    if lag < horizon:
                        roots = self._electronic(roots, False, True, dual_back_rank, None)

        guide = comb.fit_samples(snapshots(), self.n, bundle_rank, fit_back, arm_bt=bool(self.memory),
                                 backbone_bt=self.n > 1, seed=seed)
        if pre_roots[0]:
            overlaps = [temporal.project_samples(jnp.stack(site), b) if b is not None else None
                        for site, b in zip(pre_arms, guide['back_arm_bases'])]
            guide['electronic_bundle'] = fit_back(pre_roots, overlaps)
            bt.require_finite_weights(guide['electronic_bundle'])
        else:
            guide['electronic_bundle'] = guide['back_bundle']
        if guide['bundles'] is not None:
            # All pilot contractions above pair physical samples with physical
            # bases. Only the online forward degrees of freedom are anchored.
            guide['bundles'] = [(temporal.anchored_covectors(b), h) for b, h in guide['bundles']]
            if guide['back_arm_bases'] is not None:
                guide['back_arm_bases'] = [b for b, _ in guide['bundles']]
        guide['frame'] = self._guide_frame
        guide['lags'] = list(measure)
        guide['observables'] = len(targets)
        return guide

    def evolve(self, *, arm_rank, back_rank, observability='none', guide=None, dt_out_fs=None, emit=None):
        """Evolve at the integration step and read the reduced state on positive multiples of it."""
        exact = exact_constraint(observability)
        if (guide is not None) != (observability == 'full'):
            raise ValueError('A full TNBT run requires its fitted guide.')
        if guide is not None and guide['frame'] is not self._guide_frame:
            raise ValueError('Fit the supplied guide on this prepared electronic channel and bath.')
        if min(arm_rank, back_rank) < 1:
            raise ValueError('Forward ranks must be positive.')
        out = self.step_fs if dt_out_fs is None else dt_out_fs
        stride = round(out / self.step_fs)
        if stride < 1 or not np.isclose(out, stride * self.step_fs, rtol=0, atol=1e-9) or self.steps % stride:
            raise ValueError('The output step must be a positive native multiple that divides the duration.')
        arm_rank = arm_rank if self.memory else 1
        roots = self._roots(self.initial, arm_rank, back_rank, exact)
        teeth = [temporal.initial_tooth(self.memory, arm_rank)] * self.n
        transfers = comb.initial_overlaps(guide, teeth)
        electronic_bundle = guide['electronic_bundle'] if guide is not None else None
        maps, active_guide = self.maps, guide
        times, values = [], []
        for step in range(self.steps + 1):
            if step:
                remaining = min(self.memory, self.steps - step)
                depth = min(self.memory, 1 << (self.steps - step).bit_length())
                if depth < len(teeth[0]):
                    teeth = [temporal.restrict_future(a, depth) for a in teeth]
                    maps = tuple(m._replace(gates=m.gates[:depth]) for m in self.maps)
                    if guide is not None:
                        active_guide = dict(guide, bundles=[
                            (temporal.restrict_future(b, depth), h[:depth]) for b, h in guide['bundles']])
                roots = self._electronic(roots, step == 1, False, back_rank, exact, electronic_bundle, transfers)
                roots, teeth, overlap = self._bath(roots, teeth, maps, arm_rank, back_rank, exact, False,
                                                   active_guide, remaining if remaining < depth else None)
                if self.memory:
                    transfers = overlap
            if step % stride:
                continue
            frame = [jax.tree.map(lambda v: v[..., 0, :], root) if exact is not None else
                     _trace_tooth(root, tooth) for root, tooth in zip(roots, teeth)]
            if self.single:
                value = comb_1ex.observe(frame, self.half) if step else comb_1ex.contract_matrix(frame)
            else:
                value = temporal_backbone.emission(frame, self.half if step else self.identity)
            value = jax.device_get(value)
            time_fs = step * self.step_fs
            if emit is None:
                times.append(time_fs)
                values.append(value)
            else:
                emit(time_fs, value)
        if emit is None:
            return np.asarray(times), jax.tree.map(lambda *v: np.stack(v), *values)

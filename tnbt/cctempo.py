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

from tnbt.observability import exact_constraint, quadrature
from tnbt.solve import spectral_maps
from tnbt.tn import comb, comb_1ex, comb_pauli, exciton_channel, temporal, temporal_backbone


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
    channel_tolerance: float = 1e-6
    gamma: float = 1.0


def _default_guide_lags(horizon, *, dense_early=16):
    """Dense early lags 0..dense_early plus a geometric tail reaching horizon."""
    if horizon <= dense_early:
        return list(range(max(0, horizon) + 1))
    lags = list(range(dense_early + 1))
    p = dense_early
    while p < horizon:
        step = p // 4 if p == dense_early else p // 2
        cur = p + step
        while cur <= 2 * p and cur < horizon:
            lags.append(cur)
            cur += step
        p *= 2
    if lags[-1] != horizon:
        lags.append(horizon)
    return lags


@partial(jax.jit, static_argnames=('depth',))
def _trim_e0_tail(chain, depth):
    """Contract an analytically pure-e₀ dual suffix into the tip of its active prefix."""
    edge = jnp.eye(1, chain.shape[-1], dtype=chain.dtype)[0]
    tip, _ = jax.lax.scan(lambda v, c: (c[:, 0, :] @ v, None), edge, chain[depth:], reverse=True)
    last = jnp.zeros_like(chain[depth - 1]).at[:, :, 0].set(chain[depth - 1] @ tip)
    return chain[:depth].at[-1].set(last)


def _advance_site(root, tooth, maps, guide, remaining, *, single, cap, pinned, adjoint, alpha=1.0):
    if single:
        factors, centers = comb_1ex.enter_arm(root)
        charges = tuple(sorted({r - l for l, r in root} - {2}))
    else:
        factors, centers = comb_pauli.enter_arm(root, alpha=alpha)
        charges = (0, 3, 1)
    centers, tooth, transfer = temporal.advance(
        centers, tooth, maps, charges=charges, rank=cap, pin_trace=pinned,
        adjoint=adjoint, guide=guide, hermitian=True, remaining=remaining)
    root = (comb_1ex.leave_arm(root, factors, centers) if single else
            comb_pauli.leave_arm((root.shape[0], root.shape[-1]), factors, centers, alpha=alpha))
    return root, tooth, transfer


# The Pauli roots share a layout. Charge-packed roots share temporal centers
# across different spatial layouts, so their three kernels dispatch separately.
_advance_pauli_site = jax.jit(_advance_site, static_argnames=('single', 'cap', 'pinned', 'adjoint', 'alpha'))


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
            self.electronic, self.adjoint = zip(*(exciton_channel.prepare(u) for u in (half, full)))
            self.initial = comb_1ex.matrix_network(rho)
        elif isinstance(system, Superradiance):
            from tnbt.tn import collective_channel
            if not np.isfinite(system.gamma) or system.gamma <= 0:
                raise ValueError('Superradiance gamma must be positive and finite.')
            self.n = system.n_sites
            self.gamma = float(system.gamma)
            self.electronic = collective_channel.prepare(
                self.n, system.rate_per_fs, step_fs, system.detunings,
                tol=system.channel_tolerance, gamma=self.gamma)
            self.half = (self.electronic if self.gamma == 1.0 else
                         collective_channel.prepare(
                             self.n, system.rate_per_fs, step_fs, system.detunings,
                             tol=system.channel_tolerance, gamma=1.0))
            self.adjoint = tuple(w.swapaxes(-1, -2) for w in self.half)
            self.identity = (jnp.eye(4)[None, None],) * self.n
            self.initial = [jnp.asarray([1., 0., 0., self.gamma])[None, :, None, None]] * self.n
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
        channel = self.adjoint if adjoint else self.electronic
        if self.single:
            return exciton_channel.apply(roots, channel[0 if half else 1], rank, exact,
                                         back_bundle=back_bundle, arm_transfers=transfers)
        if not half:
            roots = temporal_backbone.apply_pauli(roots, channel, rank, exact)
        return temporal_backbone.apply_pauli(roots, channel, rank, exact,
                                             back_bundle=back_bundle, arm_transfers=transfers)

    def _bath(self, roots, teeth, maps, arm_cap, back_cap, exact, adjoint, guide, remaining=None):
        if not self.has_bath:
            return roots, teeth, None
        roots, teeth = list(roots), list(teeth)
        bundles = guide.get('bundles') if guide is not None else None
        back_bundle = guide.get('back_bundle') if guide is not None else None
        back_arm_bases = guide.get('back_arm_bases') if guide is not None else None
        has_arm_bases = bool(self.memory) and (bundles is not None or back_arm_bases is not None)
        transfers = []
        advance = _advance_site if self.single else _advance_pauli_site
        alpha = 1.0 if (self.single or adjoint) else self.gamma
        for s in range(self.n):
            arm_guide = (bundles[s] if bundles is not None else (back_arm_bases[s], None)) if has_arm_bases else None
            roots[s], teeth[s], overlap = advance(
                roots[s], teeth[s], maps[s], arm_guide, remaining, single=self.single,
                cap=arm_cap, pinned=exact is not None, adjoint=adjoint, alpha=alpha)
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
            if back_bundle is not None:
                bases, heads = back_bundle
                prepare = comb_1ex.backbone_step_prep if self.single else comb_pauli._backbone_step_prep
                reading, weight = prepare(bases[s], heads[s], transfers[s] if self.memory else edge, right)
            if self.single:
                bond, roots[s] = comb_1ex.split_left(
                    roots[s], cap=back_cap, exact=exact, weights=weight, suffix_sites=self.n - s)
            else:
                bond, roots[s] = comb_pauli.split_left(roots[s], cap=back_cap, exact=exact, weight=weight)
            roots[s - 1] = backend.absorb_right(roots[s - 1], bond)
            if back_bundle is not None:
                carry = comb_1ex.backbone_carry if self.single else comb_pauli._backbone_carry
                right = carry(reading, roots[s])
        return roots, teeth, transfers if has_arm_bases else None

    def observability(self, *, observables=None, shadows=2, seed=0, max_lags=None,
                      guide_lags=None, dual_arm_rank=None, dual_back_rank=None,
                      bundle_rank=None, backbone_bundle_rank=12):
        """Fit temporal and spatial covectors in orthonormal physical history coordinates."""
        if dual_arm_rank is None:
            dual_arm_rank = 5 if self.single else 4
        if dual_back_rank is None:
            dual_back_rank = 3 if self.single else 8
        if bundle_rank is None:
            bundle_rank = 12 if self.single else 8
        if min(dual_arm_rank, dual_back_rank, bundle_rank, backbone_bundle_rank) < 1:
            raise ValueError('Guide ranks must be positive.')
        if guide_lags is None:
            horizon = (self.memory or self.steps - 1) if max_lags is None else max_lags
            if not self.memory <= horizon <= self.steps:
                raise ValueError('Guide horizon must reach every retained memory lag.')
            lags = _default_guide_lags(horizon)
        else:
            lags = sorted({int(k) for k in guide_lags})
            if not lags or lags[0] < 0 or lags[-1] > self.steps:
                raise ValueError('Explicit guide lags must be integers within [0, steps].')
            horizon = lags[-1] if max_lags is None else max(max_lags, lags[-1])
        measure = quadrature(lags)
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
                    roots, overlaps, backbone_bundle_rank, self.n, seed, False, gamma=self.gamma)
        if not targets:
            raise ValueError('At least one nonzero observable is required.')
        arm_cap = dual_arm_rank if self.memory else 1
        max_lag = lags[-1]
        post_depth = min(self.memory, max(1, max_lag)) if self.memory else 0
        elec_depth = min(self.memory, max_lag + 1) if self.memory else 0
        depths = [min(self.memory, 1 << k.bit_length()) for k in range(max_lag + 1)]
        vacuum = temporal.initial_tooth(max(post_depth, elec_depth, *depths), arm_cap, adjoint=True)
        prefix_maps = {d: tuple(m._replace(gates=m.gates[:d]) for m in self.maps) for d in set(depths)}
        electronic_samples = []
        backend = comb_1ex if self.single else comb_pauli
        dual_exact = 'e0'

        def sampled_state(roots, teeth, target_depth):
            # Beyond its active lag, the adjoint tooth is exact product e₀.
            # Fit only the analytically supported prefix, then restore the rank-1 e₀ suffix.
            depth = len(teeth[0])
            if depth < target_depth:
                tail = vacuum[depth:target_depth]
                trimmed = [jnp.concatenate((a, tail)) for a in teeth]
            elif depth > target_depth:
                trimmed = [_trim_e0_tail(a, target_depth) for a in teeth]
            else:
                trimmed = teeth
            return backend.strip_global_identity(roots, trimmed, [None] * self.n), trimmed

        def extend_fit(fit):
            if not self.memory:
                return fit
            def pad_e0(arr):
                if arr is None or len(arr) >= self.memory:
                    return arr
                tail = jnp.zeros((self.memory - len(arr), *arr.shape[1:]), arr.dtype)
                return jnp.concatenate((arr, tail.at[(slice(None),) + (0,) * (arr.ndim - 1)].set(1)))
            if fit['bundles'] is not None:
                fit['bundles'] = [None if b is None else (pad_e0(b[0]), pad_e0(b[1])) for b in fit['bundles']]
                if fit['back_arm_bases'] is not None:
                    fit['back_arm_bases'] = [None if b is None else b[0] for b in fit['bundles']]
            elif fit['back_arm_bases'] is not None:
                fit['back_arm_bases'] = [pad_e0(core) for core in fit['back_arm_bases']]
            return fit

        def snapshots():
            for target in targets:
                roots = self._roots(target, arm_cap, dual_back_rank, dual_exact)
                teeth = [vacuum[:0]] * self.n
                # A physical output ends with a half electronic step after the stored bath state.
                roots = self._electronic(roots, True, True, dual_back_rank, dual_exact)
                for lag in range(max_lag + 1):
                    if lag in measure:
                        measured, complete = sampled_state(roots, teeth, post_depth)
                        grams = backend.root_grams(measured, arm_cap)
                        yield (measured, complete), grams if self.single else grams[0], measure[lag]
                    if lag < max_lag or (self.has_bath and self.n > 1):
                        depth = depths[lag]
                        if depth > len(teeth[0]):
                            tail = vacuum[len(teeth[0]):depth]
                            teeth = [jnp.concatenate((a, tail)) for a in teeth]
                        roots, teeth, _ = self._bath(roots, teeth, prefix_maps[depth], arm_cap,
                                                     dual_back_rank, dual_exact, True, None)
                        if lag in measure and self.has_bath and self.n > 1:
                            # Immediately after the forward electronic operator the future
                            # covector is B†O. Reuse this actual stage of the dual trajectory.
                            measured, complete = sampled_state(roots, teeth, elec_depth)
                            grams = backend.root_grams(measured, arm_cap)
                            electronic_samples.append(((measured, complete),
                                                       grams if self.single else grams[0], measure[lag]))
                    if lag < max_lag:
                        roots = self._electronic(roots, False, True, dual_back_rank, dual_exact)

        guide = extend_fit(comb.fit_samples(snapshots(), self.n, bundle_rank, fit_back, arm_bt=bool(self.memory),
                                            backbone_bt=self.n > 1, seed=seed))
        # The temporal marginals of B†O and O differ: the bath acts jointly on
        # the temporal and electronic legs. Each electronic measurement must
        # be projected through the temporal basis learned at its own stage.
        electronic = (extend_fit(comb.fit_samples(iter(electronic_samples), self.n, bundle_rank, fit_back,
                                                  arm_bt=False, backbone_bt=True, seed=seed))
                      if electronic_samples else guide)
        guide['electronic_bundle'] = electronic['back_bundle']
        guide['electronic_arm_bases'] = electronic['back_arm_bases']
        guide['frame'] = self._guide_frame
        guide['lags'] = list(measure)
        guide['observables'] = len(targets)
        return guide

    def evolve(self, *, arm_rank, back_rank, observability='none', guide=None, dt_out_fs=None, emit=None):
        """Evolve at the integration step and read the reduced state on positive multiples of it."""
        exact = exact_constraint(observability)
        if exact is not None and not self.single:
            exact = 'action'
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
        electronic_bundle = guide.get('electronic_bundle') if guide is not None else None
        electronic_guide = (dict(back_bundle=electronic_bundle, back_arm_bases=guide['electronic_arm_bases'])
                            if electronic_bundle is not None else None)
        maps, active_guide = self.maps, guide
        to_phys = (None if self.single or self.gamma == 1.0 else
                   jnp.asarray([1., 1. / self.gamma, 1. / self.gamma, 1. / self.gamma])[None, :, None])
        times, values = [], []
        for step in range(self.steps + 1):
            if step:
                remaining = min(self.memory, self.steps - step)
                depth = min(self.memory, 1 << (self.steps - step).bit_length())
                if depth < len(teeth[0]):
                    teeth = [temporal.restrict_future(a, depth) for a in teeth]
                    maps = tuple(m._replace(gates=m.gates[:depth]) for m in self.maps)
                    if guide is not None:
                        bundles = ([(temporal.restrict_future(b, depth, guide=True), h[:depth])
                                    for b, h in guide['bundles']]
                                   if guide.get('bundles') is not None else None)
                        back_arm_bases = ([temporal.restrict_future(b, depth, guide=True)
                                           for b in guide['back_arm_bases']]
                                          if guide.get('back_arm_bases') is not None else None)
                        active_guide = dict(guide, bundles=bundles, back_arm_bases=back_arm_bases)
                        if electronic_bundle is not None:
                            electronic_guide = dict(back_bundle=electronic_bundle, back_arm_bases=[
                                temporal.restrict_future(b, depth, guide=True) for b in guide['electronic_arm_bases']])
                transfers = comb.initial_overlaps(electronic_guide, teeth)
                roots = self._electronic(roots, step == 1, False, back_rank, exact, electronic_bundle, transfers)
                roots, teeth, _ = self._bath(roots, teeth, maps, arm_rank, back_rank, exact, False,
                                             active_guide, remaining if remaining < depth else None)
            if step % stride:
                continue
            frame = [_trace_tooth(root, tooth) for root, tooth in zip(roots, teeth)]
            if self.single:
                value = comb_1ex.observe(frame, self.half) if step else comb_1ex.contract_matrix(frame)
            else:
                if to_phys is not None:
                    frame = [f * to_phys for f in frame]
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

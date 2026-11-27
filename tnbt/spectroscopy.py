"""Finite-horizon dipole response and isotropic optical spectra."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import bath as bath_mod
from tnbt.observability import build_observability, exact_constraint
from tnbt.basis import dual_map
from tnbt.tn import comb_multi


_PHI = 0.5 * (1.0 + np.sqrt(5.0))
ICOSAHEDRON_POLARIZATIONS = np.array([
    [0.0, 1.0, _PHI], [0.0, -1.0, _PHI],
    [1.0, _PHI, 0.0], [-1.0, _PHI, 0.0],
    [_PHI, 0.0, 1.0], [_PHI, 0.0, -1.0],
], dtype=np.float64) / np.sqrt(1.0 + _PHI ** 2)
DODECAHEDRON_POLARIZATIONS = np.array([
    [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, 1.0],
    [0.0, 1.0 / _PHI, _PHI], [0.0, -1.0 / _PHI, _PHI],
    [1.0 / _PHI, _PHI, 0.0], [-1.0 / _PHI, _PHI, 0.0],
    [_PHI, 0.0, 1.0 / _PHI], [-_PHI, 0.0, 1.0 / _PHI],
], dtype=np.float64) / np.sqrt(3.0)

def _shift_hamiltonian(h, frame_freq=None):
    raw = np.asarray(h)
    h = raw.astype(np.complex128 if np.iscomplexobj(raw) else np.float64)
    if frame_freq is None:
        frame_freq = float(np.trace(h).real / h.shape[0])
    return h - frame_freq * np.eye(h.shape[0], dtype=h.dtype), float(frame_freq)


def _sample(steps, count):
    if len(steps) <= count:
        return list(steps)
    idx = sorted(set(int(i) for i in np.linspace(0, len(steps) - 1, count)))
    return [steps[i] for i in idx]


def linear_absorption(
    hamiltonian, bath, dipole, n_steps, step_fs, *,
    degree=6, arm_rank=16, back_rank=16, k_exp=2, krylov_dim=6,
    frame_freq=None, observability='full', bundle_rank=16,
    dual_arm_rank=None, dual_back_rank=None, q_samples=24, basis='bargmann',
    custom_metric=None,
):
    """Linear optical response `I(t)` via multi-sector `comb_multi`."""
    exact_flag = None if exact_constraint(observability) is None else 'auto'
    d_arm = arm_rank if dual_arm_rank is None else dual_arm_rank
    d_back = back_rank if dual_back_rank is None else dual_back_rank
    h_rot, w_ref = _shift_hamiltonian(hamiltonian, frame_freq)
    n_sites = h_rot.shape[0]
    prep = comb_multi.prepare_propagator(
        h_rot, bath, step_fs, degree=degree, basis=basis,
        custom_metric=custom_metric,
    )

    mu = np.asarray(dipole, dtype=np.complex128)
    vac_r = comb_multi.vacuum_network(n_sites)
    init_r = comb_multi.kick_ket(vac_r, mu, create=True)
    init_a, init_a_bwd = prep['boundaries']

    fut = None
    if observability == 'full' and n_steps > 0:
        bwd_steps = _sample(list(range(1, n_steps + 1)), q_samples)
        bwd_saved = comb_multi.evolve_state(
            init_r, init_a_bwd, h_rot, bath, max(bwd_steps), step_fs,
            degree=degree, arm_rank=d_arm, back_rank=d_back,
            k_exp=k_exp, krylov_dim=krylov_dim, adjoint=True, save_steps=bwd_steps,
            prebuilt=prep, basis=basis, exact='auto',
        )
        fut = comb_multi.build_observability_from_states(
            [bwd_saved[k] for k in bwd_steps], prep['mode_counts'],
            observability='full', bundle_rank=bundle_rank, leg_metrics=prep['leg_metrics'],
        )

    corr = np.empty(n_steps + 1, dtype=np.complex128)

    def _record(step_idx, r_cur, a_cur):
        corr[step_idx] = complex(comb_multi.comb_inner(
            init_r, init_a_bwd, r_cur, a_cur, pair_mats=prep['pair_mats'], log_scales=prep['log_scales'],
        ))

    comb_multi.evolve_state(
        init_r, init_a, h_rot, bath, n_steps, step_fs,
        degree=degree, arm_rank=arm_rank, back_rank=back_rank,
        k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut,
        save_steps=range(n_steps + 1), on_save=_record, prebuilt=prep, basis=basis, exact=exact_flag,
    )
    return np.arange(n_steps + 1, dtype=np.float64) * step_fs, corr, w_ref


def isotropic_linear(hamiltonian, bath, dipole_vectors, n_steps, step_fs, **kwargs):
    """Orientational average of linear absorption over 3 Cartesian axes."""
    raw = np.asarray(dipole_vectors)
    vecs = raw.astype(np.complex128 if np.iscomplexobj(raw) else np.float64)
    if vecs.shape != (len(hamiltonian), 3):
        raise ValueError(f"Expected one 3D dipole per site, got {vecs.shape}.")
    corr_avg = None
    for axis in range(3):
        times, corr, w_ref = linear_absorption(hamiltonian, bath, vecs[:, axis], n_steps, step_fs, **kwargs)
        corr_avg = corr / 3.0 if corr_avg is None else corr_avg + corr / 3.0
    return times, corr_avg, w_ref


@dataclass(frozen=True)
class Pulse:
    """One dipole action on the ket or bra excitation number."""
    side: str
    raise_excitation: bool

    def apply(self, state, dipole, *, adjoint=False):
        roots, arms = state
        action = comb_multi.kick_ket if self.side == 'ket' else comb_multi.kick_bra
        return action(roots, dipole, create=self.raise_excitation != adjoint), arms


KET_UP, KET_DOWN = Pulse('ket', True), Pulse('ket', False)
BRA_UP, BRA_DOWN = Pulse('bra', True), Pulse('bra', False)


@dataclass(frozen=True)
class Pathway:
    pump: Pulse
    wait: Pulse
    probe: Pulse
    sign: int

    @property
    def ground_wait(self):
        return not self.wait.raise_excitation

    @property
    def detector(self):
        # Number of excitations on the bra during detection: eg=0, fe=1.
        return int(self.probe == KET_UP and not self.ground_wait)


PATHWAYS = {
    'R1': Pathway(BRA_UP, KET_UP, BRA_DOWN, +1),
    'R2': Pathway(BRA_UP, BRA_DOWN, KET_UP, +1),
    'R3': Pathway(BRA_UP, KET_UP, KET_UP, -1),
    'R4': Pathway(KET_UP, BRA_UP, BRA_DOWN, +1),
    'R5': Pathway(KET_UP, KET_DOWN, KET_UP, +1),
    'R6': Pathway(KET_UP, BRA_UP, KET_UP, -1),
}


def _unpack(state, size):
    return [jax.tree.map(lambda x: x[i], state) for i in range(size)]


def _reuse(cache, key, eligible, compute):
    if cache is None or not eligible:
        return compute()
    if key not in cache:
        cache[key] = compute()
    return cache[key]


def solve_2des(
    hamiltonian, bath, dipoles, n1, n2, n3, step_fs, *,
    degree=6, arm_rank=16, back_rank=16, bundle_rank=16,
    dual_arm_rank=None, dual_back_rank=None,
    k_exp=2, krylov_dim=6, observability='full', backbone_bt=True,
    dual_iters=0, frame_freq=None, t2_save=None,
    pathways=tuple(PATHWAYS), q_samples=24, t2_pilot_samples=4, t3_pilot_samples=2,
    sample_stride=1, t1_batch_size=16, basis='bargmann', custom_metric=None, _cache=None,
):
    """Third-order dipole responses on the pump, waiting and detection grids.

    For a primal–dual guide, t3_pilot_samples controls how many positive
    detection times to sample in addition to the pulse-3 boundary state.
    A zero budget uses only that boundary. Pulses are applied losslessly.
    """
    cache = _cache
    exact = None if exact_constraint(observability) is None else 'auto'
    if min(n1, n2, n3, t3_pilot_samples) < 0 or min(sample_stride, t1_batch_size, q_samples, t2_pilot_samples) < 1:
        raise ValueError('Invalid delay grid or optical sampling budget.')
    if not pathways or not set(pathways) <= PATHWAYS.keys():
        raise ValueError('Select at least one of R1 through R6.')
    h, w_ref = _shift_hamiltonian(hamiltonian, frame_freq)
    n_sites = len(h)
    mu = np.asarray(dipoles, dtype=np.complex128)
    if mu.shape == (n_sites,):
        mu = np.broadcast_to(mu, (4, n_sites))
    if mu.shape != (4, n_sites):
        raise ValueError(f'Dipoles must contain one or four vectors of length {n_sites}.')
    mu1, mu2, mu3, mu4 = mu
    t1 = list(range(0, n1 + 1, sample_stride))
    t2 = list(range(n2 + 1)) if t2_save is None else sorted(set(t2_save))
    t3 = list(range(0, n3 + 1, sample_stride))
    if not t2 or t2[0] < 0 or t2[-1] > n2 or any(int(t) != t for t in t2):
        raise ValueError('Waiting-time indices must belong to the specified t2 grid.')

    response = {k: np.zeros((len(t1), len(t2), len(t3)), dtype=np.complex128) for k in pathways}
    active = {k: p for k, p in PATHWAYS.items() if k in pathways and p.detector < n_sites}
    families = [[p for p in active.values() if p.ground_wait == g] for g in (False, True)]
    sectors = sorted({p.detector for p in active.values()})
    ranks = (arm_rank, back_rank)
    pilots = (arm_rank if dual_arm_rank is None else dual_arm_rank,
              back_rank if dual_back_rank is None else dual_back_rank)

    def prepare():
        pre = comb_multi.prepare_propagator(h, bath, step_fs, degree, basis, custom_metric=custom_metric)
        metrics = pre['leg_metrics']
        vacuum = comb_multi.vacuum_network(n_sites)
        # Hermitian conjugation in storage coefficients is S^{-1} conjugate(S).
        conjugations = {s: m.from_ortho @ m.to_ortho.conj() for s, m in enumerate(metrics)
                        if pre['mode_counts'][s] and not m.is_ortho and jnp.iscomplexobj(m.to_ortho)}
        ground = {}
        if families[1]:
            for t in t2:
                gates = bath_mod.step_gates(basis, pre['site_params'], pre['shared'], t * step_fs, degree,
                                            n_sites=n_sites, metrics=metrics)
                forward = {s: g[:, 0] for s, g in enumerate(gates) if pre['mode_counts'][s]}
                ground[t] = (forward, {s: dual_map(g, metrics[s]) for s, g in forward.items()})
        return pre, vacuum, conjugations, ground

    prep, vacuum, conjugations, ground = _reuse(cache, 'model', True, prepare)
    primal_arms, dual_arms = prep['boundaries']
    metrics = prep['leg_metrics']

    def flip(state, primal):
        r, a = comb_multi.adjoint_state(*state)
        if primal:
            for s, mat in conjugations.items():
                a[s] = jnp.einsum('...pq,...lqr->...lpr', mat, a[s])
        return r, a

    def evolve(state, steps, budgets, *, backward=False, guide=None, batched=False):
        return comb_multi.evolve_state(*state, h, bath, max(steps), step_fs,
            arm_rank=budgets[0], back_rank=budgets[1], k_exp=k_exp, krylov_dim=krylov_dim,
            save_steps=steps, adjoint=backward, exact=exact, fut=guide, prebuilt=prep, batched=batched)

    def sample_evolution(seeds, steps, *, backward):
        size = len(seeds)
        if size == 1:
            frames = evolve(seeds[0], steps, pilots, backward=backward)
            return {t: [state] for t, state in frames.items()}
        packed = comb_multi.stack_states(seeds, pilots[0])
        frames = evolve(packed, steps, pilots, backward=backward, batched=True)
        return {t: _unpack(state, size) for t, state in frames.items()}

    def guide_for(states, primal=False):
        return comb_multi.build_observability_from_states(
            states, prep['mode_counts'], bundle_rank=bundle_rank, backbone_bt=backbone_bt,
            backbone_bundle_rank=bundle_rank, leg_metrics=metrics, adjoint_guide=primal,
        )

    def ground_interval(state, t, *, backward, training_sample):
        r, a = state
        a = list(a)
        for s, g in ground[t][backward].items():
            a[s] = jnp.einsum('mpq,...mlqr->...mlpr', g, a[s])
        # A direct final contraction accepts a noncanonical state. Sampling a marginal
        # requires right-isometric sibling arms, including the primary vacuum scale.
        if training_sample:
            return comb_multi.reorthogonalize_arms(r, a, leg_metrics=metrics, primal=not backward)
        return r, a

    def detector(sector, guide):
        def run():
            seed = comb_multi.identity_network(n_sites, sector) if sector else vacuum
            return evolve(KET_UP.apply((seed, dual_arms), mu4), t3, ranks, backward=True, guide=guide)
        return _reuse(cache, ('detector', sector, mu4.tobytes()), guide is None, run)

    def pump(times, budgets, guide, use_cache):
        return _reuse(cache, ('pump', mu1.tobytes()), use_cache and guide is None,
            lambda: evolve(KET_UP.apply((vacuum, primal_arms), mu1), times, budgets, guide=guide))

    def prefixes(seeds, times, ground_times, budgets, guide, *, sampling=False, key=None):
        """Share t1 and conjugate t2 histories. Yield pulse-3 states by pathway."""
        for paths in families:
            if not paths:
                continue
            ref = paths[0]
            ref_times = ground_times if ref.ground_wait else times
            # Free-bath ground evolution can use every sampled pump frame.
            initial = _sample(seeds, t2_pilot_samples) if sampling and not ref.ground_wait else seeds
            batched = len(initial) > 1
            def enter_wait():
                states = [ref.wait.apply(flip(x, True) if ref.pump == BRA_UP else x, mu2) for x in initial]
                if ref.ground_wait and sampling:
                    # Each exact ground propagation is canonicalized at its own arm widths.
                    return {t: [ground_interval(x, t, backward=False, training_sample=True) for x in states]
                            for t in ref_times}
                source = (comb_multi.stack_states(states, budgets[0], canonicalize_seeds=not ref.ground_wait)
                          if batched else states[0])
                if ref.ground_wait:
                    return {t: ground_interval(source, t, backward=False, training_sample=False) for t in ref_times}
                return evolve(source, ref_times, budgets, guide=guide, batched=batched)

            frames = _reuse(cache, ('waiting', mu1.tobytes(), mu2.tobytes(), ref.wait, key),
                            key is not None and observability != 'full' and not ref.ground_wait, enter_wait)
            for t, frame in frames.items():
                if sampling and not ref.ground_wait:
                    states = _unpack(frame, len(initial)) if batched else [frame]
                else:
                    states = frame if sampling else [frame]
                for state in states:
                    for path in paths:
                        waiting = state if path.pump == ref.pump else flip(state, True)
                        yield path, t, path.probe.apply(waiting, mu3)

    def primal_pass(previous):
        times1 = _sample(t1, q_samples)
        frames = pump(times1, pilots, previous.get('pump'), False)
        by_sector = {s: [] for s in sectors}
        excited_times = _sample(range(t2[-1] + 1), q_samples)
        ground_times = _sample(t2, t2_pilot_samples)
        # The GSB interval uses only bath maps. The expensive excited-state t2
        # trajectories use a bounded set of pump-delay seeds.
        for path, _, state in prefixes(list(frames.values()),
                excited_times, ground_times, pilots, previous.get('wait'), sampling=True):
            by_sector[path.detector].append(state)
        positive = sorted(set(np.linspace(0, t3[-1], min(t3[-1], t3_pilot_samples) + 1, dtype=int)[1:]))
        guides = {}
        for sector, states in by_sector.items():
            if positive:
                interior = sample_evolution(_sample(states, t2_pilot_samples), positive, backward=False)
                states += [x for group in interior.values() for x in group]
            guides[sector] = guide_for(states, primal=True)
        return dict(detection=guides, info={})

    def adjoint_pass(previous):
        guides = previous.get('detection', {})
        det = {s: detector(s, guides.get(s)) for s in sectors}
        detection_times = _sample(t3, q_samples)
        waiting_times = _sample(t2, t2_pilot_samples)
        def waiting_suffixes():
            # Adjoint pulse 3 maps a detector into the ground or excited waiting sector.
            suffixes = {(p.ground_wait, p.probe, p.detector) for p in active.values()}
            seeds = {(g, p, s): [p.apply(det[s][t], mu3, adjoint=True) for t in detection_times]
                     for g, p, s in sorted(suffixes, key=lambda k: (k[0], k[2]))}
            before_wait, inside_wait = {}, {}
            excited = [k for k in seeds if not k[0]]
            if excited:
                inside_wait = {k: list(seeds[k]) for k in excited}
                if t2[-1] == 0:
                    before_wait.update(inside_wait)
                else:
                    n_each, extra = divmod(max(len(excited), t2_pilot_samples), len(excited))
                    pairs = [(k, x) for i, k in enumerate(excited)
                             for x in _sample(seeds[k], n_each + int(i < extra))]
                    pilot_times = _sample(range(t2[-1] + 1), t2_pilot_samples)
                    snapshots = sample_evolution([x for _, x in pairs], sorted(set(pilot_times + waiting_times)),
                                                 backward=True)
                    for k in excited:
                        selected = [i for i, (kind, _) in enumerate(pairs) if kind == k]
                        inside_wait[k] += [snapshots[t][i] for t in pilot_times if t > 0 for i in selected]
                        before_wait[k] = [snapshots[t][i] for t in waiting_times for i in selected]
            for k in seeds:
                if k[0]:
                    before_wait[k] = [ground_interval(x, t, backward=True, training_sample=True)
                                      for x in seeds[k] for t in waiting_times]
            samples = []
            for path in families[0]:
                terms = inside_wait[False, path.probe, path.detector]
                samples.extend(terms if path.pump == families[0][0].pump else [flip(x, False) for x in terms])
            return before_wait, guide_for(samples) if samples else None

        waiting, wait_guide = _reuse(cache, ('suffix', mu3.tobytes(), mu4.tobytes()), not guides, waiting_suffixes)
        seeds1 = []
        if t1[-1] > 0:
            for path in active.values():
                for q in waiting[path.ground_wait, path.probe, path.detector]:
                    q1 = path.wait.apply(q, mu2, adjoint=True)
                    seeds1.append(flip(q1, False) if path.pump == BRA_UP else q1)
        if seeds1:
            times = [t for t in _sample(range(t1[-1] + 1), t2_pilot_samples) if t > 0]
            if times:
                snapshots = sample_evolution(_sample(seeds1, t2_pilot_samples), times, backward=True)
                seeds1 += [x for group in snapshots.values() for x in group]
        return dict(detectors=det, pump=guide_for(seeds1) if seeds1 else None, wait=wait_guide, info={})

    def run_pass(adjoint, guide):
        return (adjoint_pass if adjoint else primal_pass)(guide or {})

    if active:
        guides = build_observability(run_pass, observability=observability, dual_iters=dual_iters)
        packed = {}
        for sector in sectors:
            def pack():
                det = guides['detectors'][sector] if 'detectors' in guides else detector(sector, None)
                return comb_multi.prepare_bra_batch(list(det.values()), prep['pair_mats'], prep['log_scales'])
            packed[sector] = _reuse(cache, ('readout', sector, mu4.tobytes()), not dual_iters or observability != 'full', pack)
        frames = pump(t1, ranks, guides.get('pump'), observability != 'full')
        names = {p: k for k, p in active.items()}
        indices = {t: i for i, t in enumerate(t2)}
        for start in range(0, len(t1), t1_batch_size):
            delays = t1[start:start + t1_batch_size]
            width = min(len(t1), t1_batch_size)
            seeds = [frames[t] for t in delays + [delays[-1]] * (width - len(delays))]
            for path, t, state in prefixes(seeds, t2, t2, ranks, guides.get('wait'), key=start):
                values = comb_multi.detector_inner(packed[path.detector], *state, batched=width > 1)
                response[names[path]][start:start + len(delays), indices[t]] = path.sign * np.atleast_2d(values)[:len(delays)]
    return *(np.asarray(times, dtype=float) * step_fs for times in (t1, t2, t3)), response, w_ref


def isotropic_2des(hamiltonian, bath, dipole_vectors, n1, n2, n3, step_fs, *, polarization='parallel', **kwargs):
    """Fourth-moment $SO(3)$ quadrature for `'parallel'` (`<zzzz>`), `'magic_angle'`, or `'cross'` (`<zzyy>`)."""
    raw = np.asarray(dipole_vectors)
    vecs = raw.astype(np.complex128 if np.iscomplexobj(raw) else np.float64)
    if vecs.ndim != 2 or vecs.shape[1] != 3:
        raise ValueError(f'dipole_vectors must have shape (N, 3), got {vecs.shape}.')
    if polarization not in ('parallel', 'magic_angle', 'cross'):
        raise ValueError(f"polarization must be 'parallel', 'magic_angle', or 'cross', got {polarization!r}.")

    axes = ICOSAHEDRON_POLARIZATIONS
    par_terms = [(1.0 / len(axes), vecs @ e_vec) for e_vec in axes]
    ma_terms = [(1.0 / 9.0, (vecs[:, a], vecs[:, a], vecs[:, b], vecs[:, b])) for a in range(3) for b in range(3)]
    if polarization == 'parallel':
        terms = par_terms
    elif polarization == 'magic_angle':
        terms = ma_terms
    else:
        terms = [(1.5 * w, d) for w, d in ma_terms] + [(-0.5 * w, d) for w, d in par_terms]

    def _nonzero(dip):
        return (all(np.any(m != 0.0) for m in dip)
                if isinstance(dip, tuple) else bool(np.any(dip != 0.0)))

    active = [t for t in terms if _nonzero(t[1])] or terms[:1]
    cache = {}
    out_avg = None
    for weight, dip in active:
        t1, t2, t3, res, w_ref = solve_2des(
            hamiltonian, bath, dip, n1, n2, n3, step_fs, _cache=cache, **kwargs,
        )
        if out_avg is None:
            out_avg = {k: weight * v for k, v in res.items()}
        else:
            for k in out_avg:
                out_avg[k] += weight * res[k]
    return t1, t2, t3, out_avg, w_ref


def spectrum_2des(t1, t3, responses, w_ref=0.0, *, pad_factor=4, gamma_fs=0.0):
    """2D Fourier transform of `(R1..R6)` into absorptive `(w1, w3)` spectrum."""
    dt1 = float(t1[1] - t1[0]) if len(t1) > 1 else (float(t3[1] - t3[0]) if len(t3) > 1 else 1.0)
    dt3 = float(t3[1] - t3[0]) if len(t3) > 1 else dt1
    n1, n3 = len(t1), len(t3)
    m1 = int(2 ** np.ceil(np.log2(max(2, n1 * pad_factor))))
    m3 = int(2 ** np.ceil(np.log2(max(2, n3 * pad_factor))))
    w1_win = np.ones(n1)
    w1_win[0] = 0.5
    w3_win = np.ones(n3)
    w3_win[0] = 0.5
    if gamma_fs > 0.0:
        w1_win *= np.exp(-t1 / gamma_fs)
        w3_win *= np.exp(-t3 / gamma_fs)
    if not responses or not set(responses) <= PATHWAYS.keys():
        raise ValueError("Supply at least one named optical response from R1 through R6.")
    zero = np.zeros_like(next(iter(responses.values())))
    r_reph = sum((v for k, v in responses.items() if PATHWAYS[k].pump == BRA_UP), zero)
    r_nr = sum((v for k, v in responses.items() if PATHWAYS[k].pump == KET_UP), zero)
    win = w1_win[:, None, None] * w3_win[None, None, :]
    s_reph = np.fft.fftshift(np.fft.ifft(np.fft.fft(r_reph * win, n=m1, axis=0), n=m3, axis=2) * (m3 * dt1 * dt3), axes=(0, 2))
    s_nr = np.fft.fftshift(np.fft.ifft(np.fft.ifft(r_nr * win, n=m1, axis=0), n=m3, axis=2) * (m1 * m3 * dt1 * dt3), axes=(0, 2))
    w1_cm = np.fft.fftshift(np.fft.fftfreq(m1, d=dt1)) * (2.0 * np.pi / bath_mod.CM_TO_RAD_FS) + w_ref
    w3_cm = np.fft.fftshift(np.fft.fftfreq(m3, d=dt3)) * (2.0 * np.pi / bath_mod.CM_TO_RAD_FS) + w_ref
    return w1_cm, w3_cm, (s_reph + s_nr).real, s_reph, s_nr



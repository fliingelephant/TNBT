"""Run the Richter–Cygorek ideal emitter ladder with independent thermal GaAs baths."""
import argparse
import json

import numpy as np

from benchmarks.qd_superradiance import models, reference
from benchmarks.runtime import guide_times, measure, provenance, save_npz
from tnbt import solve_manybody
from tnbt.tn import comb_pauli


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n-sites', type=int, default=4)
    p.add_argument('--gamma-inv-ps', type=float, default=500., help='Radiative lifetime in ps.')
    p.add_argument('--t-max-ps', type=float, help='Default: end of the corresponding figure curve, or two lifetimes.')
    p.add_argument('--dt-ps', type=float, help='Default: 0.1 ps at 500 ps lifetime, 0.01 ps otherwise.')
    p.add_argument('--temp-k', type=float, default=4.)
    p.add_argument('--phonons', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--w-max-rad-ps', type=float, default=10., help='ACE example bandwidth in angular ps⁻¹.')
    p.add_argument('--modes', type=int, help='Override the duration-dependent positive midpoint grid.')
    p.add_argument('--basis', choices=('wh', 'bargmann', 'fock'), default='wh')
    p.add_argument('--degree', type=int, default=4)
    p.add_argument('--arm-rank', type=int, default=8)
    p.add_argument('--back-rank', type=int, default=16)
    p.add_argument('--observability', choices=('none', 'trace_only', 'full'), default='trace_only')
    p.add_argument('--guide-horizon-ps', type=float, help='Default: scored trajectory duration.')
    p.add_argument('--guide-samples', type=int, default=24, help='Include both ends. Zero selects every step.')
    p.add_argument('--gamma', type=float, help='Pauli metric scale. One gives the Hilbert–Schmidt control.')
    p.add_argument('--dual-iters', type=int, default=0)
    p.add_argument('--dual-arm-rank', type=int, default=6)
    p.add_argument('--dual-back-rank', type=int, default=12)
    p.add_argument('--bundle-rank', type=int, default=12)
    p.add_argument('--backbone-bundle-rank', type=int, default=16)
    p.add_argument('--k-exp', type=int, default=4)
    p.add_argument('--krylov-dim', type=int, default=10)
    p.add_argument('--n-substeps', type=int, default=1)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--checkpoint-every', type=int, default=100, help='Output samples between partial saves (0 disables).')
    p.add_argument('--save', required=True, help='Output NPZ with signed traces, scores and JSON metadata.')
    a = p.parse_args(argv)
    n, lifetime = a.n_sites, a.gamma_inv_ps
    if n <= 0 or lifetime <= 0 or a.temp_k < 0 or a.checkpoint_every < 0:
        p.error('N and the lifetime must be positive. Temperature and the checkpoint interval must be nonnegative.')
    refs = reference.load_reference(n, lifetime, a.phonons, a.temp_k)
    if a.dt_ps is None:
        a.dt_ps = .1 if lifetime == 500 else .01
    if a.t_max_ps is None:
        limit = refs['figure'][-1, 0] if len(refs['figure']) else 2 * lifetime
        if a.dt_ps <= 0:
            p.error('dt-ps must be positive.')
        a.t_max_ps = np.ceil(limit / a.dt_ps - 1e-12) * a.dt_ps
    if min(a.dt_ps, a.t_max_ps) <= 0 or not np.isclose(a.t_max_ps / a.dt_ps, round(a.t_max_ps / a.dt_ps),
                                                       atol=1e-9, rtol=0):
        p.error('A positive t-max-ps must lie on the solver grid.')
    bath, bath_info = (models.discretize_gaas_midpoint(a.t_max_ps, temp_k=a.temp_k,
                       w_max_rad_ps=a.w_max_rad_ps, n_modes=a.modes) if a.phonons else (None, dict(n_modes=0)))
    rate_fs = 1. / (1000. * lifetime)
    forward = comb_pauli.build_superradiance_mpo(n, rate_fs)
    adjoint = comb_pauli.build_superradiance_mpo(n, rate_fs, adjoint=True)
    targets, pilot = None, {}
    if a.observability == 'full':
        horizon = a.t_max_ps if a.guide_horizon_ps is None else a.guide_horizon_ps
        if not 0 <= horizon <= a.t_max_ps:
            p.error('The guide horizon must be inside the experiment.')
        pilot['guide_times_fs'] = guide_times(1000. * horizon, 1000. * a.dt_ps, a.guide_samples)
        targets = [comb_pauli.excitation_number_roots(n), comb_pauli.collective_intensity_roots(n)]
        for observable in targets:
            observable[0] = observable[0] / n
    meta = dict(**provenance(), args=vars(a), model='ideal collective GaAs emitters',
                source='10.48550/arXiv.2610.10259', bath=bath_info, rate_per_fs=rate_fs,
                gamma=comb_pauli.evolution_gamma(n, a.gamma))
    times, traces, pops, nex, strengths, widths = [], [], [], [], [], []
    def save(complete):
        scores = reference.score(times, nex, strengths, n, lifetime, a.phonons, refs)
        scores['max_trace_error'] = float(np.abs(np.asarray(traces) - 1).max())
        details = dict(meta, scores=scores, complete=complete)
        save_npz(a.save, times_ps=np.asarray(times), traces=np.asarray(traces), pops=np.asarray(pops),
                 n_ex=np.asarray(nex), strength=np.asarray(strengths),
                 intensity_per_ps=np.asarray(strengths) / lifetime, max_bonds=np.asarray(widths),
                 meta=json.dumps(details, allow_nan=False, default=lambda x: np.asarray(x).tolist()))
        return scores

    def emit(t_fs, values, trace, width):
        _, populations, number, strength = values
        times.append(t_fs / 1000.)
        traces.append(trace)
        pops.append(populations)
        nex.append(number)
        strengths.append(strength)
        widths.append(width)
        if a.checkpoint_every and (len(times) - 1) % a.checkpoint_every == 0 and t_fs < a.t_max_ps * 1000.:
            save(False)

    with measure() as cost:
        _, _, info = solve_manybody(
            forward, adjoint, comb_pauli.all_excited_roots(n), 1000. * a.t_max_ps, 1000. * a.dt_ps,
            bath=bath, observables=targets, observe=comb_pauli.observe_superradiance, gamma=a.gamma,
            degree=a.degree, arm_rank=a.arm_rank, back_rank=a.back_rank, basis=a.basis, seed=a.seed,
            observability=a.observability, stop_tol=0., dual_iters=a.dual_iters, dual_arm_rank=a.dual_arm_rank,
            dual_back_rank=a.dual_back_rank, bundle_rank=a.bundle_rank, backbone_bundle_rank=a.backbone_bundle_rank,
            k_exp=a.k_exp, krylov_dim=a.krylov_dim, n_substeps=a.n_substeps, emit=emit, **pilot)
    meta.update(info=info, cost=cost)
    scores = save(True)
    print(json.dumps(dict(scores=scores, cost=cost)), flush=True)


if __name__ == '__main__':
    main()

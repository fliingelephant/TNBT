"""Run and score one of the deposited seven-site Lorenzoni DAMPF trajectories."""
import argparse
import json

import numpy as np

from benchmarks.fmo7 import models
from benchmarks.runtime import guide_times, provenance, save_npz, warm_benchmark
from tnbt import solve
from tnbt.tn import comb_1ex


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--temp', type=int, default=77, choices=(77, 300))
    p.add_argument('--variant', default='s1', choices=('s1', 's4', 'e7'))
    p.add_argument('--t-max-fs', type=float, default=1000.)
    p.add_argument('--dt-fs', type=float, default=4.)
    p.add_argument('--dt-out-fs', type=float, help='Default: 8 fs for the full 77 K s1 benchmark, 1 fs otherwise.')
    p.add_argument('--basis', choices=('wh', 'bargmann', 'fock'), default='wh')
    p.add_argument('--degree', type=int, default=4)
    p.add_argument('--arm-rank', type=int, default=8)
    p.add_argument('--back-rank', type=int, default=16)
    p.add_argument('--observability', choices=('none', 'trace_only', 'full'), default='trace_only')
    p.add_argument('--guide-horizon-fs', type=float, help='Default: scored trajectory duration.')
    p.add_argument('--guide-samples', type=int, default=24, help='Include both ends. Zero selects every step.')
    p.add_argument('--shadows', type=int, default=0, help='Zero selects all 48 traceless Hermitian sensors.')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--bundle-rank', type=int, default=12)
    p.add_argument('--backbone-bundle-rank', type=int, default=16)
    p.add_argument('--dual-arm-rank', type=int, default=6)
    p.add_argument('--dual-back-rank', type=int, default=12)
    p.add_argument('--dual-iters', type=int, default=0)
    p.add_argument('--k-exp', type=int, default=2)
    p.add_argument('--krylov-dim', type=int, default=6)
    p.add_argument('--checkpoint-every', type=int, default=100, help='Output samples between partial saves (0 disables).')
    p.add_argument('--save', required=True, help='Output NPZ with native time, density, eigenvectors and JSON metadata.')
    a = p.parse_args(argv)
    primary = (a.temp, a.variant) == (77, 's1')
    formal = primary and a.t_max_fs == 1000.
    if a.dt_out_fs is None:
        a.dt_out_fs = 8. if formal else 1.
    if not 0 < a.t_max_fs <= 1000 or min(a.dt_fs, a.dt_out_fs) <= 0:
        p.error('The source window is (0,1000] fs. Both steps must be positive.')
    if not np.isclose(a.t_max_fs / a.dt_out_fs, round(a.t_max_fs / a.dt_out_fs), atol=1e-9, rtol=0):
        p.error('t-max-fs must lie on the output grid.')
    if a.shadows < 0 or a.checkpoint_every < 0 or (a.temp, a.variant) not in models.TRAJECTORIES:
        p.error('Invalid sensor count, checkpoint interval or temperature/variant combination.')
    common_grid = primary and a.t_max_fs >= 8. and np.isclose(8. / a.dt_out_fs, round(8. / a.dt_out_fs),
                                                              atol=1e-10, rtol=0)
    if formal and (not common_grid or not np.isclose(8. / a.dt_fs, round(8. / a.dt_fs), atol=1e-10, rtol=0)):
        p.error('The full 77 K s1 integration and output grids must contain every 8 fs scoring endpoint.')
    case, u, ref_t, ref = models.load_case(a.temp, a.variant, t_max_fs=a.t_max_fs, dt_out_fs=a.dt_out_fs)
    pilot = {}
    if a.observability == 'full':
        horizon = a.t_max_fs if a.guide_horizon_fs is None else a.guide_horizon_fs
        if not 0 <= horizon <= a.t_max_fs:
            p.error('The guide horizon must be inside the experiment.')
        pilot['guide_times_fs'] = guide_times(horizon, a.dt_fs, a.guide_samples)
    meta = dict(**provenance(__file__, models.__file__, *models.case_files(a.temp, a.variant).values()),
                args=vars(a), model='Lorenzoni DAMPF',
                source='10.5281/zenodo.16894519', trajectory=models.TRAJECTORIES[a.temp, a.variant][0],
                modes_per_site=len(case['bath']['freq']), sensors=(a.shadows or 48) if a.observability == 'full' else 0,
                preparation_max_error=float(np.abs(case['rho0'] - ref[0] / ref[0].trace()).max()),
                eigengauge='largest site amplitude positive', warm_wall_s=None, flops=None)
    def save(times, rhos, complete):
        times = np.asarray(times)
        density = np.asarray(rhos)
        scores = (models.score_8fs(times, density, ref_t, ref, u, end_fs=a.t_max_fs if complete else times[-1])
                  if common_grid else models.score(times, density, ref_t, ref, u))
        if complete and not scores['n_scored']:
            raise ValueError('The chosen output grid contains no positive native DAMPF sample.')
        details = dict(meta, scores=scores, complete=complete)
        save_npz(a.save, times_fs=times, rho=density, exciton_eigenvectors=u,
                 meta=json.dumps(details, allow_nan=False, default=lambda x: np.asarray(x).tolist()))
        return scores

    def run(checkpoints, phase):
        times, rhos = [], []
        def emit(t, rho):
            times.append(t)
            rhos.append(np.asarray(rho))
            if checkpoints and a.checkpoint_every and (len(times) - 1) % a.checkpoint_every == 0 and t < a.t_max_fs:
                save(times, rhos, False)

        with phase() as cost:
            targets = None
            if a.observability == 'full':
                if a.shadows:
                    targets = comb_1ex.shadow_observables(7, a.shadows, seed=a.seed)
                    scale = 1 / np.sqrt(a.shadows)
                    for network in targets:
                        network[0] = {key: scale * block for key, block in network[0].items()}
                else:
                    targets = models.density_observables()
            info = solve(case, emit=emit, step_fs=a.dt_fs, degree=a.degree, arm_rank=a.arm_rank,
                         back_rank=a.back_rank, basis=a.basis, observability=a.observability,
                         stop_tol=0., observables=targets, dual_iters=a.dual_iters, seed=a.seed,
                         bundle_rank=a.bundle_rank, backbone_bundle_rank=a.backbone_bundle_rank,
                         dual_arm_rank=a.dual_arm_rank, dual_back_rank=a.dual_back_rank,
                         k_exp=a.k_exp, krylov_dim=a.krylov_dim, **pilot)
        return (np.asarray(times), np.stack(rhos)), info, dict(solver=cost)

    (times, rhos), info, measured = warm_benchmark(run)
    meta.update(measured, info=info, cost=measured['costs']['solver'])
    scores = save(times, rhos, True)
    print(json.dumps(dict(scores=scores, cost=meta['cost'], warm_wall_s=meta['warm_wall_s'],
                          flops=meta['flops'], cpu_count=meta['cpu_count'], cpu_model=meta['cpu_model'])), flush=True)


if __name__ == '__main__':
    main()

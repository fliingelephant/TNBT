"""Run a matched CCTEMPO policy and measure its full setup, guide and propagation cost."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import jax
import numpy as np

from benchmarks import runtime
from benchmarks.fmo7 import models as fmo
from benchmarks.qd_superradiance import models as qd
from tnbt.cctempo import CCTEMPO, SingleExcitation, Superradiance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=('fmo7', 'qd'))
    parser.add_argument('--duration-fs', type=float, required=True)
    parser.add_argument('--step-fs', type=float, required=True)
    parser.add_argument('--output-step-fs', type=float)
    parser.add_argument('--memory-lags', type=int, help='Omit to keep full memory.')
    parser.add_argument('--n-sites', type=int, default=12, help='Number of QDs.')
    parser.add_argument('--lifetime-ps', type=float, default=50.)
    parser.add_argument('--channel-tolerance', type=float, default=1e-6, help='QD electronic propagator tolerance.')
    parser.add_argument('--gamma', type=float, default=1., help='QD Pauli coordinate scale (1.0 = standard ACE).')
    parser.add_argument('--reference', type=Path, help='Qualified all-site ACE NPZ for 12-dot waveform scoring.')
    parser.add_argument('--modes', type=int, help='QD continuum discretization.')
    parser.add_argument('--detuning-std-mev', type=float, default=0., help='Gaussian energy disorder for QD.')
    parser.add_argument('--detuning-seed', type=int, default=0)
    parser.add_argument('--arm-rank', type=int, required=True)
    parser.add_argument('--back-rank', type=int, required=True)
    parser.add_argument('--observability', choices=('none', 'trace_only', 'full'), required=True)
    parser.add_argument('--guide-lags', type=str, help='Optional comma-separated explicit guide lags.')
    parser.add_argument('--max-lags', type=int)
    parser.add_argument('--shadows', type=int, default=2)
    parser.add_argument('--dual-arm-rank', type=int, help='Defaults to 5 on FMO7 or 4 on QD.')
    parser.add_argument('--dual-back-rank', type=int, help='Defaults to 3 on FMO7 or 8 on QD.')
    parser.add_argument('--bundle-rank', type=int, help='Defaults to 12 on FMO7 or 8 on QD.')
    parser.add_argument('--backbone-bundle-rank', type=int, default=12, help='Defaults to 12 on both FMO7 and QD.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--save', type=Path, required=True, help='Write the trajectory to this NPZ and the measurement to a sibling JSON.')
    args = parser.parse_args(argv)
    if args.save.suffix != '.npz':
        parser.error('--save must name an NPZ file.')
    if not jax.config.x64_enabled:
        parser.error('These benchmark instances require x64.')
    if args.output_step_fs is None:
        args.output_step_fs = 8. if args.system == 'fmo7' else 500.
    if args.dual_arm_rank is None:
        args.dual_arm_rank = 5 if args.system == 'fmo7' else 4
    if args.dual_back_rank is None:
        args.dual_back_rank = 3 if args.system == 'fmo7' else 8
    if args.bundle_rank is None:
        args.bundle_rank = 12 if args.system == 'fmo7' else 8
    guide_lags = ([int(x) for x in args.guide_lags.split(',') if x.strip()]
                  if args.guide_lags else None)
    if (not all(np.isfinite(v) and v > 0 for v in (args.output_step_fs, args.step_fs, args.duration_fs, args.gamma))
            or args.n_sites < 1 or args.lifetime_ps <= 0 or args.detuning_std_mev < 0):
        parser.error('Use positive time steps, duration, lifetime, gamma and site count, and a nonnegative disorder width.')
    if args.reference and (args.system, args.n_sites, args.lifetime_ps, args.detuning_std_mev,
                           args.duration_fs) != ('qd', 12, 50., 0., 44500.):
        parser.error('The ACE waveform reference requires 12 identical dots, a 50 ps lifetime and 44.5 ps duration.')

    if args.system == 'fmo7':
        if not 8. <= args.duration_fs <= 1000. or not np.isclose(8. / args.output_step_fs,
                                             round(8. / args.output_step_fs), atol=1e-10, rtol=0):
            parser.error('FMO7 requires at least one common 8 fs sample within the deposited 1000 fs window.')
        case, u, ref_times, ref = fmo.load_case(77, 's1')
        sources = [fmo.__file__, *fmo.case_files(77, 's1').values()]
        source = 'Zenodo 16894519, rhotel_BD_35_dt_0.5_NB_10'
    else:
        detuning = np.random.default_rng(args.detuning_seed).normal(0., args.detuning_std_mev, args.n_sites)
        detuning -= detuning.mean()
        source = 'Richter and Cygorek, arXiv:2610.10259, SI S4'
        sources = [qd.__file__]
        if args.reference:
            sources.append(Path(__file__).with_name('external_baselines') / 'qd12_si.py')
    provenance = runtime.provenance(__file__, *sources)

    def run(checkpoints, phase):
        with phase() as setup:
            if args.system == 'fmo7':
                system = SingleExcitation(case['hamiltonian'], case['rho0'])
                bath = case['bath']
            else:
                system = Superradiance(args.n_sites, 1. / (1000 * args.lifetime_ps),
                                       detuning / (1000 * .6582119569), args.channel_tolerance,
                                       gamma=args.gamma)
                bath = qd.gaas_midpoint_bath(args.duration_fs / 1000., w_max_rad_ps=10., n_modes=args.modes)
            experiment = CCTEMPO(system, bath, step_fs=args.step_fs, t_max_fs=args.duration_fs,
                                 memory_lags=args.memory_lags)
            jax.block_until_ready(vars(experiment))
        with phase() as offline:
            guide = None
            if args.observability == 'full':
                guide = experiment.observability(
                    shadows=args.shadows, seed=args.seed, guide_lags=guide_lags, max_lags=args.max_lags,
                    dual_arm_rank=args.dual_arm_rank, dual_back_rank=args.dual_back_rank,
                    bundle_rank=args.bundle_rank, backbone_bundle_rank=args.backbone_bundle_rank)
                jax.block_until_ready(guide)
        with phase() as online:
            ts, result = experiment.evolve(arm_rank=args.arm_rank, back_rank=args.back_rank,
                                          observability=args.observability, guide=guide, dt_out_fs=args.output_step_fs)
        return (ts, result), (guide['lags'] if guide else [], guide['observables'] if guide else 0,
                              experiment.memory), dict(setup=setup, offline=offline, online=online)

    (ts, result), (guide_lags, observables, memory), measurement = runtime.warm_benchmark(run)

    if args.system == 'fmo7':
        arrays = dict(times_fs=ts, rho=result)
        scores = fmo.score_8fs(ts, result, ref_times, ref, u, end_fs=args.duration_fs)
    else:
        trace, pops, number, strength = result
        arrays = dict(times_ps=ts / 1000., traces=trace, pops=pops, n_ex=number,
                      strength=strength, intensity_per_ps=strength / args.lifetime_ps, detunings_mev=detuning)
        _, bath_checks = qd.discretize_gaas_midpoint(args.duration_fs / 1000., w_max_rad_ps=10., n_modes=args.modes)
        scores = dict(n_samples=len(ts), bath=bath_checks)
        if not all(np.isfinite(v).all() for v in arrays.values()):
            raise FloatingPointError('Nonfinite QD trajectory.')
        if args.reference:
            from benchmarks.external_baselines.qd12_si import score_waveform
            scores.update(score_waveform(ts / 1000., number, args.reference, populations=pops))
    meta = dict(**provenance, source=source, system=args.system,
                args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                complete=True, scores=scores,
                memory_lags=memory, guide_lags=guide_lags, observables=observables, **measurement)
    record_text = json.dumps(meta, allow_nan=False, indent=2)
    runtime.save_npz(args.save, **arrays, meta=record_text)
    with NamedTemporaryFile(mode='w', dir=args.save.parent, suffix='.json', delete=False) as f:
        f.write(record_text + '\n')
    os.replace(f.name, args.save.with_suffix('.json'))
    print(f"{args.system} {args.observability}: {meta['warm_wall_s']:.3f} s warmed, {meta['flops']/1e12:.8g} TFLOPs")


if __name__ == '__main__':
    main()

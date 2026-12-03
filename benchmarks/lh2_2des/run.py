"""Propagate one LH2 disorder realization. All times are in fs."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from benchmarks.lh2_2des import models
from benchmarks.runtime import measure, provenance, save_npz
from tnbt import spectroscopy


def delay_steps(text, dt):
    """Translate physical list/range syntax to exact, ordered integration steps."""
    if ':' in text:
        lo, hi, spacing = map(float, text.split(':'))
        if min(lo, hi - lo) < 0 or spacing <= 0:
            raise ValueError(f'Expected a nonnegative increasing range, got {text}.')
        n = int(round((hi - lo) / spacing))
        if abs(lo + n * spacing - hi) > 1.0e-8:
            raise ValueError(f'End of range {text} does not lie on its grid.')
        times = lo + spacing * np.arange(n + 1)
    else:
        times = np.asarray(text.split(','), dtype=float)
    steps = np.rint(times / dt).astype(int)
    if steps[0] < 0 or np.any(np.diff(steps) <= 0) or not np.allclose(steps * dt, times, atol=1.0e-8, rtol=0):
        raise ValueError(f'Delays {text} must be increasing multiples of {dt} fs.')
    return steps


def parse_draws(text):
    """Parse comma-separated nonnegative integer seeds and/or inclusive a-b ranges."""
    ids = []
    for part in text.split(','):
        part = part.strip()
        if '-' in part:
            lo_s, hi_s = part.split('-', 1)
            if not (lo_s.isdecimal() and hi_s.isdecimal()):
                raise ValueError(f'Invalid draw range {part!r}.')
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f'Draw range {part!r} must be nondecreasing.')
            ids.extend(range(lo, hi + 1))
        else:
            if not part.isdecimal():
                raise ValueError(f'Invalid draw seed {part!r}.')
            ids.append(int(part))
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Specify distinct nonnegative integer draw seeds.')
    return ids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preset', choices=['cupellini', 'legacy_50'], default='cupellini')
    p.add_argument('--mode', choices=['linear', '2des', 'bath'], default='2des')
    p.add_argument('--temp-k', type=int, choices=[293, 80], default=293)
    p.add_argument('--draw', help='Independent nonnegative integer seed, or clean for zero shifts.')
    p.add_argument('--draws', help='Batched ensemble of draws (e.g. 0-5 or 0,1,2,3); writes per-draw NPZs.')
    bath_group = p.add_mutually_exclusive_group()
    bath_group.add_argument(
        '--bath-bins', type=int, default=128, help='Bins per Cupellini site over the entire source grid.'
    )
    bath_group.add_argument('--compact-modes', type=int, choices=(72, 96),
                            help='Brownian–Padé mode budget per Cupellini site, including shared thermal poles.')
    p.add_argument('--t1', type=float, default=160.0)
    p.add_argument('--t3', type=float, default=160.0)
    p.add_argument(
        '--t2-list',
        default='0,20,100,200,500,1000',
        help='Comma-separated fs or an inclusive start:stop:step grid.',
    )
    for axis in (1, 2, 3):
        p.add_argument(f'--t{axis}-save', help=f'Subset of the global t{axis} material grid, in fs.')
    p.add_argument('--guide-wait', help='Waiting times in fs used to train every tile on this grid.')
    p.add_argument('--dt', type=float, default=4.0)
    p.add_argument('--sample-stride', type=int, default=1)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--polarization', nargs='+', choices=['MA', 'AP', 'CP'],
                       help='Evaluate these channels with shared pump trajectories and pooled detector guides.')
    group.add_argument(
        '--pol-idx',
        type=int,
        choices=range(-1, 10),
        help='One historical fixed projection, or -1 for isotropic AP.',
    )
    p.add_argument('--top-vib', type=int, help='Legacy intramolecular mode count (default 50).')
    p.add_argument('--vib-gamma', type=float, help='Legacy vibrational damping (default zero).')
    p.add_argument('--sigma-b850', type=float, help='Legacy B850 disorder SD in cm⁻¹ (default 135).')
    p.add_argument('--sigma-b800', type=float, help='Legacy B800 disorder SD in cm⁻¹ (default 80).')
    p.add_argument('--disorder-seed', type=int, help='Historical alias for the legacy draw (-1 is clean).')
    p.add_argument('--degree', type=int, default=6)
    p.add_argument('--arm-rank', type=int, default=8)
    p.add_argument('--back-rank', type=int, default=8)
    p.add_argument('--dual-arm-rank', type=int)
    p.add_argument('--dual-back-rank', type=int)
    p.add_argument('--sector-ranks', nargs='+',
                   help='Per-sector (arm,back) overrides as ket,bra=arm,back (e.g. 2,1=10,14).')
    p.add_argument('--dual-sector-ranks', nargs='+',
                   help='Per-sector pilot (arm,back) overrides as ket,bra=arm,back.')
    p.add_argument('--bundle-rank', type=int, default=12)
    p.add_argument('--krylov-dim', type=int, default=6)
    p.add_argument('--k-exp', type=int, default=2)
    p.add_argument('--dual-iters', '--dual-bt', type=int, default=argparse.SUPPRESS,
                   help='Number of primal/adjoint training pairs. Defaults to 1 for 2DES and 0 for linear response.')
    p.add_argument('--q-samples', type=int, default=24)
    p.add_argument('--t2-pilot-samples', type=int, default=4)
    p.add_argument('--t3-pilot-samples', type=int, default=2)
    p.add_argument('--t1-batch-size', type=int, default=16)
    p.add_argument('--backbone-bt', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        '--observability', '--metric', choices=['none', 'trace_only', 'full', 'plain'], default='full'
    )
    p.add_argument('--basis', choices=['bargmann', 'wh', 'fock'], default='bargmann')
    p.add_argument('--orientation-seed', type=int,
                   help='Use one independently randomized six-frame stratum per global disorder draw.')
    p.add_argument('--antithetic', action='store_true',
                   help='Pair 12-draw blocks as (+dE, -dE) sharing the same 6 stratified orientation frames.')
    p.add_argument('--checkpoint', type=Path, help='Directory for resumable linear or third-order trajectories.')
    p.add_argument('--checkpoint-stride', type=int, default=32,
                   help='Commit every N linear propagation steps or observed third-order waits.')
    p.add_argument('--keep-prepared', action='store_true',
                   help='Retain prepared detector banks, pump frames, and training guides after 2DES completion.')
    p.add_argument('--out', type=Path, required=True,
                   help='Joint channels are written separately as <stem>-MA.npz, <stem>-AP.npz, and <stem>-CP.npz.')
    args = p.parse_args()
    jax.config.update('jax_enable_x64', True)

    if args.compact_modes is not None and (args.preset != 'cupellini' or args.basis != 'bargmann'):
        p.error('The compact Cupellini bath requires --preset cupellini --basis bargmann.')
    if args.preset != 'legacy_50' and any(
        v is not None
        for v in (args.top_vib, args.vib_gamma, args.sigma_b850, args.sigma_b800, args.disorder_seed)
    ):
        p.error('Select --preset legacy_50 for the historical bath or disorder overrides.')
    if sum(v is not None for v in (args.draw, args.draws, args.disorder_seed)) > 1:
        p.error('Specify at most one of --draw, --draws, or --disorder-seed.')
    if args.draws is not None and args.mode == 'bath':
        p.error('--draws applies to linear and 2DES propagation.')
    draw_ids_batch = None
    if args.draws is not None:
        try:
            draw_ids_batch = parse_draws(args.draws)
        except ValueError as exc:
            p.error(str(exc))
        draw = str(draw_ids_batch[0])
    else:
        draw = args.draw if args.disorder_seed is None else str(args.disorder_seed)
        draw = ('clean' if args.preset == 'legacy_50' else '0') if draw is None else draw
        if draw == '-1':
            draw = 'clean'
        if draw != 'clean' and not draw.isdecimal():
            p.error('--draw must be clean or a nonnegative integer.')
        if draw != 'clean':
            draw = str(int(draw))
    polarizations = args.polarization or ['AP' if args.pol_idx == -1 else 'MA']
    if len(set(polarizations)) != len(polarizations):
        p.error('Repeated polarization channel.')
    polarization = polarizations[0]
    if args.pol_idx is not None and args.pol_idx >= 0:
        polarization = f'p{args.pol_idx}'
    if args.preset == 'legacy_50' and args.polarization is None and args.pol_idx is None:
        polarization = 'p0'
    if args.mode == 'linear' and (args.pol_idx is not None or args.polarization is not None):
        p.error('Linear calibration uses the three-axis isotropic average.')

    if args.mode != '2des' and args.orientation_seed is not None:
        p.error('Orientation strata apply to 2DES.')
    if args.mode == 'bath' and args.checkpoint is not None:
        p.error('Checkpoints apply to linear and 2DES propagation.')
    if args.orientation_seed is not None and polarization.startswith('p'):
        p.error('Use an isotropic polarization for stratified orientation sampling.')
    if args.antithetic and (args.mode == 'bath' or (draw_ids_batch is None and draw == 'clean')):
        p.error('--antithetic applies to disordered linear or 2DES draws.')

    tile_args = (args.t1_save, args.t2_save, args.t3_save)
    if args.mode != '2des' and (any(tile_args) or args.guide_wait or args.sector_ranks or args.dual_sector_ranks):
        p.error('Optical delay tiles, --guide-wait, and sector rank overrides apply to 2DES.')

    def parse_sector_ranks(items):
        if not items:
            return None
        parsed = {}
        for item in items:
            try:
                sec_s, rank_s = item.split('=', 1)
                sec = tuple(int(v) for v in sec_s.split(','))
                pair = tuple(int(v) for v in rank_s.split(','))
            except ValueError:
                p.error(f'Expected ket,bra=arm,back, got {item!r}.')
            if len(sec) != 2 or len(pair) != 2 or min(pair) < 1:
                p.error(f'Expected ket,bra=arm,back with positive ranks, got {item!r}.')
            parsed[sec] = pair
        return parsed

    sector_ranks = parse_sector_ranks(args.sector_ranks)
    dual_sector_ranks = parse_sector_ranks(args.dual_sector_ranks)

    if args.mode == 'bath':
        if args.preset != 'cupellini' or args.t1 <= 0 or args.dt <= 0:
            p.error('Bath convergence uses the canonical tables and a positive time grid.')
        count = int(np.ceil(args.t1 / args.dt))
        times = np.linspace(0, args.t1, count + 1)
        exact, approx = models.cupellini_correlation(args.temp_k, args.bath_bins, times, compact_modes=args.compact_modes)
        error = abs(exact - approx) / exact[0].real
        meta = dict(
            preset=args.preset,
            temp_k=args.temp_k,
            bins=args.bath_bins if args.compact_modes is None else None,
            compact_modes=args.compact_modes,
            classes=['B850_alpha', 'B850_beta', 'B800'],
            correlation_units='cm^-2', dtype=str(exact.dtype),
            max_relative_C0=error.max(axis=0).tolist(),
            rms_relative_C0=np.sqrt(np.trapezoid(error**2, times, axis=0) / times[-1]).tolist(),
        )
        save_npz(args.out, times_fs=times, C_reference=exact, C_modes=approx, meta=json.dumps(meta))
        print(json.dumps(meta))
        return
    instance_kw = dict(
        bins=args.bath_bins,
        compact_modes=args.compact_modes,
        top_vib=50 if args.top_vib is None else args.top_vib,
        vib_gamma=args.vib_gamma or 0.0,
        legacy_sigmas=(
            135.0 if args.sigma_b850 is None else args.sigma_b850,
            80.0 if args.sigma_b800 is None else args.sigma_b800,
        ),
    )
    def draw_sampling(d_label):
        if d_label == 'clean':
            return dict(disorder_base_draw=None, disorder_sign=0, antithetic_block=None)
        d_int = int(d_label)
        if args.antithetic:
            return dict(disorder_base_draw=(d_int // 12) * 6 + (d_int % 6),
                        disorder_sign=1 if (d_int % 12) < 6 else -1,
                        antithetic_block=d_int // 12)
        return dict(disorder_base_draw=d_int, disorder_sign=1, antithetic_block=None)

    if draw_ids_batch is None:
        if args.antithetic:
            spec = draw_sampling(draw)
            h_clean, mu, baths, frame, physical = models.instance(args.preset, args.temp_k, 'clean', **instance_kw)
            shift = spec['disorder_sign'] * np.asarray(
                models.instance(args.preset, args.temp_k, str(spec['disorder_base_draw']), **instance_kw)[4]['shift_cm'])
            order = np.asarray(physical['site_order'], dtype=int)
            h = h_clean + np.diag(shift.astype(h_clean.dtype)[order])
            physical = dict(physical, shift_cm=shift.tolist())
        else:
            h, mu, baths, frame, physical = models.instance(args.preset, args.temp_k, draw, **instance_kw)
        site_energy_shifts = raw_shifts = None
    else:
        h, mu, baths, frame, physical = models.instance(args.preset, args.temp_k, 'clean', **instance_kw)
        order = np.asarray(physical['site_order'], dtype=int)
        raw_shifts = []
        for d in draw_ids_batch:
            spec = draw_sampling(d)
            s = np.asarray(
                models.instance(args.preset, args.temp_k, str(spec['disorder_base_draw']), **instance_kw)[4]['shift_cm'])
            raw_shifts.append((spec['disorder_sign'] * s).tolist())
        site_energy_shifts = np.stack([np.asarray(s, dtype=h.dtype)[order] for s in raw_shifts])
    settings = dict(
        degree=args.degree,
        arm_rank=args.arm_rank,
        back_rank=args.back_rank,
        backbone_bt=args.backbone_bt,
        bundle_rank=args.bundle_rank,
        observability='trace_only' if args.observability == 'plain' else args.observability,
        basis=args.basis,
        k_exp=args.k_exp,
        krylov_dim=args.krylov_dim,
        q_samples=args.q_samples,
        dual_iters=getattr(args, 'dual_iters', int(args.mode == '2des')),
        frame_freq=frame,
        return_info=True,
    )
    if args.dual_arm_rank is not None:
        settings['dual_arm_rank'] = args.dual_arm_rank
    if args.dual_back_rank is not None:
        settings['dual_back_rank'] = args.dual_back_rank
    if sector_ranks is not None:
        settings['sector_ranks'] = sector_ranks
    if dual_sector_ranks is not None:
        settings['dual_sector_ranks'] = dual_sector_ranks
    if args.dt <= 0 or min(args.t1, args.t3) < 0 or args.sample_stride < 1:
        p.error('Use positive dt and stride and nonnegative coherence windows.')
    n1, n3 = np.rint(np.array([args.t1, args.t3]) / args.dt).astype(int)
    if not np.allclose(np.array([n1, n3]) * args.dt, [args.t1, args.t3], atol=1e-8, rtol=0):
        p.error('Coherence windows must lie on the propagation grid.')
    counts = {id(b): (len(models.pair_complex_poles(b.exponents, b.residues)) if isinstance(b, models.RationalBath)
                      else len(b['freq'])) for b in {id(b): b for b in baths}.values()}

    def json_settings(cfg):
        out = cfg.copy()
        for k in ('sector_ranks', 'dual_sector_ranks'):
            if k in out:
                out[k] = {f'{s[0]},{s[1]}': list(v) for s, v in out[k].items()}
        return out

    meta = dict(
        **provenance(__file__, models.__file__),
        preset=args.preset,
        mode=args.mode,
        temp_k=args.temp_k,
        draw=draw,
        antithetic=bool(args.antithetic),
        **(draw_sampling(draw) if draw_ids_batch is None else {}),
        polarization='isotropic_linear' if args.mode == 'linear' else polarization,
        dt=args.dt,
        sample_stride=args.sample_stride,
        basis=args.basis,
        jax_enable_x64=bool(jax.config.x64_enabled), real_dtype=str(h.dtype),
        observability=settings['observability'],
        bath_diag=physical,
        solver_settings=json_settings(settings),
        modes_per_site=[counts[id(b)] for b in baths],
    )
    def out_for(d, pol=None):
        text = str(args.out)
        base = (args.out if draw_ids_batch is None else
                Path(text.format(draw=d)) if '{draw}' in text else
                args.out.with_name(f'{args.out.stem}-draw{d}{args.out.suffix}'))
        return base if pol is None else base.with_name(f'{base.stem}-{pol}{base.suffix}')

    def draw_guide(i):
        if draw_ids_batch is None or args.orientation_seed is None or not isinstance(info, dict) or 'frames' not in info:
            return info
        return dict(info, frames=[info['frames'][i]])

    runtime = dict(checkpoint=args.checkpoint, checkpoint_stride=args.checkpoint_stride)
    if args.mode == '2des' and args.keep_prepared:
        runtime['keep_prepared'] = True
    ensemble_kw = {} if site_energy_shifts is None else dict(site_energy_shifts=site_energy_shifts)
    if args.mode == 'linear':
        with measure() as cost:
            times, corr, frame, info = spectroscopy.isotropic_linear(
                h, baths, mu, n1, args.dt, **settings, **ensemble_kw, **runtime)
        if draw_ids_batch is not None:
            for i, d in enumerate(draw_ids_batch):
                path = out_for(d)
                record = dict(meta, draw=str(d), **draw_sampling(d),
                              bath_diag=dict(physical, shift_cm=raw_shifts[i]),
                              **cost, guide=draw_guide(i))
                save_npz(path, times=times, corr=corr[i], w_ref=frame, meta=json.dumps(record))
                print(json.dumps(dict(output=str(path), preset=args.preset, draw=str(d),
                                      ensemble_wall_s=cost['wall_s'])), flush=True)
            return
        data = dict(times=times, corr=corr, w_ref=frame)
    else:
        if n1 % args.sample_stride or n3 % args.sample_stride:
            p.error('Requested coherence windows must lie on the saved grid.')
        ids = delay_steps(args.t2_list, args.dt)
        global_grid = (np.arange(0, n1 + 1, args.sample_stride), ids, np.arange(0, n3 + 1, args.sample_stride))
        for axis, (request, grid) in enumerate(zip(tile_args, global_grid), 1):
            if request:
                positions = delay_steps(request, args.dt)
                if not np.isin(positions, grid).all():
                    p.error(f't{axis} tile must be a subset of its declared global grid.')
                settings[f't{axis}_save'] = positions.tolist()
        if 't2_save' not in settings:
            settings['t2_save'] = ids.tolist()
        guide_wait = delay_steps(args.guide_wait, args.dt) if args.guide_wait else ids
        if guide_wait[-1] > ids[-1]:
            p.error('The waiting guide extends past the global waiting horizon.')
        if any(tile_args) or args.guide_wait:
            settings['t2_guide'] = guide_wait.tolist()
        meta['material_grid_fs'] = [(g * args.dt).tolist() for g in global_grid]
        meta['guide_wait_fs'] = (guide_wait * args.dt).tolist()
        settings.update(
            t2_pilot_samples=args.t2_pilot_samples,
            t3_pilot_samples=args.t3_pilot_samples,
            t1_batch_size=args.t1_batch_size,
            sample_stride=args.sample_stride,
            backbone_bt=args.backbone_bt,
        )
        meta['solver_settings'] = json_settings(settings)
        meta['solver_settings']['orientation_seed'] = args.orientation_seed
        with measure() as cost:
            if polarization.startswith('p'):
                direction = spectroscopy.DODECAHEDRON_POLARIZATIONS[int(polarization[1:])]
                out = spectroscopy.solve_2des(
                    h, baths, mu @ direction, n1, ids[-1], n3, args.dt, **settings, **ensemble_kw, **runtime)
            else:
                names = {'MA': 'magic_angle', 'CP': 'cross', 'AP': 'parallel'}
                selections = tuple(names[pol] for pol in polarizations)
                draw_ids_arg = None
                if args.orientation_seed is not None:
                    raw_ids = draw_ids_batch if draw_ids_batch is not None else [0 if draw == 'clean' else int(draw)]
                    draw_ids_arg = [(d // 12) * 6 + (d % 6) for d in raw_ids] if args.antithetic else raw_ids
                out = spectroscopy.isotropic_2des(
                    h, baths, mu, n1, ids[-1], n3, args.dt,
                    polarization=selections if len(selections) > 1 else selections[0],
                    orientation_seed=args.orientation_seed,
                    draw_ids=draw_ids_arg,
                    **settings, **ensemble_kw, **runtime,
                )
            t1, t2, t3, paths, frame, info = out
        if draw_ids_batch is not None:
            for i, d in enumerate(draw_ids_batch):
                base_rec = dict(meta, draw=str(d), **draw_sampling(d),
                                bath_diag=dict(physical, shift_cm=raw_shifts[i]),
                                **cost, guide=draw_guide(i))
                if len(polarizations) > 1:
                    for pol, name in zip(polarizations, selections, strict=True):
                        path = out_for(d, pol)
                        record = dict(base_rec, polarization=pol, pooled_polarizations=polarizations)
                        save_npz(path, t1=t1, t2=t2, t3=t3, w_ref=frame,
                                 **{k: v[i] for k, v in paths[name].items()}, meta=json.dumps(record))
                        print(json.dumps(dict(output=str(path), draw=str(d), polarization=pol,
                                              ensemble_wall_s=cost['wall_s'])), flush=True)
                else:
                    path = out_for(d)
                    draw_paths = {k: v[i] for k, v in paths.items()}
                    data = dict(t1=t1, t2=t2, t3=t3, w_ref=frame, **draw_paths)
                    if args.preset == 'legacy_50' and not any(tile_args):
                        w1, w3, absorptive, _, _ = spectroscopy.spectrum_2des(t1, t3, draw_paths, w_ref=frame)
                        data.update(w1=w1, w3=w3, s_abs=absorptive)
                        base_rec.update(pol_idx=int(polarization[1:]) if polarization.startswith('p') else None,
                                        disorder_seed=d)
                    save_npz(path, **data, meta=json.dumps(base_rec))
                    print(json.dumps(dict(output=str(path), preset=args.preset, draw=str(d),
                                          ensemble_wall_s=cost['wall_s'])), flush=True)
            return
        if len(polarizations) > 1:
            for pol, name in zip(polarizations, selections, strict=True):
                path = out_for(draw, pol)
                record = dict(meta, **cost, guide=info, polarization=pol, pooled_polarizations=polarizations)
                save_npz(path, t1=t1, t2=t2, t3=t3, w_ref=frame, **paths[name], meta=json.dumps(record))
                print(json.dumps(dict(output=str(path), draw=draw, polarization=pol, joint_wall_s=cost['wall_s'])), flush=True)
            return
        data = dict(t1=t1, t2=t2, t3=t3, w_ref=frame, **paths)
        if args.preset == 'legacy_50' and not any(tile_args):
            w1, w3, absorptive, _, _ = spectroscopy.spectrum_2des(t1, t3, paths, w_ref=frame)
            data.update(w1=w1, w3=w3, s_abs=absorptive)
            meta.update(
                pol_idx=int(polarization[1:]) if polarization.startswith('p') else None,
                disorder_seed=-1 if draw == 'clean' else int(draw),
            )
    meta.update(**cost, guide=info)
    save_npz(args.out, **data, meta=json.dumps(meta))
    print(json.dumps(dict(output=str(args.out), preset=args.preset, draw=draw, **cost)), flush=True)


if __name__ == '__main__':
    main()

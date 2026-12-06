"""Score matched LH2 draws against the Keil v1 native maps."""

import argparse
import json
import re
from collections import defaultdict
from contextlib import nullcontext
from glob import iglob
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import curve_fit

from benchmarks.lh2_2des import instrument, models
from benchmarks.runtime import save_npz


def fixed_window(w1, w3, maps, temp):
    """Signed mean over the area spanned by the native nodes in the closed rectangle."""
    b1, b3 = ((12369, 12569), (11495, 11695)) if temp == 293 else ((12359, 12559), (11348, 11548))
    i = (w1 >= b1[0]) & (w1 <= b1[1])
    j = (w3 >= b3[0]) & (w3 <= b3[1])
    if i.sum() < 2 or j.sum() < 2:
        raise ValueError('The native frequency grid must cover the cross-peak window.')
    return np.trapezoid(np.trapezoid(maps[i, ...][..., j], w3[j], axis=-1), w1[i], axis=0) / (
        np.ptp(w1[i]) * np.ptp(w3[j])
    )


def feature_values(w1, w3, maps, pairs):
    return RegularGridInterpolator((w1, w3), maps.transpose(0, 2, 1))(pairs).T


def delete_group_sem(estimate, leave_one_out, counts):
    """Paired cluster jackknife. For a mean each influence is the group residual divided by N."""
    reps = np.asarray(leave_one_out)
    mass = np.asarray(counts) / sum(counts)
    influence = (reps - estimate) * (1 - mass).reshape((-1,) + (1,) * (reps.ndim - 1))
    return len(mass) / np.sqrt(len(mass) - 1) * np.std(influence, axis=0)


def kinetics(times, values, *, t_min=100.0, t_max=6000.0):
    mask = (times >= t_min) & (times <= t_max)
    t, y = times[mask] / 1000, values[mask]

    def recovery(t, offset, amplitude, tau):
        return offset + amplitude * np.exp(-t / tau)

    fit, _ = curve_fit(
        recovery,
        t,
        y,
        p0=(y[-1], y[0] - y[-1], 1.0),
        bounds=([-np.inf, -np.inf, 1e-5], [np.inf, np.inf, np.inf]),
        maxfev=10000,
    )
    return float(fit[2])


def _folder_pulse_energy_nj(folder):
    match = re.search(r'_(\d+(?:p\d+)?)nJ_', folder or '')
    return float(match[1].replace('p', '.')) if match else None


def _corr_safe(a, b):
    x, y = a.ravel(), b.ravel()
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def index_tiles(tiles, grid):
    """Prove complete disjoint coverage of a Cartesian material grid."""
    shape = tuple(map(len, grid))
    if len(tiles) == 1:
        path, axes = tiles[0]
        if any(not np.array_equal(local, global_axis) for local, global_axis in zip(axes, grid, strict=True)):
            raise ValueError(f'Incomplete optical grid in {path}.')
        return [(path, tuple(slice(None) for _ in grid), shape)]
    covered = np.zeros((shape[0], shape[1], (shape[2] + 7) // 8), np.uint8)
    volume = 0
    indexed = []
    for path, axes in tiles:
        indices = []
        for local, global_axis in zip(axes, grid, strict=True):
            ix = np.searchsorted(global_axis, local)
            if (
                not len(ix)
                or ix[-1] >= len(global_axis)
                or np.any(np.diff(ix) <= 0)
                or not np.array_equal(global_axis[ix], local)
            ):
                raise ValueError(f'Optical tile {path} falls outside the declared grid.')
            indices.append(ix)
        mask = np.zeros(shape[2], bool)
        mask[indices[2]] = True
        packed = np.packbits(mask)
        bytes_live = np.flatnonzero(packed)
        region = np.ix_(indices[0], indices[1], bytes_live)
        bits = covered[region]
        if np.any(bits & packed[bytes_live]):
            raise ValueError(f'Overlapping optical tiles at {path}.')
        covered[region] = bits | packed[bytes_live]
        extent = tuple(map(len, axes))
        volume += int(np.prod(extent))
        indexed.append((path, np.ix_(*indices), extent))
    if volume != np.prod(shape):
        raise ValueError(f'Optical tiles cover {volume} of {np.prod(shape)} material samples.')
    return indexed


def ordered_responses(tiles, shape, pathways=(('R1', 'R2', 'R3'), ('R4', 'R5', 'R6'))):
    """Read the requested global prefix after full source coverage has been validated."""
    pieces = []
    for path, indices, extent in tiles:
        if isinstance(indices[0], slice):
            sizes = shape
            target = indices
        else:
            positions = [i.ravel() for i in indices]
            sizes = [int(np.searchsorted(i, end)) for i, end in zip(positions, shape, strict=True)]
            if 0 in sizes:
                continue
            target = np.ix_(*(i[:n] for i, n in zip(positions, sizes, strict=True)))
        pieces.append((path, target, extent, tuple(slice(0, n) for n in sizes)))
    for paths in pathways:
        with TemporaryFile() if len(pieces) > 1 else nullcontext() as scratch:
            if len(pieces) > 1:
                joined = np.memmap(scratch, dtype=np.complex128, mode='w+', shape=shape)
            for path, indices, extent, local in pieces:
                with np.load(path) as src:
                    for j, name in enumerate(paths):
                        full = src[name]
                        if full.shape != extent:
                            raise ValueError(f'Pathway shape does not match the declared axes in {path}.')
                        if j == 0:
                            response = full if full[local].shape == extent else full[local].copy()
                        else:
                            response += full[local]
                        del full
                if len(pieces) > 1:
                    joined[indices] = response
                else:
                    joined = response
            yield joined


def compare(*, responses, linear, raw, out, delays, tails, origins, resolution, linear_fwhm, band,
            origin_from=None, separate_esa=False, coherence_window=None, material_wait_end=None,
            score_wait_end=None):
    sets = defaultdict(dict)
    grid = linear_times = None
    zero = {}
    model = {}
    sampling = {}
    settings = {}
    inputs = {}
    for expected, paths in (('linear', linear), ('2des', responses)):
        for path in paths:
            with np.load(path) as reading:
                meta = json.loads(str(reading['meta']))
                if meta['mode'] != expected or meta['preset'] != 'cupellini':
                    raise ValueError(f'Expected a canonical {expected} result in {path}.')
                temp = meta['temp_k']
                draw, pol = meta['draw'], meta['polarization']
                if pol not in ('isotropic_linear', 'MA', 'AP', 'CP'):
                    raise ValueError(f'Keil scoring requires an isotropic polarization, received {pol}.')
                description = (temp, meta['bath_diag'], float(reading['w_ref']))
                if draw in model and model[draw] != description:
                    raise ValueError(f'Physical parameters or frame differ within draw {draw}.')
                model[draw] = description
                is_antithetic = bool(meta.get('antithetic', False))
                if draw == 'clean':
                    expected_policy = (False, None, 0, None)
                    if is_antithetic:
                        raise ValueError('Clean draw cannot use antithetic disorder sampling.')
                else:
                    d_int = int(draw)
                    if is_antithetic:
                        expected_policy = (True, (d_int // 12) * 6 + (d_int % 6),
                                           1 if (d_int % 12) < 6 else -1, d_int // 12)
                    else:
                        expected_policy = (False, d_int, 1, None)
                for field, canon in zip(('disorder_base_draw', 'disorder_sign', 'antithetic_block'),
                                        expected_policy[1:], strict=True):
                    if field in meta and meta[field] != canon:
                        raise ValueError(f'Invalid {field}={meta[field]!r} for draw {draw} (expected {canon!r}).')
                if draw in sampling and sampling[draw] != expected_policy:
                    raise ValueError(f'Disorder sampling metadata differ within draw {draw}.')
                sampling[draw] = expected_policy
                # A waiting-time shard has its own target subset. Keep other sampling choices fixed.
                inputs[str(path)] = dict(draw=draw, polarization=pol, revision=meta.get('revision'))
                key = (
                    {
                        k: v
                        for k, v in meta['solver_settings'].items()
                        if k not in ('t1_save', 't2_save', 't3_save', 't2_guide', 't1_batch_size')
                    },
                    meta.get('guide_wait_fs'),
                    meta['dt'],
                    meta['sample_stride'],
                    sorted(meta.get('pooled_polarizations', [])),
                    bool(meta.get('antithetic', False)),
                )
                if expected in settings and key != settings[expected]:
                    raise ValueError(f'Numerical settings differ across {expected} inputs.')
                settings[expected] = key
                if expected == '2des':
                    tile = tuple(reading[k] for k in ('t1', 't2', 't3'))
                    if coherence_window is not None or material_wait_end is not None:
                        inputs[str(path)].update(source_tile_fs=[ax.tolist() for ax in tile],
                            source_solver_settings=meta['solver_settings'], source_guide=meta.get('guide'))
                    declared = tuple(np.asarray(ax) for ax in meta.get('material_grid_fs', tile))
                    if grid is not None:
                        if material_wait_end is not None:
                            same_coh = (np.array_equal(grid[0], declared[0])
                                        and np.array_equal(grid[2], declared[2]))
                            g_pre = grid[1][grid[1] <= material_wait_end]
                            d_pre = declared[1][declared[1] <= material_wait_end]
                            if not (same_coh and np.array_equal(g_pre, d_pre)
                                    and material_wait_end in declared[1]):
                                raise ValueError(f'Global material grids differ in {path}.')
                            if len(declared[1]) < len(grid[1]):
                                grid = (grid[0], declared[1], grid[2])
                        elif any(not np.array_equal(a, b) for a, b in zip(grid, declared, strict=True)):
                            raise ValueError(f'Global material grids differ in {path}.')
                    else:
                        grid = declared
                    sets[pol].setdefault(draw, []).append((path, tile))
                else:
                    if draw in zero:
                        raise ValueError(f'Duplicate linear result for draw {draw}.')
                    sets[pol][draw] = path
                    t = reading['times']
                    if linear_times is not None and not np.array_equal(t, linear_times):
                        raise ValueError('Linear time grids differ across draws.')
                    linear_times = t
                    zero[draw] = reading['corr']
    if 'MA' not in sets or any(set(paths) != set(sets['MA']) for paths in sets.values()):
        raise ValueError('Use the same complete set of draws for 1D, MA and each supplied polarization.')
    if ('AP' in sets) != ('CP' in sets):
        raise ValueError('Supply both AP and CP for anisotropy.')
    draws = sorted(sets['MA'])
    if 'clean' in draws and len(draws) > 1:
        raise ValueError('The zero-disorder control requires a separate ensemble.')
    if 'linear' in settings and settings['linear'][5] != settings['2des'][5]:
        raise ValueError('Antithetic sampling policy must match across linear and 2DES inputs.')
    antithetic = bool(settings['2des'][5])
    orientation_seed = settings['2des'][0].get('orientation_seed')
    groups = defaultdict(list)
    for draw in draws:
        if draw == 'clean':
            group = 'clean'
        else:
            d_int = int(draw)
            _, base_draw, _, block = sampling[draw]
            if orientation_seed is not None:
                group = (d_int // 12 if block is None else int(block)) if antithetic else d_int // 6
            elif antithetic:
                group = ((d_int // 12) * 6 + (d_int % 6)) if base_draw is None else int(base_draw)
            else:
                group = draw
        groups[group].append(draw)
    counts = np.array([len(members) for members in groups.values()])
    N, G = len(draws), len(counts)
    temperature, physical, frame = next(iter(model.values()))
    bath_spec = {k: v for k, v in physical.items() if k != 'shift_cm'}
    for temp, params, w_ref in model.values():
        if (temp, w_ref, {k:v for k,v in params.items() if k != 'shift_cm'}) != (temperature, frame, bath_spec):
            raise ValueError('Use one temperature, bath representation and rotating frame per ensemble.')
    source, native, absorption = instrument.measured_linear(temperature)
    if zero:
        linear_mean = np.mean(list(zero.values()), axis=0)
        calibration = instrument.linear_origin(
            linear_times, linear_mean, frame, temperature, fwhm_cm=linear_fwhm, band=band,
            require_b800='calibrated' in origins)
    else:
        if 'calibrated' in origins or 'calibrated_b850' in origins:
            raise ValueError('Calibrated spectra require independent matched linear trajectories.')
        blue = (native >= 12050.) & (native <= 12850.)
        calibration = dict(measured_B800_cm=float(native[blue][np.argmax(absorption[blue])]),
                           measurement_source=source, delta_cm=None)
    offsets = {'absolute': 0.0}
    if 'calibrated' in origins:
        offsets['calibrated'] = calibration['delta_cm']
    if 'calibrated_b850' in origins:
        if calibration.get('predicted_B850_cm') is None or calibration.get('measured_B850_cm') is None:
            raise ValueError('The independent linear B850 calibration is unresolved.')
        offsets['calibrated_b850'] = float(calibration['measured_B850_cm'] - calibration['predicted_B850_cm'])
    if 'fixed' in origins:
        if origin_from is None:
            raise ValueError('A fixed origin requires the score file with the reference linear calibration.')
        with np.load(origin_from) as src:
            other = json.loads(str(src['meta']))
            reference_frame = float(src['rotating_frame_cm'])
        shifts = {draw: model[draw][1].get('shift_cm') for draw in draws}
        if other['temperature_K'] != temperature or reference_frame != frame or other['disorder_shifts_cm'] != shifts:
            raise ValueError('The reference linear origin must use the same temperature, rotating frame and disorder draws.')
        offsets['fixed'] = other['calibration']['delta_cm']
        if offsets['fixed'] is None:
            raise ValueError('The independent reference linear B800 calibration is unresolved.')
    pols = sorted(set(sets) - {'isotropic_linear'})
    exp = {pol: models.load_lh2_exp_2des(temperature, pol, zip_path=raw) for pol in pols}
    for pol in pols:
        for draw, tiles in sets[pol].items():
            if material_wait_end is not None and len(tiles) == 1:
                path, axes = tiles[0]
                if (np.array_equal(axes[0], grid[0]) and np.array_equal(axes[2], grid[2])
                        and len(axes[1]) >= len(grid[1])
                        and np.array_equal(axes[1][:len(grid[1])], grid[1])):
                    sets[pol][draw] = [(path, tuple(slice(None) for _ in grid), tuple(map(len, axes)))]
                    continue
            sets[pol][draw] = index_tiles(tiles, grid)
    analysis_grid = []
    for axis, end in zip(grid, (coherence_window, material_wait_end, coherence_window), strict=True):
        if end is not None and end not in axis:
            raise ValueError(f'Analysis endpoint {end:g} fs is absent from the completed material grid.')
        analysis_grid.append(axis if end is None else axis[axis <= end])
    t1, t2, t3 = analysis_grid
    shape = tuple(map(len, analysis_grid))
    if min(len(t1), len(t3)) < 2:
        raise ValueError('Scoring requires at least two pump and detection samples.')
    selected = {}
    max_score_t2 = min(t2[-1], 6000.0) if score_wait_end is None else min(t2[-1], float(score_wait_end), 6000.0)
    for pol, rec in exp.items():
        available = rec['t2'][(rec['t2'] >= 0) & (rec['t2'] <= max_score_t2)]
        selected[pol] = available if delays is None else np.intersect1d(delays, available)
        if not len(selected[pol]):
            raise ValueError(f'No exact common {pol} delays.')
    if 20 not in selected['MA']:
        raise ValueError('Include the native 20 fs MA normalization map.')
    if delays is not None and not np.all(np.isin(delays, np.unique(np.concatenate(list(selected.values()))))):
        raise ValueError(
            'An explicitly requested delay has no measured counterpart inside the material trajectory.'
        )
    # Subtract per-pixel pre-overlap (-1000 fs) experimental background from positive-delay maps
    # while keeping raw pre-overlap maps intact for noise RMS and denominator thresholds.
    exp_bg = {}
    exp_sub = {}
    for pol, rec in exp.items():
        neg_mask = rec['t2'] <= -100
        if np.any(neg_mask):
            bg = np.mean(rec['s_real'][:, neg_mask, :], axis=1, keepdims=True)
            exp_bg[pol] = bg
            exp_sub[pol] = rec['s_real'] - bg
        else:
            exp_sub[pol] = rec['s_real']
    report = dict(
        temperature_K=temperature,
        calibration=calibration,
        optical_origin_cm={name: offsets[name] for name in origins},
        fixed_origin_source=None if origin_from is None else str(origin_from),
        bath=bath_spec,
        draws=draws, matched_linear=bool(zero),
        disorder_shifts_cm={draw: model[draw][1].get('shift_cm') for draw in draws},
        orientation_seed=orientation_seed,
        antithetic=antithetic,
        independent_draw_groups=list(groups.values()),
        resolution_FWHM_cm=resolution,
        ordered_pulse_model=True,
        separate_signed_ESA=separate_esa,
        material_last_wait_fs=float(t2[-1]),
        score_wait_end_fs=float(max_score_t2),
        exp_background_subtracted={pol: pol in exp_bg for pol in pols},
        coherence_windows_fs=[float(t1[-1]), float(t3[-1])],
        saved_coherence_spacing_fs=[float(t1[1]), float(t3[1])],
        propagation_dt_fs=settings['2des'][2],
        response_settings=settings['2des'][0],
        source_material_grid_fs=[axis.tolist() for axis in grid],
        source_guide_wait_fs=settings['2des'][1],
        analysis_grid_fs=[axis.tolist() for axis in analysis_grid],
        metrics={},
        input_records=inputs,
        overlap_dimer={},
    )
    arrays = {'rotating_frame_cm': frame}
    if zero:
        arrays.update(linear_time_fs=linear_times, linear_mean_correlation=linear_mean)
    b800 = calibration['measured_B800_cm']
    pixel = np.gradient(native)
    qy = (native >= 11000.) & (native <= 13000.)
    b850 = 11595 if temperature == 293 else 11448
    red, blue, se, esa = (11460, 11750, 11370, 11900) if temperature == 293 else (11340, 11590, 11350, 11750)
    pairs = [(red, se), (red, esa), (blue, se), (blue, esa)]
    exp_scale = float(exp_sub['MA'][:, np.flatnonzero(exp['MA']['t2'] == 20)[0], :].max())
    e_ma = _folder_pulse_energy_nj(exp['MA'].get('folder'))
    ch_scale = {}
    for pol in pols:
        e_pol = _folder_pulse_energy_nj(exp[pol].get('folder'))
        ch_scale[pol] = (e_ma / e_pol) ** 2 if (e_ma and e_pol and pol != 'MA') else 1.0
    # Cache group-summed time-domain responses once per (pol, group) across all (origin, tail) pairs.
    # Linearity of material_spectrum reduces N_draws transforms to G group transforms (576 -> 48 for 48 draws).
    group_list = list(groups.values())
    cached_group_responses = {}
    cached_group_esa = {}

    def _group_summed_responses(pol, g_idx, *, esa_only=False):
        store = cached_group_esa if esa_only else cached_group_responses
        cache_key = (pol, g_idx)
        if cache_key not in store:
            pw = (('R3',), ('R6',)) if esa_only else (('R1', 'R2', 'R3'), ('R4', 'R5', 'R6'))
            acc = None
            for draw in group_list[g_idx]:
                pair = tuple(ordered_responses(sets[pol][draw], shape, pw))
                if any(not np.all(np.isfinite(arr)) for arr in pair):
                    raise FloatingPointError(f'Nonfinite material response for {draw}, {pol}.')
                if acc is None:
                    acc = [arr.astype(np.complex128, copy=True) for arr in pair]
                else:
                    for a, b in zip(acc, pair, strict=True):
                        a += b
            store[cache_key] = tuple(acc)
        return iter(store[cache_key])

    for origin in origins:
        delta = offsets[origin]
        if zero:
            supported = qy & (abs(native-frame-delta) + pixel/2 < np.pi/(models.CM_TO_RAD_FS*linear_times[1]))
            w = native[supported]
            line = instrument.linear_spectrum(linear_times, linear_mean, frame+delta, w, pixel[supported], linear_fwhm)
            key = 'linear_' + origin
            arrays[key+'_native_cm'], arrays[key+'_measurement'] = w, absorption[supported]
            arrays[key+'_unnormalized_prediction'] = line
            if 'predicted_B850_height' in calibration:
                b850_height = calibration['predicted_B850_height']
                if delta != 0.0 and 'b850_search_band_cm' in calibration and 'b850_pixel_cm' in calibration:
                    lo_b, hi_b = calibration['b850_search_band_cm']
                    freq_b = np.arange(np.ceil(lo_b + delta), hi_b + delta + 0.5, 1.0)
                    line_b = instrument.linear_spectrum(
                        linear_times, linear_mean, frame + delta, freq_b,
                        calibration['b850_pixel_cm'], linear_fwhm)
                    pk = int(np.argmax(line_b))
                    if 0 < pk < len(freq_b) - 1 and line_b[pk] > 0:
                        curv = line_b[pk - 1] - 2 * line_b[pk] + line_b[pk + 1]
                        off = 0.5 * (line_b[pk - 1] - line_b[pk + 1]) / curv
                        b850_height = float(line_b[pk] - 0.5 * curv * off ** 2)
                prediction = line / b850_height
                arrays[key+'_prediction_over_B850'] = prediction
                report.setdefault('linear_scores', {})[origin] = dict(
                    rmse=float(np.sqrt(np.mean((prediction-absorption[supported])**2))),
                    b850_normalization_height=float(b850_height),
                    Qy_interval_cm=[11000., 13000.], native_points=len(w))
        for tail in tails:
            label = f'{origin}_{tail}'
            results, sem = {}, {}
            observations = {}
            esa_maps = {}
            group_sums = defaultdict(list)
            normalizations = []
            for pol in pols:
                rec = exp[pol]
                # Include the instrument convolution support inside the material Nyquist range.
                axes = []
                for name, t, fwhm in zip(('w1', 'w3'), (t1, t3), resolution):
                    margin = 5 * fwhm / 2.354820045 + (fwhm / 2 if fwhm else 0.0)
                    ax = rec[name]
                    ax = ax[abs(ax - frame - delta) < np.pi / (models.CM_TO_RAD_FS * t[1]) - margin]
                    if len(ax) < 2:
                        raise ValueError('Material optical grid has no common instrumental bandwidth.')
                    axes.append(ax)
                w1, w3 = axes
                target = selected[pol]
                prefix = f'{label}_{pol}'
                arrays[prefix + '_pump_cm'], arrays[prefix + '_probe_cm'], arrays[prefix + '_waiting_fs'] = (
                    w1,
                    w3,
                    target,
                )
                idx = np.ix_(np.isin(rec['w1'], w1), np.isin(rec['t2'], target), np.isin(rec['w3'], w3))
                measured = exp_sub[pol][idx]
                total, weighted_mean, m2, mass = 0., 0., 0., 0
                esa_total = 0.
                for g_idx, group in enumerate(group_list):
                    n = len(group)
                    sums = instrument.material_spectrum(
                        t1, t2, t3, _group_summed_responses(pol, g_idx, esa_only=False),
                        frame + delta, w1, target, w3, tail=tail, resolution=resolution,
                    )
                    if not np.all(np.isfinite(sums)):
                        raise FloatingPointError(f'Nonfinite calculated map for group {g_idx}, {pol}.')
                    if separate_esa:
                        esa_total += instrument.material_spectrum(
                            t1, t2, t3, _group_summed_responses(pol, g_idx, esa_only=True),
                            frame + delta, w1, target, w3, tail=tail, resolution=resolution,
                        )
                    total += sums
                    if G > 1:
                        if pol == 'MA':
                            normalizations.append(sums[:, np.searchsorted(target, 20), :].copy())
                            group_sums[pol].append(fixed_window(w1, w3, sums, temperature))
                        else:
                            group_sums[pol].append(feature_values(w1, w3, sums, pairs))
                        # Stable sum of squared independent-group residuals. Only
                        # one block of dense maps is live, including for uneven blocks.
                        combined = mass + n**2
                        diff = sums/n - weighted_mean
                        m2 += (n**2 * mass / combined) * diff**2
                        weighted_mean += (n**2 / combined) * diff
                        mass = combined
                results[pol] = total / N
                if separate_esa:
                    esa_maps[pol] = esa_total/N
                if G > 1:
                    residual = m2 + mass * (weighted_mean - results[pol])**2
                    sem[pol] = (np.sqrt(G/(G-1)) / N) * np.sqrt(residual)
                observations[pol] = measured
            scale = results['MA'][:, np.flatnonzero(selected['MA'] == 20)[0], :].max()
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError('Expected a positive calculated MA maximum at 20 fs.')
            fit_t = exp['MA']['t2'][(exp['MA']['t2'] >= 100) & (exp['MA']['t2'] <= 6000)]
            complete_kinetics = len(fit_t) >= 3 and fit_t[0] == 100 and fit_t[-1] == 6000 and np.all(np.isin(fit_t, selected['MA']))
            fit_t2k = exp['MA']['t2'][(exp['MA']['t2'] >= 100) & (exp['MA']['t2'] <= 2000)]
            complete_kinetics_2k = len(fit_t2k) >= 3 and fit_t2k[0] == 100 and fit_t2k[-1] == 2000 and np.all(np.isin(fit_t2k, selected['MA']))
            score = dict(MA20_experiment=exp_scale, MA20_theory=float(scale),
                         exp_channel_energy_scale=dict(ch_scale), maps={},
                         complete_100_to_6000_fs_MA_series=bool(complete_kinetics),
                         complete_100_to_2000_fs_MA_series=bool(complete_kinetics_2k))
            readings = {}
            if G > 1:
                # Omit the same independent group in every channel. Keep the
                # original per-draw weighting when a group is incomplete.
                normalizations = np.asarray(normalizations)
                others = N - counts
                loo_scale = ((normalizations.sum(axis=0) - normalizations) / others[:, None, None]).max(axis=(1, 2))
                leave_one_out = {
                    pol: (np.sum(v, axis=0) - v) / others.reshape((-1,) + (1,)*np.ndim(v[0]))
                    for pol, v in group_sums.items()
                }
                normalized_area = leave_one_out['MA'] / loo_scale[:, None]
                area = np.sum(group_sums['MA'],axis=0) / (N*scale)
                arrays[label + '_MA_crosspeak_jackknife_sem'] = delete_group_sem(area, normalized_area, counts)
            cp_b1, cp_b3 = ((12369, 12569), (11495, 11695)) if temperature == 293 else ((12359, 12559), (11348, 11548))
            for pol in pols:
                key = f'{label}_{pol}'
                w1, w3, t = (arrays[key + s] for s in ('_pump_cm', '_probe_cm', '_waiting_fs'))
                maps = results[pol] / scale
                measured = observations[pol] * (ch_scale[pol] / exp_scale)
                arrays[key + '_prediction'], arrays[key + '_measurement'] = maps, measured
                if separate_esa:
                    arrays[key + '_signed_ESA_prediction'] = esa_maps[pol]/scale
                if pol in sem:
                    arrays[key + '_ensemble_sem_over_MA20'] = sem[pol] / scale
                regions = {}
                for rname, m1, m3 in (
                    ('B850_diag', w1 <= 12050., w3 <= 12050.),
                    ('B800_diag', w1 > 12050., w3 > 12050.),
                    ('B800_to_B850_crosspeak', w1 > 12050., w3 <= 12050.),
                    ('keil_crosspeak_box', (w1 >= cp_b1[0]) & (w1 <= cp_b1[1]), (w3 >= cp_b3[0]) & (w3 <= cp_b3[1])),
                ):
                    if m1.sum() >= 2 and m3.sum() >= 2:
                        sub_p = maps[np.ix_(m1, np.arange(len(t)), m3)]
                        sub_m = measured[np.ix_(m1, np.arange(len(t)), m3)]
                        regions[rname] = dict(
                            rmse=float(np.sqrt(np.mean((sub_p - sub_m) ** 2))),
                            correlation=_corr_safe(sub_p, sub_m),
                        )
                pol_entry = dict(
                    rmse=float(np.sqrt(np.mean((maps - measured) ** 2))),
                    correlation=_corr_safe(maps, measured),
                    regions=regions,
                )
                pre_neg = exp[pol]['t2'][exp[pol]['t2'] <= -100]
                if len(pre_neg):
                    pre_idx = np.ix_(np.isin(exp[pol]['w1'], w1), np.isin(exp[pol]['t2'], pre_neg),
                                     np.isin(exp[pol]['w3'], w3))
                    pre_map = exp[pol]['s_real'][pre_idx] * (ch_scale[pol] / exp_scale)
                    pol_entry['exp_pre_overlap_map_rms'] = float(np.sqrt(np.mean(pre_map ** 2)))
                score['maps'][pol] = pol_entry
                arrays[key + '_rmse_by_delay'] = np.sqrt(np.mean((maps - measured) ** 2, axis=(0, 2)))
                arrays[key + '_correlation_by_delay'] = np.array([
                    np.nan if (c := _corr_safe(maps[:, i, :], measured[:, i, :])) is None else c
                    for i in range(len(t))
                ])
                if pol == 'MA':
                    features = [(b850, b850), (b800, b800), (red, esa)]
                    arrays[key + '_feature_pump_probe_cm'] = features
                    for name, stack in (('prediction', maps), ('measurement', measured)):
                        arrays[key + '_' + name + '_diagonals_blue_ESA'] = feature_values(
                            w1, w3, stack, features
                        )
                        trace = fixed_window(w1, w3, stack, temperature)
                        arrays[key + '_' + name + '_crosspeak'] = trace
                        if complete_kinetics:
                            score[name + '_crosspeak_tau_ps'] = kinetics(t, trace, t_min=100., t_max=6000.)
                            if name == 'prediction' and G > 1:
                                taus = [kinetics(t, curve, t_min=100., t_max=6000.) for curve in normalized_area]
                                score['prediction_crosspeak_tau_jackknife_sem_ps'] = float(
                                    delete_group_sem(score[name + '_crosspeak_tau_ps'], taus, counts)
                                )
                        if complete_kinetics_2k:
                            score[name + '_crosspeak_tau_2000fs_ps'] = kinetics(t, trace, t_min=100., t_max=2000.)
                            if name == 'prediction' and G > 1:
                                taus2k = [kinetics(t, curve, t_min=100., t_max=2000.) for curve in normalized_area]
                                score['prediction_crosspeak_tau_2000fs_jackknife_sem_ps'] = float(
                                    delete_group_sem(score[name + '_crosspeak_tau_2000fs_ps'], taus2k, counts)
                                )
                else:
                    readings[pol] = (
                        feature_values(w1, w3, maps, pairs),
                        feature_values(w1, w3, measured, pairs),
                    )
            if 'AP' in pols:
                common, ap, cp = np.intersect1d(selected['AP'], selected['CP'], return_indices=True)
                arrays[label + '_anisotropy_waiting_fs'], arrays[label + '_anisotropy_pump_probe_cm'] = (
                    common,
                    pairs,
                )
                negative = np.intersect1d(exp['AP']['t2'], exp['CP']['t2'])
                negative = negative[negative <= -100]
                if not len(negative):
                    raise ValueError('AP/CP anisotropy scoring requires negative-delay (-1000 fs) baseline maps.')
                noise = []
                for pol in ('AP', 'CP'):
                    rec = exp[pol]
                    pre = rec['s_real'][:, np.searchsorted(rec['t2'], negative), :] * (ch_scale[pol] / exp_scale)
                    noise.append(feature_values(rec['w1'], rec['w3'], pre, pairs))
                for gain in [1.0, (0.6 / 0.5) ** 2] if temperature == 80 else [1.0]:
                    threshold = 3 * np.sqrt(np.mean((noise[0] + 2 * gain * noise[1]) ** 2, axis=0))
                    tag = f'{label}_gain_{gain:.6f}'
                    arrays[tag + '_denominator_noise_3rms'] = threshold
                    for i, kind in enumerate(('prediction', 'measurement')):
                        # The gain correction acts on the measured detector channels only.
                        a, c = readings['AP'][i][ap], readings['CP'][i][cp] * (gain if i else 1.0)
                        denom = a + 2 * c
                        valid = abs(denom) > threshold
                        arrays[tag + '_' + kind + '_anisotropy'] = np.divide(
                            a - c, denom, out=np.full_like(a, np.nan), where=valid
                        )
                        arrays[tag + '_' + kind + '_valid'] = valid
                    if G > 1:
                        a = leave_one_out['AP'][:, ap, :] / loo_scale[:, None, None]
                        c = leave_one_out['CP'][:, cp, :] / loo_scale[:, None, None]
                        valid = np.all(abs(a + 2 * c) > threshold, axis=0)
                        ratios = np.divide(a - c, a + 2 * c, where=valid, out=np.full_like(a, np.nan))
                        arrays[tag + '_prediction_anisotropy_jackknife_sem'] = delete_group_sem(
                            arrays[tag + '_prediction_anisotropy'], ratios, counts)
            report['metrics'][label] = score
            if tail != 'impulsive':
                # The missing late material is physical. Its unknown contribution is bounded
                # by its sup norm times the omitted L1 kernel mass at this frequency pair.
                nw = instrument.next_fast_len(2 * len(t2))
                lag = np.fft.fftfreq(nw) * nw * t2[1]
                omega = 2 * np.pi * np.fft.fftfreq(nw, d=t2[1]) / models.CM_TO_RAD_FS
                field = instrument.pulse_field(tail)
                last = max(ts[-1] for ts in selected.values())
                tail_mass = []
                for w1, w3 in [*pairs, (b800, b850), (b800, b800), (b850, b850)]:
                    for sign in (-1, 1):
                        kernel = abs(np.fft.fft(field(w1 - sign * omega) * field(w3 - omega)))
                        tail_mass.append(kernel[lag < last - t2[-1]].sum() / kernel.sum())
                score['max_feature_omitted_kernel_L1_fraction_at_last_delay'] = float(max(tail_mass))
                clean_h, mu, _, _, phy = models.instance('cupellini', temperature, 'clean', bins=1)
                idx = np.array([phy['site_order'].index(i) for i in (0, 2)])
                dimer = clean_h[np.ix_(idx, idx)] + np.eye(2) * delta
                projected = mu[idx] @ (np.ones(3) / np.sqrt(3))
                report['overlap_dimer'][label] = {
                    str(delays_fs): instrument.overlap_control(
                        dimer, projected, 12000.0, tail, delays=delays_fs
                    )
                    for delays_fs in ((0.0, 20.0, 0.0), (40.0, 20.0, 20.0))
                }
    save_npz(out, **arrays, meta=json.dumps(report, allow_nan=False))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--response', type=Path, nargs='+', required=True)
    p.add_argument('--linear', type=Path, nargs='+', default=[],
                   help='Matched linear files, required for independent calibration. Absolute/fixed numerical controls may omit them.')
    p.add_argument('--raw', type=Path, required=True, help='Original LH2_raw_data.zip (Zenodo v1).')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--delays', help='Optional exact experimental delays (comma-separated fs).')
    p.add_argument('--pulse', nargs='+', choices=['taper', 'hard', 'impulsive'], default=['taper', 'hard'])
    p.add_argument(
        '--origins', nargs='+', choices=['absolute', 'calibrated', 'calibrated_b850', 'fixed'],
        default=['absolute', 'calibrated']
    )
    p.add_argument('--origin-from', type=Path, help='Use the linear calibration from this score file for the fixed origin.')
    p.add_argument('--separate-esa', action='store_true', help='Also transform the signed R3 and R6 pathways by themselves.')
    p.add_argument('--coherence-window', type=float, help='Analyze an exact t1 and t3 prefix of the completed material in fs.')
    p.add_argument('--material-wait-end', type=float, help='Analyze a waiting prefix ending at this exact material delay in fs.')
    p.add_argument('--score-wait-end', type=float, help='Maximum experimental waiting delay to score in fs (independent of material guard).')
    p.add_argument('--resolution', type=float, nargs=2, default=[33.0, 55.0], metavar=('PUMP', 'PROBE'))
    p.add_argument(
        '--linear-fwhm', type=float, default=0.0, help='Additional 1D instrumental Gaussian FWHM, cm⁻¹.'
    )
    p.add_argument('--b800-band', type=float, nargs=2, help='Unregistered B800 search interval in cm⁻¹.')
    a = p.parse_args()
    # Expand quoted patterns internally so scheduler-size tile sets bypass the shell's argument limit.
    sources = {}
    for name in ('linear', 'response'):
        sources[name] = []
        for pattern in getattr(a, name):
            matched = list(iglob(str(pattern)))
            if not matched:
                p.error(f'No {name} files match {pattern}.')
            sources[name].extend(matched)
    report = compare(
        responses=sources['response'],
        linear=sources['linear'],
        raw=a.raw,
        out=a.out,
        delays=None if a.delays is None else list(map(float, a.delays.split(','))),
        tails=a.pulse,
        origins=a.origins,
        resolution=a.resolution,
        linear_fwhm=a.linear_fwhm,
        band=a.b800_band,
        origin_from=a.origin_from,
        separate_esa=a.separate_esa,
        coherence_window=a.coherence_window,
        material_wait_end=a.material_wait_end,
        score_wait_end=a.score_wait_end,
    )
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

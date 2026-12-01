"""Score the 12-dot 50 ps ACE reference on the common half-picosecond bins."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.external_baselines.ace_measurement import read_execution
from benchmarks.qd_superradiance.models import dicke_peak


BIN_EDGES_PS = np.arange(90, dtype=float) * .5
SI_INPUT_SHA256 = 'a909ade1adf2c22f6452b135db23227dc5d02221f000a7e61c576946e98fd240'
ACE_REVISION = '49b151e5d89a6ced94136274426432ff2deb6d88'


def binned_occupation(times_ps, n_ex):
    """Read a total occupation or a vector of occupations at each half-ps boundary."""
    times = np.asarray(times_ps)
    number = np.asarray(n_ex)
    if np.iscomplexobj(times) or np.iscomplexobj(number) or not np.isfinite(times).all() or not np.isfinite(number).all():
        raise ValueError('Use finite real times and occupations.')
    if (times.ndim != 1 or number.ndim not in (1, 2) or len(number) != len(times) or
            not len(times) or not np.all(np.diff(times) > 0)):
        raise ValueError('Use one occupation sample for each strictly increasing time.')
    indices = np.searchsorted(times, BIN_EDGES_PS - 1e-9)
    if indices[-1] >= len(times) or not np.allclose(times[indices], BIN_EDGES_PS, atol=1e-9, rtol=0):
        raise ValueError('The native time grid must contain every half-ps endpoint from 0 to 44.5 ps.')
    return number[indices]


def score_waveform(times_ps, total_occupation, reference_npz, *, populations=None):
    """Compare a measured N_ex(t) to the all-site SI reference. Use raw signed interval emission."""
    path = Path(reference_npz)
    with path.open('rb') as stream:
        reference_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        with np.load(stream) as z:
            meta = json.loads(z['meta'].item())
            if meta.get('occupation_source') != 'sum of 12 measured sites':
                raise ValueError('A saved all-site N=12 SI reference is required.')
            settings = ('n_sites', 'lifetime_ps', 'temperature_K', 'end_ps', 'bin_ps',
                        'dt_ps', 'threshold', 't_mem_ps', 'upstream_revision')
            if tuple(meta.get(k) for k in settings) != (12, 50., 4., 44.5, .5, .01, 1e-7, 25.6, ACE_REVISION):
                raise ValueError('The archive must match the upstream N=12 SI physics, grid, memory and threshold.')
            input_hash = meta.get('input_sha256')
            if input_hash is None and path.with_name('qd12-si.param').is_file():
                input_hash = hashlib.sha256(path.with_name('qd12-si.param').read_bytes()).hexdigest()
            if input_hash != SI_INPUT_SHA256:
                raise ValueError('The QD SI reference must identify the verified native ACE input.')
            ts, sites, number = z['times_ps'], z['pops'], z['n_ex']
            np.testing.assert_allclose(ts, np.arange(4451)*.01, rtol=0, atol=1e-10)
            if sites.shape != (4451, 12) or number.shape != (4451,):
                raise ValueError('The SI archive must contain all twelve measured sites on every native step.')
            np.testing.assert_allclose(number, sites.sum(axis=1), rtol=1e-13, atol=1e-13)
            ref = binned_occupation(ts, number)
            ref_sites = binned_occupation(ts, sites)
            dicke = 12 / 50 * dicke_peak(12)[0]
            np.testing.assert_allclose(meta['dicke_peak_per_ps'], dicke, rtol=1e-12, atol=0.)
    pred = binned_occupation(times_ps, total_occupation)
    if pred.ndim != 1:
        raise ValueError('Supply one total occupation for each time.')
    intensity = -np.diff(pred) / .5
    peak = int(np.argmax(intensity))
    scores = dict(reference_sha256=reference_hash, reference_input_sha256=input_hash,
                  interval_max_over_Dicke=float(np.max(abs(np.diff(pred-ref))) / (.5*dicke)),
                  occupation_max_per_dot=float(np.max(abs(pred-ref)) / 12),
                  interval_peak_ratio=float(intensity[peak] / dicke),
                  peak_bin_ps=BIN_EDGES_PS[peak:peak+2].tolist(), n_intervals=len(intensity))
    if populations is not None:
        sites = binned_occupation(times_ps, populations)
        if sites.shape != ref_sites.shape:
            raise ValueError('Supply all twelve site occupations for the site-resolved score.')
        np.testing.assert_allclose(pred, sites.sum(axis=1), rtol=1e-11, atol=1e-12)
        scores['site_occupation_max_error'] = float(np.max(abs(sites - ref_sites)))
    return scores


def score(directory, coarse_files=(), cpu_model=''):
    input_hash = hashlib.sha256((directory / 'qd12-si.param').read_bytes()).hexdigest()
    execution = read_execution(directory, cpu_model)
    if input_hash != SI_INPUT_SHA256 or execution['upstream_revision'] != ACE_REVISION:
        raise ValueError('The native SI input or official ACE revision differs from the qualified instance.')
    table = np.loadtxt(directory / 'occupations.out', ndmin=2)
    if table.shape != (4451, 25) or not np.isfinite(table).all():
        raise ValueError('Expected 4451 times and 12 complex occupations in the SI output.')
    times = table[:, 0]
    np.testing.assert_allclose(times, np.arange(4451) * .01, rtol=0, atol=1e-10)
    pops = table[:, 1::2]
    np.testing.assert_allclose(pops[0], 1., rtol=0, atol=1e-10)
    number = pops.sum(axis=1)
    ends = BIN_EDGES_PS
    dicke = 12 / 50 * dicke_peak(12)[0]
    total_binned = binned_occupation(times, number)
    site0_proxy = binned_occupation(times, 12 * pops[:, 0])
    within_si = total_binned - site0_proxy
    intensity = -np.diff(total_binned) / .5
    peak = int(np.argmax(intensity))
    summary = dict(**execution, input_sha256=input_hash,
                   n_sites=12, lifetime_ps=50, temperature_K=4, end_ps=44.5, occupation_source='sum of 12 measured sites',
                   dt_ps=.01, threshold=1e-7, t_mem_ps=25.6, bin_ps=.5,
                   dicke_peak_per_ps=dicke, interval_peak_ratio=float(intensity[peak] / dicke),
                   peak_bin_ps=ends[peak:peak+2].tolist(),
                   SI_sum_vs_12site0=dict(
                       interval_max_over_Dicke=float(np.max(abs(np.diff(within_si))) / (.5*dicke)),
                       occupation_max_per_dot=float(np.max(abs(within_si)) / 12)), comparisons=[])
    revision = directory / 'postprocess' / 'revision'
    if revision.is_file():
        summary['scoring_revision'] = revision.read_text().strip()
    for path in coarse_files:
        threshold = None
        if path.suffix == '.npz':
            with np.load(path) as z:
                meta = json.loads(z['meta'].item())
                if (meta['n_sites'], meta['gamma_inv_ps'], meta['dt_ps'], meta['temp_k'],
                    meta['detuning_std_mev'], meta.get('pin_trace', False)) != (12, 50., .05, 4., 0., False):
                    raise ValueError(f'Incompatible historical ACE instance in {path}.')
                coarse_t, coarse_sites, occupation = z['times_ps'], z['pops'], z['n_ex']
                if coarse_sites.shape != (len(coarse_t), 12):
                    raise ValueError(f'Expected twelve stored site columns in {path}.')
                np.testing.assert_allclose(coarse_t[:891], np.arange(891)*.05, rtol=0, atol=1e-10)
                source = meta.get('occupation_source')
                if source == 'all measured sites':
                    if (meta['t_mem_ps'], meta['solver']) != (25.6, 'official C++ ACE (CCTEMPO)'):
                        raise ValueError(f'Incompatible all-site ACE settings in {path}.')
                    if 'input_text' in z:
                        native_input = z['input_text'].item().encode()
                    else:
                        native_input = (path.parent / ('_work_' + meta['tag']) / (meta['tag'] + '.param')).read_bytes()
                    if hashlib.sha256(native_input).hexdigest() != meta['input_sha256']:
                        raise ValueError(f'Native input hash mismatch in {path}.')
                    np.testing.assert_allclose(occupation, coarse_sites.sum(axis=1), rtol=1e-13, atol=1e-13)
                    fine_n, quantity = total_binned, 'sum of 12 sites on both grids'
                elif source is None and meta.get('solver') == 'ACE_CCTEMPO':
                    np.testing.assert_array_equal(coarse_sites, np.broadcast_to(coarse_sites[:, :1], coarse_sites.shape))
                    np.testing.assert_array_equal(occupation, 12 * coarse_sites[:, 0])
                    fine_n, quantity = site0_proxy, '12 times site 0 on both grids'
                else:
                    raise ValueError(f'Unknown occupation provenance in {path}.')
                coarse_n = binned_occupation(coarse_t, occupation)
                threshold = meta['thr']
        else:
            raw = np.loadtxt(path, ndmin=2)
            if raw.shape[1] != 25 or not np.isfinite(raw).all():
                raise ValueError(f'Expected 12 native measured sites in {path}.')
            np.testing.assert_allclose(raw[:891, 0], np.arange(891)*.05, rtol=0, atol=1e-10)
            coarse_n = binned_occupation(raw[:, 0], raw[:, 1::2].sum(axis=1))
            fine_n = total_binned
            quantity = 'sum of 12 sites on both grids'
        delta = fine_n - coarse_n
        delta_total = total_binned - coarse_n
        summary['comparisons'].append(dict(
            source=str(path), matched_observable=quantity,
            coarse_threshold=threshold,
            matched_interval_max_over_Dicke=float(np.max(np.abs(np.diff(delta))) / (.5*dicke)),
            matched_occupation_max_per_dot=float(np.max(np.abs(delta)) / 12),
            SI_total_vs_coarse_interval_max_over_Dicke=float(np.max(np.abs(np.diff(delta_total))) / (.5*dicke)),
            SI_total_vs_coarse_occupation_max_per_dot=float(np.max(np.abs(delta_total)) / 12)))
    np.savez_compressed(directory / 'qd12-si.npz', times_ps=times, pops=pops, n_ex=number,
                        bin_edges_ps=ends, interval_intensity_per_ps=intensity, meta=json.dumps(summary))
    (directory / 'qd12-si.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--coarse', type=Path, action='append', default=[])
    parser.add_argument('--cpu-model', help='Processor model from the original Slurm node.')
    args = parser.parse_args()
    print(json.dumps(score(args.directory, args.coarse, args.cpu_model), indent=2))

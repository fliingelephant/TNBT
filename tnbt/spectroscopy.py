"""Linear and third-order spectroscopy of isotropic and oriented Frenkel systems."""
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from tnbt.bath import CM_TO_RAD_FS
from tnbt.material import FrenkelMaterial
from tnbt.observability import provenance
from tnbt.optical import BRA_UP, KET_UP, PATHWAYS, linear_response, response_2des
from tnbt.polarization import (DODECAHEDRON_POLARIZATIONS, ICOSAHEDRON_POLARIZATIONS, Pump, Readout,
                               polarization_plan, stratified_frames)


def linear_absorption(hamiltonian, bath, dipole, n_steps, step_fs, *,
                      degree=6, arm_rank=16, back_rank=16, k_exp=2, krylov_dim=6,
                      frame_freq=None, observability='full', bundle_rank=16, dual_arm_rank=None,
                      dual_back_rank=None, q_samples=24, basis='bargmann', custom_metric=None,
                      dual_iters=0, backbone_bt=True, return_info=False, checkpoint=None, checkpoint_stride=32):
    """Linear correlation for one projected optical dipole."""
    material = FrenkelMaterial(hamiltonian, bath, step_fs, degree=degree, basis=basis, frame_freq=frame_freq,
        custom_metric=custom_metric, k_exp=k_exp, krylov_dim=krylov_dim, dtype=np.asarray(dipole).dtype)
    return linear_response(material, dipole, n_steps, arm_rank=arm_rank, back_rank=back_rank,
        observability=observability, bundle_rank=bundle_rank, dual_arm_rank=dual_arm_rank,
        dual_back_rank=dual_back_rank, q_samples=q_samples, dual_iters=dual_iters,
        backbone_bt=backbone_bt, return_info=return_info, checkpoint=checkpoint, checkpoint_stride=checkpoint_stride)


def isotropic_linear(hamiltonian, bath, dipole_vectors, n_steps, step_fs, *, degree=6,
                     basis='bargmann', frame_freq=None, custom_metric=None, site_energy_shifts=None,
                     k_exp=2, krylov_dim=6, observability='full', return_info=False, checkpoint=None, **settings):
    """Average the three Cartesian dipole correlations of one shared material."""
    vecs = np.asarray(dipole_vectors)
    if vecs.shape != (len(hamiltonian), 3):
        raise ValueError('Supply one three-dimensional dipole per site.')
    material = FrenkelMaterial(hamiltonian, bath, step_fs, degree=degree, basis=basis, frame_freq=frame_freq,
        custom_metric=custom_metric, site_energy_shifts=site_energy_shifts, k_exp=k_exp, krylov_dim=krylov_dim,
        dtype=vecs.dtype)
    rows, info = [], []
    for axis, mu in enumerate(vecs.T):
        directory = None if checkpoint is None else Path(checkpoint) / f'axis-{axis}'
        t, c, frame, *metadata = linear_response(material, mu, n_steps, observability=observability,
                                                 return_info=return_info, checkpoint=directory, **settings)
        rows.append(c)
        info.extend(metadata)
    result = (t, np.mean(rows, axis=0), frame)
    return (*result, dict(orientations=info)) if return_info else result


def solve_2des(hamiltonian, bath, dipoles, n1, n2, n3, step_fs, *,
               degree=6, arm_rank=16, back_rank=16, bundle_rank=16, dual_arm_rank=None, dual_back_rank=None,
               sector_ranks=None, dual_sector_ranks=None,
               k_exp=2, krylov_dim=6, observability='full', backbone_bt=True, dual_iters=1, frame_freq=None,
               t2_save=None, t1_save=None, t3_save=None, t2_guide=None, pathways=tuple(PATHWAYS), q_samples=24,
               t2_pilot_samples=4, t3_pilot_samples=2, sample_stride=1, t1_batch_size=16, basis='bargmann',
               custom_metric=None, site_energy_shifts=None, return_info=False, checkpoint=None, checkpoint_stride=32,
               keep_prepared=False, t2_stage_stride=None, stop_at_t2=None, stop_check=None,
               on_stage=None, on_progress=None, diagnostics=None):
    """Compute the six signed pathways for one ordered quartet of projected dipoles.

    Full observability uses a forward pilot to guide the detection trajectory.
    Delays and save selections are in integer steps. A dense waiting grid
    streams one closed observation at a time. See response_2des for checkpoints.
    """
    mu = np.asarray(dipoles)
    if mu.shape == (len(hamiltonian),):
        mu = np.broadcast_to(mu, (4, len(hamiltonian)))
    if mu.shape != (4, len(hamiltonian)):
        raise ValueError('Supply one projected dipole or four ordered projected dipoles.')
    material = FrenkelMaterial(hamiltonian, bath, step_fs, degree=degree, basis=basis, frame_freq=frame_freq,
        custom_metric=custom_metric, site_energy_shifts=site_energy_shifts, k_exp=k_exp,
        krylov_dim=krylov_dim, dtype=mu.dtype)
    source = Pump(mu[0], mu[1], (Readout(mu[2], mu[3], np.ones((1, 2))),))
    sources = [source] if np.any(mu, axis=1).all() else []
    t1, t2, t3, channels, frame, *info = response_2des(material, sources, ('oriented',), n1, n2, n3,
        arm_rank=arm_rank, back_rank=back_rank, bundle_rank=bundle_rank, dual_arm_rank=dual_arm_rank,
        dual_back_rank=dual_back_rank, sector_ranks=sector_ranks, dual_sector_ranks=dual_sector_ranks,
        observability=observability, backbone_bt=backbone_bt, dual_iters=dual_iters,
        t2_save=t2_save, t1_save=t1_save, t3_save=t3_save, t2_guide=t2_guide, pathways=pathways, q_samples=q_samples,
        t2_pilot_samples=t2_pilot_samples, t3_pilot_samples=t3_pilot_samples, sample_stride=sample_stride,
        t1_batch_size=t1_batch_size, checkpoint=checkpoint, checkpoint_stride=checkpoint_stride,
        keep_prepared=keep_prepared, return_info=return_info, t2_stage_stride=t2_stage_stride,
        stop_at_t2=stop_at_t2, stop_check=stop_check, on_stage=on_stage,
        on_progress=on_progress, diagnostics=diagnostics)
    result = (t1, t2, t3, channels['oriented'], frame)
    if return_info:
        return (*result, info[0][0] if info[0] else dict(passes=[], dual_iters=0, observability=observability,
                pathways=[], model=material.fingerprint, basis=basis, targets=provenance(mu)))
    return result


def isotropic_2des(hamiltonian, bath, dipole_vectors, n1, n2, n3, step_fs, *, polarization='parallel',
                   degree=6, basis='bargmann', frame_freq=None, custom_metric=None, site_energy_shifts=None,
                   k_exp=2, krylov_dim=6, observability='full', orientation_seed=None, draw_ids=None,
                   return_info=False, **settings):
    """Joint isotropic four-dipole channels, exact by default.

    Use ('parallel','cross','magic_angle') for three channels from six shared
    pump directions. 'double_crossed' denotes (45°,−45°,90°,0°). Four ordered
    lab vectors define a custom polarization. A tuple of names or a mapping
    returns nested results[channel][pathway]. A single polarization gives the
    usual results[pathway]. Each pulse may have its own (sites,3) dipole table.

    orientation_seed selects one randomized frame per disorder draw. Supply
    global draw_ids when partitioning an ensemble between calls. Outputs are
    signed per-draw estimators; form nonlinear scores after ensemble averaging.
    """
    vecs = np.asarray(dipole_vectors)
    n = len(hamiltonian)
    if vecs.shape == (n, 3):
        vecs = np.broadcast_to(vecs, (4, n, 3))
    if vecs.shape != (4, n, 3):
        raise ValueError('Supply one (sites,3) dipole table or four ordered tables.')
    material = FrenkelMaterial(hamiltonian, bath, step_fs, degree=degree, basis=basis, frame_freq=frame_freq,
        custom_metric=custom_metric, site_energy_shifts=site_energy_shifts, k_exp=k_exp,
        krylov_dim=krylov_dim, dtype=vecs.dtype)
    frame = None
    if orientation_seed is not None:
        count = material.ensemble_shape[0] if material.ensemble_shape else 1
        ids = np.arange(count) if draw_ids is None else np.atleast_1d(draw_ids)
        if ids.shape != (count,):
            raise ValueError('Specify one global orientation draw ID per realization.')
        selected = stratified_frames(ids, orientation_seed)
        frame = selected if material.ensemble_shape else int(selected[0])
    elif draw_ids is not None:
        raise ValueError('draw_ids select orientation strata and require orientation_seed.')
    names, directions = polarization_plan(polarization, frame=frame)

    def project(i, d):
        return d.astype(np.result_type(vecs.real, 1.), copy=False) @ vecs[i].T

    sources = []
    for s in directions:
        first, second = project(0, s.first), project(1, s.second)
        if np.any(first) and np.any(second):
            probes = (Readout(project(2, r.third), project(3, r.fourth), r.weights) for r in s.readouts)
            contributing = tuple(r for r in probes if np.any(r.third) and np.any(r.fourth))
            if contributing:
                sources.append(Pump(first, second, contributing))
    t1, t2, t3, out, w_ref, *info = response_2des(material, sources, names, n1, n2, n3, observability=observability,
                                            return_info=return_info, **settings)
    multiple = isinstance(polarization, Mapping) or (isinstance(polarization, (tuple, list))
                                                and all(isinstance(x, str) for x in polarization))
    result = (t1, t2, t3, out if multiple else out[names[0]], w_ref)
    if return_info:
        return (*result, dict(sources=info[0], channels=list(names), orientation_seed=orientation_seed,
                              frames=list(range(6)) if frame is None else selected.tolist()))
    return result


def spectrum_2des(t1, t3, responses, w_ref=0.0, *, pad_factor=4, gamma_fs=0.0):
    """Fourier transform the pump and probe axes of responses shaped (..., t1, t2, t3)."""
    dt1 = float(t1[1] - t1[0]) if len(t1) > 1 else (float(t3[1] - t3[0]) if len(t3) > 1 else 1.0)
    dt3 = float(t3[1] - t3[0]) if len(t3) > 1 else dt1
    n1, n3 = len(t1), len(t3)
    m1 = int(2 ** np.ceil(np.log2(max(2, n1 * pad_factor))))
    m3 = int(2 ** np.ceil(np.log2(max(2, n3 * pad_factor))))
    if not responses or not set(responses) <= PATHWAYS.keys():
        raise ValueError("Supply at least one named optical response from R1 through R6.")
    zero = np.zeros_like(next(iter(responses.values())))
    dtype = np.result_type(zero.real, 1.0)
    w1_win = np.ones(n1, dtype=dtype)
    w1_win[0] = 0.5
    w3_win = np.ones(n3, dtype=dtype)
    w3_win[0] = 0.5
    if gamma_fs > 0.0:
        w1_win *= np.exp(-t1 / gamma_fs)
        w3_win *= np.exp(-t3 / gamma_fs)
    r_reph = sum((v for k, v in responses.items() if PATHWAYS[k].pump == BRA_UP), zero)
    r_nr = sum((v for k, v in responses.items() if PATHWAYS[k].pump == KET_UP), zero)
    win = w1_win[:, None, None] * w3_win[None, None, :]
    s_reph = np.fft.fftshift(np.fft.ifft(np.fft.fft(r_reph * win, n=m1, axis=-3), n=m3, axis=-1) * (m3 * dt1 * dt3), axes=(-3, -1))
    s_nr = np.fft.fftshift(np.fft.ifft(np.fft.ifft(r_nr * win, n=m1, axis=-3), n=m3, axis=-1) * (m1 * m3 * dt1 * dt3), axes=(-3, -1))
    w1_cm = np.fft.fftshift(np.fft.fftfreq(m1, d=dt1)) * (2.0 * np.pi / CM_TO_RAD_FS) + w_ref
    w3_cm = np.fft.fftshift(np.fft.fftfreq(m3, d=dt3)) * (2.0 * np.pi / CM_TO_RAD_FS) + w_ref
    return w1_cm, w3_cm, (s_reph + s_nr).real, s_reph, s_nr



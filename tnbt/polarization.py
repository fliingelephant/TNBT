"""Isotropic fourth-rank electric-dipole averages in ordered field slots."""
from collections.abc import Mapping
from typing import NamedTuple

import numpy as np


_PHI = (1. + np.sqrt(5.)) / 2.
ICOSAHEDRON_POLARIZATIONS = np.array([
    [0., 1., _PHI], [0., -1., _PHI], [1., _PHI, 0.],
    [-1., _PHI, 0.], [_PHI, 0., 1.], [-_PHI, 0., 1.],
]) / np.sqrt(1. + _PHI**2)
DODECAHEDRON_POLARIZATIONS = np.array([
    [1., 1., 1.], [-1., 1., 1.], [1., -1., 1.], [-1., -1., 1.],
    [0., 1./_PHI, _PHI], [0., -1./_PHI, _PHI], [1./_PHI, _PHI, 0.],
    [-1./_PHI, _PHI, 0.], [_PHI, 0., 1./_PHI], [-_PHI, 0., 1./_PHI],
]) / np.sqrt(3.)


class Readout(NamedTuple):
    """Ordered third and fourth operators and their signed (channel, R/NR) weights."""
    third: object
    fourth: object
    weights: np.ndarray


class Pump(NamedTuple):
    """Two ordered pump operators that share one set of waiting histories."""
    first: object
    second: object
    readouts: tuple


def stratified_frames(draw_ids, seed):
    """Randomize all six orientations independently per block of six global draw IDs.

    Every draw has a uniform marginal orientation, including an incomplete final
    block. The assignment is invariant to distributing the draws across jobs.
    """
    ids = np.asarray(draw_ids)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0):
        raise ValueError('Use a nonnegative integer ID for each disorder realization.')
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('The orientation seed must be a nonnegative integer.')
    frames = np.empty(len(ids), dtype=int)
    for block in np.unique(ids // 6):
        select = ids // 6 == block
        # The spawn key separates orientation permutations from draw RNGs
        # initialized directly with the same integer seed.
        stream = np.random.SeedSequence(seed, spawn_key=(int(block),))
        perm = np.random.default_rng(stream).permutation(6)
        frames[select] = perm[ids[select] % 6]
    return frames


def polarization_plan(polarization, *, frame=None):
    """Return names and molecular direction pairs for exact or single-frame SO(3) averaging.

    A named sequence, a (4,3) array of lab vectors, or a mapping from output
    names to these specifications defines the experiment. A tuple of names
    computes the named outputs jointly. Complex fields follow the rephasing
    (first/fourth conjugated) and nonrephasing (second/fourth conjugated) conventions.
    For sampling, frame is an integer or a vector of integers, one per draw.
    """
    if isinstance(polarization, Mapping):
        specs = polarization
    elif isinstance(polarization, str):
        specs = {polarization: polarization}
    elif isinstance(polarization, (tuple, list)) and all(isinstance(x, str) for x in polarization):
        if len(set(polarization)) != len(polarization):
            raise ValueError('Duplicate polarization channel.')
        specs = {x: x for x in polarization}
    else:
        specs = {'custom': polarization}
    if not specs or any(not isinstance(name, str) for name in specs):
        raise ValueError('Supply at least one named polarization channel.')

    # (AP, CP, double-crossed) spans all three fourth-rank rotation invariants.
    named = {'parallel': (1., 0., 0.), 'cross': (0., 1., 0.),
             'magic_angle': (1./3., 2./3., 0.), 'double_crossed': (0., 0., 1.)}
    channels = []
    for spec in specs.values():
        if isinstance(spec, str):
            if spec not in named:
                raise ValueError(f'Unknown fourth-rank polarization {spec!r}.')
            channels.append([named[spec]] * 2)
            continue
        fields = np.asarray(spec)
        if fields.shape != (4, 3) or not np.isfinite(fields).all():
            raise ValueError('Supply four finite laboratory polarization vectors of length three.')
        pair = []
        for pump in (0, 1):
            e = fields.copy()
            e[[pump, 3]] = e[[pump, 3]].conj()
            l1 = (e[0] @ e[1]) * (e[2] @ e[3])
            l2 = (e[0] @ e[2]) * (e[1] @ e[3])
            l3 = (e[0] @ e[3]) * (e[1] @ e[2])
            aligned = (l2 + l3) / 2
            pair.append((aligned, l1 - aligned, l2 - l3))
        channels.append(pair)
    coef = np.asarray(channels) / (6 if frame is None else 1)
    ap, cp, dc = np.moveaxis(coef, -1, 0)
    if frame is not None:
        index = np.asarray(frame)
        if index.ndim > 1 or not np.issubdtype(index.dtype, np.integer) or np.any((index < 0) | (index >= 6)):
            raise ValueError('Frame indices must be integers from zero through five.')
    groups = []
    for idx in range(6) if frame is None else (frame,):
        u = ICOSAHEDRON_POLARIZATIONS[idx]
        v = (u == 0).astype(u.dtype)
        w = np.cross(u, v)
        probes = tuple(Readout(e, e, weight) for e, weight in ((u, ap), (v, cp/2), (w, cp/2))
                       if np.any(weight))
        if probes:
            groups.append(Pump(u, u, probes))
        if np.any(dc):
            # A = v⊗w − w⊗v. The six-frame average of A⊗A/4 equals
            # (δ_ik δ_jl − δ_il δ_jk)/12 for (45°,−45°,90°,0°).
            groups.extend((Pump(v, w, (Readout(v, w, dc/4), Readout(w, v, -dc/4))),
                           Pump(w, v, (Readout(v, w, -dc/4), Readout(w, v, dc/4)))))
    return tuple(specs), groups

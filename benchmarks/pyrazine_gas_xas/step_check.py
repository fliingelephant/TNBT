"""Diagnose one native vacuum TDVP step from a frozen population checkpoint.

Run on each target device using the same input file. Both step sizes use the
saved wavepacket as their initial state. Pass the first device's output .npz
as --compare on the second to measure their full wavepacket difference.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import vibronic
from tnbt.checkpoint import OpticalCheckpoint
from .model import V, build_model


def distance(a, b):
    """Norm of two MPSs' difference using square-root QR on their joint suffix."""
    left = right = np.ones((1, 1), dtype=np.complex128)
    for first, second in reversed(tuple(zip(a[1:], b[1:], strict=True))):
        first = np.asarray(first) @ left
        second = np.asarray(second) @ right
        stacked = np.concatenate((first, second), axis=0).reshape(len(first) + len(second), -1)
        r = np.linalg.qr(stacked.conj().T, mode='r').conj().T
        left, right = np.split(r, [len(first)])
    return float(np.linalg.norm(np.asarray(a[0]) @ left - np.asarray(b[0]) @ right))


@jax.jit
def cut_ledger(center, bond, iso):
    m = center.reshape(center.shape[0], -1)
    v = iso.reshape(iso.shape[0], -1)
    # The small row Gram gives an independent optimum to O(eps ||m||²)
    # for the squared discarded singular values on this unweighted cut.
    gram = m @ m.conj().T
    residual = m - bond @ v
    return (jnp.vdot(m, m).real - jnp.vdot(bond, bond).real, jnp.vdot(residual, residual).real,
            jnp.linalg.norm(v @ v.conj().T - jnp.eye(len(v))), gram)


def check_step(hamiltonian, original, dt, settings):
    discarded, enriched, evolved = [], [], []
    split_right = vibronic._right_split
    enrich_right = vibronic._enrich_suffix

    def split(center, cap, weight):
        bond, iso = split_right(center, cap, weight)
        discarded.append((cap, cut_ledger(center, bond, iso)))
        return bond, iso

    def enrich(site, center, env, capacity):
        bond, iso = enrich_right(site, center, env, capacity)
        enriched.append(cut_ledger(center, bond, iso)[:3])
        return bond, iso

    def record_exponential(function, center_arg):
        def wrapped(*args):
            final = function(*args)
            seed = args[center_arg]
            evolved.append(jnp.vdot(seed, seed).real - jnp.vdot(final, final).real)
            return final
        return wrapped

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(vibronic, '_right_split', split))
        hooks.enter_context(patch.object(vibronic, '_enrich_suffix', enrich))
        for name, center_arg in (('_evolve_site', 1), ('_evolve_bond', 0)):
            hooks.enter_context(patch.object(vibronic, name,
                                            record_exponential(getattr(vibronic, name), center_arg)))
        final = hamiltonian.step(original, dt, settings['rank'], expansion=settings['expansion'],
                                 krylov=settings['krylov'])
    final = tuple(np.asarray(core) for core in final)
    cuts = []
    for position, (cap, values) in enumerate(reversed(discarded), 1):
        lost, residual, orthogonality, gram = jax.device_get(values)
        eig = np.linalg.eigvalsh(gram)
        tail = np.maximum(eig[:max(0, len(eig)-cap)], 0).sum()
        cuts.append(dict(bond=position, loss=float(lost), residual_sq=float(residual),
                         gram_tail_sq=float(tail), isometry=float(orthogonality)))
    enrich = np.asarray(jax.device_get(enriched))
    evolution = np.asarray(jax.device_get(evolved))
    before = np.asarray(vibronic.electronic_density(original)).diagonal().real
    after = np.asarray(vibronic.electronic_density(final)).diagonal().real
    lost = sum(c['loss'] for c in cuts)
    return final, dict(dt_fs=dt, source_distance=distance(original, final),
            populations=after.tolist(), norm_loss=float(before.sum()-after.sum()),
            sum_cut_loss=lost, max_cut_isometry=max(c['isometry'] for c in cuts),
            max_cut_oracle_error=max(abs(c['residual_sq']-c['gram_tail_sq']) for c in cuts),
            max_enrichment_loss=float(np.abs(enrich[:, 0]).max()),
            max_enrichment_residual_sq=float(enrich[:, 1].max()),
            max_enrichment_isometry=float(enrich[:, 2].max()),
            sum_exponential_loss=float(evolution.sum()), max_exponential_loss=float(np.abs(evolution).max()),
            unaccounted_loss=float(before.sum()-after.sum()-lost), cuts=cuts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='Diagnostic JSON output path.')
    parser.add_argument('--dt', type=float, default=.25)
    parser.add_argument('--compare', type=Path, help='Advanced packet .npz from a matched run.')
    args = parser.parse_args()
    with np.load(args.checkpoint, allow_pickle=False) as data:
        _, key, _ = json.loads(str(data['manifest']))
    settings = json.loads(key)
    if settings['method'] != 'one-site':
        raise ValueError('The cut ledger requires a one-site population checkpoint.')
    original, populations, _ = OpticalCheckpoint(args.checkpoint, key).load(array=jax.device_put)
    model = build_model(settings['variant'], modes=settings['modes'], dimensions=settings['dimensions'],
                        temperature=0.)
    h = vibronic.VibronicHamiltonian(*model.block(V, shift=settings['energy_origin_eV']))
    steps = []
    for dt in dict.fromkeys([0., args.dt]):
        final, ledger = check_step(h, original, dt, settings)
        steps.append(ledger)
    if args.compare is not None:
        with np.load(args.compare, allow_pickle=False) as comparison:
            other = tuple(comparison[f'arr_{i}'] for i in range(len(final)))
        steps[-1]['other_device_distance'] = distance(final, other)
    result = dict(source_fs=(len(populations)-1)*settings['step_fs'], settings=settings,
                  source_populations=populations[-1], backend=jax.default_backend(), steps=steps)
    np.savez(args.output.with_suffix('.npz'), *final)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps([{k:v for k,v in row.items() if k != 'cuts'} for row in steps]), flush=True)


if __name__ == '__main__':
    main()

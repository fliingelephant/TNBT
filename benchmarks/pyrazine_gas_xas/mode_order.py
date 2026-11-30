"""Choose a chain order from measured local correlations in a frozen vacuum pilot.

The graph uses classical mutual information of local measurements. On each
vibration, measure Q in three bins separated by the ground-state RMS coordinate
±1/sqrt(2), or the oscillator number in bins 0, 1, 2+. Measure the full diabatic
population on the electronic site. Average over measurement bases independently
on each side of each edge. The graph uses the normalized pilot wavepacket.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

from tnbt.checkpoint import OpticalCheckpoint
from .model import HARTREE, TREE_ORDER, V, oscillator, read_operator


def transfer(core, environments):
    """Advance a batch of prefix environments without forming a two-mode density."""
    left, size, right = core.shape
    active = (environments @ core.reshape(left, size*right)).reshape(-1, left*size, right)
    return core.reshape(left*size, right).conj().T @ active


def graph(state):
    n = len(state)
    suffix = [None]*n + [np.ones((1,1,1), dtype=np.complex128)]
    for j in reversed(range(n)):
        suffix[j] = transfer(state[j].transpose(2,1,0), suffix[j+1])
    norm = float(suffix[0][0,0,0].real)
    left = suffix[-1]
    weight = np.zeros((n,n))
    measurements = []
    worst_mass = worst_negative = 0.
    for j, core in enumerate(state):
        _, d, _ = core.shape
        if j == 0:
            groups = [[core[:,i:i+1] for i in range(d)]]
        else:
            q, basis, _ = oscillator(d)
            numbers = np.einsum('pn,lpr->lnr', basis, core, optimize=True)
            rms = 1 / np.sqrt(2.)
            # Hermite grids with d=2 have nodes exactly at the boundary.
            boundaries = np.sqrt(np.finfo(float).eps)*rms
            mask = np.where(q < -rms-boundaries, 0, np.where(q > rms+boundaries, 2, 1))
            groups = [[core[:,mask == i] for i in range(3)],
                      [numbers[:,:1], numbers[:,1:2], numbers[:,2:]]]
        groups = [[part for part in outcomes if part.shape[1]] for outcomes in groups]
        parts = [part for outcomes in groups for part in outcomes]
        effects = np.stack([transfer(part.transpose(2,1,0), suffix[j+1])[0] for part in parts])
        joint = (left.reshape(len(left),-1) @ effects.reshape(len(parts),-1).T).real / norm
        worst_negative = max(worst_negative, float(-joint.min()))
        boundaries = np.r_[0, np.cumsum([len(group) for group in groups])]
        current = [slice(int(a),int(b)) for a,b in zip(boundaries[:-1],boundaries[1:])]
        for i, previous in enumerate(measurements):
            scores = []
            for a in previous:
                for b in current:
                    raw = joint[a,b]
                    worst_mass = max(worst_mass, float(abs(1-raw.sum())))
                    probability = np.maximum(raw, 0.)
                    probability /= probability.sum()
                    independent = np.outer(probability.sum(axis=1),probability.sum(axis=0))
                    occupied = probability > 0.
                    scores.append(np.sum(probability[occupied] * (np.log(probability[occupied])
                                                           - np.log(independent[occupied]))))
            weight[i,j] = weight[j,i] = max(0., float(np.mean(scores)))
        if j+1 < n:
            # Limit live temporary storage to eight environments per transfer.
            seeds = [transfer(part, left[:1]) for part in parts]
            offset = len(left)
            left = np.concatenate([*(transfer(core,left[k:k+8]) for k in range(0,len(left),8)),*seeds])
            measurements.append([slice(offset+s.start,offset+s.stop) for s in current])
    weight[weight < 64*n*np.finfo(float).eps] = 0.
    return weight, dict(wavepacket_norm_sq=norm,max_joint_mass_error=worst_mass,
                        most_negative_probability=-worst_negative)


def arrangement(weight, nodes):
    """Fiedler ordering by component, anchored at the electronic edge."""
    _, labels = connected_components(weight, directed=False)
    components = [np.flatnonzero(labels == lab) for lab in np.unique(labels)]
    components.sort(key=lambda ids:(0 not in nodes[ids], -weight[np.ix_(ids,ids)].sum(), min(nodes[ids])))
    ordered = []
    for ids in components:
        active = nodes[ids]
        if len(ids) == 1:
            ordered.extend(active.tolist())
            continue
        edges = weight[np.ix_(ids,ids)]
        eigenvalues, vectors = np.linalg.eigh(np.diag(edges.sum(axis=1))-edges)
        close = np.abs(eigenvalues-eigenvalues[1]) <= 128*len(ids)*np.finfo(float).eps*eigenvalues[-1]
        subspace = vectors[:,close]
        # Resolve degeneracies by projecting the source mode IDs into the
        # eigenspace. This uses the projector, which is invariant to its gauge.
        movement = subspace @ (subspace.T @ (active-active.mean()))
        if np.linalg.norm(movement) < 1.e-12:
            movement = subspace @ subspace[np.argmax(np.sum(subspace**2, axis=1))]
        order = active[np.lexsort((active, np.round(movement/np.linalg.norm(movement), 12)))].tolist()
        if 0 in order:
            order.remove(0)
            def anchored_cost(seq):
                pos = np.array([seq.index(k) for k in active])
                return float(np.sum(edges*(pos[:,None]-pos)**2))
            order = min(([0,*order],[0,*reversed(order)]), key=lambda seq:(anchored_cost(seq),seq))
        ordered.extend(order)
    return ordered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.checkpoint, allow_pickle=False) as data:
        _, key, _ = json.loads(str(data['manifest']))
    settings = json.loads(key)
    state, populations, _ = OpticalCheckpoint(args.checkpoint,key).load()
    modes = settings['modes']
    if tuple(core.shape[1] for core in state[1:]) != tuple(settings['dimensions']):
        raise ValueError('Supply a vacuum population checkpoint on the native oscillator sites.')
    weights, diagnostics = graph(state)
    nodes = np.array([0,*modes], dtype=int)

    def cost(order):
        pos = np.array([order.index(node) for node in nodes])
        return float(np.sum(weights*(pos[:,None]-pos)**2)/2)

    op = read_operator(settings['variant'])
    forces = {}
    for mode in modes:
        force = np.zeros((len(V),len(V)))
        for (pair, label), coefficient in op.products[mode-1].items():
            if label == 'q' and pair is not None and all(k in V for k in pair):
                i,j = (V.index(k) for k in pair)
                force[i,j] = force[j,i] = coefficient
        force -= np.eye(len(V)) * np.trace(force)/len(V)
        forces[mode] = float(np.linalg.norm(force)/(HARTREE*op.parameters[f'omega_{mode}']))
    fiedler = arrangement(weights, nodes)
    selected = fiedler.copy()
    while True:
        # Fixed electronic edge. Choose the best single-mode relocation from
        # the graph objective; lexicographic ties use the source mode IDs.
        candidates = []
        for index in range(1,len(selected)):
            node = selected[index]
            rest = selected[:index]+selected[index+1:]
            candidates.extend(rest[:j]+[node]+rest[j:] for j in range(1,len(selected)) if j != index)
        if not candidates:
            break
        best = min(candidates,key=lambda seq:(cost(seq),seq))
        if cost(best) >= cost(selected) - 64*np.finfo(float).eps*max(1.,cost(selected)):
            break
        selected = best
    tree = [m for m in TREE_ORDER if m in modes]
    candidates = dict(pilot=[0,*modes], natural=[0,*sorted(modes)], tree=[0,*tree],
                      reverse_tree=[0,*reversed(tree)], force=[0,*sorted(modes,key=lambda m:(-forces[m],m))],
                      fiedler=fiedler, fiedler_relocated=selected)
    report = dict(pilot=key, source_delay_fs=(len(populations)-1)*settings['step_fs'], nodes=nodes.tolist(),
        weights_nats=weights.tolist(), measurement='Diabatic electronic state; Q split at ±1/sqrt(2), N in {0,1,2+}. Mean pairwise classical mutual information over distinct measurement bases.',
        force_over_frequency=forces, diagnostics=diagnostics, graph_cost='Sum W_ij times squared chain distance over i<j.',
        candidates={name:dict(modes=seq[1:],cost=cost(seq)) for name,seq in candidates.items()},
        selected_modes_csv=','.join(map(str,selected[1:])))
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['selected_modes_csv'],flush=True)


if __name__ == '__main__':
    main()

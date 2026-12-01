"""Finite-time reachability and observability measures for comb cuts."""
from hashlib import sha256
import math

import jax
import numpy as np


def exact_constraint(observability):
    if observability not in ('none', 'trace_only', 'full'):
        raise ValueError(f"observability must be none, trace_only, or full, got {observability!r}.")
    return None if observability == 'none' else 'e0'


def build_observability(run_pass, *, observability='full', dual_iters=0):
    """Run Q alone or alternate P and Q. Keep the metadata from every pass."""
    exact_constraint(observability)
    if dual_iters < 0:
        raise ValueError('dual_iters must be nonnegative.')
    if observability != 'full':
        return dict(bundles=None, back_bundle=None, info=dict(observability=observability, dual_iters=0, passes=[]))
    guide = None
    passes = []
    directions = (True,) if dual_iters == 0 else (False, True) * dual_iters
    for index, adjoint in enumerate(directions):
        guide = run_pass(adjoint=adjoint, guide=guide)
        guide['info']['remaining_passes'] = len(directions) - index - 1
        passes.append(dict(direction='adjoint' if adjoint else 'primal', **guide['info']))
    guide['info'].update(observability=observability, dual_iters=dual_iters, passes=passes)
    return guide


def quadrature(nodes, count=None):
    """Trapezoid weights for a uniform physical-time measure of unit mass.

    At a one-node budget the nearest available midpoint represents the interval.
    """
    nodes = np.asarray(nodes)
    if count == 1 and len(nodes) > 1:
        nodes = nodes[[np.argmin(np.abs(nodes - (nodes[0] + nodes[-1]) / 2))]]
    elif count is not None and len(nodes) > count:
        nodes = nodes[np.rint(np.linspace(0, len(nodes) - 1, count)).astype(int)]
    if len(nodes) == 1:
        return {nodes[0].item(): 1.}
    gaps = np.diff(nodes) / (2. * (nodes[-1] - nodes[0]))
    return dict(zip(nodes.tolist(), (np.r_[0., gaps] + np.r_[gaps, 0.]).tolist()))


def lag_measure(t_max, step, max_lags=None, times_fs=None, weights=None):
    """Map explicit physical lag times to integrator steps. Both pilots use this measure."""
    if not math.isfinite(step) or step <= 0 or not math.isfinite(t_max) or t_max < 0:
        raise ValueError('Guide duration must be finite and nonnegative and step must be positive.')
    end = math.floor(round(t_max / step, 12))
    if max_lags is not None:
        if max_lags < 0 or int(max_lags) != max_lags:
            raise ValueError('max_lags must be a nonnegative integer.')
        end = min(end, int(max_lags))
    if times_fs is None:
        indices = np.arange(end + 1)
    else:
        times = np.asarray(times_fs, dtype=float)
        if (times.ndim != 1 or not times.size or not np.isfinite(times).all() or
                (np.diff(times) <= 0).any() or times[0] < 0):
            raise ValueError('guide_times_fs must contain increasing finite, nonnegative times.')
        indices = np.rint(times / step).astype(int)
        if indices[-1] > end or not np.allclose(indices * step, times, rtol=0, atol=1e-9):
            raise ValueError('Guide times must lie on the integrator grid inside the guide horizon.')
    if weights is None:
        return quadrature(indices)
    w = np.asarray(weights, dtype=float)
    if w.shape != indices.shape or not np.isfinite(w).all() or (w < 0).any() or not np.any(w):
        raise ValueError('guide_weights must match the times and have finite, nonnegative, nonzero mass.')
    return dict(zip(indices[w > 0].tolist(), w[w > 0].tolist()))


def provenance(*inputs):
    """Identify numerical model or target data without retaining device buffers."""
    leaves, tree = jax.tree.flatten(inputs)
    digest = sha256(str(tree).encode())
    for leaf in leaves:
        a = np.ascontiguousarray(leaf)
        digest.update(str((a.dtype.str, a.shape)).encode())
        digest.update(memoryview(a).cast('B') if a.size else b'')
    return digest.hexdigest()


def should_stop_lags(weights, stop_tol):
    """Optional half-window heuristic on a uniform grid. Zero uses the full horizon."""
    mid = len(weights) // 2
    first = sum(weights[:mid])
    return stop_tol > 0 and first > 0 and (sum(weights[mid:]) / first) ** 2 <= stop_tol


def trajectories(states, advance, snapshot, measure, *, stop_tol, sampled):
    """Advance every integration step, evaluating marginal factors only at requested times."""
    if not math.isfinite(stop_tol) or stop_tol < 0:
        raise ValueError('stop_tol must be finite and nonnegative.')
    if stop_tol and len(measure) > 2 and np.ptp(np.diff(list(measure))) != 0:
        raise ValueError('The half-window heuristic requires uniform sampling. Use stop_tol=0 for irregular lags.')
    history = []
    if not states:
        return
    for lag in range(max(measure) + 1):
        if lag:
            states[:] = [advance(*state) for state in states]
        if lag not in measure:
            continue
        signal = 0.
        for state in states:
            roots, arms, _ = state
            centers, marginals, mass = snapshot(roots, arms)
            yield (centers, arms), marginals, measure[lag]
            if stop_tol and lag:
                signal += float(mass)
        sampled.append(lag)
        if stop_tol and lag:
            history.append(signal)
            if should_stop_lags(history, stop_tol):
                break


def sampling_info(sampled, measure, step, stop_tol):
    return dict(times_fs=[k * step for k in sampled], weights=[measure[k] for k in sampled],
                horizon_fs=max(measure) * step, stop_tol=stop_tol,
                stop_reason=('no_targets' if not sampled else
                             'horizon' if sampled[-1] == max(measure) else 'half_window'))

"""Finite-horizon sampling of primal states and adjoint observables."""


def exact_constraint(observability):
    if observability not in ('none', 'trace_only', 'full'):
        raise ValueError(f"observability must be none, trace_only, or full, got {observability!r}.")
    return None if observability == 'none' else 'e0'


def build_observability(run_pass, *, observability='full', dual_iters=0):
    """Alternate forward and backward pilot passes. The final guide is a dual guide."""
    exact_constraint(observability)
    if dual_iters < 0:
        raise ValueError('dual_iters must be nonnegative.')
    if observability != 'full':
        return dict(bundles=None, back_bundle=None, info=dict(observability=observability, dual_iters=0))
    guide = None
    directions = (True,) if dual_iters == 0 else (False, True) * dual_iters
    for adjoint in directions:
        guide = run_pass(adjoint=adjoint, guide=guide)
    guide['info'].update(observability=observability, dual_iters=dual_iters)
    return guide


def should_stop_lags(weights, stop_tol):
    """Half-window decay estimate. A zero tolerance requests the full horizon."""
    mid = len(weights) // 2
    first = sum(weights[:mid])
    return stop_tol > 0 and first > 0 and (sum(weights[mid:]) / first) ** 2 <= stop_tol


def trajectories(states, advance, *, max_lags, stop_tol):
    """Advance the ensemble one lag at a time on the integrator's sampling grid.

    Each step returns a new state, cut marginals, and a tail weight. Collect
    all samples at a given lag before testing the ensemble stopping criterion.
    """
    history = []
    for _ in range(max_lags):
        weight = 0.0
        for i, state in enumerate(states):
            state, marginals, signal = advance(*state)
            states[i] = state
            yield state, marginals
            if stop_tol > 0:
                weight += float(signal)
        if stop_tol > 0:
            history.append(weight)
            if should_stop_lags(history, stop_tol):
                break

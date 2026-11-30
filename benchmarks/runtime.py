"""Run metadata, atomic checkpoints and finite pilot grids for benchmark entry points."""
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import math
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
import time

import jax
import numpy as np


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as tmp:
        try:
            np.savez(tmp, **arrays)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def provenance():
    import tnbt

    root = Path(tnbt.__file__).resolve().parent.parent
    revision = os.environ.get('TNBT_REVISION')
    if not revision and (root / '.git').exists():
        try:
            git = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True)
        except OSError:
            revision = None
        else:
            revision = git.stdout.strip() if git.returncode == 0 else None
    return dict(solver_path=str(root / 'tnbt'), revision=revision or None,
                jax_version=jax.__version__, device=jax.devices()[0].device_kind)


def guide_times(duration_fs, step_fs, samples):
    if duration_fs < 0 or step_fs <= 0 or samples < 0:
        raise ValueError('Guide duration and sample count must be nonnegative and step must be positive.')
    steps = int(np.floor(np.nextafter(duration_fs / step_fs, np.inf)))
    if samples == 1 and steps:
        raise ValueError('A nonzero guide window requires at least two samples.')
    count = min(samples or steps + 1, steps + 1)
    return (np.rint(np.linspace(0, steps, count)).astype(int) * step_fs).tolist()


class _DispatchCost(jax.core.Trace):
    """Count the actual top-level dispatches; price each distinct program once."""
    def __init__(self, parent):
        super().__init__()
        self.parent = parent
        self.programs = Counter()
        self.other = Counter()

    def stage_value(self, value):
        return value

    def process_primitive(self, primitive, args, params, /):
        from jax.extend import core
        with core.set_current_trace(self.parent):
            if primitive.name in ('jit', 'pjit'):
                self.programs[params['jaxpr']] += 1
            else:
                self.other[primitive.name] += 1
            return primitive.bind(*args, **params)

    def process_custom_jvp_call(self, prim, fun, jvp, args, /, **params):
        return fun.call_wrapped(*args)

    def process_custom_vjp_call(self, prim, fun, fwd, bwd, args, /, **params):
        return fun.call_wrapped(*args)


def _program_costs(programs):
    """Real-operation model for contractions and dense decompositions.

    A multiply-add costs 2 (complex 8). Static scans include all trips. A
    conditional takes its largest-cost branch. Data-dependent while loops
    and opaque calls have no assigned cost and are counted separately.
    """
    from jax.extend import core

    @lru_cache(None)
    def cost(program):
        flops, dots, unknown = 0., 0., 0
        for eq in program.eqns:
            name = eq.primitive.name
            p = eq.params
            nested = list(core.jaxprs_in_params(p))
            if name == 'while':
                unknown += 1
            elif name == 'custom_linear_solve':
                solve_cost = cost(p['jaxprs'].solve.jaxpr)
                flops += solve_cost[0]
                dots += solve_cost[1]
                unknown += solve_cost[2]
            elif nested:
                parts = [cost(j) for j in nested]
                subtotal = max(parts) if name == 'cond' else tuple(map(sum, zip(*parts)))
                n = p['length'] if name == 'scan' else 1
                flops += n * subtotal[0]
                dots += n * subtotal[1]
                unknown += n * subtotal[2]
            elif name == 'dot_general':
                a = eq.invars[0].aval
                out = eq.outvars[0].aval
                k = math.prod(a.shape[i] for i in p['dimension_numbers'][0][0])
                work = math.prod(out.shape) * k * (8 if out.dtype.kind == 'c' else 2)
                flops += work
                dots += work
            elif name == 'ormqr':
                # Apply each stored reflector on a successively shorter axis of C.
                c = eq.invars[2].aval
                length, count = c.shape[-2:] if p['left'] else c.shape[-2:][::-1]
                k = eq.invars[1].aval.shape[-1]
                work = 4 * count * (k * length - k * (k - 1) / 2) * math.prod(c.shape[:-2])
                flops += (4 if c.dtype.kind == 'c' else 1) * work
            elif name in ('qr', 'geqrf', 'svd', 'eigh', 'lu', 'cholesky', 'triangular_solve'):
                a = eq.invars[0].aval
                m, n = sorted(a.shape[-2:], reverse=True)
                if name == 'triangular_solve':
                    work = n * math.prod(eq.invars[1].aval.shape)
                else:
                    work = {'qr': 4*m*n*n - 4*n**3/3, 'geqrf': 2*m*n*n - 2*n**3/3,
                            'svd': 6*m*n*n + 20*n**3,
                            'eigh': 9*n**3, 'lu': m*n*n - n**3/3,
                            'cholesky': n**3/3}[name] * math.prod(a.shape[:-2])
                flops += (4 if a.dtype.kind == 'c' else 1) * work
            elif 'callback' in name or name in ('ffi_call', 'custom_call'):
                unknown += 1
        return flops, dots, unknown

    totals = [0., 0., 0]
    for program, calls in programs.items():
        for i, value in enumerate(cost(program.jaxpr)):
            totals[i] += calls * value
    cost.cache_clear()
    return totals


@contextmanager
def measure():
    """Synchronized elapsed time. TNBT_COUNT_FLOPS=1 enables arithmetic estimates."""
    from jax.extend import core
    result = {}
    counting = os.environ.get('TNBT_COUNT_FLOPS') == '1'
    with core.take_current_trace() if counting else nullcontext() as parent:
        meter = _DispatchCost(parent) if counting else None
        with core.set_current_trace(meter) if counting else nullcontext():
            start = time.perf_counter()
            try:
                yield result
            finally:
                jax.effects_barrier()
                result['wall_s'] = time.perf_counter() - start
        if meter is not None:
            work, dots, unknown = _program_costs(meter.programs)
            result.update(cost_model='JAX contractions and dense decompositions', flops_estimate=work,
                          contraction_flops=dots, opaque_regions=int(unknown),
                          unattributed_calls=dict(meter.other), priced_dispatches=sum(meter.programs.values()))

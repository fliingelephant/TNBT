"""Run metadata, atomic checkpoints and finite pilot grids for benchmark entry points."""
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import lru_cache, partial
import hashlib
import json
import math
import os
from pathlib import Path
import platform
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


@lru_cache(maxsize=1)
def cpu_resources():
    """Record the hardware and CPU affinity of the process doing the numerical work."""
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
    assigned = os.environ.get('SLURM_CPUS_PER_TASK')
    if platform.system() == 'Darwin':
        model = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
        physical = int(subprocess.check_output(['sysctl', '-n', 'hw.physicalcpu'], text=True))
    elif Path('/proc/cpuinfo').is_file():
        processors = [dict(line.split(':', 1) for line in block.splitlines() if ':' in line)
                      for block in Path('/proc/cpuinfo').read_text().strip().split('\n\n')]
        processors = [{k.strip(): v.strip() for k, v in cpu.items()} for cpu in processors]
        allowed = set(affinity) if affinity is not None else None
        visible = [cpu for cpu in processors if allowed is None or int(cpu['processor']) in allowed]
        model = visible[0].get('model name', platform.machine())
        physical = (len({(cpu['physical id'], cpu['core id']) for cpu in visible})
                    if all('core id' in cpu and 'physical id' in cpu for cpu in visible) else None)
    else:
        model, physical = platform.processor() or platform.machine(), None
    logical = len(affinity) if affinity is not None else os.cpu_count()
    return dict(cpu_model=model, cpu_count=physical if physical is not None else logical,
                cpu_count_unit='physical cores' if physical is not None else 'logical CPUs',
                logical_cpus=logical, allocated_cpus=int(assigned) if assigned else None, physical_cores=physical,
                affinity=affinity, hostname=platform.node())


def provenance(*sources):
    import tnbt

    root = Path(tnbt.__file__).resolve().parent.parent
    revision = os.environ.get('TNBT_REVISION')
    state = {}
    if sources and (root / '.git').exists():
        git = ['git', '-C', str(root)]
        head = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()
        if revision and revision != head:
            state['declared_revision'] = revision
        revision = head
        paths = ['tnbt', 'benchmarks/runtime.py', *(str(Path(p).resolve().relative_to(root)) for p in sources)]
        changes = subprocess.check_output([*git, 'status', '--porcelain=v1', '-z', '--no-renames',
                                           '--untracked-files=all', '--', *paths])
        if changes:
            names = subprocess.check_output([*git, 'ls-files', '-z', '--cached', '--others',
                                             '--exclude-standard', '--', *paths]).split(b'\0')
            files = {}
            for name in sorted(set(os.fsdecode(n) for n in names if n)):
                if (root / name).is_file():
                    with (root / name).open('rb') as stream:
                        files[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
            state.update(base_revision=head, source_state='modified worktree', source_files_sha256=files,
                         changed_paths=[os.fsdecode(line[3:]) for line in changes.split(b'\0') if line],
                         worktree_sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())
            revision = None
        else:
            state['source_state'] = 'clean worktree'
    elif not revision and (root / '.git').exists():
        try:
            git = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True)
        except OSError:
            revision = None
        else:
            revision = git.stdout.strip() if git.returncode == 0 else None
    return dict(**cpu_resources(), solver_path=str(root / 'tnbt'), revision=revision or None, **state,
                job_id=os.environ.get('SLURM_JOB_ID'), source_tree=os.environ.get('TNBT_SOURCE_TREE'),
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


_FFI_FLOP_KIND = {
    'tnbt_hh_qr_z128': 'qr',
    'tnbt_hh_qr_large_z128': 'qr',
    'tnbt_hh_qr_r_z128': 'geqrf',
    'tnbt_hh_qr_r_large_z128': 'geqrf',
    'tnbt_svd_left_z128': 'svd',
}


def telemetry():
    """Zero-sync host RSS/HWM and GPU memory snapshot in GiB."""
    gib = 1024.0 ** 3
    rss_kb = hwm_kb = 0
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    rss_kb = int(line.split()[1])
                elif line.startswith('VmHWM:'):
                    hwm_kb = int(line.split()[1])
    except OSError:
        pass
    gpu_cur = gpu_peak = None
    try:
        stats = jax.devices()[0].memory_stats() or {}
        if 'bytes_in_use' in stats:
            gpu_cur = float(stats['bytes_in_use']) / gib
        if 'peak_bytes_in_use' in stats:
            gpu_peak = float(stats['peak_bytes_in_use']) / gib
    except Exception:
        pass
    return dict(
        host_rss_gib=rss_kb * 1024.0 / gib if rss_kb else None,
        host_hwm_gib=hwm_kb * 1024.0 / gib if hwm_kb else None,
        gpu_mem_gib=gpu_cur,
        gpu_peak_gib=gpu_peak,
    )


def _dense_op_flops(kind, a, rhs=None):
    m, n = sorted(a.shape[-2:], reverse=True)
    if kind == 'triangular_solve':
        work = n * math.prod(rhs.shape)
    else:
        work = {'qr': 4*m*n*n - 4*n**3/3, 'geqrf': 2*m*n*n - 2*n**3/3,
                'svd': 6*m*n*n + 20*n**3,
                'eigh': 9*n**3, 'lu': m*n*n - n**3/3,
                'cholesky': n**3/3}[kind] * math.prod(a.shape[:-2])
    return (4 if a.dtype.kind == 'c' else 1) * work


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
                if name == 'cond':
                    priced = max(parts, key=lambda branch: (branch[0], branch[1]))
                    subtotal = priced[0], priced[1], max(branch[2] for branch in parts)
                else:
                    subtotal = tuple(map(sum, zip(*parts)))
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
                rhs = eq.invars[1].aval if name == 'triangular_solve' else None
                flops += _dense_op_flops(name, a, rhs)
            elif name == 'ffi_call' and p.get('target_name') in _FFI_FLOP_KIND:
                flops += _dense_op_flops(_FFI_FLOP_KIND[p['target_name']], eq.invars[0].aval)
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
def measure(*, count_flops=None):
    """Synchronized elapsed time (with JIT compile time separated). TNBT_COUNT_FLOPS=1 enables FLOP estimates."""
    from jax.extend import core
    result = {}
    counting = (os.environ.get('TNBT_COUNT_FLOPS') == '1') if count_flops is None else count_flops
    jit_s = [0.0]

    def _on_compile(event, seconds, **_):
        if event.startswith('/jax/core/compile/'):
            jit_s[0] += float(seconds)

    monitoring_active = hasattr(jax, 'monitoring') and hasattr(jax.monitoring, 'register_event_duration_secs_listener')
    if monitoring_active:
        jax.monitoring.register_event_duration_secs_listener(_on_compile)
    try:
        with core.take_current_trace() if counting else nullcontext() as parent:
            meter = _DispatchCost(parent) if counting else None
            with core.set_current_trace(meter) if counting else nullcontext():
                start = time.perf_counter()
                try:
                    yield result
                finally:
                    jax.effects_barrier()
                    wall = time.perf_counter() - start
                    result['wall_s'] = wall
                    result['jit_compile_s'] = jit_s[0]
                    result['compute_wall_s'] = max(0.0, wall - jit_s[0])
                    tel = telemetry()
                    if tel['host_hwm_gib'] is not None:
                        result['peak_host_rss_gib'] = tel['host_hwm_gib']
                    if tel['gpu_peak_gib'] is not None:
                        result['peak_gpu_gib'] = tel['gpu_peak_gib']
            if meter is not None:
                work, dots, unknown = _program_costs(meter.programs)
                result.update(cost_model='JAX contractions, dense decompositions, and priced CUDA FFI QR/SVD',
                              flops_estimate=work, contraction_flops=dots, opaque_regions=int(unknown),
                              unattributed_calls=dict(meter.other), priced_dispatches=sum(meter.programs.values()))
    finally:
        if monitoring_active:
            jax.monitoring.unregister_event_duration_listener(_on_compile)


def warm_benchmark(run):
    """Run a checkpoint-capable warm-up, time an uninstrumented replay, and count a separate replay.

    run(checkpoints, phase) returns numerical outputs, solver metadata and named phase measurements.
    Each phase must synchronize the arrays it produces before leaving its measurement context.
    """
    unmetered = partial(measure, count_flops=False)
    jax.block_until_ready(run(True, unmetered)[0])
    compiled = Counter()
    def record(event, seconds, **_):
        if event.startswith('/jax/core/compile/'):
            compiled[event.rsplit('/', 1)[-1]] += 1
    jax.monitoring.register_event_duration_secs_listener(record)
    try:
        start = time.perf_counter()
        arrays, info, warm = run(False, unmetered)
        jax.block_until_ready(arrays)
        seconds = time.perf_counter() - start
    finally:
        jax.monitoring.unregister_event_duration_listener(record)
    if compiled:
        raise RuntimeError(f'Warm benchmark incurred JIT work: {dict(compiled)}.')
    counted, _, costs = run(False, partial(measure, count_flops=True))
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-11, atol=2e-12), arrays, counted)
    opaque = sum(c['opaque_regions'] for c in costs.values())
    if opaque:
        raise RuntimeError(f'The run contains {opaque} opaque cost regions.')
    for name, cost in costs.items():
        cost['wall_s'] = warm[name]['wall_s']
    return arrays, info, dict(warm_wall_s=seconds, warm_by_phase_s={k: v['wall_s'] for k, v in warm.items()},
                              jit_in_warm_s=0., flops=sum(c['flops_estimate'] for c in costs.values()),
                              costs=costs, opaque_regions=opaque,
                              cost_scope='Numerical solver from supplied physical inputs. Setup, guide, evolution and readout.')

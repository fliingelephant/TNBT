"""Memory-bounded staging, evolved-shape batch sizing, and reader residency for optical runs."""
import ctypes
import gc
import os
import sys

import jax
import numpy as np


_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024
_MALLOC_TRIM = None


def release_host_memory():
    """Collect freed host buffers and return fragmented Linux glibc heap arenas to the OS."""
    global _MALLOC_TRIM
    gc.collect()
    if _MALLOC_TRIM is None:
        if sys.platform.startswith('linux'):
            try:
                fn = ctypes.CDLL('libc.so.6').malloc_trim
                fn.argtypes = [ctypes.c_size_t]
                fn.restype = ctypes.c_int
                _MALLOC_TRIM = fn
            except (OSError, AttributeError):
                _MALLOC_TRIM = False
        else:
            _MALLOC_TRIM = False
    if _MALLOC_TRIM:
        _MALLOC_TRIM(0)


def _read_stat_key(path, keys):
    try:
        with open(path) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0] in keys:
                    return int(parts[1])
    except (OSError, ValueError):
        pass
    return 0


def _read_cgroup_available_bytes():
    """Return remaining memory under this process's Linux cgroup v2/v1 limits, excluding inactive file cache."""
    roots = []
    try:
        with open('/proc/self/cgroup') as f:
            for line in f:
                parts = line.strip().split(':', 2)
                if len(parts) != 3:
                    continue
                if parts[1] == '':
                    roots.append(('/sys/fs/cgroup', parts[2].lstrip('/'),
                                  'memory.max', 'memory.current', ('inactive_file',)))
                elif 'memory' in parts[1].split(','):
                    roots.append(('/sys/fs/cgroup/memory', parts[2].lstrip('/'),
                                  'memory.limit_in_bytes', 'memory.usage_in_bytes',
                                  ('total_inactive_file', 'inactive_file')))
    except OSError:
        return None
    avail = []
    for base, rel, lim_name, cur_name, cache_keys in roots:
        cur_dir = os.path.normpath(os.path.join(base, rel)) if rel else base
        while True:
            try:
                with open(os.path.join(cur_dir, lim_name)) as f:
                    raw_lim = f.read().strip()
                if raw_lim != 'max':
                    lim = int(raw_lim)
                    if 0 < lim < (1 << 60):
                        with open(os.path.join(cur_dir, cur_name)) as f:
                            cur = int(f.read().strip())
                        reclaim = _read_stat_key(os.path.join(cur_dir, 'memory.stat'), cache_keys)
                        avail.append(max(0, lim - max(0, cur - reclaim)))
            except (OSError, ValueError):
                pass
            if cur_dir == base or os.path.dirname(cur_dir) == cur_dir:
                break
            cur_dir = os.path.dirname(cur_dir)
    return min(avail) if avail else None


def _default_host_reader_budget_bytes(cached_bytes=0):
    """Size host reader cache from remaining job/node memory headroom."""
    headroom = 40 * _GIB
    bounds = []
    cg_avail = _read_cgroup_available_bytes()
    if cg_avail is not None:
        bounds.append(cg_avail + cached_bytes)
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    bounds.append(int(line.split()[1]) * 1024 + cached_bytes)
                    break
    except OSError:
        pass
    rss = _read_stat_key('/proc/self/status', ('VmRSS:',)) * 1024
    slurm_mb = os.environ.get('SLURM_MEM_PER_NODE')
    slurm_lim = None
    if slurm_mb and slurm_mb.isdigit() and int(slurm_mb) > 0:
        slurm_lim = int(slurm_mb) * _MIB
    else:
        per_cpu = os.environ.get('SLURM_MEM_PER_CPU')
        cpus = os.environ.get('SLURM_CPUS_PER_TASK')
        if per_cpu and per_cpu.isdigit() and int(per_cpu) > 0 and cpus and cpus.isdigit() and int(cpus) > 0:
            slurm_lim = int(per_cpu) * int(cpus) * _MIB
    if slurm_lim is not None:
        bounds.append(max(0, slurm_lim - max(0, rss - cached_bytes)))
    if not bounds:
        return 100 * _GIB
    return max(0, min(bounds) - headroom)


def _budget_bytes(env_name, default_gb, explicit=None):
    if explicit is not None:
        return max(0, int(explicit))
    raw = os.environ.get(env_name)
    if raw:
        return max(0, int(float(raw) * 1e9))
    if callable(default_gb):
        return max(0, int(default_gb()))
    return max(0, int(default_gb * 1e9))


def _default_gpu_reader_budget_bytes(reserve_bytes=0):
    """Max GPU VRAM for resident detector banks after reserving waiting workspace and allocator headroom."""
    try:
        stats = jax.devices()[0].memory_stats() or {}
        limit = int(stats.get('bytes_limit', 0))
        if limit > 0:
            return max(0, int(0.85 * limit) - int(reserve_bytes))
    except Exception:
        pass
    return max(0, 32 * _GIB - int(reserve_bytes))


def tree_nbytes(tree):
    """Total byte footprint of all array leaves in a pytree."""
    return sum(int(getattr(x, 'nbytes', 0)) for x in jax.tree.leaves(tree))


def balanced_ranges(count, max_chunk):
    """Partition `count` items into balanced `(start, stop)` slices of at most `max_chunk` items."""
    step_cap = max(1, int(max_chunk))
    n_chunks = (count + step_cap - 1) // step_cap
    step = (count + n_chunks - 1) // n_chunks
    return [(start, min(count, start + step)) for start in range(0, count, step)]


def _default_pilot_workspace_bytes():
    """Peak GPU VRAM cap for batched pilot evolution (~55% of usable limit, leaving headroom for guides/XLA)."""
    try:
        stats = jax.devices()[0].memory_stats() or {}
        limit = int(stats.get('bytes_limit', 0))
        if limit > 0:
            return max(4 * _GIB, min(40 * _GIB, int(0.55 * limit)))
    except Exception:
        pass
    return 40 * _GIB


def pilot_batch_limit(material, sample_states, target_ranks, budget_bytes=None):
    """Maximum simultaneous pilot trajectories fitting inside the GPU workspace budget."""
    ws_sizer = getattr(material, 'pilot_workspace_bytes', None)
    if budget_bytes is None and not os.environ.get('TNBT_GPU_BATCH_BUDGET_GB') and ws_sizer is not None:
        budget = _budget_bytes('TNBT_GPU_PILOT_WORKSPACE_GB', _default_pilot_workspace_bytes)
        measure = lambda st: ws_sizer(st, target_ranks)
    else:
        budget = _budget_bytes('TNBT_GPU_BATCH_BUDGET_GB', 3.5, budget_bytes)
        sizer = getattr(material, 'state_bytes', None)
        measure = (lambda st: sizer(st, target_ranks)) if sizer is not None else tree_nbytes
    per_state = max(measure(st) for st in sample_states)
    return max(1, int(budget // max(1, per_state)))


class ReaderBank:
    """Lifecycle and residency controller for (readout, sector) detector banks.

    During preparation, persists built detector banks to checkpoint storage and
    evicts GPU banks from host RAM so later pilot trajectories do not compete with
    saved readers. Before production observation, chooses GPU residency (when
    within headroom), host caching with synchronous per-reader or t3-tiled GPU
    streaming, or bounded single-bank disk streaming.
    """

    def __init__(self, products, material, *, on_gpu, resident_budget_bytes=None,
                 tile_budget_bytes=None, host_budget_bytes=None):
        self.products = products
        self.material = material
        self.on_gpu = on_gpu
        self.ensemble_ndim = len(getattr(material, 'ensemble_shape', ()))
        self._explicit_resident_budget = resident_budget_bytes
        self.resident_budget = _budget_bytes(
            'TNBT_GPU_READER_BUDGET_GB', _default_gpu_reader_budget_bytes, resident_budget_bytes)
        self.tile_budget = _budget_bytes('TNBT_GPU_READER_TILE_GB', 12.0, tile_budget_bytes)
        self._explicit_host_budget = host_budget_bytes
        self.host_budget = _budget_bytes('TNBT_HOST_READER_BUDGET_GB', _default_host_reader_budget_bytes, host_budget_bytes)
        self._store = {}
        self._sizes = {}
        self._verified = set()
        self._gpu_resident = False

    def _name(self, key):
        j, sector = key
        return f'detector-{j}-{sector}'

    def _t3_len(self, reader):
        fn = getattr(self.material, 'detectors_len', None)
        return fn(reader) if fn is not None else int(reader.shape[self.ensemble_ndim])

    def _slice_t3(self, reader, start, stop):
        fn = getattr(self.material, 'slice_detectors', None)
        if fn is not None:
            return fn(reader, start, stop)
        return reader[(slice(None),) * self.ensemble_ndim + (slice(start, stop),)]

    def exists(self, key):
        if key in self._store or key in self._verified:
            return True
        if self.products.exists(self._name(key)):
            self._verified.add(key)
            return True
        return False

    def put(self, key, value):
        """Persist a built detector bank; evict from RAM on GPU when backed by disk."""
        self.products.save(self._name(key), value)
        self._sizes[key] = tree_nbytes(value)
        self._verified.add(key)
        if self.on_gpu and self.products.directory is not None:
            self._store.pop(key, None)
        else:
            self._store[key] = value

    def prepare_production(self, keys, *, reserve_bytes=0):
        """Choose GPU residency, host caching, or bounded disk streaming before waiting."""
        keys = list(keys)
        if not keys:
            return
        if not self.on_gpu:
            for key in keys:
                if key not in self._store:
                    self._store[key] = self.products.result(self._name(key), stage_host=False)
            return

        for key in keys:
            if key not in self._sizes:
                self._sizes[key] = (tree_nbytes(self._store[key]) if key in self._store
                                    else self.products.size(self._name(key)))

        # Reclaim freed host-staged pilot heaps before measuring remaining RAM headroom.
        release_host_memory()
        self.resident_budget = _budget_bytes(
            'TNBT_GPU_READER_BUDGET_GB', lambda: _default_gpu_reader_budget_bytes(reserve_bytes),
            self._explicit_resident_budget)
        already_cached = 0 if self._gpu_resident else sum(self._sizes[k] for k in keys if k in self._store)
        self.host_budget = _budget_bytes(
            'TNBT_HOST_READER_BUDGET_GB', lambda: _default_host_reader_budget_bytes(already_cached),
            self._explicit_host_budget)
        total_bytes = sum(self._sizes[k] for k in keys)
        if total_bytes <= self.resident_budget:
            for key in keys:
                bank = self._store.pop(key, None)
                # Decode disk leaves directly to device when not in host memory to avoid 2x host peak.
                self._store[key] = (self.products.result(self._name(key), stage_host=False)
                                    if bank is None else jax.device_put(bank))
                del bank
            self._gpu_resident = True
        elif total_bytes <= self.host_budget or self.products.directory is None:
            for key in keys:
                if key not in self._store:
                    bank = self.products.result(self._name(key), stage_host=True)
                    self._sizes[key] = tree_nbytes(bank)
                    self._store[key] = bank
            self._gpu_resident = False
        else:
            # Keep as many banks cached in host RAM as fit while reserving room for one streamed bank.
            reserve = max(self._sizes[k] for k in keys)
            keep_limit = max(0, self.host_budget - reserve)
            kept = {}
            used = 0
            for key in keys:
                sz = self._sizes[key]
                if used + sz <= keep_limit:
                    bank = self._store.pop(key, None)
                    if bank is None:
                        bank = self.products.result(self._name(key), stage_host=True)
                        self._sizes[key] = tree_nbytes(bank)
                    kept[key] = bank
                    used += self._sizes[key]
            self._store.clear()
            self._store.update(kept)
            self._gpu_resident = False

    def read(self, key, kets, *, batched, width):
        """Evaluate all kets against one (readout, sector) bank with bounded device memory."""
        def eval_kets(dev_reader):
            return {
                tag: (row[..., :width, :] if batched else row[..., None, :])
                for tag, z in kets
                for row in (self.material.read(dev_reader, z, batched=batched),)
            }

        if self._gpu_resident:
            # Sync each bank to host so multiple (readout, sector) contractions cannot pile up on device.
            return jax.device_get(eval_kets(self._store[key]))

        reader = self._store.get(key)
        ephemeral = reader is None
        if ephemeral:
            reader = self.products.result(self._name(key), stage_host=self.on_gpu)
            self._sizes[key] = tree_nbytes(reader)
        try:
            if not self.on_gpu:
                return eval_kets(reader)
            nbytes = self._sizes.get(key) or tree_nbytes(reader)
            if nbytes <= self.tile_budget or self._t3_len(reader) <= 1:
                gpu_reader = jax.device_put(reader)
                try:
                    return jax.device_get(eval_kets(gpu_reader))
                finally:
                    del gpu_reader
            n_t3 = self._t3_len(reader)
            max_step = max(1, (n_t3 * self.tile_budget) // max(1, nbytes))
            pieces = {tag: [] for tag, _ in kets}
            for start, stop in balanced_ranges(n_t3, max_step):
                tile = self._slice_t3(reader, start, stop)
                gpu_tile = jax.device_put(tile)
                try:
                    for tag, val in jax.device_get(eval_kets(gpu_tile)).items():
                        pieces[tag].append(val)
                finally:
                    del gpu_tile, tile
            return {tag: np.concatenate(vals, axis=-1) for tag, vals in pieces.items()}
        finally:
            if ephemeral:
                del reader

    def read_many(self, key, kets, *, batched, width):
        """Evaluate multiple (tag, roots, arms, conj_ket) items against one bank in one fused call."""
        def eval_kets(dev_reader):
            rows = self.material.read_many(
                dev_reader, [(r, a, c) for _, r, a, c in kets], batched=batched)
            return {
                tag: (row[..., :width, :] if batched else row[..., None, :])
                for (tag, _, _, _), row in zip(kets, rows, strict=True)
            }

        if self._gpu_resident:
            return jax.device_get(eval_kets(self._store[key]))

        reader = self._store.get(key)
        ephemeral = reader is None
        if ephemeral:
            reader = self.products.result(self._name(key), stage_host=self.on_gpu)
            self._sizes[key] = tree_nbytes(reader)
        try:
            if not self.on_gpu:
                return eval_kets(reader)
            nbytes = self._sizes.get(key) or tree_nbytes(reader)
            if nbytes <= self.tile_budget or self._t3_len(reader) <= 1:
                gpu_reader = jax.device_put(reader)
                try:
                    return jax.device_get(eval_kets(gpu_reader))
                finally:
                    del gpu_reader
            n_t3 = self._t3_len(reader)
            max_step = max(1, (n_t3 * self.tile_budget) // max(1, nbytes))
            pieces = {tag: [] for tag, _, _, _ in kets}
            for start, stop in balanced_ranges(n_t3, max_step):
                tile = self._slice_t3(reader, start, stop)
                gpu_tile = jax.device_put(tile)
                try:
                    for tag, val in jax.device_get(eval_kets(gpu_tile)).items():
                        pieces[tag].append(val)
                finally:
                    del gpu_tile, tile
            return {tag: np.concatenate(vals, axis=-1) for tag, vals in pieces.items()}
        finally:
            if ephemeral:
                del reader

    def release(self):
        self._store.clear()
        self._sizes.clear()
        self._verified.clear()
        self._gpu_resident = False
        if self.on_gpu:
            release_host_memory()

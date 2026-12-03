"""Memory-bounded staging, evolved-shape batch sizing, and reader residency for optical runs."""
import os

import jax
import numpy as np


def _default_host_reader_budget_bytes():
    """Size host reader cache from node/Slurm memory headroom instead of a fixed ceiling."""
    headroom = 40_000_000_000
    slurm_mb = os.environ.get('SLURM_MEM_PER_NODE')
    if slurm_mb and slurm_mb.isdigit():
        return max(16_000_000_000, int(slurm_mb) * 1_000_000 - headroom)
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    avail_kb = int(line.split()[1])
                    return max(16_000_000_000, avail_kb * 1024 - headroom)
    except OSError:
        pass
    return 100_000_000_000


def _budget_bytes(env_name, default_gb, explicit=None):
    if explicit is not None:
        return max(1, int(explicit))
    raw = os.environ.get(env_name)
    if raw:
        return max(1, int(float(raw) * 1e9))
    if callable(default_gb):
        return max(1, int(default_gb()))
    return max(1, int(default_gb * 1e9))


def tree_nbytes(tree):
    """Total byte footprint of all array leaves in a pytree."""
    return sum(int(getattr(x, 'nbytes', 0)) for x in jax.tree.leaves(tree))


def balanced_ranges(count, max_chunk):
    """Partition `count` items into balanced `(start, stop)` slices of at most `max_chunk` items."""
    step_cap = max(1, int(max_chunk))
    n_chunks = (count + step_cap - 1) // step_cap
    step = (count + n_chunks - 1) // n_chunks
    return [(start, min(count, start + step)) for start in range(0, count, step)]


def pilot_batch_limit(material, sample_states, target_ranks, budget_bytes=None):
    """Maximum simultaneous pilot trajectories fitting inside the GPU workspace budget."""
    budget = _budget_bytes('TNBT_GPU_BATCH_BUDGET_GB', 14.0, budget_bytes)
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
        self.resident_budget = _budget_bytes('TNBT_GPU_READER_BUDGET_GB', 32.0, resident_budget_bytes)
        self.tile_budget = _budget_bytes('TNBT_GPU_READER_TILE_GB', 12.0, tile_budget_bytes)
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

    def prepare_production(self, keys):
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
            self._store.clear()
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
            # Bank stays resident; outer stream_measurements syncs all results once per t2 step.
            return eval_kets(self._store[key])

        reader = self._store.get(key)
        ephemeral = reader is None
        if ephemeral:
            reader = self.products.result(self._name(key), stage_host=self.on_gpu)
            self._sizes[key] = tree_nbytes(reader)
        try:
            if not self.on_gpu:
                return eval_kets(reader)
            nbytes = self._sizes.get(key) or tree_nbytes(reader)
            n_t3 = self._t3_len(reader)
            if nbytes <= self.tile_budget or n_t3 <= 1:
                gpu_reader = jax.device_put(reader)
                try:
                    return jax.device_get(eval_kets(gpu_reader))
                finally:
                    del gpu_reader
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

    def release(self):
        self._store.clear()
        self._sizes.clear()
        self._verified.clear()
        self._gpu_resident = False

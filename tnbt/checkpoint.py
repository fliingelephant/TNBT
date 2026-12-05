"""Atomic, data-only checkpoints for optical measurements and their material cursors."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from shutil import rmtree
from tempfile import NamedTemporaryFile

import numpy as np

_FORMAT = 2


class OpticalCheckpoint:
    """A single committed measurement cursor identified by the experiment fingerprint."""

    def __init__(self, path, key):
        self.path = Path(path)
        self.key = key

    @contextmanager
    def locked(self):
        """Hold a POSIX writer lock across reading chunks, advancing and committing."""
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_name(self.path.name + '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    def save(self, payload):
        arrays = []
        indices = {}

        def encode(x):
            if isinstance(x, np.generic):
                x = x.item()
            if isinstance(x, complex):
                return ['complex', [x.real, x.imag]]
            if isinstance(x, dict):
                return ['dict', [[encode(k), encode(v)] for k, v in x.items()]]
            if isinstance(x, (list, tuple)):
                return ['tuple' if isinstance(x, tuple) else 'list', [encode(v) for v in x]]
            if x is None or isinstance(x, (str, int, float, bool)):
                return x
            if id(x) not in indices:
                a = x if hasattr(x, 'dtype') else np.asarray(x)
                if np.dtype(a.dtype).hasobject:
                    raise TypeError(f'Unsupported optical checkpoint value: {type(x).__name__}')
                indices[id(x)] = len(arrays)
                arrays.append(a)
            return ['array', indices[id(x)]]

        manifest = json.dumps([_FORMAT, self.key, encode(payload)], separators=(',', ':'), allow_nan=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as tmp:
            try:
                np.savez(tmp, *arrays, manifest=manifest)
                tmp.flush()
                os.fsync(tmp.fileno())
                tmp.close()
                os.replace(tmp.name, self.path)
                directory = os.open(self.path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            finally:
                Path(tmp.name).unlink(missing_ok=True)

    def clear(self):
        self.path.unlink(missing_ok=True)

    def _read_manifest(self, data):
        version, key, tree = json.loads(str(data['manifest']))
        if version != _FORMAT or key != self.key:
            raise ValueError('Checkpoint belongs to a different optical calculation or format.')
        return tree

    def matches(self):
        """Verify that this checkpoint exists and matches the current experiment key without loading arrays."""
        try:
            archive = np.load(self.path, allow_pickle=False)
        except FileNotFoundError:
            return False
        with archive as data:
            self._read_manifest(data)
            return True

    def load(self, *, array=np.asarray):
        try:
            archive = np.load(self.path, allow_pickle=False)
        except FileNotFoundError:
            return None
        with archive as data:
            tree = self._read_manifest(data)

            arrays = {}

            def decode(node):
                if not isinstance(node, list):
                    return node
                kind, item = node
                if kind == 'complex':
                    return complex(*item)
                if kind == 'array':
                    if item not in arrays:
                        arrays[item] = array(data[f'arr_{item}'])
                    return arrays[item]
                if kind == 'dict':
                    return {decode(k): decode(v) for k, v in item}
                if kind == 'tuple':
                    return tuple(decode(v) for v in item)
                if kind == 'list':
                    return [decode(v) for v in item]
                raise ValueError(f'Unknown optical checkpoint field: {kind}')
            return decode(tree)


class OpticalPreparation:
    """Recover fitted guides, readers and sampled material trajectories under the experiment lock."""

    def __init__(self, directory, key, material, stride):
        self.directory = None if directory is None else Path(directory)
        self.key = key
        self.material = material
        self.stride = stride

    def path(self, name):
        return None if self.directory is None else self.directory / f'{name}.npz'

    def size(self, name):
        target = self.path(name)
        if target is None:
            raise FileNotFoundError(f'Missing prepared optical result {name}.')
        return target.stat().st_size

    def exists(self, name):
        target = self.path(name)
        return False if target is None else OpticalCheckpoint(target, self.key).matches()

    def has_cursor(self, name):
        """Return True if an unchunked or chunked trajectory cursor exists under `name`."""
        if self.directory is None:
            return False
        base = self.directory / name
        return (base / 'cursor.npz').exists() or any(base.glob('chunks-*/cursor.npz'))

    def load(self, name, *, stage_host=False):
        target = self.path(name)
        if target is None:
            return None
        stored = OpticalCheckpoint(target, self.key).load(
            array=np.asarray if stage_host else self.material.restore_array)
        return None if stored is None else stored['result']

    def save(self, name, value):
        target = self.path(name)
        if target is not None:
            OpticalCheckpoint(target, self.key).save(dict(result=value))

    def result(self, name, compute=None, *, stage_host=False):
        stored = self.load(name, stage_host=stage_host)
        if stored is not None:
            return stored
        if compute is None:
            raise FileNotFoundError(f'Missing prepared optical result {name}.')
        value = compute()
        self.save(name, value)
        return value

    def evolve(self, name, seed, steps, ranks, *, stage_host=False, **options):
        """Persist requested closed frames once and the latest open integrator cursor."""
        def _host(tree):
            import jax
            return jax.tree.map(lambda x: np.asarray(x) if isinstance(x, jax.Array) else x, tree)

        if self.directory is None:
            if stage_host:
                return {t: _host(state) for t, state, _ in self.material.stream(
                    seed, steps, ranks, **options)}
            return self.material.evolve(seed, steps, ranks, **options)
        requested = frozenset(steps)
        end = max(requested)
        directory = self.directory / name
        head = OpticalCheckpoint(directory / 'cursor.npz', self.key)
        restore = self.material.restore_array
        frame_restore = np.asarray if stage_host else restore
        progress = head.load(array=restore)
        blocks = progress['blocks'] if progress else 0
        frames = {}
        for i in range(blocks):
            frames.update(OpticalCheckpoint(directory / f'frames-{i}.npz', self.key).load(array=frame_restore))
        if progress and progress['done']:
            return frames

        boundaries = set(range(self.stride, end, self.stride)) | {end}
        resume = progress.pop('resume', None) if progress else None
        pending = {}
        if getattr(self.material, 'supports_cursor_steps', False):
            trajectory = self.material.stream(seed, sorted(requested), ranks, resume=resume,
                                              cursor_steps=sorted(boundaries - requested), **options)
        else:
            trajectory = self.material.stream(seed, sorted(requested | boundaries), ranks,
                                              resume=resume, **options)
        del resume
        for t, state, cursor in trajectory:
            if t in requested:
                saved = _host(state) if stage_host else state
                frames[t] = pending[t] = saved
            if t in boundaries:
                if pending:
                    OpticalCheckpoint(directory / f'frames-{blocks}.npz', self.key).save(pending)
                    blocks += 1
                    pending.clear()
                head.save(dict(blocks=blocks, done=t == end, resume=None if t == end else cursor))
            state = cursor = None
        return frames

    def clear(self, name=None):
        if self.directory is not None:
            path = self.directory if name is None else self.directory / name
            if path.is_dir():
                rmtree(path)

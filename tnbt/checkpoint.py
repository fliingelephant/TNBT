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

    def load(self, *, array=np.asarray):
        try:
            archive = np.load(self.path, allow_pickle=False)
        except FileNotFoundError:
            return None
        with archive as data:
            version, key, tree = json.loads(str(data['manifest']))
            if version != _FORMAT or key != self.key:
                raise ValueError('Checkpoint belongs to a different optical calculation or format.')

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

    def result(self, name, compute=None):
        file = None
        if self.directory is not None:
            file = OpticalCheckpoint(self.directory / f'{name}.npz', self.key)
            stored = file.load(array=self.material.restore_array)
            if stored is not None:
                return stored['result']
        if compute is None:
            raise FileNotFoundError(f'Missing prepared optical result {name}.')
        value = compute()
        if file is not None:
            file.save(dict(result=value))
        return value

    def evolve(self, name, seed, steps, ranks, **options):
        """Persist requested closed frames once and the latest open integrator cursor."""
        if self.directory is None:
            return self.material.evolve(seed, steps, ranks, **options)
        requested = frozenset(steps)
        end = max(requested)
        directory = self.directory / name
        head = OpticalCheckpoint(directory / 'cursor.npz', self.key)
        restore = self.material.restore_array
        progress = head.load(array=restore)
        blocks = progress['blocks'] if progress else 0
        frames = {}
        for i in range(blocks):
            frames.update(OpticalCheckpoint(directory / f'frames-{i}.npz', self.key).load(array=restore))
        if progress and progress['done']:
            return frames

        # A sparse pilot can span many hours between requested samples. Closing
        # the state at a cursor boundary leaves the open Strang evolution intact.
        boundaries = set(range(self.stride, end, self.stride)) | {end}
        cursor = progress['resume'] if progress else None
        pending = {}
        for t, state, cursor in self.material.stream(seed, sorted(requested | boundaries), ranks,
                                                     resume=cursor, **options):
            if t in requested:
                frames[t] = pending[t] = state
            if t in boundaries:
                if pending:
                    OpticalCheckpoint(directory / f'frames-{blocks}.npz', self.key).save(pending)
                    blocks += 1
                    pending.clear()
                head.save(dict(blocks=blocks, done=t == end, resume=None if t == end else cursor))
        return frames

    def clear(self, name=None):
        if self.directory is not None:
            path = self.directory if name is None else self.directory / name
            if path.is_dir():
                rmtree(path)

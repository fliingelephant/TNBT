"""Atomic, data-only checkpoints for optical measurements and their material cursors."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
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
                a = np.asarray(x)
                if a.dtype.hasobject:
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

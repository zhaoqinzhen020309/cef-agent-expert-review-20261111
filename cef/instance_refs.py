"""Lossless matrix references for task and probe artifacts."""
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

from .store import canonical
from .task_tools import _atomic


KEYS = ('distance_matrix', 'processing_times')
REFS = 'matrix_references'


def _array_hash(matrix):
    return hashlib.sha256(np.ascontiguousarray(matrix, dtype='<f8')).hexdigest()


def freeze_instance(instance, store, *, npz_path=None):
    """Reference the original NPZ or store one exact copy of an inline matrix."""
    compact = dict(instance)
    references = {}
    for key in KEYS:
        if key not in compact:
            continue
        matrix = compact.pop(key)
        shape = [len(matrix), len(matrix[0]) if len(matrix) else 0]
        if npz_path is not None:
            reference = dict(format='npz_float64', path=str(Path(npz_path).resolve()),
                             sha256=_array_hash(matrix))
        else:
            raw = canonical(matrix).encode('utf-8')
            digest = hashlib.sha256(raw).hexdigest()
            path = Path(store).resolve() / (digest + '.json.zlib')
            if not path.is_file():
                _atomic(path, zlib.compress(raw, level=1))
            reference = dict(format='zlib_json', path=str(path), sha256=digest)
        references[key] = dict(reference, shape=shape)
    if references:
        compact[REFS] = references
    return compact


def load_instance(instance):
    """Check referenced content; legacy inline matrices pass through unchanged."""
    material = dict(instance)
    for key, reference in material.pop(REFS, {}).items():
        if reference['format'] == 'npz_float64':
            with np.load(reference['path'], allow_pickle=False) as file:
                array = np.asarray(file[key], dtype=float)
            digest = _array_hash(array)
            matrix = array.tolist()
        elif reference['format'] == 'zlib_json':
            raw = zlib.decompress(Path(reference['path']).read_bytes())
            digest = hashlib.sha256(raw).hexdigest()
            matrix = json.loads(raw)
        else:
            raise ValueError('unknown matrix reference format')
        if digest != reference['sha256'] or matrix_shape({key: matrix}, key) != reference['shape']:
            raise ValueError('matrix reference identity changed: ' + reference['path'])
        material[key] = matrix
    return material


def matrix_shape(instance, key):
    reference = instance.get(REFS, {}).get(key)
    if reference is not None:
        return reference['shape']
    matrix = instance.get(key, [])
    return [len(matrix), len(matrix[0]) if len(matrix) else 0]

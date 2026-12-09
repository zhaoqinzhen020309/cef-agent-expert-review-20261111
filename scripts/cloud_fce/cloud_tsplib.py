"""Load portable, hash-bound TSPLIB EUC_2D input in its original integer metric."""

import hashlib
from pathlib import Path, PurePosixPath

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or '\\' in value or ':' in value:
        raise ValueError('benchmark path must be project-relative')
    target = ROOT.joinpath(*path.parts)
    if not target.resolve().is_relative_to(ROOT):
        raise ValueError('benchmark path leaves the project')
    return target


def read_matrix(text, dimension):
    headers, nodes = {}, {}
    coordinates = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line == 'EOF':
            break
        if line == 'NODE_COORD_SECTION':
            coordinates = True
        elif coordinates:
            index, x, y = line.split()
            index = int(index)
            if index in nodes:
                raise ValueError('duplicate TSPLIB node number')
            nodes[index] = (float(x), float(y))
        else:
            key, sep, value = line.partition(':')
            if not sep:
                parts = line.split(None, 1)
                key, value = parts if len(parts) == 2 else (parts[0], '')
            headers[key.strip()] = value.strip()
    if (headers.get('EDGE_WEIGHT_TYPE') != 'EUC_2D' or int(headers.get('DIMENSION', -1)) != dimension
            or sorted(nodes) != list(range(1, dimension + 1))):
        raise ValueError('invalid TSPLIB EUC_2D dimensions or node numbering')
    points = np.asarray([nodes[i] for i in range(1, dimension + 1)], dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError('nonfinite TSPLIB coordinates')
    delta = points[:, None, :] - points[None, :, :]
    return np.floor(np.sqrt(np.sum(delta ** 2, axis=2)) + 0.5)


def matrix_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype='<u4').tobytes()).hexdigest()


def file_hash(value):
    return hashlib.sha256(project_path(value).read_bytes()).hexdigest()


def load_matrix(row):
    raw = project_path(row['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row['sha256']:
        raise ValueError('TSPLIB coordinate hash mismatch: ' + row['id'])
    matrix = read_matrix(raw.decode('utf-8'), row['n'])
    if matrix_hash(matrix) != row['matrix_sha256']:
        raise ValueError('TSPLIB integer matrix hash mismatch: ' + row['id'])
    return matrix

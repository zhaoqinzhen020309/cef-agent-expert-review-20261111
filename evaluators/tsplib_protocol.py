from __future__ import annotations

import math
from pathlib import Path

import numpy as np


TSPLIB29_INSTANCES = (
    "eil51.tsp",
    "berlin52.tsp",
    "st70.tsp",
    "eil76.tsp",
    "pr76.tsp",
    "rat99.tsp",
    "rd100.tsp",
    "kroA100.tsp",
    "kroB100.tsp",
    "kroC100.tsp",
    "kroD100.tsp",
    "kroE100.tsp",
    "eil101.tsp",
    "lin105.tsp",
    "pr107.tsp",
    "pr124.tsp",
    "bier127.tsp",
    "ch130.tsp",
    "pr136.tsp",
    "pr144.tsp",
    "ch150.tsp",
    "kroA150.tsp",
    "kroB150.tsp",
    "pr152.tsp",
    "u159.tsp",
    "rat195.tsp",
    "d198.tsp",
    "kroA200.tsp",
    "kroB200.tsp",
)

CANONICAL_OPTIMAL_COSTS = {
    "eil51.tsp": 426.0,
    "berlin52.tsp": 7542.0,
    "st70.tsp": 675.0,
    "eil76.tsp": 538.0,
    "pr76.tsp": 108159.0,
    "rat99.tsp": 1211.0,
    "rd100.tsp": 7910.0,
    "kroA100.tsp": 21282.0,
    "kroB100.tsp": 22141.0,
    "kroC100.tsp": 20749.0,
    "kroD100.tsp": 21294.0,
    "kroE100.tsp": 22068.0,
    "eil101.tsp": 629.0,
    "lin105.tsp": 14379.0,
    "pr107.tsp": 44303.0,
    "pr124.tsp": 59030.0,
    "bier127.tsp": 118282.0,
    "ch130.tsp": 6110.0,
    "pr136.tsp": 96772.0,
    "pr144.tsp": 58537.0,
    "ch150.tsp": 6528.0,
    "kroA150.tsp": 26524.0,
    "kroB150.tsp": 26130.0,
    "pr152.tsp": 73682.0,
    "u159.tsp": 42080.0,
    "rat195.tsp": 2323.0,
    "d198.tsp": 15780.0,
    "kroA200.tsp": 29368.0,
    "kroB200.tsp": 29437.0,
}


_SECTION_NAMES = {
    "NODE_COORD_SECTION",
    "EDGE_WEIGHT_SECTION",
    "DISPLAY_DATA_SECTION",
    "TOUR_SECTION",
    "EOF",
}


def load_tsplib_instance(path: str | Path) -> tuple[np.ndarray, dict[str, object]]:
    source = Path(path)
    header, sections = _read_sections(source)
    dimension = int(header["DIMENSION"])
    edge_weight_type = header.get("EDGE_WEIGHT_TYPE", "EUC_2D").upper()
    if edge_weight_type == "EXPLICIT":
        matrix = _explicit_matrix(
            sections.get("EDGE_WEIGHT_SECTION", []),
            dimension,
            header.get("EDGE_WEIGHT_FORMAT", "FULL_MATRIX").upper(),
        )
    else:
        coordinates = _coordinates(
            sections.get("NODE_COORD_SECTION", []),
            dimension,
        )
        matrix = _coordinate_matrix(coordinates, edge_weight_type)
    return matrix, {
        "name": header.get("NAME", source.stem),
        "dimension": dimension,
        "edge_weight_type": edge_weight_type,
        "edge_weight_format": header.get("EDGE_WEIGHT_FORMAT"),
    }


def load_tsplib_tour(path: str | Path, dimension: int) -> tuple[int, ...]:
    _header, sections = _read_sections(Path(path))
    values = []
    terminated = False
    for line in sections.get("TOUR_SECTION", []):
        for token in line.split():
            value = int(token)
            if value == -1:
                terminated = True
                break
            values.append(value - 1)
        if terminated:
            break
    if len(values) != dimension or set(values) != set(range(dimension)):
        raise ValueError(f"invalid TSPLIB tour in {path}")
    return tuple(values)


def tour_cost(matrix: np.ndarray, tour: tuple[int, ...]) -> float:
    return float(sum(
        matrix[tour[index], tour[(index + 1) % len(tour)]]
        for index in range(len(tour))
    ))


def _read_sections(path: Path) -> tuple[dict[str, str], dict[str, list[str]]]:
    header: dict[str, str] = {}
    sections: dict[str, list[str]] = {}
    current_section: str | None = None
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        marker = line.upper()
        if marker in _SECTION_NAMES:
            if marker == "EOF":
                break
            current_section = marker
            sections.setdefault(marker, [])
            continue
        if current_section is not None:
            sections[current_section].append(line)
            continue
        if ":" in line:
            key, value = line.split(":", 1)
        else:
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            key, value = parts
        header[key.strip().upper()] = value.strip()
    return header, sections


def _coordinates(lines: list[str], dimension: int) -> np.ndarray:
    coordinates = np.zeros((dimension, 2), dtype=float)
    seen = set()
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        index = int(parts[0]) - 1
        if index < 0 or index >= dimension:
            raise ValueError(f"coordinate index out of range: {index + 1}")
        coordinates[index] = (float(parts[1]), float(parts[2]))
        seen.add(index)
    if len(seen) != dimension:
        raise ValueError(
            f"expected {dimension} coordinates, found {len(seen)}"
        )
    return coordinates


def _coordinate_matrix(coordinates: np.ndarray, edge_weight_type: str) -> np.ndarray:
    dimension = len(coordinates)
    matrix = np.zeros((dimension, dimension), dtype=float)
    for first in range(dimension):
        for second in range(first + 1, dimension):
            distance = _coordinate_distance(
                coordinates[first],
                coordinates[second],
                edge_weight_type,
            )
            matrix[first, second] = distance
            matrix[second, first] = distance
    return matrix


def _coordinate_distance(first, second, edge_weight_type: str) -> int:
    dx = float(first[0] - second[0])
    dy = float(first[1] - second[1])
    if edge_weight_type == "EUC_2D":
        return _nint(math.hypot(dx, dy))
    if edge_weight_type == "CEIL_2D":
        return math.ceil(math.hypot(dx, dy))
    if edge_weight_type == "MAN_2D":
        return _nint(abs(dx) + abs(dy))
    if edge_weight_type == "MAX_2D":
        return _nint(max(abs(dx), abs(dy)))
    if edge_weight_type == "ATT":
        raw = math.sqrt((dx * dx + dy * dy) / 10.0)
        rounded = _nint(raw)
        return rounded + 1 if rounded < raw else rounded
    if edge_weight_type == "GEO":
        latitude_first = _geo_radians(float(first[0]))
        longitude_first = _geo_radians(float(first[1]))
        latitude_second = _geo_radians(float(second[0]))
        longitude_second = _geo_radians(float(second[1]))
        cosine = (
            0.5
            * (
                (1.0 + math.cos(longitude_first - longitude_second))
                * math.cos(latitude_first - latitude_second)
                - (1.0 - math.cos(longitude_first - longitude_second))
                * math.cos(latitude_first + latitude_second)
            )
        )
        cosine = min(1.0, max(-1.0, cosine))
        return int(6378.388 * math.acos(cosine) + 1.0)
    raise ValueError(f"unsupported EDGE_WEIGHT_TYPE: {edge_weight_type}")


def _explicit_matrix(lines: list[str], dimension: int, format_name: str) -> np.ndarray:
    values = [float(token) for line in lines for token in line.split()]
    matrix = np.zeros((dimension, dimension), dtype=float)
    position = 0
    if format_name == "FULL_MATRIX":
        expected = dimension * dimension
        if len(values) != expected:
            raise ValueError(f"expected {expected} edge weights, found {len(values)}")
        return np.asarray(values, dtype=float).reshape((dimension, dimension))

    upper = format_name.startswith("UPPER")
    lower = format_name.startswith("LOWER")
    diagonal = "DIAG" in format_name
    if not upper and not lower:
        raise ValueError(f"unsupported EDGE_WEIGHT_FORMAT: {format_name}")
    for row in range(dimension):
        if upper:
            columns = range(row if diagonal else row + 1, dimension)
        else:
            columns = range(0, row + 1 if diagonal else row)
        for column in columns:
            if position >= len(values):
                raise ValueError("EDGE_WEIGHT_SECTION ended early")
            matrix[row, column] = values[position]
            matrix[column, row] = values[position]
            position += 1
    if position != len(values):
        raise ValueError("EDGE_WEIGHT_SECTION contains extra values")
    return matrix


def _geo_radians(value: float) -> float:
    degrees = int(value)
    minutes = value - degrees
    return math.pi * (degrees + 5.0 * minutes / 3.0) / 180.0


def _nint(value: float) -> int:
    return int(value + 0.5)

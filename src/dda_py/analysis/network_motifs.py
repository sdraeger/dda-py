"""Transform directed CD-DDA matrices into network motifs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class NetworkEdge:
    source: int
    target: int
    weight: float


@dataclass(frozen=True)
class AdjacencyMatrix:
    index: int
    delay: float
    matrix: np.ndarray
    edges: List[NetworkEdge]

    @property
    def flattened_matrix(self) -> np.ndarray:
        """Return the row-major representation used by ``dda-rs`` JSON."""
        return self.matrix.ravel()


@dataclass(frozen=True)
class NetworkMotifData:
    num_nodes: int
    node_labels: List[str]
    adjacency_matrices: List[AdjacencyMatrix]
    delay_values: List[float]


def transform_cd_to_network_motifs(
    q_matrix: Sequence[Sequence[float]],
    channel_pairs: Sequence[Sequence[int]],
    channel_names: Sequence[str],
    delays: Sequence[float],
    threshold: Optional[float] = 0.25,
) -> NetworkMotifData:
    """Build normalized adjacency matrices at 25%, 50%, and 75% of a run."""
    rows = [np.asarray(row, dtype=float).reshape(-1) for row in q_matrix]
    num_timepoints = rows[0].size if rows else 0
    if num_timepoints == 0:
        raise ValueError("Q-matrix has no timepoints")

    pairs = [_normalize_pair(pair) for pair in channel_pairs]
    nodes = sorted({node for pair in pairs for node in pair})
    if not nodes:
        raise ValueError("No nodes found in channel pairs")

    node_positions = {node: position for position, node in enumerate(nodes)}
    node_labels = [
        str(channel_names[node]) if node < len(channel_names) else f"Ch{node + 1}"
        for node in nodes
    ]
    indices = _selected_time_indices(num_timepoints)
    delay_values = [
        float(delays[index]) if index < len(delays) else float(index)
        for index in indices
    ]
    cutoff = 0.25 if threshold is None else float(threshold)

    matrices = [
        _adjacency_at_time(
            matrix_index,
            time_index,
            delay_values[matrix_index],
            rows,
            pairs,
            node_positions,
            cutoff,
        )
        for matrix_index, time_index in enumerate(indices)
    ]
    return NetworkMotifData(
        num_nodes=len(nodes),
        node_labels=node_labels,
        adjacency_matrices=matrices,
        delay_values=delay_values,
    )


def _adjacency_at_time(
    matrix_index: int,
    time_index: int,
    delay: float,
    rows: List[np.ndarray],
    pairs: List[Tuple[int, int]],
    node_positions: dict[int, int],
    threshold: float,
) -> AdjacencyMatrix:
    values = np.asarray(
        [
            rows[pair_index][time_index]
            if pair_index < len(rows) and time_index < rows[pair_index].size
            else np.nan
            for pair_index in range(len(pairs))
        ],
        dtype=float,
    )
    finite = np.isfinite(values)
    if finite.any():
        minimum = float(values[finite].min())
        maximum = float(values[finite].max())
        value_range = maximum - minimum
        values[finite] = (
            (values[finite] - minimum) / value_range if value_range > 1e-10 else 1.0
        )

    matrix = np.zeros((len(node_positions), len(node_positions)), dtype=float)
    edges = []
    for pair_index, (source, target) in enumerate(pairs):
        weight = values[pair_index]
        if not np.isfinite(weight) or weight < threshold:
            weight = 0.0
        source_position = node_positions[source]
        target_position = node_positions[target]
        matrix[source_position, target_position] = weight
        if weight > 0.0:
            edges.append(
                NetworkEdge(
                    source=source_position,
                    target=target_position,
                    weight=float(weight),
                )
            )

    return AdjacencyMatrix(
        index=matrix_index,
        delay=delay,
        matrix=matrix,
        edges=edges,
    )


def _normalize_pair(pair: Sequence[int]) -> Tuple[int, int]:
    if len(pair) != 2:
        raise ValueError(f"Channel pair must contain two indices, got {pair!r}")
    source, target = int(pair[0]), int(pair[1])
    if source < 0 or target < 0:
        raise ValueError("Channel indices must be non-negative")
    return source, target


def _selected_time_indices(num_timepoints: int) -> Tuple[int, int, int]:
    if num_timepoints >= 3:
        return num_timepoints // 4, num_timepoints // 2, num_timepoints * 3 // 4
    if num_timepoints == 2:
        return 0, 1, 1
    return 0, 0, 0


__all__ = [
    "NetworkEdge",
    "AdjacencyMatrix",
    "NetworkMotifData",
    "transform_cd_to_network_motifs",
]

import numpy as np

from dda_py import transform_cd_to_network_motifs


def test_transform_cd_to_network_motifs_matches_rust_layout():
    pairs = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
    q_matrix = [
        [0.1, 0.2, 0.3, 0.4, 0.5],
        [0.2, 0.3, 0.4, 0.5, 0.6],
        [0.3, 0.4, 0.5, 0.6, 0.7],
        [0.4, 0.5, 0.6, 0.7, 0.8],
        [0.5, 0.6, 0.7, 0.8, 0.9],
        [0.6, 0.7, 0.8, 0.9, 1.0],
    ]
    result = transform_cd_to_network_motifs(
        q_matrix, pairs, ["A", "B", "C"], [0.1, 0.2, 0.3, 0.4, 0.5]
    )

    assert result.num_nodes == 3
    assert result.node_labels == ["A", "B", "C"]
    assert result.delay_values == [0.2, 0.3, 0.4]
    assert len(result.adjacency_matrices) == 3
    assert all(item.matrix.shape == (3, 3) for item in result.adjacency_matrices)
    assert all(
        item.flattened_matrix.shape == (9,) for item in result.adjacency_matrices
    )


def test_constant_values_normalize_to_one_before_thresholding():
    result = transform_cd_to_network_motifs(
        [[2.0], [2.0]], [(0, 1), (1, 0)], ["X", "Y"], [0.1]
    )
    np.testing.assert_allclose(
        result.adjacency_matrices[0].matrix, [[0.0, 1.0], [1.0, 0.0]]
    )


def test_sparse_node_indices_are_remapped_sequentially():
    result = transform_cd_to_network_motifs(
        [[0.0, 1.0], [1.0, 0.0]],
        [(2, 5), (5, 2)],
        ["A", "B", "C"],
        [1.0, 2.0],
    )
    assert result.node_labels == ["C", "Ch6"]
    assert result.adjacency_matrices[1].matrix.shape == (2, 2)

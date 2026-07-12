"""Compatibility checks for the domain-oriented package layout."""

import importlib

import pytest


@pytest.mark.parametrize(
    ("compatibility_path", "canonical_path"),
    [
        ("dda_py.api", "dda_py.workflows.api"),
        ("dda_py.batch", "dda_py.workflows.batch"),
        ("dda_py.bids", "dda_py.workflows.bids"),
        ("dda_py.ccd_stats", "dda_py.analysis.ccd"),
        ("dda_py.dda", "dda_py.backends.legacy"),
        ("dda_py.model_encoding", "dda_py.core.model_encoding"),
        ("dda_py.network_motifs", "dda_py.analysis.network_motifs"),
        ("dda_py.plotting", "dda_py.visualization.plotting"),
        ("dda_py.results", "dda_py.core.results"),
        ("dda_py.runner", "dda_py.backends.native"),
        ("dda_py.rust_backend", "dda_py.backends.rust"),
        ("dda_py.stats", "dda_py.analysis.statistics"),
        ("dda_py.structure_selection", "dda_py.analysis.structure_selection"),
        ("dda_py.variants", "dda_py.core.variants"),
    ],
)
def test_compatibility_module_is_canonical_module(compatibility_path, canonical_path):
    assert importlib.import_module(compatibility_path) is importlib.import_module(
        canonical_path
    )


def test_model_encoding_cli_entrypoint(capsys):
    module = importlib.import_module("dda_py.core.model_encoding")
    assert module.main(["1", "1"]) == 0
    assert "Model Space" in capsys.readouterr().out

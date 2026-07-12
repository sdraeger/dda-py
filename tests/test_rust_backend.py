import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dda_py import (
    RUST_VARIANT_IDS,
    RustBackendError,
    normalize_rust_variant,
    run_rust_file,
)
from dda_py.rust_backend import find_rust_binary


def _payload(file_path):
    return {
        "id": "result-id",
        "file_path": str(file_path),
        "channels": ["Channel 1", "Channel 2"],
        "q_matrix": [[0.1, 0.2]],
        "variant_results": [
            {
                "variant_id": "CCDLOG",
                "variant_name": "Conditional Cross-Dynamical log-MSE ratio (CCDLOG)",
                "q_matrix": [[0.1, 0.2]],
                "channel_labels": ["Channel 1 -> Channel 2"],
                "error_values": None,
            }
        ],
        "raw_output": None,
        "window_parameters": {
            "window_length": 64,
            "window_step": 32,
            "ct_window_length": None,
            "ct_window_step": None,
        },
        "delay_parameters": {"delays": [1, 2]},
        "created_at": "2026-07-12T00:00:00Z",
        "error_values": None,
    }


def test_variant_normalization_covers_advanced_rust_variants():
    assert normalize_rust_variant("ccdlog") == "CCDLOG"
    assert normalize_rust_variant("conditional_cross_dynamical_partial_r2") == "CCDPR2"
    assert "MVCCD" in RUST_VARIANT_IDS
    with pytest.raises(ValueError, match="Unknown dda-rs variant"):
        normalize_rust_variant("unknown")


def test_run_rust_file_serializes_pythonic_variant_config(monkeypatch, tmp_path):
    binary = tmp_path / "ddalab"
    binary.touch()
    data = tmp_path / "data.txt"
    np.savetxt(data, np.arange(256, dtype=float).reshape(128, 2))

    def fake_run(command, **kwargs):
        assert kwargs == {"capture_output": True, "text": True, "check": False}
        assert command[:4] == [str(binary), "run", "--file", str(data)]
        assert command[command.index("--variants") + 1] == "CCDLOG"
        config_path = Path(command[command.index("--variant-configs") + 1])
        config = json.loads(config_path.read_text())
        assert config == {
            "CCDLOG": {
                "conditioningChannels": [2],
                "conditioningStrategy": "all_selected",
            }
        }
        return subprocess.CompletedProcess(
            command, 0, stdout=json.dumps(_payload(data)), stderr=""
        )

    monkeypatch.setattr("dda_py.rust_backend.subprocess.run", fake_run)
    result = run_rust_file(
        data,
        channels=[0, 1, 2],
        variants=["CCDLOG"],
        cd_pairs=[(0, 1)],
        delays=[1, 2],
        wl=64,
        ws=32,
        rust_binary=binary,
        variant_configs={
            "CCDLOG": {
                "conditioning_channels": np.array([2]),
                "conditioning_strategy": "all_selected",
            }
        },
    )

    assert result.variant_ids == ["CCDLOG"]
    np.testing.assert_allclose(result["ccdlog"].q_matrix, [[0.1, 0.2]])
    assert result.window_params.WL == 64
    assert result.delay_params.delays == [1, 2]


def test_run_rust_file_reports_backend_errors(monkeypatch, tmp_path):
    binary = tmp_path / "ddalab"
    binary.touch()
    data = tmp_path / "data.txt"
    data.write_text("0 1\n")
    monkeypatch.setattr(
        "dda_py.rust_backend.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 3, stdout="", stderr="numerical failure"
        ),
    )
    with pytest.raises(RustBackendError, match="numerical failure"):
        run_rust_file(data, channels=[0], rust_binary=binary)


@pytest.mark.integration
def test_run_rust_file_with_local_engine(tmp_path):
    binary = find_rust_binary()
    if binary is None:
        pytest.skip("ddalab executable not available")

    time = np.arange(256, dtype=float)
    data = np.column_stack((np.sin(time * 0.05), np.cos(time * 0.07)))
    path = tmp_path / "signals.txt"
    np.savetxt(path, data)
    result = run_rust_file(
        path,
        channels=[0, 1],
        variants=["ST"],
        delays=[1, 2],
        wl=64,
        ws=32,
        rust_binary=binary,
    )
    assert result.variant_ids == ["ST"]
    assert result["ST"].q_matrix.size > 0


@pytest.mark.integration
def test_advanced_ccd_variant_with_local_engine(tmp_path):
    binary = find_rust_binary()
    if binary is None:
        pytest.skip("ddalab executable not available")

    time = np.arange(320, dtype=float)
    driver = np.sin(time * 0.05)
    data = np.column_stack(
        (driver + 0.1 * np.cos(time * 0.11), np.roll(driver, 1), np.cos(time * 0.03))
    )
    path = tmp_path / "signals.txt"
    np.savetxt(path, data)
    result = run_rust_file(
        path,
        channels=[0, 1, 2],
        variants=["CCDLOG"],
        delays=[1, 2],
        wl=64,
        ws=32,
        cd_pairs=[(0, 1)],
        variant_configs={
            "CCDLOG": {
                "conditioning_channels": [2],
                "conditioning_strategy": "all_selected",
            }
        },
        rust_binary=binary,
    )
    assert result.variant_ids == ["CCDLOG"]
    assert result["CCDLOG"].q_matrix.size > 0

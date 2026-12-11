import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dda_py import (
    RUST_VARIANT_IDS,
    RustBackendError,
    normalize_rust_variant,
    run_rust,
    run_rust_file,
)
from dda_py.rust_backend import find_rust_binary


def _document_payload(file_path):
    return {
        "schema": "ddalab.result/2",
        "id": "doc-id",
        "file_name": Path(file_path).name,
        "created_at_iso": "2026-12-11T00:00:00Z",
        "diagnostics": [],
        "window_centers_seconds": [0.5, 1.0],
        "variants": [
            {
                "id": "ST",
                "label": "Single Timeseries (ST)",
                "row_labels": ["Fp1", "Fp2"],
                "matrix": [[0.1, None], [0.3, 0.4]],
                "min_value": 0.1,
                "max_value": 0.4,
                "row_mean_absolute": [0.1, 0.35],
                "row_peak_absolute": [0.1, 0.4],
                "coefficient_matrices": [
                    [[0.1, 0.2], [0.3, 0.4]],
                    [[0.5, 0.6], [0.7, 0.8]],
                ],
                "fit_error_matrix": [[0.01, 0.02], [0.03, 0.04]],
            }
        ],
        "reproduction": {
            "selected_channel_names": ["Fp1", "Fp2"],
            "window_length_samples": 64,
            "window_step_samples": 32,
            "delays": [1, 2],
            "request": {
                "file_path": str(file_path),
                "window_parameters": {
                    "window_length": 64,
                    "window_step": 32,
                },
                "delay_parameters": {"delays": [1, 2]},
            },
        },
    }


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


def test_run_rust_file_parses_ddalab_result_v2_and_preprocessing_flags(
    monkeypatch, tmp_path
):
    binary = tmp_path / "ddalab"
    binary.touch()
    data = tmp_path / "recording.edf"
    data.write_bytes(b"")
    electrodes = tmp_path / "electrodes.tsv"
    electrodes.write_text("name\tx\ty\tz\n")

    def fake_run(command, **kwargs):
        assert command[command.index("--highpass") + 1] == "0.5"
        assert command[command.index("--lowpass") + 1] == "45.0"
        assert command[command.index("--notch") + 1] == "60.0"
        assert command[command.index("--reference") + 1] == "bipolar"
        assert command[command.index("--electrodes") + 1] == str(electrodes)
        assert command[command.index("--device") + 1] == "cpu"
        return subprocess.CompletedProcess(
            command, 0, stdout=json.dumps(_document_payload(data)), stderr=""
        )

    monkeypatch.setattr("dda_py.rust_backend.subprocess.run", fake_run)
    result = run_rust_file(
        data,
        channels=[0, 1],
        variants=["ST"],
        delays=[1, 2],
        wl=64,
        ws=32,
        highpass=0.5,
        lowpass=45.0,
        notch=60.0,
        reference="bipolar",
        electrodes=electrodes,
        device="cpu",
        rust_binary=binary,
    )

    assert result.id == "doc-id"
    assert result.file_path == str(data)
    assert result.channels == ["Fp1", "Fp2"]
    assert result.variant_ids == ["ST"]
    assert result.created_at == "2026-12-11T00:00:00Z"
    assert result.window_params.WL == 64
    assert result.window_params.WS == 32
    assert result.delay_params.delays == [1, 2]
    np.testing.assert_allclose(result.window_centers, [0.5, 1.0])
    st = result["ST"]
    assert st.channel_labels == ["Fp1", "Fp2"]
    assert np.isnan(st.q_matrix[0, 1])
    assert st.q_matrix[1, 1] == pytest.approx(0.4)
    assert st.coefficients.shape == (2, 2, 2)
    assert st.error_values.shape == (2, 2)


@pytest.mark.integration
def test_run_rust_array_with_local_engine():
    binary = find_rust_binary()
    if binary is None:
        pytest.skip("ddalab executable not available")

    time = np.arange(256, dtype=float)
    data = np.vstack((np.sin(time * 0.05), np.cos(time * 0.07)))
    result = run_rust(
        data,
        sfreq=100.0,
        variants=["ST", "CT"],
        delays=[1, 2],
        wl=64,
        ws=32,
        rust_binary=binary,
    )
    assert result.variant_ids == ["ST", "CT"]
    assert result["ST"].q_matrix.shape[0] == 2
    assert result["ST"].coefficients is not None
    assert result["CT"].q_matrix.shape[0] == 1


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

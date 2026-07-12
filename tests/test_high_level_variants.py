import numpy as np

from dda_py import CDResult, SYResult, run_cd, run_sy


def _raw_result(entities, coefficients):
    return {
        "channels": [
            {
                "timepoints": [
                    {
                        "window_start": 0,
                        "window_end": 10,
                        "coefficients": coefficients,
                        "error": float(entity),
                    }
                ]
            }
            for entity in range(entities)
        ]
    }


def test_run_cd_builds_ordered_pair_labels(monkeypatch):
    def fake_run(**kwargs):
        assert kwargs["flavor"] == "CD"
        return _raw_result(6, [0.5]), ["ch0", "ch1", "ch2"], {"wl": 10}

    monkeypatch.setattr("dda_py.api._run_raw_variant", fake_run)
    result = run_cd(np.ones((3, 50)), wl=10, ws=5)

    assert isinstance(result, CDResult)
    assert result.pair_labels == [
        "ch0->ch1",
        "ch0->ch2",
        "ch1->ch0",
        "ch1->ch2",
        "ch2->ch0",
        "ch2->ch1",
    ]
    assert result.coefficients.shape == (6, 1, 1)


def test_run_sy_returns_channel_by_window_values(monkeypatch):
    def fake_run(**kwargs):
        assert kwargs["flavor"] == "SY"
        return _raw_result(2, []), ["left", "right"], {"wl": 10}

    monkeypatch.setattr("dda_py.api._run_raw_variant", fake_run)
    result = run_sy(np.ones((2, 50)), wl=10, ws=5)

    assert isinstance(result, SYResult)
    assert result.channel_labels == ["left", "right"]
    np.testing.assert_allclose(result.synchronization, [[0.0], [1.0]])

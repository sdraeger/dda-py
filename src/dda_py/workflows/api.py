"""High-level DDA analysis functions.

Provides high-level runners for all five native DDA variants. Functions accept
NumPy arrays or MNE Raw objects and return structured NumPy-backed results.

Example::

    import numpy as np
    from dda_py import run_st

    data = np.random.randn(3, 10000)
    result = run_st(data, sfreq=256.0, delays=(7, 10), wl=200, ws=100)
    print(result.coefficients.shape)   # (3, n_windows, 3)
    print(result.to_dataframe().head())

MNE integration (optional)::

    import mne
    from dda_py import run_st

    raw = mne.io.read_raw_edf("data.edf", preload=True)
    result = run_st(raw, delays=(7, 10), wl=200, ws=100)
"""

from __future__ import annotations

import os
import tempfile
from itertools import combinations, permutations
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..backends.native import DDARequest, DDARunner, Defaults
from ..core.results import CDResult, CTResult, DEResult, STResult, SYResult
from ..core.variants import DEFAULT_DELAYS, find_binary


def _optional_mne():
    try:
        import mne
    except ImportError:  # pragma: no cover - depends on optional environment.
        return None
    return mne


def _extract_data(
    data: Union[np.ndarray, Any],
    sfreq: float,
    channels: Optional[Union[List[int], List[str]]] = None,
) -> Tuple[np.ndarray, float, List[str]]:
    """Extract numpy array, sfreq, and labels from input.

    Handles both ``np.ndarray`` and ``mne.io.BaseRaw``.

    Returns:
        (data_array, sfreq, channel_labels)
    """
    mne = _optional_mne()
    if mne is not None and isinstance(data, mne.io.BaseRaw):
        if channels is not None:
            if all(isinstance(c, str) for c in channels):
                picks = mne.pick_channels(data.ch_names, include=channels)
            else:
                picks = [int(c) for c in channels]
        else:
            picks = list(range(len(data.ch_names)))

        raw_data, _ = data[picks, :]
        ch_labels = [data.ch_names[i] for i in picks]
        return raw_data, data.info["sfreq"], ch_labels

    # numpy array path
    if not isinstance(data, np.ndarray):
        raise TypeError(
            f"data must be np.ndarray or mne.io.BaseRaw, got {type(data).__name__}"
        )

    if data.ndim == 1:
        data = data.reshape(1, -1)
    elif data.ndim != 2:
        raise ValueError(f"data must be 1D or 2D array, got {data.ndim}D")

    if channels is not None:
        if all(isinstance(c, str) for c in channels):
            raise ValueError("String channel names require MNE Raw input")
        ch_indices = [int(c) for c in channels]
        data = data[ch_indices]
        ch_labels = [f"ch{i}" for i in ch_indices]
    else:
        ch_labels = [f"ch{i}" for i in range(data.shape[0])]

    return data, sfreq, ch_labels


def _write_temp_ascii(data: np.ndarray) -> str:
    """Write numpy array (n_channels, n_samples) to a temp ASCII file.

    The DDA binary expects rows = timepoints, columns = channels.

    Returns:
        Path to the temporary file.
    """
    fd, path = tempfile.mkstemp(suffix=".txt", prefix="dda_input_")
    try:
        np.savetxt(path, data.T, fmt="%.10g", delimiter=" ")
    except Exception:
        os.close(fd)
        os.unlink(path)
        raise
    else:
        os.close(fd)
    return path


def _raw_to_result_st(
    raw_result: Dict[str, Any],
    channel_labels: List[str],
    params: Dict[str, Any],
) -> STResult:
    """Convert DDARunner raw dict output to STResult."""
    coefficients, errors, window_starts, window_ends = _coefficient_arrays(raw_result)

    return STResult(
        coefficients=coefficients,
        errors=errors,
        window_starts=window_starts,
        window_ends=window_ends,
        channel_labels=channel_labels,
        params=params,
    )


def _raw_to_pair_result(
    result_type: Any,
    raw_result: Dict[str, Any],
    pair_labels: List[str],
    params: Dict[str, Any],
) -> Union[CTResult, CDResult]:
    coefficients, errors, window_starts, window_ends = _coefficient_arrays(raw_result)

    return result_type(
        coefficients=coefficients,
        errors=errors,
        window_starts=window_starts,
        window_ends=window_ends,
        pair_labels=pair_labels,
        params=params,
    )


def _raw_to_result_de(
    raw_result: Dict[str, Any],
    params: Dict[str, Any],
) -> DEResult:
    """Convert DDARunner raw dict output to DEResult."""
    values, window_starts, window_ends = _scalar_arrays(raw_result)

    return DEResult(
        ergodicity=values[0] if values.shape[0] else np.empty(0),
        window_starts=window_starts,
        window_ends=window_ends,
        params=params,
    )


def _raw_to_result_sy(
    raw_result: Dict[str, Any],
    channel_labels: List[str],
    params: Dict[str, Any],
) -> SYResult:
    values, window_starts, window_ends = _scalar_arrays(raw_result)
    return SYResult(
        synchronization=values,
        window_starts=window_starts,
        window_ends=window_ends,
        channel_labels=channel_labels[: values.shape[0]],
        params=params,
    )


def _scalar_arrays(
    raw_result: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    channels_data = raw_result["channels"]
    n_entities = len(channels_data)
    n_windows = len(channels_data[0]["timepoints"]) if channels_data else 0
    values = np.empty((n_entities, n_windows), dtype=float)
    window_starts = np.empty(n_windows, dtype=np.int64)
    window_ends = np.empty(n_windows, dtype=np.int64)

    for entity_idx, entity_data in enumerate(channels_data):
        for window_idx, timepoint in enumerate(entity_data["timepoints"]):
            values[entity_idx, window_idx] = timepoint["error"]
            if entity_idx == 0:
                window_starts[window_idx] = timepoint["window_start"]
                window_ends[window_idx] = timepoint["window_end"]
    return values, window_starts, window_ends


def _coefficient_arrays(
    raw_result: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    channels_data = raw_result["channels"]
    n_entities = len(channels_data)
    n_windows = len(channels_data[0]["timepoints"]) if channels_data else 0
    if n_windows == 0:
        return (
            np.empty((n_entities, 0, 0)),
            np.empty((n_entities, 0)),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )

    n_coeffs = len(channels_data[0]["timepoints"][0]["coefficients"])
    coefficients = np.zeros((n_entities, n_windows, n_coeffs))
    errors = np.zeros((n_entities, n_windows))
    window_starts = np.zeros(n_windows, dtype=np.int64)
    window_ends = np.zeros(n_windows, dtype=np.int64)

    for entity_idx, entity_data in enumerate(channels_data):
        for win_idx, timepoint in enumerate(entity_data["timepoints"]):
            coefficients[entity_idx, win_idx, :] = timepoint["coefficients"]
            errors[entity_idx, win_idx] = timepoint["error"]
            if entity_idx == 0:
                window_starts[win_idx] = timepoint["window_start"]
                window_ends[win_idx] = timepoint["window_end"]
    return coefficients, errors, window_starts, window_ends


def _make_params_dict(
    sfreq: float,
    delays: Sequence[int],
    model: List[int],
    wl: Optional[int],
    ws: Optional[int],
    model_dimension: int,
    polynomial_order: int,
    num_tau: int,
) -> Dict[str, Any]:
    return {
        "sfreq": sfreq,
        "delays": list(delays),
        "model": list(model),
        "wl": wl,
        "ws": ws,
        "model_dimension": model_dimension,
        "polynomial_order": polynomial_order,
        "num_tau": num_tau,
    }


def _run_ddalab_variant(
    *,
    flavor: str,
    arr: np.ndarray,
    sfreq: float,
    delays: Sequence[int],
    model_terms: List[int],
    wl: Optional[int],
    ws: Optional[int],
    model_dimension: int,
    polynomial_order: int,
    num_tau: int,
) -> Dict[str, Any]:
    import ddalab

    n_channels = arr.shape[0]
    wl_eff = Defaults.WINDOW_LENGTH if wl is None else int(wl)
    ws_eff = Defaults.WINDOW_STEP if ws is None else int(ws)
    kwargs: Dict[str, Any] = {
        "sfreq": float(sfreq),
        "variants": [flavor],
        "wl": wl_eff,
        "ws": ws_eff,
        "delays": [int(d) for d in delays],
        "model": [int(m) for m in model_terms],
        "dm": int(model_dimension),
        "order": int(polynomial_order),
        "nr_tau": int(num_tau),
    }
    if flavor == "CT":
        kwargs["ct_pairs"] = list(combinations(range(n_channels), 2))
    elif flavor == "CD":
        kwargs["cd_pairs"] = list(permutations(range(n_channels), 2))

    result = ddalab.run(arr, **kwargs)
    variant = result.variants[flavor]
    n_entities, n_windows = variant.q.shape
    lead_in = int(model_dimension) + (max((int(d) for d in delays), default=0))
    starts = [lead_in + idx * ws_eff for idx in range(n_windows)]
    ends = [start + wl_eff for start in starts]

    channels_out = []
    for entity_idx in range(n_entities):
        timepoints = []
        for win_idx in range(n_windows):
            if variant.coefficients is not None:
                coeffs = [
                    float(variant.coefficients[c_idx, entity_idx, win_idx])
                    for c_idx in range(variant.coefficients.shape[0])
                ]
                err = (
                    float(variant.fit_error[entity_idx, win_idx])
                    if variant.fit_error is not None
                    else float("nan")
                )
            elif flavor == "CD":
                coeffs = [float(variant.q[entity_idx, win_idx])]
                err = float("nan")
            else:
                coeffs = []
                err = float(variant.q[entity_idx, win_idx])
            timepoints.append(
                {
                    "window_start": starts[win_idx],
                    "window_end": ends[win_idx],
                    "coefficients": coeffs,
                    "error": err,
                }
            )
        channels_out.append({"channel_index": entity_idx, "timepoints": timepoints})
    return {"channels": channels_out}


def _run_raw_variant(
    *,
    flavor: str,
    data: Union[np.ndarray, Any],
    sfreq: float,
    delays: Sequence[int],
    model: Optional[List[int]],
    wl: Optional[int],
    ws: Optional[int],
    channels: Optional[Union[List[int], List[str]]],
    binary_path: Optional[str],
    model_dimension: int,
    polynomial_order: int,
    num_tau: int,
    ct_wl: Optional[int] = None,
    ct_ws: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[str], Dict[str, Any]]:
    model_terms = list(Defaults.MODEL_PARAMS) if model is None else list(model)
    arr, sfreq_actual, ch_labels = _extract_data(data, sfreq, channels)

    if binary_path is None and find_binary() is None:
        raw_result = _run_ddalab_variant(
            flavor=flavor,
            arr=arr,
            sfreq=sfreq_actual,
            delays=delays,
            model_terms=model_terms,
            wl=wl,
            ws=ws,
            model_dimension=model_dimension,
            polynomial_order=polynomial_order,
            num_tau=num_tau,
        )
    else:
        temp_path = _write_temp_ascii(arr)
        try:
            request = DDARequest(
                file_path=temp_path,
                channels=list(range(arr.shape[0])),
                variants=[flavor],
                window_length=wl,
                window_step=ws,
                delays=list(delays),
                model_params=model_terms,
                ct_window_length=ct_wl,
                ct_window_step=ct_ws,
                model_dimension=model_dimension,
                polynomial_order=polynomial_order,
                num_tau=num_tau,
            )
            raw_result = DDARunner(binary_path=binary_path).run(request)[flavor]
        finally:
            os.unlink(temp_path)

    params = _make_params_dict(
        sfreq_actual,
        delays,
        model_terms,
        wl,
        ws,
        model_dimension,
        polynomial_order,
        num_tau,
    )
    return raw_result, ch_labels, params


def _run_pair_variant(
    *,
    flavor: str,
    result_type: Any,
    directed: bool,
    data: Union[np.ndarray, Any],
    sfreq: float,
    delays: Sequence[int],
    model: Optional[List[int]],
    wl: Optional[int],
    ws: Optional[int],
    ct_wl: Optional[int],
    ct_ws: Optional[int],
    channels: Optional[Union[List[int], List[str]]],
    binary_path: Optional[str],
    model_dimension: int,
    polynomial_order: int,
    num_tau: int,
) -> Union[CTResult, CDResult]:
    arr, sfreq_actual, channel_labels = _extract_data(data, sfreq, channels)
    if arr.shape[0] < 2:
        raise ValueError(f"{flavor} analysis requires at least 2 channels")

    pairs = (
        permutations(channel_labels, 2) if directed else combinations(channel_labels, 2)
    )
    separator = "->" if directed else "-"
    pair_labels = [f"{left}{separator}{right}" for left, right in pairs]
    effective_ct_wl = ct_wl or wl
    effective_ct_ws = ct_ws or ws
    raw_result, _, params = _run_raw_variant(
        flavor=flavor,
        data=arr,
        sfreq=sfreq_actual,
        delays=delays,
        model=model,
        wl=wl,
        ws=ws,
        channels=None,
        binary_path=binary_path,
        model_dimension=model_dimension,
        polynomial_order=polynomial_order,
        num_tau=num_tau,
        ct_wl=effective_ct_wl,
        ct_ws=effective_ct_ws,
    )
    params.update(ct_wl=effective_ct_wl, ct_ws=effective_ct_ws)
    return _raw_to_pair_result(result_type, raw_result, pair_labels, params)


def run_st(
    data: Union[np.ndarray, Any],
    sfreq: float = 1.0,
    delays: Sequence[int] = DEFAULT_DELAYS,
    model: Optional[List[int]] = None,
    wl: int = Defaults.WINDOW_LENGTH,
    ws: int = Defaults.WINDOW_STEP,
    channels: Optional[Union[List[int], List[str]]] = None,
    binary_path: Optional[str] = None,
    model_dimension: int = Defaults.MODEL_DIMENSION,
    polynomial_order: int = Defaults.POLYNOMIAL_ORDER,
    num_tau: int = Defaults.NUM_TAU,
) -> STResult:
    """Run Single Timeseries (ST) DDA analysis.

    Args:
        data: Input data as ``np.ndarray`` (n_channels, n_samples) or
            ``mne.io.BaseRaw``. A 1D array is treated as a single channel.
        sfreq: Sampling frequency in Hz. Ignored if *data* is an MNE Raw
            object (extracted automatically).
        delays: Delay values (tau), default ``(7, 10)``.
        model: Model encoding indices, default ``[1, 2, 10]``.
        wl: Window length in samples.
        ws: Window step in samples.
        channels: Channel indices (int) or names (str) to analyze.
            If ``None``, all channels are used.
        binary_path: Path to the ``run_DDA_AsciiEdf`` binary, or ``None``
            for auto-discovery.
        model_dimension: Embedding dimension (``-dm`` flag).
        polynomial_order: Polynomial order (``-order`` flag).
        num_tau: Number of tau values (``-nr_tau`` flag).

    Returns:
        :class:`STResult` with numpy arrays.
    """
    raw_result, ch_labels, params = _run_raw_variant(
        flavor="ST",
        data=data,
        sfreq=sfreq,
        delays=delays,
        model=model,
        wl=wl,
        ws=ws,
        channels=channels,
        binary_path=binary_path,
        model_dimension=model_dimension,
        polynomial_order=polynomial_order,
        num_tau=num_tau,
    )
    return _raw_to_result_st(raw_result, ch_labels, params)


def run_ct(
    data: Union[np.ndarray, Any],
    sfreq: float = 1.0,
    delays: Sequence[int] = DEFAULT_DELAYS,
    model: Optional[List[int]] = None,
    wl: int = Defaults.WINDOW_LENGTH,
    ws: int = Defaults.WINDOW_STEP,
    ct_wl: Optional[int] = None,
    ct_ws: Optional[int] = None,
    channels: Optional[Union[List[int], List[str]]] = None,
    binary_path: Optional[str] = None,
    model_dimension: int = Defaults.MODEL_DIMENSION,
    polynomial_order: int = Defaults.POLYNOMIAL_ORDER,
    num_tau: int = Defaults.NUM_TAU,
) -> CTResult:
    """Run Cross-Timeseries (CT) DDA analysis.

    Requires at least 2 channels. Analyzes all unique channel pairs.

    Args:
        data: Input data as ``np.ndarray`` (n_channels, n_samples) or
            ``mne.io.BaseRaw``.
        sfreq: Sampling frequency in Hz.
        delays: Delay values (tau), default ``(7, 10)``.
        model: Model encoding indices, default ``[1, 2, 10]``.
        wl: Window length in samples.
        ws: Window step in samples.
        ct_wl: CT-specific window length (defaults to *wl* if not set).
        ct_ws: CT-specific window step (defaults to *ws* if not set).
        channels: Channel indices or names to analyze.
        binary_path: Path to the DDA binary, or ``None`` for auto-discovery.
        model_dimension: Embedding dimension.
        polynomial_order: Polynomial order.
        num_tau: Number of tau values.

    Returns:
        :class:`CTResult` with numpy arrays.

    Raises:
        ValueError: If fewer than 2 channels are provided.
    """
    return _run_pair_variant(
        flavor="CT",
        result_type=CTResult,
        directed=False,
        data=data,
        sfreq=sfreq,
        delays=delays,
        model=model,
        wl=wl,
        ws=ws,
        ct_wl=ct_wl,
        ct_ws=ct_ws,
        channels=channels,
        binary_path=binary_path,
        model_dimension=model_dimension,
        polynomial_order=polynomial_order,
        num_tau=num_tau,
    )


def run_cd(
    data: Union[np.ndarray, Any],
    sfreq: float = 1.0,
    delays: Sequence[int] = DEFAULT_DELAYS,
    model: Optional[List[int]] = None,
    wl: int = Defaults.WINDOW_LENGTH,
    ws: int = Defaults.WINDOW_STEP,
    ct_wl: Optional[int] = None,
    ct_ws: Optional[int] = None,
    channels: Optional[Union[List[int], List[str]]] = None,
    binary_path: Optional[str] = None,
    model_dimension: int = Defaults.MODEL_DIMENSION,
    polynomial_order: int = Defaults.POLYNOMIAL_ORDER,
    num_tau: int = Defaults.NUM_TAU,
) -> CDResult:
    """Run directed Cross-Dynamical analysis over every ordered channel pair."""
    return _run_pair_variant(
        flavor="CD",
        result_type=CDResult,
        directed=True,
        data=data,
        sfreq=sfreq,
        delays=delays,
        model=model,
        wl=wl,
        ws=ws,
        ct_wl=ct_wl,
        ct_ws=ct_ws,
        channels=channels,
        binary_path=binary_path,
        model_dimension=model_dimension,
        polynomial_order=polynomial_order,
        num_tau=num_tau,
    )


def run_de(
    data: Union[np.ndarray, Any],
    sfreq: float = 1.0,
    delays: Sequence[int] = DEFAULT_DELAYS,
    model: Optional[List[int]] = None,
    wl: int = Defaults.WINDOW_LENGTH,
    ws: int = Defaults.WINDOW_STEP,
    ct_wl: Optional[int] = None,
    ct_ws: Optional[int] = None,
    channels: Optional[Union[List[int], List[str]]] = None,
    binary_path: Optional[str] = None,
    model_dimension: int = Defaults.MODEL_DIMENSION,
    polynomial_order: int = Defaults.POLYNOMIAL_ORDER,
    num_tau: int = Defaults.NUM_TAU,
) -> DEResult:
    """Run Dynamical Ergodicity (DE) DDA analysis.

    Args:
        data: Input data as ``np.ndarray`` (n_channels, n_samples) or
            ``mne.io.BaseRaw``.
        sfreq: Sampling frequency in Hz.
        delays: Delay values (tau), default ``(7, 10)``.
        model: Model encoding indices, default ``[1, 2, 10]``.
        wl: Window length in samples.
        ws: Window step in samples.
        ct_wl: CT-specific window length (required by DE variant).
        ct_ws: CT-specific window step (required by DE variant).
        channels: Channel indices or names to analyze.
        binary_path: Path to the DDA binary, or ``None`` for auto-discovery.
        model_dimension: Embedding dimension.
        polynomial_order: Polynomial order.
        num_tau: Number of tau values.

    Returns:
        :class:`DEResult` with numpy arrays.
    """
    raw_result, _, params = _run_raw_variant(
        flavor="DE",
        data=data,
        sfreq=sfreq,
        delays=delays,
        model=model,
        wl=wl,
        ws=ws,
        channels=channels,
        binary_path=binary_path,
        model_dimension=model_dimension,
        polynomial_order=polynomial_order,
        num_tau=num_tau,
        ct_wl=ct_wl or wl,
        ct_ws=ct_ws or ws,
    )
    return _raw_to_result_de(raw_result, params)


def run_sy(
    data: Union[np.ndarray, Any],
    sfreq: float = 1.0,
    delays: Sequence[int] = DEFAULT_DELAYS,
    model: Optional[List[int]] = None,
    wl: int = Defaults.WINDOW_LENGTH,
    ws: int = Defaults.WINDOW_STEP,
    channels: Optional[Union[List[int], List[str]]] = None,
    binary_path: Optional[str] = None,
    model_dimension: int = Defaults.MODEL_DIMENSION,
    polynomial_order: int = Defaults.POLYNOMIAL_ORDER,
    num_tau: int = Defaults.NUM_TAU,
) -> SYResult:
    """Run Synchronization analysis for each selected channel."""
    raw_result, channel_labels, params = _run_raw_variant(
        flavor="SY",
        data=data,
        sfreq=sfreq,
        delays=delays,
        model=model,
        wl=wl,
        ws=ws,
        channels=channels,
        binary_path=binary_path,
        model_dimension=model_dimension,
        polynomial_order=polynomial_order,
        num_tau=num_tau,
    )
    return _raw_to_result_sy(raw_result, channel_labels, params)

"""Parsing and normalization for native DDA output files."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ...core.results import VariantResultData
from .request import DDARequest, SamplingRate


def read_numeric_rows(file_path: Path) -> List[List[float]]:
    """Read numeric, non-comment rows from a native output file."""
    rows: List[List[float]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            try:
                values = [float(part) for part in stripped.split()]
            except ValueError:
                continue
            rows.append(values)
    return rows


def pack_variant_result(
    variant_abbrev: str,
    variant: Any,
    channels: List[Dict[str, Any]],
    request: DDARequest,
    labels: List[str],
) -> VariantResultData:
    """Convert parsed channel rows to the structured result representation."""
    n_entities = len(channels)
    n_windows = len(channels[0]["timepoints"]) if channels else 0
    n_coefficients = (
        len(channels[0]["timepoints"][0]["coefficients"]) if n_windows else 0
    )
    coefficients = np.empty((n_entities, n_windows, n_coefficients), dtype=float)
    errors = np.empty((n_entities, n_windows), dtype=float)
    T = np.empty((n_windows, 2), dtype=np.int64)

    for entity_idx, channel_data in enumerate(channels):
        for window_idx, timepoint in enumerate(channel_data["timepoints"]):
            coefficients[entity_idx, window_idx, :] = timepoint["coefficients"]
            errors[entity_idx, window_idx] = timepoint["error"]
            if entity_idx == 0:
                T[window_idx, 0] = _integer_output_index(timepoint["window_start"])
                T[window_idx, 1] = _integer_output_index(timepoint["window_end"])

    A = _binary_payload_matrix(coefficients, errors)
    t = _compute_t_axis(T[:, 0] if n_windows else [], request)
    window_starts, window_ends = _result_window_bounds(request, variant, T)

    return VariantResultData(
        variant_id=variant_abbrev,
        variant_name=variant.name,
        A=A,
        coefficients=coefficients,
        errors=errors,
        T=T,
        t=t,
        window_starts=window_starts,
        window_ends=window_ends,
        channel_labels=labels[:n_entities] if labels else None,
    )


def _integer_output_index(value: Union[int, float]) -> int:
    if not float(value).is_integer():
        raise ValueError(f"DDA output T values must be integer-valued, got {value}")
    return int(value)


def _binary_payload_matrix(coefficients: np.ndarray, errors: np.ndarray) -> np.ndarray:
    n_entities, n_windows, n_coefficients = coefficients.shape
    matrix = np.empty((n_windows, n_entities * (n_coefficients + 1)), dtype=float)
    column = 0
    for entity_idx in range(n_entities):
        for coefficient_idx in range(n_coefficients):
            matrix[:, column] = coefficients[entity_idx, :, coefficient_idx]
            column += 1
        matrix[:, column] = errors[entity_idx, :]
        column += 1
    return matrix


def _compute_t_axis(raw_T: Sequence[int], request: DDARequest) -> np.ndarray:
    denominator = _sampling_rate_scale(request.sampling_rate)
    return np.array(
        [
            (float(value) + 1 + request.derivative_points + request.TM) / denominator
            for value in raw_T
        ],
        dtype=float,
    )


def _sampling_rate_scale(sampling_rate: SamplingRate) -> float:
    if sampling_rate is None:
        return 1.0
    if isinstance(sampling_rate, tuple):
        return float(max(sampling_rate))
    return float(sampling_rate)


def _result_window_bounds(
    request: DDARequest, variant: Any, T: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    if T.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if getattr(variant, "required_params", None):
        return T[:, 0].copy(), T[:, 1].copy()
    if request.WL is None or request.WS is None:
        return T[:, 0].copy(), T[:, 1].copy()
    start_offset = int(request.time_range[0]) if request.time_range is not None else 0
    starts = np.array(
        [start_offset + idx * request.WS for idx in range(T.shape[0])],
        dtype=np.int64,
    )
    ends = starts + int(request.WL)
    return starts, ends


def find_output_file(output_base: str, variant: Any, abbrev: str) -> Optional[Path]:
    """Resolve current and legacy filenames for one variant output."""
    output_file = Path(f"{output_base}{variant.output_suffix}")
    if output_file.is_file():
        return output_file
    legacy_file = Path(f"{output_base}_{abbrev}")
    if legacy_file.is_file():
        return legacy_file
    return None


def channel_labels_for_variant(variant: Any, base_labels: List[str]) -> List[str]:
    """Expand input labels to match a variant's channel organization."""
    channel_format = getattr(variant, "channel_format", None)
    format_value = getattr(channel_format, "value", str(channel_format))
    if format_value == "individual":
        return list(base_labels)
    if format_value == "pairs":
        return [
            f"{base_labels[i]}-{base_labels[j]}"
            for i in range(len(base_labels))
            for j in range(i + 1, len(base_labels))
        ]
    if format_value == "directed_pairs":
        return [
            f"{base_labels[i]}->{base_labels[j]}"
            for i in range(len(base_labels))
            for j in range(len(base_labels))
            if i != j
        ]
    return list(base_labels)


def resolve_requested_channel_labels(
    file_path: str, channels: Sequence[int], *, fallback_prefix: str
) -> List[str]:
    """Resolve requested channel indices to labels when input metadata exists."""
    inferred = _infer_input_channel_labels(file_path)
    labels: List[str] = []
    for channel in channels:
        idx = int(channel)
        if inferred is not None and idx <= len(inferred):
            label = _sanitize_channel_label(inferred[idx - 1])
            if label:
                labels.append(label)
                continue
        labels.append(f"{fallback_prefix}{idx}")
    return labels


def _infer_input_channel_labels(file_path: str) -> Optional[List[str]]:
    path = Path(file_path)
    if not path.is_file():
        return None
    try:
        if path.suffix.lower() == ".edf":
            return _read_edf_channel_labels(path)
        return _read_ascii_channel_labels(path)
    except OSError:
        return None


def _read_edf_channel_labels(path: Path) -> Optional[List[str]]:
    with path.open("rb") as handle:
        fixed_header = handle.read(256)
        if len(fixed_header) != 256:
            return None
        try:
            signal_count = int(fixed_header[252:256].decode("ascii").strip())
        except ValueError:
            return None
        if signal_count <= 0:
            return None
        labels = []
        for _ in range(signal_count):
            field = handle.read(16)
            if len(field) != 16:
                return None
            labels.append(_sanitize_channel_label(field.decode("latin1")))
        return labels if any(labels) else None


def _read_ascii_channel_labels(path: Path) -> Optional[List[str]]:
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fields = _split_ascii_fields(stripped)
            if not fields:
                continue
            if all(_is_numeric_field(field) for field in fields):
                return None
            return fields
    return None


def _split_ascii_fields(line: str) -> List[str]:
    if "\t" in line:
        parts = line.split("\t")
    elif "," in line:
        parts = line.split(",")
    else:
        parts = line.split()
    return [_sanitize_channel_label(part) for part in parts]


def _is_numeric_field(field: str) -> bool:
    try:
        float(field.strip())
    except ValueError:
        return False
    return bool(field.strip())


def _sanitize_channel_label(label: str) -> str:
    return label.replace("\0", " ").strip().strip("\"'")


__all__ = [
    "channel_labels_for_variant",
    "find_output_file",
    "pack_variant_result",
    "read_numeric_rows",
    "resolve_requested_channel_labels",
]

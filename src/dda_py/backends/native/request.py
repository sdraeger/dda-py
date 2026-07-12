"""Native DDA request normalization and command defaults."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from ...core.model_encoding import model_matrix_to_encoding
from ...core.variants import (
    SELECT_MASK_SIZE,
    FileType,
    get_variant_by_abbrev,
    parse_select_mask,
)

DEFAULT_MODEL_PARAMS = [1, 2, 10]
DEFAULT_DERIVATIVE_POINTS = 3
DEFAULT_POLYNOMIAL_ORDER = 4
DEFAULT_NUM_TAU = 2
DEFAULT_WINDOW_LENGTH: Optional[int] = None
DEFAULT_WINDOW_STEP: Optional[int] = None
DEFAULT_DELAYS = (7, 10)

SamplingRate = Optional[Union[int, Tuple[int, int]]]


@dataclass(init=False)
class DDARequest:
    """Parameters for one native DDA analysis.

    Parameters stay close to the binary flags. ``channels`` are 1-based unless
    a legacy caller includes channel ``0``; in that case every channel is
    shifted by one for the binary command.
    """

    file_path: str
    channels: List[int]
    binary_channels: List[int]
    variants: List[str]
    flavors: List[str]
    WL: Optional[int]
    WS: Optional[int]
    window_length: Optional[int]
    window_step: Optional[int]
    delays: List[int]
    model_terms: List[int]
    model_params: List[int]
    derivative_points: int
    dm: int
    model_dimension: int
    order: int
    polynomial_order: int
    nr_tau: int
    num_tau: int
    time_range: Optional[Tuple[float, float]]
    ct_window_length: Optional[int]
    ct_window_step: Optional[int]
    select: Optional[List[int]]
    input_format: FileType
    sampling_rate: SamplingRate
    TM: int
    tm: int
    out_fn: Optional[str]
    passthrough_args: List[str]

    def __init__(
        self,
        file_path: str,
        channels: Sequence[int],
        variants: Optional[Sequence[str]] = None,
        *,
        flavors: Optional[Sequence[str]] = None,
        window_length: Optional[int] = None,
        window_step: Optional[int] = None,
        WL: Optional[int] = None,
        WS: Optional[int] = None,
        delays: Optional[Sequence[int]] = None,
        model_params: Optional[Sequence[int]] = None,
        model: Optional[
            Union[Sequence[int], Sequence[Sequence[int]], np.ndarray]
        ] = None,
        model_encoding: Optional[
            Union[Sequence[int], Sequence[Sequence[int]], np.ndarray]
        ] = None,
        derivative_points: Optional[int] = None,
        dm: Optional[int] = None,
        model_dimension: Optional[int] = None,
        polynomial_order: Optional[int] = None,
        order: Optional[int] = None,
        num_tau: Optional[int] = None,
        nr_tau: Optional[int] = None,
        time_range: Optional[Tuple[float, float]] = None,
        ct_window_length: Optional[int] = None,
        ct_window_step: Optional[int] = None,
        WL_CT: Optional[int] = None,
        WS_CT: Optional[int] = None,
        select: Optional[Sequence[int]] = None,
        input_format: Optional[Union[str, FileType]] = None,
        sampling_rate: Optional[Union[int, float, Sequence[Union[int, float]]]] = None,
        TM: Optional[int] = None,
        out_fn: Optional[str] = None,
        tau_file: Optional[str] = None,
        tau2: Optional[Sequence[int]] = None,
        model2: Optional[Sequence[int]] = None,
        no_norm: bool = False,
        WN_list: Optional[Sequence[int]] = None,
    ) -> None:
        self.file_path = str(file_path)
        self.channels = [int(ch) for ch in channels]
        self.binary_channels = _normalize_channels(self.channels)

        self.select = _normalize_select(select)
        self.variants = _resolve_variants(variants, flavors, self.select)
        self.flavors = self.variants

        self.WL = _resolve_optional_int_alias("WL", WL, "window_length", window_length)
        self.WS = _resolve_optional_int_alias("WS", WS, "window_step", window_step)
        self.window_length = self.WL
        self.window_step = self.WS

        self.ct_window_length = _resolve_optional_int_alias(
            "WL_CT", WL_CT, "ct_window_length", ct_window_length
        )
        self.ct_window_step = _resolve_optional_int_alias(
            "WS_CT", WS_CT, "ct_window_step", ct_window_step
        )

        self.delays = _as_int_list("delays", delays or DEFAULT_DELAYS)
        self.nr_tau = _resolve_positive_int_alias("nr_tau", nr_tau, "num_tau", num_tau)
        self.num_tau = self.nr_tau

        self.derivative_points = _resolve_derivative_points(
            derivative_points, dm, model_dimension
        )
        self.dm = self.derivative_points
        self.model_dimension = self.derivative_points
        self.order = _resolve_positive_int_alias(
            "order", order, "polynomial_order", polynomial_order
        )
        self.polynomial_order = self.order

        _validate_custom_model_request(
            model=model,
            model_encoding=model_encoding,
            derivative_points=derivative_points,
            dm=dm,
            model_dimension=model_dimension,
            order=order,
            polynomial_order=polynomial_order,
        )
        self.model_terms = _resolve_model_terms(
            model=model,
            model_encoding=model_encoding,
            model_params=model_params,
            nr_tau=self.nr_tau,
            order=self.order,
        )
        self.model_params = self.model_terms

        self.time_range = _normalize_time_range(time_range)
        self.input_format = _resolve_input_format(self.file_path, input_format)
        self.sampling_rate = _normalize_sampling_rate(sampling_rate)
        self.TM = _resolve_tm(self.delays, TM)
        self.tm = self.TM
        self.out_fn = out_fn
        self.passthrough_args = _build_passthrough_args(
            tau_file=tau_file,
            tau2=tau2,
            model2=model2,
            no_norm=no_norm,
            WN_list=WN_list,
        )


class Flags:
    DATA_FILE = "-DATA_FN"
    OUTPUT_FILE = "-OUT_FN"
    CHANNEL_LIST = "-CH_list"
    SELECT_MASK = "-SELECT"
    MODEL = "-MODEL"
    DELAY_VALUES = "-TAU"
    MODEL_DIMENSION = "-dm"
    POLYNOMIAL_ORDER = "-order"
    NUM_TAU = "-nr_tau"
    WINDOW_LENGTH = "-WL"
    WINDOW_STEP = "-WS"
    CT_WINDOW_LENGTH = "-WL_CT"
    CT_WINDOW_STEP = "-WS_CT"
    TIME_BOUNDS = "-StartEnd"
    SAMPLING_RATE = "-SR"


class Defaults:
    MODEL_PARAMS = DEFAULT_MODEL_PARAMS
    MODEL_DIMENSION = DEFAULT_DERIVATIVE_POINTS
    DERIVATIVE_POINTS = DEFAULT_DERIVATIVE_POINTS
    POLYNOMIAL_ORDER = DEFAULT_POLYNOMIAL_ORDER
    NUM_TAU = DEFAULT_NUM_TAU
    WINDOW_LENGTH = DEFAULT_WINDOW_LENGTH
    WINDOW_STEP = DEFAULT_WINDOW_STEP
    WL = DEFAULT_WINDOW_LENGTH
    WS = DEFAULT_WINDOW_STEP
    DELAYS = DEFAULT_DELAYS
    SAMPLING_RATE = None


def _normalize_channels(channels: Sequence[int]) -> List[int]:
    normalized = [int(ch) for ch in channels]
    if not normalized:
        raise ValueError("At least one channel must be provided")
    if any(ch < 0 for ch in normalized):
        raise ValueError(
            "Channels must be positive 1-based indices, or legacy 0-based indices"
        )
    if any(ch == 0 for ch in normalized):
        return [ch + 1 for ch in normalized]
    return normalized


def _normalize_select(select: Optional[Sequence[int]]) -> Optional[List[int]]:
    if select is None:
        return None
    normalized = [int(bit) for bit in select]
    if len(normalized) != SELECT_MASK_SIZE:
        raise ValueError(f"select must have {SELECT_MASK_SIZE} entries")
    if any(bit not in (0, 1) for bit in normalized):
        raise ValueError("select entries must be 0 or 1")
    if not any(normalized):
        raise ValueError("select must enable at least one variant")
    return normalized


def _resolve_variants(
    variants: Optional[Sequence[str]],
    flavors: Optional[Sequence[str]],
    select: Optional[List[int]],
) -> List[str]:
    if select is not None:
        resolved = parse_select_mask(select)
        if not resolved:
            raise ValueError("select must enable at least one non-reserved variant")
        return resolved

    selected = flavors if flavors is not None else variants
    if selected is None:
        selected = ["ST"]
    resolved = [str(flavor).upper() for flavor in selected]
    if not resolved:
        raise ValueError("At least one flavor must be provided")
    unknown = [flavor for flavor in resolved if get_variant_by_abbrev(flavor) is None]
    if unknown:
        raise ValueError(f"Unknown DDA flavor(s): {unknown}")
    return resolved


def _resolve_optional_int_alias(
    preferred_name: str,
    preferred: Optional[int],
    legacy_name: str,
    legacy: Optional[int],
) -> Optional[int]:
    if preferred is not None and legacy is not None and int(preferred) != int(legacy):
        raise ValueError(
            f"Conflicting {preferred_name!r} and {legacy_name!r} values: "
            f"{preferred} and {legacy}"
        )
    value = preferred if preferred is not None else legacy
    if value is None:
        return None
    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"{preferred_name} must be positive")
    return normalized


def _resolve_positive_int_alias(
    preferred_name: str,
    preferred: Optional[int],
    legacy_name: str,
    legacy: Optional[int],
) -> int:
    value = _resolve_optional_int_alias(preferred_name, preferred, legacy_name, legacy)
    if value is None:
        if preferred_name == "nr_tau":
            return DEFAULT_NUM_TAU
        if preferred_name == "order":
            return DEFAULT_POLYNOMIAL_ORDER
        raise ValueError(f"{preferred_name} must be provided")
    return value


def _resolve_derivative_points(
    derivative_points: Optional[int],
    dm: Optional[int],
    model_dimension: Optional[int],
) -> int:
    values = [
        int(value)
        for value in (derivative_points, dm, model_dimension)
        if value is not None
    ]
    if not values:
        return DEFAULT_DERIVATIVE_POINTS
    reference = values[0]
    if any(value != reference for value in values[1:]):
        raise ValueError("derivative_points, dm, and model_dimension disagree")
    if reference <= 0:
        raise ValueError("derivative_points must be positive")
    return reference


def _validate_custom_model_request(
    *,
    model: Any,
    model_encoding: Any,
    derivative_points: Optional[int],
    dm: Optional[int],
    model_dimension: Optional[int],
    order: Optional[int],
    polynomial_order: Optional[int],
) -> None:
    if model is None and model_encoding is None:
        return
    has_derivative_points = any(
        value is not None for value in (derivative_points, dm, model_dimension)
    )
    has_order = order is not None or polynomial_order is not None
    if not has_derivative_points or not has_order:
        raise ValueError("Passing model requires explicit derivative_points and order")


def _resolve_model_terms(
    *,
    model: Any,
    model_encoding: Any,
    model_params: Optional[Sequence[int]],
    nr_tau: int,
    order: int,
) -> List[int]:
    selected = model_encoding
    if selected is None:
        selected = model
    if selected is None:
        selected = model_params
    if selected is None:
        return list(DEFAULT_MODEL_PARAMS)

    if _is_matrix_like(selected):
        return model_matrix_to_encoding(
            selected,
            num_delays=nr_tau,
            polynomial_order=order,
        )
    return _as_int_list("model", selected)


def _is_matrix_like(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.ndim == 2
    if isinstance(value, (str, bytes)):
        return False
    try:
        rows = list(value)
    except TypeError:
        return False
    if not rows:
        return False
    return isinstance(rows[0], Iterable) and not isinstance(rows[0], (str, bytes))


def _as_int_list(name: str, value: Sequence[int]) -> List[int]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a list of integers")
    try:
        values = list(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a list of integers") from exc
    if not values:
        raise ValueError(f"{name} must not be empty")
    normalized = []
    for item in values:
        if not isinstance(item, (int, np.integer)):
            raise ValueError(f"{name} must contain only integers")
        normalized.append(int(item))
    return normalized


def _normalize_time_range(
    time_range: Optional[Tuple[float, float]],
) -> Optional[Tuple[float, float]]:
    if time_range is None:
        return None
    if len(time_range) != 2:
        raise ValueError("time_range must contain exactly two values")
    start, stop = float(time_range[0]), float(time_range[1])
    return start, stop


def _resolve_input_format(
    file_path: str, input_format: Optional[Union[str, FileType]]
) -> FileType:
    if isinstance(input_format, FileType):
        return input_format
    if input_format is not None:
        normalized = str(input_format).strip().lstrip(":-").upper()
        if normalized == "ASCII":
            return FileType.ASCII
        if normalized == "EDF":
            return FileType.EDF
        raise ValueError("input_format must be 'ascii' or 'edf'")

    detected = FileType.from_extension(Path(file_path).suffix)
    return detected if detected is not None else FileType.ASCII


def _normalize_sampling_rate(
    sampling_rate: Optional[Union[int, float, Sequence[Union[int, float]]]],
) -> SamplingRate:
    if sampling_rate is None:
        return None
    if isinstance(sampling_rate, (int, float, np.integer, np.floating)):
        return _normalize_sampling_rate_value("Sampling rate", sampling_rate)
    values = list(sampling_rate)
    if len(values) != 2:
        raise ValueError("sampling_rate must be None, a scalar, or exactly two numbers")
    return (
        _normalize_sampling_rate_value("First sampling rate", values[0]),
        _normalize_sampling_rate_value("Second sampling rate", values[1]),
    )


def _normalize_sampling_rate_value(name: str, value: Union[int, float]) -> int:
    if not np.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    if not float(value).is_integer():
        raise ValueError(f"{name} must be integer-valued")
    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"{name} must be positive")
    return normalized


def sampling_rate_args(sampling_rate: SamplingRate) -> List[str]:
    """Render normalized sampling-rate values for the native CLI."""
    if sampling_rate is None:
        return []
    if isinstance(sampling_rate, tuple):
        return [str(sampling_rate[0]), str(sampling_rate[1])]
    return [str(sampling_rate)]


def _resolve_tm(delays: Sequence[int], TM: Optional[int]) -> int:
    if TM is not None:
        tm = int(TM)
        if tm < 0:
            raise ValueError("TM must be non-negative")
        return tm
    return max(delays) if delays else 0


def _build_passthrough_args(
    *,
    tau_file: Optional[str],
    tau2: Optional[Sequence[int]],
    model2: Optional[Sequence[int]],
    no_norm: bool,
    WN_list: Optional[Sequence[int]],
) -> List[str]:
    args: List[str] = []
    if tau_file is not None:
        args.extend(["-TAU_file", str(tau_file)])
    if tau2 is not None:
        args.append("-TAU2")
        args.extend(str(value) for value in _as_int_list("tau2", tau2))
    if model2 is not None:
        args.append("-MODEL2")
        args.extend(str(value) for value in _as_int_list("model2", model2))
    if no_norm:
        args.append("-NoNorm")
    if WN_list is not None:
        args.append("-WN_list")
        args.extend(str(value) for value in _as_int_list("WN_list", WN_list))
    return args


__all__ = ["DDARequest", "Defaults", "Flags", "SamplingRate"]

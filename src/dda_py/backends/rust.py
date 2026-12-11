"""Thin Python interface to the pure-Rust ``ddalab`` executable."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from itertools import combinations, permutations
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..core.results import (
    DelayParameters,
    RustDDAResult,
    RustVariantResult,
    WindowParameters,
)
from ..workflows.api import _extract_data, _write_temp_ascii

DDALAB_BINARY_ENV_VAR = "DDALAB_BINARY_PATH"
RUST_VARIANT_IDS = (
    "ST",
    "CT",
    "CD",
    "CCD",
    "CCDLOG",
    "CCDPR2",
    "CCDSIG",
    "CCDSTAB",
    "TRCCD",
    "MVCCD",
    "DE",
    "SY",
)

_VARIANT_ALIASES = {
    "single_timeseries": "ST",
    "cross_timeseries": "CT",
    "cross_dynamical": "CD",
    "conditional_cross_dynamical": "CCD",
    "conditional_cross_dynamical_log_mse_ratio": "CCDLOG",
    "conditional_cross_dynamical_partial_r2": "CCDPR2",
    "conditional_cross_dynamical_significance": "CCDSIG",
    "conditional_cross_dynamical_stability": "CCDSTAB",
    "temporally_regularized_conditional_cross_dynamical": "TRCCD",
    "multivariate_conditional_cross_dynamical": "MVCCD",
    "dynamical_ergodicity": "DE",
    "synchronization": "SY",
    "synchronisation": "SY",
}

_CONFIG_FIELD_NAMES = {
    "selected_channels": "selectedChannels",
    "ct_channel_pairs": "ctChannelPairs",
    "cd_channel_pairs": "cdChannelPairs",
    "conditioning_channels": "conditioningChannels",
    "conditioning_strategy": "conditioningStrategy",
    "surrogate_shifts": "surrogateShifts",
    "temporal_lambda": "temporalLambda",
    "max_active_sources": "maxActiveSources",
}


class RustBackendError(RuntimeError):
    """Raised when ``ddalab`` cannot execute or returns invalid JSON."""


@dataclass(frozen=True)
class _RunOptions:
    binary: str
    file_path: Path
    channels: Sequence[int]
    variants: Sequence[str]
    delays: Sequence[int]
    model: Optional[Sequence[int]]
    wl: int
    ws: int
    ct_wl: Optional[int]
    ct_ws: Optional[int]
    ct_pairs: Optional[Sequence[Tuple[int, int]]]
    cd_pairs: Optional[Sequence[Tuple[int, int]]]
    config_path: Optional[Path]
    sampling_rate: Optional[float]
    start: Optional[float]
    end: Optional[float]
    start_sample: Optional[int]
    end_sample: Optional[int]
    model_dimension: int
    polynomial_order: int
    num_tau: int
    highpass: Optional[float] = None
    lowpass: Optional[float] = None
    notch: Optional[float] = None
    reference: Optional[str] = None
    electrodes: Optional[Path] = None
    device: Optional[str] = None


def find_rust_binary(
    explicit_path: Optional[Union[str, os.PathLike]] = None,
) -> Optional[str]:
    """Locate ``ddalab`` from explicit, configured, sibling, PATH, or Python env locations."""
    if explicit_path is not None:
        path = Path(explicit_path).expanduser()
        return str(path) if path.is_file() else None

    configured = os.environ.get(DDALAB_BINARY_ENV_VAR)
    if configured:
        path = Path(configured).expanduser()
        if path.is_file():
            return str(path)

    binary_name = "ddalab.exe" if os.name == "nt" else "ddalab"
    packages_dir = Path(__file__).resolve().parents[3].parent
    for base in (packages_dir / "dda-rs" / "target", packages_dir.parent / "target"):
        for profile in ("release", "debug"):
            candidate = base / profile / binary_name
            if candidate.is_file():
                return str(candidate)

    installed = shutil.which("ddalab")
    if installed:
        return installed

    exe_dir = Path(sys.executable).resolve().parent
    for candidate in (exe_dir / binary_name, exe_dir / "Scripts" / binary_name):
        if candidate.is_file():
            return str(candidate)
    return None


def require_rust_binary(
    explicit_path: Optional[Union[str, os.PathLike]] = None,
) -> str:
    path = find_rust_binary(explicit_path)
    if path is None:
        raise FileNotFoundError(
            "The pure-Rust 'ddalab' executable was not found. Pass rust_binary=..., "
            f"set ${DDALAB_BINARY_ENV_VAR}, or install ddalab on PATH."
        )
    return path


def normalize_rust_variant(variant: str) -> str:
    token = str(variant).strip().lower().replace("-", "_").replace(" ", "_")
    canonical = token.upper()
    if canonical in RUST_VARIANT_IDS:
        return canonical
    try:
        return _VARIANT_ALIASES[token]
    except KeyError as exc:
        choices = ", ".join(RUST_VARIANT_IDS)
        raise ValueError(
            f"Unknown dda-rs variant {variant!r}. Expected one of: {choices}"
        ) from exc


def run_rust(
    data: Any,
    *,
    sfreq: float = 1.0,
    channels: Optional[Sequence[Union[int, str]]] = None,
    variants: Sequence[str] = ("ST",),
    rust_binary: Optional[Union[str, os.PathLike]] = None,
    **kwargs: Any,
) -> RustDDAResult:
    """Run the pure-Rust engine on a NumPy array or MNE Raw object."""
    array, actual_sfreq, labels = _extract_data(data, sfreq, channels)
    input_path = _write_temp_ascii(array)
    try:
        result = run_rust_file(
            input_path,
            channels=list(range(array.shape[0])),
            variants=variants,
            sampling_rate=actual_sfreq,
            rust_binary=rust_binary,
            **kwargs,
        )
    finally:
        Path(input_path).unlink(missing_ok=True)

    result.file_path = "<array>"
    result.channels = labels
    for variant in result.variant_results:
        if variant.variant_id in {"ST", "DE", "SY"} and variant.n_rows == len(labels):
            variant.channel_labels = list(labels)
    return result


def run_rust_file(
    file_path: Union[str, os.PathLike],
    *,
    channels: Optional[Sequence[int]] = None,
    variants: Sequence[str] = ("ST",),
    delays: Sequence[int] = (7, 10),
    model: Optional[Sequence[int]] = None,
    wl: int = 200,
    ws: int = 100,
    ct_wl: Optional[int] = None,
    ct_ws: Optional[int] = None,
    ct_pairs: Optional[Sequence[Sequence[int]]] = None,
    cd_pairs: Optional[Sequence[Sequence[int]]] = None,
    variant_configs: Optional[Mapping[str, Mapping[str, Any]]] = None,
    sampling_rate: Optional[float] = None,
    start: Optional[float] = None,
    end: Optional[float] = None,
    start_sample: Optional[int] = None,
    end_sample: Optional[int] = None,
    model_dimension: int = 4,
    polynomial_order: int = 4,
    num_tau: int = 2,
    highpass: Optional[float] = None,
    lowpass: Optional[float] = None,
    notch: Optional[float] = None,
    reference: Optional[str] = None,
    electrodes: Optional[Union[str, os.PathLike]] = None,
    device: Optional[str] = None,
    rust_binary: Optional[Union[str, os.PathLike]] = None,
) -> RustDDAResult:
    """Run any dda-rs variant on an EDF, BDF, BrainVision, EEGLAB, FIFF, NWB, CSV, or ASCII file.

    Channel and pair indices are 0-based, matching ``dda-rs``.
    """
    path = Path(file_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    selected_channels = _normalize_channels(channels)
    selected_variants = _normalize_variants(variants)
    normalized_ct_pairs = _normalize_pairs(ct_pairs, "ct_pairs")
    normalized_cd_pairs = _normalize_pairs(cd_pairs, "cd_pairs")
    if "CT" in selected_variants and normalized_ct_pairs is None:
        normalized_ct_pairs = list(combinations(selected_channels, 2))
    if "CD" in selected_variants and normalized_cd_pairs is None:
        normalized_cd_pairs = list(permutations(selected_channels, 2))

    config_path = _write_variant_configs(variant_configs)
    try:
        command = _build_command(
            _RunOptions(
                binary=require_rust_binary(rust_binary),
                file_path=path,
                channels=selected_channels,
                variants=selected_variants,
                delays=delays,
                model=model,
                wl=wl,
                ws=ws,
                ct_wl=ct_wl,
                ct_ws=ct_ws,
                ct_pairs=normalized_ct_pairs,
                cd_pairs=normalized_cd_pairs,
                config_path=config_path,
                sampling_rate=sampling_rate,
                start=start,
                end=end,
                start_sample=start_sample,
                end_sample=end_sample,
                model_dimension=model_dimension,
                polynomial_order=polynomial_order,
                num_tau=num_tau,
                highpass=highpass,
                lowpass=lowpass,
                notch=notch,
                reference=reference,
                electrodes=Path(electrodes).expanduser() if electrodes is not None else None,
                device=device,
            )
        )
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise RustBackendError(f"Failed to execute ddalab: {exc}") from exc
    finally:
        if config_path is not None:
            config_path.unlink(missing_ok=True)

    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "unknown error"
        raise RustBackendError(
            f"ddalab failed with exit code {completed.returncode}: {detail}"
        )
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RustBackendError("ddalab returned invalid JSON") from exc
    return _parse_result(payload)


def _build_command(options: _RunOptions) -> list[str]:
    command = [
        options.binary,
        "run",
        "--file",
        str(options.file_path),
        "--variants",
        *options.variants,
        "--wl",
        str(options.wl),
        "--ws",
        str(options.ws),
        "--delays",
        *(str(delay) for delay in options.delays),
        "--dm",
        str(options.model_dimension),
        "--order",
        str(options.polynomial_order),
        "--nr-tau",
        str(options.num_tau),
        "--compact",
        "--quiet",
    ]
    if options.channels:
        command.extend(["--channels", *(str(channel) for channel in options.channels)])
    if options.model is not None:
        command.extend(["--model", *(str(term) for term in options.model)])
    _append_option(command, "--ct-wl", options.ct_wl)
    _append_option(command, "--ct-ws", options.ct_ws)
    _append_pairs(command, "--ct-pairs", options.ct_pairs)
    _append_pairs(command, "--cd-pairs", options.cd_pairs)
    _append_option(command, "--variant-configs", options.config_path)
    _append_option(command, "--sr", options.sampling_rate)
    _append_option(command, "--highpass", options.highpass)
    _append_option(command, "--lowpass", options.lowpass)
    _append_option(command, "--notch", options.notch)
    _append_option(command, "--reference", options.reference)
    _append_option(command, "--electrodes", options.electrodes)
    _append_option(command, "--device", options.device)
    _append_option(command, "--start", options.start)
    _append_option(command, "--end", options.end)
    _append_option(command, "--start-sample", options.start_sample)
    _append_option(command, "--end-sample", options.end_sample)
    return command


def _append_option(command: list[str], flag: str, value: Any) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def _append_pairs(
    command: list[str], flag: str, pairs: Optional[Sequence[Tuple[int, int]]]
) -> None:
    if pairs:
        command.extend([flag, *(f"{left},{right}" for left, right in pairs)])


def _normalize_channels(channels: Optional[Sequence[int]]) -> list[int]:
    if channels is None:
        return []
    normalized = [int(channel) for channel in channels]
    if any(channel < 0 for channel in normalized):
        raise ValueError("channels must contain non-negative 0-based indices")
    return normalized


def _normalize_variants(variants: Sequence[str]) -> list[str]:
    normalized = []
    for variant in variants:
        canonical = normalize_rust_variant(variant)
        if canonical not in normalized:
            normalized.append(canonical)
    if not normalized:
        raise ValueError("At least one dda-rs variant must be selected")
    return normalized


def _normalize_pairs(
    pairs: Optional[Sequence[Sequence[int]]], name: str
) -> Optional[list[Tuple[int, int]]]:
    if pairs is None:
        return None
    normalized = []
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError(f"{name} entries must contain two channel indices")
        left, right = int(pair[0]), int(pair[1])
        if left < 0 or right < 0:
            raise ValueError(f"{name} must contain non-negative channel indices")
        if left == right:
            raise ValueError(f"{name} cannot contain identical channels")
        normalized.append((left, right))
    return normalized


def _write_variant_configs(
    configs: Optional[Mapping[str, Mapping[str, Any]]],
) -> Optional[Path]:
    if configs is None:
        return None
    payload = {
        str(variant): {
            _CONFIG_FIELD_NAMES.get(str(key), str(key)): _json_compatible(value)
            for key, value in config.items()
        }
        for variant, config in configs.items()
    }
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", prefix="dda_variant_configs_", delete=False
    ) as handle:
        json.dump(payload, handle)
        return Path(handle.name)


def _json_compatible(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    return value


def _parse_result(payload: Mapping[str, Any]) -> RustDDAResult:
    try:
        if "variants" in payload and "variant_results" not in payload:
            return _parse_document_result(payload)
        return _parse_legacy_result(payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise RustBackendError(f"Invalid ddalab result payload: {exc}") from exc


def _parse_document_result(payload: Mapping[str, Any]) -> RustDDAResult:
    reproduction = payload.get("reproduction") or {}
    request = reproduction.get("request") or {}
    window = request.get("window_parameters") or {}
    delays_req = request.get("delay_parameters") or {}
    variant_payloads = payload.get("variants") or []
    variants = [_parse_document_variant_result(item) for item in variant_payloads]
    primary = variants[0] if variants else None
    delays = reproduction.get("delays")
    if delays is None:
        delays = delays_req.get("delays", [])
    return RustDDAResult(
        id=str(payload["id"]),
        file_path=str(request.get("file_path") or payload.get("file_name") or ""),
        channels=[str(channel) for channel in reproduction.get("selected_channel_names", [])],
        q_matrix=primary.q_matrix if primary is not None else np.empty((0, 0), dtype=float),
        variant_results=variants,
        raw_output=None,
        window_params=WindowParameters(
            WL=window.get("window_length", reproduction.get("window_length_samples")),
            WS=window.get("window_step", reproduction.get("window_step_samples")),
            ct_window_length=window.get("ct_window_length"),
            ct_window_step=window.get("ct_window_step"),
        ),
        delay_params=DelayParameters(delays=[int(delay) for delay in delays]),
        created_at=str(payload.get("created_at_iso") or ""),
        error_values=primary.error_values if primary is not None else None,
        window_centers=_optional_vector(payload.get("window_centers_seconds")),
    )


def _parse_document_variant_result(payload: Mapping[str, Any]) -> RustVariantResult:
    labels = payload.get("row_labels")
    return RustVariantResult(
        variant_id=str(payload["id"]),
        variant_name=str(payload.get("label", payload["id"])),
        q_matrix=_matrix(payload.get("matrix", [])),
        channel_labels=[str(label) for label in labels] if labels is not None else None,
        error_values=_optional_matrix(payload.get("fit_error_matrix")),
        coefficients=_optional_cube(payload.get("coefficient_matrices")),
    )


def _parse_legacy_result(payload: Mapping[str, Any]) -> RustDDAResult:
    window = payload["window_parameters"]
    delays = payload["delay_parameters"]
    variant_payloads = payload.get("variant_results") or []
    variants = [_parse_variant_result(item) for item in variant_payloads]
    return RustDDAResult(
        id=str(payload["id"]),
        file_path=str(payload["file_path"]),
        channels=[str(channel) for channel in payload.get("channels", [])],
        q_matrix=_matrix(payload.get("q_matrix", [])),
        variant_results=variants,
        raw_output=payload.get("raw_output"),
        window_params=WindowParameters(
            WL=window.get("window_length"),
            WS=window.get("window_step"),
            ct_window_length=window.get("ct_window_length"),
            ct_window_step=window.get("ct_window_step"),
        ),
        delay_params=DelayParameters(
            delays=[int(delay) for delay in delays.get("delays", [])]
        ),
        created_at=str(payload["created_at"]),
        error_values=_optional_vector(payload.get("error_values")),
    )


def _parse_variant_result(payload: Mapping[str, Any]) -> RustVariantResult:
    labels = payload.get("channel_labels")
    return RustVariantResult(
        variant_id=str(payload["variant_id"]),
        variant_name=str(payload["variant_name"]),
        q_matrix=_matrix(payload.get("q_matrix", [])),
        channel_labels=[str(label) for label in labels] if labels is not None else None,
        error_values=_optional_vector(payload.get("error_values")),
    )


def _matrix(value: Any) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if matrix.size == 0:
        return np.empty((0, 0), dtype=float)
    if matrix.ndim != 2:
        raise ValueError("q_matrix must be two-dimensional")
    return matrix


def _optional_matrix(value: Any) -> Optional[np.ndarray]:
    return None if value is None else _matrix(value)


def _optional_cube(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    cube = np.asarray(value, dtype=float)
    if cube.size == 0:
        return np.empty((0, 0, 0), dtype=float)
    if cube.ndim != 3:
        raise ValueError("coefficient_matrices must be three-dimensional")
    return cube


def _optional_vector(value: Any) -> Optional[np.ndarray]:
    return None if value is None else np.asarray(value, dtype=float)


__all__ = [
    "DDALAB_BINARY_ENV_VAR",
    "RUST_VARIANT_IDS",
    "RustBackendError",
    "find_rust_binary",
    "require_rust_binary",
    "normalize_rust_variant",
    "run_rust",
    "run_rust_file",
]

"""Execution layer for the native DDA binary."""

from __future__ import annotations

import os
import subprocess
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from ...core.results import (
    DDAResult,
    DelayParameters,
    VariantResultData,
    WindowParameters,
)
from ...core.variants import (
    REQUIRES_SHELL_WRAPPER,
    generate_select_mask,
    get_variant_by_abbrev,
    require_binary,
)
from .output import (
    channel_labels_for_variant,
    find_output_file,
    pack_variant_result,
    read_numeric_rows,
    resolve_requested_channel_labels,
)
from .request import DDARequest, Defaults, Flags, sampling_rate_args


class DDARunner:
    """Execute ``run_DDA_AsciiEdf`` and parse its output files."""

    def __init__(self, binary_path: Optional[str] = None):
        if binary_path is None:
            self.binary_path = Path(require_binary())
        else:
            self.binary_path = Path(binary_path).expanduser()
            if not self.binary_path.exists():
                raise FileNotFoundError(f"DDA binary not found: {binary_path}")

    def run(self, request: DDARequest) -> Dict[str, Any]:
        """Run DDA and return the legacy raw dictionary format."""
        with self._output_files(request) as output_base:
            return self._parse_results(request, output_base)

    def run_structured(self, request: DDARequest) -> DDAResult:
        """Run DDA and return a structured ``DDAResult``."""
        with self._output_files(request) as output_base:
            variant_results = self._parse_variant_results(request, output_base)
            base_labels = resolve_requested_channel_labels(
                request.file_path,
                request.binary_channels,
                fallback_prefix="Channel ",
            )
            if variant_results:
                T = variant_results[0].T
                t = variant_results[0].t
                A = variant_results[0].A
            else:
                T = np.empty((0, 2), dtype=np.int64)
                t = np.empty(0, dtype=float)
                A = np.empty((0, 0), dtype=float)

            return DDAResult(
                id=str(uuid.uuid4()),
                file_path=request.file_path,
                channels=base_labels,
                T=T,
                t=t,
                A=A,
                variant_results=variant_results,
                window_params=WindowParameters(
                    request.WL,
                    request.WS,
                    request.ct_window_length,
                    request.ct_window_step,
                ),
                delay_params=DelayParameters(list(request.delays)),
                created_at=datetime.now(timezone.utc).isoformat(),
            )

    @contextmanager
    def _output_files(self, request: DDARequest) -> Iterator[str]:
        output_base, cleanup_output = self._execute(request)
        try:
            yield output_base
        finally:
            if cleanup_output:
                self._cleanup_outputs(output_base, request.variants)

    def build_command_string(self, request: DDARequest, output_base: str) -> str:
        return " ".join(
            self._build_command(request, output_base, Path(request.file_path))
        )

    def _execute(self, request: DDARequest) -> Tuple[str, bool]:
        input_file = Path(request.file_path).expanduser()
        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {request.file_path}")

        output_base, cleanup_output = self._resolve_output_base(request)
        command = self._build_command(request, output_base, input_file)

        try:
            subprocess.run(command, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                "DDA execution failed:\n"
                f"Command: {' '.join(command)}\n"
                f"Error: {exc.stderr}"
            ) from exc

        self._ensure_logical_command_info(request, output_base, input_file)
        return output_base, cleanup_output

    @staticmethod
    def _resolve_output_base(request: DDARequest) -> Tuple[str, bool]:
        if request.out_fn:
            return request.out_fn, False
        return os.path.join(
            tempfile.gettempdir(), f"dda_output_{os.getpid()}_{uuid.uuid4().hex}"
        ), True

    def _build_command(
        self, request: DDARequest, output_base: str, input_file: Path
    ) -> List[str]:
        command = _command_prefix(self.binary_path)
        command.append(request.input_format.flag)
        command.extend(["-DATA_FN", str(input_file), "-OUT_FN", output_base])

        command.append("-CH_list")
        command.extend(str(channel) for channel in request.binary_channels)

        mask = (
            request.select
            if request.select is not None
            else generate_select_mask(request.variants)
        )
        command.append("-SELECT")
        command.extend(str(bit) for bit in mask)

        command.append("-MODEL")
        command.extend(str(term) for term in request.model_terms)
        command.append("-TAU")
        command.extend(str(delay) for delay in request.delays)

        if request.WL is not None:
            command.extend(["-WL", str(request.WL)])
        if request.WS is not None:
            command.extend(["-WS", str(request.WS)])

        command.extend(["-dm", str(request.derivative_points)])
        command.extend(["-order", str(request.order)])
        command.extend(["-nr_tau", str(request.nr_tau)])

        if request.ct_window_length is not None:
            command.extend(["-WL_CT", str(request.ct_window_length)])
        if request.ct_window_step is not None:
            command.extend(["-WS_CT", str(request.ct_window_step)])

        if request.time_range is not None:
            start, stop = request.time_range
            command.extend(["-StartEnd", str(int(start)), str(int(stop))])

        rate_args = sampling_rate_args(request.sampling_rate)
        if rate_args:
            command.append("-SR")
            command.extend(rate_args)

        command.extend(request.passthrough_args)
        return command

    def _logical_command(
        self, request: DDARequest, output_base: str, input_file: Path
    ) -> List[str]:
        command = self._build_command(request, output_base, input_file)
        if len(command) >= 2 and command[0] == "sh":
            return command[1:]
        return command

    def _ensure_logical_command_info(
        self, request: DDARequest, output_base: str, input_file: Path
    ) -> None:
        info_path = Path(f"{output_base}.info")
        if info_path.exists() and info_path.read_text(encoding="utf-8").strip():
            return
        logical = self._logical_command(request, output_base, input_file)
        info_path.write_text(" ".join(logical) + "\n", encoding="utf-8")

    def _parse_results(self, request: DDARequest, output_base: str) -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        for variant_abbrev in request.variants:
            loaded = self._load_variant_channels(
                output_base, variant_abbrev, required=True
            )
            if loaded is None:
                continue
            variant, channels = loaded
            results[variant_abbrev] = {
                "channels": channels,
                "num_channels": len(channels),
                "num_timepoints": len(channels[0]["timepoints"]) if channels else 0,
                "stride": variant.stride,
            }
        return results

    def _parse_variant_results(
        self, request: DDARequest, output_base: str
    ) -> List[VariantResultData]:
        base_labels = resolve_requested_channel_labels(
            request.file_path,
            request.binary_channels,
            fallback_prefix="Channel ",
        )
        results: List[VariantResultData] = []
        for variant_abbrev in request.variants:
            loaded = self._load_variant_channels(
                output_base, variant_abbrev, required=False
            )
            if loaded is None:
                continue
            variant, channels = loaded
            if not channels:
                continue
            labels = channel_labels_for_variant(variant, base_labels)
            results.append(
                pack_variant_result(variant_abbrev, variant, channels, request, labels)
            )
        return results

    def _load_variant_channels(
        self, output_base: str, variant_abbrev: str, *, required: bool
    ) -> Optional[Tuple[Any, List[Dict[str, Any]]]]:
        variant = get_variant_by_abbrev(variant_abbrev)
        if variant is None:
            return None
        output_file = find_output_file(output_base, variant, variant_abbrev)
        if output_file is None:
            if required:
                raise FileNotFoundError(
                    f"Expected output file not found for {variant_abbrev}: "
                    f"{output_base}{variant.output_suffix}"
                )
            return None
        channels = self._parse_output_file_structured(output_file, variant.stride)[
            "channels"
        ]
        return variant, channels

    @staticmethod
    def _parse_output_file_structured(file_path: Path, stride: int) -> Dict[str, Any]:
        raw_data = read_numeric_rows(file_path)
        if not raw_data:
            return {"channels": []}

        data_columns = len(raw_data[0]) - 2
        if data_columns <= 0 or data_columns % stride != 0:
            raise ValueError(
                f"Invalid data format: {data_columns} data columns is not "
                f"divisible by stride {stride}"
            )

        num_channels = data_columns // stride
        channels = []
        for channel_idx in range(num_channels):
            timepoints = []
            for row in raw_data:
                start_col = 2 + channel_idx * stride
                values = row[start_col : start_col + stride]
                if len(values) >= 2:
                    coefficients = values[:-1]
                    error = values[-1]
                elif len(values) == 1:
                    coefficients = []
                    error = values[0]
                else:
                    coefficients = []
                    error = 0.0
                timepoints.append(
                    {
                        "window_start": int(row[0]),
                        "window_end": int(row[1]),
                        "coefficients": coefficients,
                        "error": error,
                    }
                )
            channels.append({"channel_index": channel_idx, "timepoints": timepoints})
        return {"channels": channels}

    @staticmethod
    def _cleanup_outputs(output_base: str, variants: Sequence[str]) -> None:
        for variant_abbrev in variants:
            variant = get_variant_by_abbrev(variant_abbrev)
            if variant is not None:
                Path(f"{output_base}{variant.output_suffix}").unlink(missing_ok=True)
            Path(f"{output_base}_{variant_abbrev}").unlink(missing_ok=True)
        Path(f"{output_base}.info").unlink(missing_ok=True)


def run_DDA(
    *,
    file_path: str,
    channels: Sequence[int],
    flavors: Optional[Sequence[str]] = None,
    variants: Optional[Sequence[str]] = None,
    binary_path: Optional[str] = None,
    **kwargs: Any,
) -> DDAResult:
    """Run the native DDA binary with Julia-parity keyword arguments."""
    request = DDARequest(
        file_path=file_path,
        channels=channels,
        flavors=flavors,
        variants=variants,
        **kwargs,
    )
    return DDARunner(binary_path=binary_path).run_structured(request)


def build_command_string(
    runner: DDARunner, request: DDARequest, output_base: str
) -> str:
    """Render a native command as a string for diagnostics and tests."""
    return runner.build_command_string(request, output_base)


def _command_prefix(binary_path: Path) -> List[str]:
    if REQUIRES_SHELL_WRAPPER and os.name != "nt":
        return ["sh", str(binary_path)]
    return [str(binary_path)]


__all__ = [
    "DDARequest",
    "DDARunner",
    "Defaults",
    "Flags",
    "build_command_string",
    "run_DDA",
]

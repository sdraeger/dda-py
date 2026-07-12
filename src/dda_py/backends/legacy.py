"""Compatibility facade for the original ``dda_py.dda`` API.

New code should use :mod:`dda_py.backends.native`. This module keeps the historical
tuple-returning interface while delegating command construction to the single
maintained runner implementation.
"""

from __future__ import annotations

import asyncio
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .native import DDARequest, DDARunner as _CoreRunner
from ..core.variants import FileType

DEFAULT_MODEL_DIMENSION = 4
DEFAULT_POLYNOMIAL_ORDER = 4
DEFAULT_NUM_TAU = 2
DEFAULT_WINDOW_LENGTH = 200
DEFAULT_WINDOW_STEP = 100
DEFAULT_MODEL_PARAMS = [1, 2, 10]
DEFAULT_DELAYS = [7, 10]

__all__ = ["DDARunner", "init", "DDA_BINARY_PATH", "run_dda", "run_dda_async"]

DDA_BINARY_PATH: Optional[str] = None


def init(dda_binary_path: str) -> str:
    """Set the binary used by compatibility helpers."""
    path = Path(dda_binary_path)
    if not path.exists():
        raise FileNotFoundError(f"DDA binary not found at {dda_binary_path}")

    global DDA_BINARY_PATH
    DDA_BINARY_PATH = str(path)
    print(f"Set DDA_BINARY_PATH to {DDA_BINARY_PATH}")
    return DDA_BINARY_PATH


class DDARunner:
    """Adapter preserving the original tuple-returning runner."""

    def __init__(self, binary_path: Optional[str] = None):
        resolved = binary_path or DDA_BINARY_PATH
        if not resolved:
            raise ValueError(
                "DDA binary path must be initialized via init() or provided."
            )
        self.binary_path = str(resolved)
        self._runner = _CoreRunner(binary_path=self.binary_path)

    @staticmethod
    def _create_tempfile(subdir: Optional[str] = None, **kwargs) -> Path:
        directory = Path(tempfile.gettempdir()) / ".dda" / (subdir or "")
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=directory, delete=False, **kwargs
        ) as handle:
            return Path(handle.name)

    def _make_request(
        self,
        input_file: str,
        output_file: str,
        channel_list: List[int],
        bounds: Optional[Tuple[int, int]] = None,
        cpu_time: bool = False,
        select_mask: Optional[List[int]] = None,
        model_params: Optional[List[int]] = None,
        delays: Optional[List[int]] = None,
        window_length: Optional[int] = None,
        window_step: Optional[int] = None,
        ct_window_length: Optional[int] = None,
        ct_window_step: Optional[int] = None,
        model_dimension: Optional[int] = None,
        polynomial_order: Optional[int] = None,
        num_tau: Optional[int] = None,
    ) -> DDARequest:
        select = list(select_mask) if select_mask is not None else None
        if select is not None and len(select) == 4:
            select.extend([0, 0])

        request = DDARequest(
            file_path=input_file,
            channels=channel_list,
            select=select,
            WL=(window_length if window_length is not None else DEFAULT_WINDOW_LENGTH),
            WS=window_step if window_step is not None else DEFAULT_WINDOW_STEP,
            delays=delays if delays is not None else DEFAULT_DELAYS,
            model_params=(
                model_params if model_params is not None else DEFAULT_MODEL_PARAMS
            ),
            derivative_points=(
                model_dimension
                if model_dimension is not None
                else DEFAULT_MODEL_DIMENSION
            ),
            order=(
                polynomial_order
                if polynomial_order is not None
                else DEFAULT_POLYNOMIAL_ORDER
            ),
            nr_tau=num_tau if num_tau is not None else DEFAULT_NUM_TAU,
            time_range=bounds,
            WL_CT=ct_window_length,
            WS_CT=ct_window_step,
            input_format=FileType.EDF,
            out_fn=output_file,
        )
        if cpu_time:
            request.passthrough_args.append("-CPUtime")
        return request

    def _make_command(
        self,
        input_file: str,
        output_file: str,
        channel_list: List[int],
        bounds: Optional[Tuple[int, int]] = None,
        cpu_time: bool = False,
        select_mask: Optional[List[int]] = None,
        model_params: Optional[List[int]] = None,
        delays: Optional[List[int]] = None,
        window_length: Optional[int] = None,
        window_step: Optional[int] = None,
        ct_window_length: Optional[int] = None,
        ct_window_step: Optional[int] = None,
        model_dimension: Optional[int] = None,
        polynomial_order: Optional[int] = None,
        num_tau: Optional[int] = None,
    ) -> List[str]:
        request = self._make_request(
            input_file,
            output_file,
            channel_list,
            bounds,
            cpu_time,
            select_mask,
            model_params,
            delays,
            window_length,
            window_step,
            ct_window_length,
            ct_window_step,
            model_dimension,
            polynomial_order,
            num_tau,
        )
        return self._runner._build_command(
            request, output_file, Path(input_file).expanduser()
        )

    @staticmethod
    def _process_output(output_path: Path) -> Tuple[np.ndarray, Path]:
        st_path = output_path.with_name(f"{output_path.stem}_ST")
        if not st_path.exists():
            st_path = output_path.with_suffix(f"{output_path.suffix}_ST")

        values = np.atleast_2d(np.loadtxt(st_path))
        if values.shape[1] > 2:
            values = values[:, 2:][:, 1::4].T
        return values, st_path

    def run(
        self,
        input_file: str,
        output_file: Optional[str] = None,
        channel_list: Optional[List[int]] = None,
        bounds: Optional[Tuple[int, int]] = None,
        cpu_time: bool = False,
        raise_on_error: bool = False,
        **kwargs,
    ) -> Tuple[np.ndarray, Path]:
        output_path = Path(output_file) if output_file else self._create_tempfile()
        command = self._make_command(
            input_file,
            str(output_path),
            channel_list or [],
            bounds,
            cpu_time,
            **kwargs,
        )
        subprocess.run(
            command,
            capture_output=raise_on_error,
            check=raise_on_error,
        )
        return self._process_output(output_path)

    async def run_async(self, *args, **kwargs) -> Tuple[np.ndarray, Path]:
        """Run the compatibility API without blocking the event loop."""
        return await asyncio.to_thread(self.run, *args, **kwargs)


def run_dda(*args, **kwargs) -> Tuple[np.ndarray, Path]:
    """Run through the module-level binary configured by :func:`init`."""
    return DDARunner().run(*args, **kwargs)


async def run_dda_async(*args, **kwargs) -> Tuple[np.ndarray, Path]:
    """Asynchronous counterpart to :func:`run_dda`."""
    return await DDARunner().run_async(*args, **kwargs)

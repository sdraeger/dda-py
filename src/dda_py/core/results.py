"""Structured result types shared by DDA backends and workflows.

Each result class wraps numpy arrays with metadata and provides
convenience methods for conversion to pandas DataFrames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


def _require_pandas():
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover - depends on optional environment.
        raise ImportError(
            "pandas is required for to_dataframe(). "
            "Install with: pip install 'dda-py[pandas]'"
        ) from None
    return pd


@dataclass
class WindowParameters:
    """Window parameters passed to the DDA binary."""

    WL: Optional[int] = None
    WS: Optional[int] = None
    ct_window_length: Optional[int] = None
    ct_window_step: Optional[int] = None


@dataclass
class DelayParameters:
    """Delay parameters passed to the DDA binary."""

    delays: List[int]


@dataclass
class VariantResultData:
    """Parsed output for one DDA flavor.

    ``T`` contains the first two integer columns from the binary output file.
    ``A`` contains every remaining column in output-file order.
    """

    variant_id: str
    variant_name: str
    A: np.ndarray
    coefficients: np.ndarray
    errors: np.ndarray
    T: np.ndarray
    t: np.ndarray
    window_starts: np.ndarray
    window_ends: np.ndarray
    channel_labels: Optional[List[str]]


@dataclass
class DDAResult:
    """Result returned by the direct binary-facing ``run_DDA`` API.

    Flavor matrices are exposed as dynamic attributes, for example
    ``result.ST`` and ``result.CT``. These return the corresponding flavor's
    ``A`` matrix directly, matching the Julia bindings.
    """

    id: str
    file_path: str
    channels: List[str]
    T: np.ndarray
    t: np.ndarray
    A: np.ndarray
    variant_results: List[VariantResultData]
    window_params: WindowParameters
    delay_params: DelayParameters
    created_at: str

    def __getattr__(self, name: str) -> np.ndarray:
        for result in self.__dict__.get("variant_results", ()):
            if result.variant_id == name:
                return result.A
        raise AttributeError(name)


class _CoefficientResultMixin:
    @property
    def n_windows(self) -> int:
        return self.coefficients.shape[1]

    @property
    def n_coeffs(self) -> int:
        return self.coefficients.shape[2]

    def _to_dataframe(self, label_column: str, labels: List[str]) -> "pd.DataFrame":
        pandas = _require_pandas()
        rows = []
        for entity_idx, label in enumerate(labels):
            for window_idx in range(self.n_windows):
                row: Dict[str, Any] = {
                    label_column: label,
                    "window_start": int(self.window_starts[window_idx]),
                    "window_end": int(self.window_ends[window_idx]),
                }
                row.update(
                    {
                        f"a_{coefficient_idx + 1}": float(
                            self.coefficients[entity_idx, window_idx, coefficient_idx]
                        )
                        for coefficient_idx in range(self.n_coeffs)
                    }
                )
                row["error"] = float(self.errors[entity_idx, window_idx])
                rows.append(row)
        return pandas.DataFrame(rows)


@dataclass
class STResult(_CoefficientResultMixin):
    """Single Timeseries DDA result.

    Attributes:
        coefficients: Coefficient values, shape (n_channels, n_windows, n_coeffs).
        errors: Residual error per channel per window, shape (n_channels, n_windows).
        window_starts: Window start sample indices, shape (n_windows,).
        window_ends: Window end sample indices, shape (n_windows,).
        channel_labels: Channel name strings.
        params: Parameters used for this analysis run.
    """

    coefficients: np.ndarray
    errors: np.ndarray
    window_starts: np.ndarray
    window_ends: np.ndarray
    channel_labels: List[str]
    params: Dict[str, Any]

    @property
    def n_channels(self) -> int:
        return self.coefficients.shape[0]

    def to_dataframe(self) -> "pd.DataFrame":
        """Convert to long-format pandas DataFrame.

        Returns:
            DataFrame with columns: channel, window_start, window_end,
            a_1, a_2, ..., a_N, error.

        Raises:
            ImportError: If pandas is not installed.
        """
        return self._to_dataframe("channel", self.channel_labels)


@dataclass
class CTResult(_CoefficientResultMixin):
    """Cross-Timeseries DDA result.

    Attributes:
        coefficients: Coefficient values, shape (n_pairs, n_windows, n_coeffs).
        errors: Residual error per pair per window, shape (n_pairs, n_windows).
        window_starts: Window start sample indices, shape (n_windows,).
        window_ends: Window end sample indices, shape (n_windows,).
        pair_labels: Pair label strings (e.g. ["ch0-ch1", "ch0-ch2"]).
        params: Parameters used for this analysis run.
    """

    coefficients: np.ndarray
    errors: np.ndarray
    window_starts: np.ndarray
    window_ends: np.ndarray
    pair_labels: List[str]
    params: Dict[str, Any]

    @property
    def n_pairs(self) -> int:
        return self.coefficients.shape[0]

    def to_dataframe(self) -> "pd.DataFrame":
        """Convert to long-format pandas DataFrame.

        Returns:
            DataFrame with columns: pair, window_start, window_end,
            a_1, a_2, ..., a_N, error.

        Raises:
            ImportError: If pandas is not installed.
        """
        return self._to_dataframe("pair", self.pair_labels)


@dataclass
class CDResult(CTResult):
    """Directed Cross-Dynamical result.

    The array layout matches :class:`CTResult`; ``pair_labels`` use
    ``source->target`` notation and preserve direction.
    """


@dataclass
class SYResult:
    """Synchronization values for each channel and time window."""

    synchronization: np.ndarray
    window_starts: np.ndarray
    window_ends: np.ndarray
    channel_labels: List[str]
    params: Dict[str, Any]

    @property
    def n_channels(self) -> int:
        return self.synchronization.shape[0]

    @property
    def n_windows(self) -> int:
        return self.synchronization.shape[1]

    def to_dataframe(self) -> "pd.DataFrame":
        pandas = _require_pandas()
        rows = [
            {
                "channel": label,
                "window_start": int(self.window_starts[window_idx]),
                "window_end": int(self.window_ends[window_idx]),
                "synchronization": float(self.synchronization[channel_idx, window_idx]),
            }
            for channel_idx, label in enumerate(self.channel_labels)
            for window_idx in range(self.n_windows)
        ]
        return pandas.DataFrame(rows)


@dataclass
class DEResult:
    """Delay Embedding (Dynamical Ergodicity) DDA result.

    Attributes:
        ergodicity: Ergodicity values per window, shape (n_windows,).
        window_starts: Window start sample indices, shape (n_windows,).
        window_ends: Window end sample indices, shape (n_windows,).
        params: Parameters used for this analysis run.
    """

    ergodicity: np.ndarray
    window_starts: np.ndarray
    window_ends: np.ndarray
    params: Dict[str, Any]

    @property
    def n_windows(self) -> int:
        return self.ergodicity.shape[0]

    def to_dataframe(self) -> "pd.DataFrame":
        """Convert to pandas DataFrame.

        Returns:
            DataFrame with columns: window_start, window_end, ergodicity.

        Raises:
            ImportError: If pandas is not installed.
        """
        pandas = _require_pandas()

        return pandas.DataFrame(
            {
                "window_start": self.window_starts.astype(int),
                "window_end": self.window_ends.astype(int),
                "ergodicity": self.ergodicity,
            }
        )


@dataclass
class RustVariantResult:
    """One variant returned by the pure-Rust ``ddalab`` backend."""

    variant_id: str
    variant_name: str
    q_matrix: np.ndarray
    channel_labels: Optional[List[str]] = None
    error_values: Optional[np.ndarray] = None
    coefficients: Optional[np.ndarray] = None

    @property
    def n_rows(self) -> int:
        return self.q_matrix.shape[0]

    @property
    def n_windows(self) -> int:
        return self.q_matrix.shape[1] if self.q_matrix.ndim == 2 else 0


@dataclass
class RustDDAResult:
    """Structured result returned by :func:`dda_py.run_rust`."""

    id: str
    file_path: str
    channels: List[str]
    q_matrix: np.ndarray
    variant_results: List[RustVariantResult]
    window_params: WindowParameters
    delay_params: DelayParameters
    created_at: str
    raw_output: Optional[str] = None
    error_values: Optional[np.ndarray] = None
    window_centers: Optional[np.ndarray] = None

    @property
    def variant_ids(self) -> List[str]:
        return [result.variant_id for result in self.variant_results]

    def get_variant(self, variant_id: str) -> RustVariantResult:
        normalized = variant_id.upper()
        for result in self.variant_results:
            if result.variant_id.upper() == normalized:
                return result
        raise KeyError(f"Result does not contain variant {variant_id!r}")

    def __getitem__(self, variant_id: str) -> RustVariantResult:
        return self.get_variant(variant_id)

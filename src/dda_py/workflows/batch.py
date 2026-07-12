"""Batch processing for DDA analysis over multiple files."""

from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Union

import numpy as np

from .api import run_cd, run_ct, run_de, run_st, run_sy
from ..core.results import (
    CDResult,
    CTResult,
    DEResult,
    STResult,
    SYResult,
    _require_pandas,
)

if TYPE_CHECKING:
    import pandas as pd

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - exercised when optional extra is absent.
    tqdm = None


@dataclass
class GroupResult:
    """Stacked results from multiple subjects.

    Attributes:
        coefficients: Shape (n_subjects, n_channels, n_windows, n_coeffs).
        errors: Shape (n_subjects, n_channels, n_windows).
        subject_labels: Subject identifiers.
        channel_labels: Channel or pair labels (from first result).
        params: Parameters dict (from first result).
        variant: ``ST``, ``CT``, ``CD``, ``DE``, or ``SY``.
    """

    coefficients: np.ndarray
    errors: np.ndarray
    subject_labels: List[str]
    channel_labels: List[str]
    params: Dict[str, Any]
    variant: str

    @property
    def n_subjects(self) -> int:
        return self.coefficients.shape[0]

    @property
    def n_channels(self) -> int:
        return self.coefficients.shape[1]

    @property
    def n_windows(self) -> int:
        return self.coefficients.shape[2]

    @property
    def n_coeffs(self) -> int:
        return self.coefficients.shape[3]

    def mean_over_windows(self) -> np.ndarray:
        """Average coefficients across windows.

        Returns:
            Array of shape (n_subjects, n_channels, n_coeffs).
        """
        return self.coefficients.mean(axis=2)

    def to_dataframe(self) -> "pd.DataFrame":
        """Convert to long-format DataFrame."""
        pandas = _require_pandas()
        rows: list[dict[str, Any]] = []
        for subj_idx, subj_label in enumerate(self.subject_labels):
            for ch_idx, ch_label in enumerate(self.channel_labels):
                for win_idx in range(self.n_windows):
                    row: Dict[str, Any] = {
                        "subject": subj_label,
                        "channel": ch_label,
                        "window": win_idx,
                    }
                    for c in range(self.n_coeffs):
                        row[f"a_{c + 1}"] = float(
                            self.coefficients[subj_idx, ch_idx, win_idx, c]
                        )
                    row["error"] = float(self.errors[subj_idx, ch_idx, win_idx])
                    rows.append(row)
        return pandas.DataFrame(rows)


def _get_run_func(variant: str):
    """Get the run function for a variant."""
    dispatch = {
        "st": run_st,
        "ct": run_ct,
        "cd": run_cd,
        "de": run_de,
        "sy": run_sy,
    }
    key = variant.lower()
    if key not in dispatch:
        choices = ", ".join(dispatch)
        raise ValueError(f"Unknown variant '{variant}'. Must be one of: {choices}")
    return dispatch[key]


def _process_file(args: tuple) -> Any:
    """Process a single file. Top-level function for pickling."""
    file_path, variant, kwargs = args
    run_func = _get_run_func(variant)
    data = np.loadtxt(file_path).T  # (n_samples, n_channels) -> (n_channels, n_samples)
    return run_func(data, **kwargs)


def run_batch(
    files: List[str],
    variant: str = "st",
    sfreq: float = 1.0,
    delays: Sequence[int] = (7, 10),
    model: Optional[List[int]] = None,
    wl: int = 200,
    ws: int = 100,
    channels: Optional[Union[List[int], List[str]]] = None,
    binary_path: Optional[str] = None,
    n_jobs: int = 1,
    progress: bool = True,
    labels: Optional[List[str]] = None,
    **kwargs: Any,
) -> "List[Union[STResult, CTResult, CDResult, DEResult, SYResult]]":
    """Run DDA analysis on multiple files in batch.

    Args:
        files: List of file paths (ASCII text format, whitespace-delimited).
        variant: ``st``, ``ct``, ``cd``, ``de``, or ``sy`` (case-insensitive).
        sfreq: Sampling frequency.
        delays: Delay values.
        model: Model encoding.
        wl: Window length.
        ws: Window step.
        channels: Channel selection.
        binary_path: Path to DDA binary.
        n_jobs: Number of parallel workers. 1 = sequential.
        progress: Show progress bar (uses tqdm if available).
        labels: Deprecated compatibility argument. Pass labels to
            :func:`collect_results` when stacking the returned results.
        **kwargs: Extra keyword arguments passed to the selected runner.

    Returns:
        List of result objects, one per file.
    """
    run_func = _get_run_func(variant)
    if n_jobs <= 0:
        raise ValueError("n_jobs must be positive")

    if labels is not None:
        warnings.warn(
            "run_batch(labels=...) has no effect; pass labels to collect_results()",
            DeprecationWarning,
            stacklevel=2,
        )

    for file_path in files:
        if not Path(file_path).is_file():
            raise FileNotFoundError(f"Input file not found: {file_path}")

    run_kwargs: Dict[str, Any] = {
        "sfreq": sfreq,
        "delays": delays,
        "wl": wl,
        "ws": ws,
        **kwargs,
    }
    if model is not None:
        run_kwargs["model"] = model
    if channels is not None:
        run_kwargs["channels"] = channels
    if binary_path is not None:
        run_kwargs["binary_path"] = binary_path

    if n_jobs == 1:
        return _run_sequential(files, run_func, run_kwargs, progress)
    return _run_parallel(files, variant, run_kwargs, n_jobs, progress)


def _run_sequential(files, run_func, run_kwargs, progress):
    using_tqdm = progress and tqdm is not None
    iterator = enumerate(files)
    if using_tqdm:
        iterator = tqdm(iterator, total=len(files), desc="DDA batch", unit="file")

    results = []
    for index, file_path in iterator:
        if progress and not using_tqdm:
            print(
                f"Processing {index + 1}/{len(files)}: {Path(file_path).name}",
                file=sys.stderr,
            )
        results.append(run_func(np.loadtxt(file_path).T, **run_kwargs))
    return results


def _run_parallel(files, variant, run_kwargs, n_jobs, progress):
    tasks = [(file_path, variant, run_kwargs) for file_path in files]
    results = [None] * len(files)
    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        futures = {
            executor.submit(_process_file, task): index
            for index, task in enumerate(tasks)
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            index = futures[future]
            results[index] = future.result()
            if progress:
                print(
                    f"Completed {completed}/{len(files)}: {Path(files[index]).name}",
                    file=sys.stderr,
                )
    return results


def collect_results(
    results: "List[Union[STResult, CTResult, CDResult, DEResult, SYResult]]",
    labels: Optional[List[str]] = None,
) -> GroupResult:
    """Stack multiple results into a single GroupResult.

    All results must have matching channel/coefficient dimensions.
    Windows are truncated to the minimum across subjects.

    Args:
        results: List of result objects (all same type).
        labels: Subject labels. If None, uses 'subject_0', etc.

    Returns:
        GroupResult with 4D coefficient array.
    """
    if not results:
        raise ValueError("Cannot collect empty results list")

    first = results[0]
    result_type = type(first)

    for i, r in enumerate(results):
        if type(r) is not result_type:
            raise ValueError(
                f"All results must be the same type. "
                f"Got {result_type.__name__} and {type(r).__name__} at index {i}"
            )

    if labels is None:
        labels = [f"subject_{i}" for i in range(len(results))]
    elif len(labels) != len(results):
        raise ValueError(f"labels has {len(labels)} entries for {len(results)} results")

    if isinstance(first, DEResult):
        stacked = _collect_de_results(results)
    elif isinstance(first, SYResult):
        stacked = _collect_sy_results(results)
    elif isinstance(first, (STResult, CTResult)):
        stacked = _collect_coefficient_results(results)
    else:
        raise ValueError(f"Unsupported result type: {result_type.__name__}")

    coefficients, errors, channel_labels, variant = stacked

    return GroupResult(
        coefficients=coefficients,
        errors=errors,
        subject_labels=labels,
        channel_labels=channel_labels,
        params=first.params,
        variant=variant,
    )


def _minimum_windows(results) -> int:
    minimum = min(result.n_windows for result in results)
    if any(result.n_windows != minimum for result in results):
        warnings.warn(
            f"Window counts vary across subjects. Truncating to minimum: {minimum}",
            stacklevel=3,
        )
    return minimum


def _collect_de_results(results):
    minimum = _minimum_windows(results)
    coefficients = np.stack(
        [result.ergodicity[:minimum].reshape(1, minimum, 1) for result in results],
        axis=0,
    )
    errors = np.zeros((len(results), 1, minimum), dtype=np.float64)
    return coefficients, errors, ["ergodicity"], "DE"


def _collect_sy_results(results):
    minimum = _minimum_windows(results)
    coefficients = np.stack(
        [result.synchronization[:, :minimum, None] for result in results], axis=0
    )
    errors = np.zeros(coefficients.shape[:-1], dtype=np.float64)
    return coefficients, errors, results[0].channel_labels, "SY"


def _collect_coefficient_results(results):
    first = results[0]
    expected_entities, channel_labels, variant = _coefficient_metadata(first)
    for index, result in enumerate(results):
        entities, _, _ = _coefficient_metadata(result)
        if entities != expected_entities:
            raise ValueError(
                f"Channel count mismatch: expected {expected_entities}, "
                f"got {entities} at index {index}"
            )
        if result.n_coeffs != first.n_coeffs:
            raise ValueError(
                f"Coefficient count mismatch: expected {first.n_coeffs}, "
                f"got {result.n_coeffs} at index {index}"
            )

    minimum = _minimum_windows(results)
    coefficients = np.stack(
        [result.coefficients[:, :minimum, :] for result in results], axis=0
    )
    errors = np.stack([result.errors[:, :minimum] for result in results], axis=0)
    return coefficients, errors, channel_labels, variant


def _coefficient_metadata(result):
    if isinstance(result, STResult):
        return result.n_channels, result.channel_labels, "ST"
    variant = "CD" if isinstance(result, CDResult) else "CT"
    return result.n_pairs, result.pair_labels, variant

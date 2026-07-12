"""BIDS dataset integration for DDA analysis."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Union

from .batch import _get_run_func

if TYPE_CHECKING:
    from ..core.results import CDResult, CTResult, DEResult, STResult, SYResult

try:
    import mne_bids
    from mne_bids import BIDSPath, read_raw_bids
except ImportError:  # pragma: no cover - exercised when optional extra is absent.
    mne_bids = None
    BIDSPath = None
    read_raw_bids = None

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - exercised when optional extra is absent.
    tqdm = None


def _require_mne_bids():
    if mne_bids is None:
        raise ImportError(
            "mne-bids is required for BIDS integration. "
            "Install with: pip install 'dda-py[mne-bids]'"
        )
    return mne_bids


@dataclass
class BIDSRecording:
    """Metadata for a single BIDS recording.

    Attributes:
        subject: Subject ID (e.g. '01').
        session: Session ID or None.
        task: Task name.
        run: Run number or None.
        datatype: Data type (e.g. 'eeg', 'meg').
        fpath: Absolute path to the data file.
    """

    subject: str
    session: Optional[str]
    task: str
    run: Optional[str]
    datatype: str
    fpath: str

    @property
    def label(self) -> str:
        """Human-readable label like 'sub-01_ses-02_task-rest'."""
        parts = [f"sub-{self.subject}"]
        if self.session:
            parts.append(f"ses-{self.session}")
        parts.append(f"task-{self.task}")
        if self.run:
            parts.append(f"run-{self.run}")
        return "_".join(parts)


def find_recordings(
    bids_root: str,
    datatype: str = "eeg",
    task: Optional[str] = None,
    subject: Optional[str] = None,
    session: Optional[str] = None,
    run: Optional[str] = None,
) -> List[BIDSRecording]:
    """Discover BIDS recordings matching filters.

    Args:
        bids_root: Path to BIDS dataset root.
        datatype: Data modality ('eeg', 'meg', 'ieeg').
        task: Filter by task name.
        subject: Filter by subject ID.
        session: Filter by session.
        run: Filter by run.

    Returns:
        List of BIDSRecording objects.
    """
    mne_bids = _require_mne_bids()

    kwargs: Dict[str, Any] = {
        "root": bids_root,
        "datatypes": [datatype],
    }
    if task is not None:
        kwargs["tasks"] = [task]
    if subject is not None:
        kwargs["subjects"] = [subject]
    if session is not None:
        kwargs["sessions"] = [session]
    if run is not None:
        kwargs["runs"] = [run]

    bids_paths = mne_bids.find_matching_paths(**kwargs)

    recordings = []
    for bp in bids_paths:
        recordings.append(
            BIDSRecording(
                subject=bp.subject or "",
                session=bp.session,
                task=bp.task or "",
                run=bp.run,
                datatype=bp.datatype or datatype,
                fpath=str(bp.fpath),
            )
        )

    return recordings


def run_bids(
    bids_root: str,
    variant: str = "st",
    datatype: str = "eeg",
    task: Optional[str] = None,
    subject: Optional[str] = None,
    session: Optional[str] = None,
    delays: Sequence[int] = (7, 10),
    model: Optional[list[int]] = None,
    wl: int = 200,
    ws: int = 100,
    channels: Optional[Union[List[int], List[str]]] = None,
    binary_path: Optional[str] = None,
    n_jobs: int = 1,
    progress: bool = True,
    **kwargs: Any,
) -> "Dict[str, Union[STResult, CTResult, CDResult, DEResult, SYResult]]":
    """Run DDA over all matching BIDS recordings.

    Args:
        bids_root: Path to BIDS dataset root.
        variant: ``st``, ``ct``, ``cd``, ``de``, or ``sy``.
        datatype: Data modality.
        task: Filter by task.
        subject: Filter by subject.
        session: Filter by session.
        delays: Delay values.
        model: Model encoding.
        wl: Window length.
        ws: Window step.
        channels: Channel selection (indices or names).
        binary_path: Path to DDA binary.
        n_jobs: Number of concurrent recording workers.
        progress: Show progress bar.
        **kwargs: Extra arguments passed to the selected high-level runner.

    Returns:
        Dict mapping recording label to result object.
    """
    _require_mne_bids()
    if n_jobs <= 0:
        raise ValueError("n_jobs must be positive")

    recordings = find_recordings(
        bids_root,
        datatype=datatype,
        task=task,
        subject=subject,
        session=session,
    )

    if not recordings:
        return {}

    run_func = _get_run_func(variant)

    run_kwargs: Dict[str, Any] = {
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

    def analyze(recording: BIDSRecording):
        bids_path = BIDSPath(
            subject=recording.subject,
            session=recording.session,
            task=recording.task,
            run=recording.run,
            datatype=recording.datatype,
            root=bids_root,
        )
        raw = read_raw_bids(bids_path=bids_path, verbose=False)
        raw.load_data()
        return run_func(raw, **run_kwargs)

    if n_jobs == 1:
        return _collect_bids_results(recordings, map(analyze, recordings), progress)

    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        return _collect_bids_results(
            recordings,
            executor.map(analyze, recordings),
            progress,
        )


def _collect_bids_results(
    recordings: Sequence[BIDSRecording], analyzed: Iterable[Any], progress: bool
) -> Dict[str, Any]:
    pairs = zip(recordings, analyzed)
    using_tqdm = progress and tqdm is not None
    if using_tqdm:
        pairs = tqdm(
            pairs,
            total=len(recordings),
            desc="BIDS DDA",
            unit="recording",
        )

    results = {}
    for index, (recording, result) in enumerate(pairs):
        if progress and not using_tqdm:
            print(
                f"Completed {index + 1}/{len(recordings)}: {recording.label}",
                file=sys.stderr,
            )
        results[recording.label] = result
    return results

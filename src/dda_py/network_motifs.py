"""Compatibility alias for :mod:`dda_py.analysis.network_motifs`."""

import sys as _sys

from .analysis import network_motifs as _implementation

_sys.modules[__name__] = _implementation

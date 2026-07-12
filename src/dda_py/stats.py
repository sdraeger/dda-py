"""Compatibility alias for :mod:`dda_py.analysis.statistics`."""

import sys as _sys

from .analysis import statistics as _implementation

_sys.modules[__name__] = _implementation

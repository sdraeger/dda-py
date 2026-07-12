"""Compatibility alias for :mod:`dda_py.analysis.structure_selection`."""

import sys as _sys

from .analysis import structure_selection as _implementation

_sys.modules[__name__] = _implementation

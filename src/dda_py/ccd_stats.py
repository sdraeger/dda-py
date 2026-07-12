"""Compatibility alias for :mod:`dda_py.analysis.ccd`."""

import sys as _sys

from .analysis import ccd as _implementation

_sys.modules[__name__] = _implementation

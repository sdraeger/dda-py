"""Compatibility alias for :mod:`dda_py.core.results`."""

import sys as _sys

from .core import results as _implementation

_sys.modules[__name__] = _implementation

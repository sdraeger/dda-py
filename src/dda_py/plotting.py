"""Compatibility alias for :mod:`dda_py.visualization.plotting`."""

import sys as _sys

from .visualization import plotting as _implementation

_sys.modules[__name__] = _implementation

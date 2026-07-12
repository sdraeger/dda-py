"""Compatibility alias for :mod:`dda_py.workflows.bids`."""

import sys as _sys

from .workflows import bids as _implementation

_sys.modules[__name__] = _implementation

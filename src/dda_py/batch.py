"""Compatibility alias for :mod:`dda_py.workflows.batch`."""

import sys as _sys

from .workflows import batch as _implementation

_sys.modules[__name__] = _implementation

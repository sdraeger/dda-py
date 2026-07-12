"""Compatibility alias for :mod:`dda_py.workflows.api`."""

import sys as _sys

from .workflows import api as _implementation

_sys.modules[__name__] = _implementation

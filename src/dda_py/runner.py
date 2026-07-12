"""Compatibility alias for :mod:`dda_py.backends.native`."""

import sys as _sys

from .backends import native as _implementation

_sys.modules[__name__] = _implementation

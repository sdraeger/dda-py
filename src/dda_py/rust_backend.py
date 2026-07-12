"""Compatibility alias for :mod:`dda_py.backends.rust`."""

import sys as _sys

from .backends import rust as _implementation

_sys.modules[__name__] = _implementation

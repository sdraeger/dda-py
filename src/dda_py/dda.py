"""Compatibility alias for :mod:`dda_py.backends.legacy`."""

import sys as _sys

from .backends import legacy as _implementation

_sys.modules[__name__] = _implementation

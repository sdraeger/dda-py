"""Compatibility alias for :mod:`dda_py.core.variants`."""

import sys as _sys

from .core import variants as _implementation

_sys.modules[__name__] = _implementation

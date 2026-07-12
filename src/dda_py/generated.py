"""Compatibility re-export of the public :mod:`dda_py` API."""

from . import *  # noqa: F401,F403
from . import __all__ as _package_exports

__all__ = list(_package_exports)

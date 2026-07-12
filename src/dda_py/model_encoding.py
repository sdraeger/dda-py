"""Compatibility alias for :mod:`dda_py.core.model_encoding`."""

if __name__ == "__main__":
    from .core.model_encoding import main

    raise SystemExit(main())
else:
    import sys as _sys

    from .core import model_encoding as _implementation

    _sys.modules[__name__] = _implementation

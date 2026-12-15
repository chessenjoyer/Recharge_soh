"""Command interface for :mod:`soh.release.summary`."""

import sys

from soh.release import summary as _implementation


if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation

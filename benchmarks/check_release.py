"""Command interface for :mod:`soh.release.check_release`."""

import sys

from soh.release import check_release as _implementation


if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation

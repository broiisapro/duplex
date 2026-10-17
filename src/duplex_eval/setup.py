"""Build shim for the ``duplex_eval`` package.

The import package is this directory itself (``src/duplex_eval``), so the
project name has to be mapped explicitly with ``package_dir``. Subpackages are
discovered at build time, so adding a module never requires editing this file.
"""

from setuptools import find_packages, setup

_NAME = "duplex_eval"

if __name__ == "__main__":
    setup(
        package_dir={_NAME: "."},
        packages=[_NAME, *[f"{_NAME}.{p}" for p in find_packages(where=".")]],
    )

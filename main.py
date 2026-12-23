"""Compatibility wrapper for the historical flat ``main`` module.

The implementation now lives in :mod:`organizing_files_is_fun.main`.  Importing
``main`` aliases the package module object so monkeypatching and existing scripts
continue to work; running ``python main.py`` still invokes the CLI.
"""

from organizing_files_is_fun import main as _package_main

if __name__ == "__main__":
    raise SystemExit(_package_main.main())
else:
    import sys as _sys

    _sys.modules[__name__] = _package_main

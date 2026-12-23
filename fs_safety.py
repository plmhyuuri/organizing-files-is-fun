"""Compatibility wrapper for :mod:`organizing_files_is_fun.fs_safety`."""

import sys as _sys

from organizing_files_is_fun import fs_safety as _package_module

_sys.modules[__name__] = _package_module

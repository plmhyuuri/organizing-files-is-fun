"""Compatibility wrapper for :mod:`organizing_files_is_fun.extractor`."""

import sys as _sys

from organizing_files_is_fun import extractor as _package_module

_sys.modules[__name__] = _package_module

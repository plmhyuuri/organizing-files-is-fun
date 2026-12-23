"""Compatibility wrapper for :mod:`organizing_files_is_fun.ml_classifier`."""

import sys as _sys

from organizing_files_is_fun import ml_classifier as _package_module

_sys.modules[__name__] = _package_module

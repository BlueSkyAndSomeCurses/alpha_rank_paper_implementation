"""
Verify that the installed package is importable.
"""

import importlib


def test_package_import():
    assert importlib.import_module("alpharank") is not None

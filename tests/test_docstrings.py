"""
Every public class, method and function has a docstring.

A ``///`` comment in the Rust source attaches to whatever item comes
next, so inserting another item between a docstring and its class
silently removes the docstring from Python.  That hid the docs of the
four main HDU classes until this test was added.
"""

import inspect

import pytest

import rustfits


def _public_names():
    return sorted(n for n in dir(rustfits) if not n.startswith("_"))


def _public_classes():
    return [
        n for n in _public_names() if inspect.isclass(getattr(rustfits, n))
    ]


@pytest.mark.parametrize("name", _public_names())
def test_public_object_has_docstring(name):
    obj = getattr(rustfits, name)
    if not (inspect.isclass(obj) or callable(obj)):
        pytest.skip("not a class or function")
    # vars() for classes: getattr would fall back to a base class doc.
    doc = vars(obj).get("__doc__") if inspect.isclass(obj) else obj.__doc__
    assert doc and doc.strip(), f"rustfits.{name} has no docstring"


@pytest.mark.parametrize("name", _public_classes())
def test_public_members_have_docstrings(name):
    cls = getattr(rustfits, name)
    missing = [
        attr
        for attr, value in vars(cls).items()
        if not attr.startswith("_")
        and not (getattr(value, "__doc__", None) or "").strip()
    ]
    assert not missing, f"rustfits.{name}: no docstring on {missing}"


@pytest.mark.parametrize(
    "name",
    ["ImageHDU", "CompressedImageHDU", "TableHDU", "CompressedTableHDU"],
)
def test_hdu_class_docs_show_slicing(name):
    """
    ``hdu[...]`` can't carry its own docstring (PyO3 exposes only a
    generic one), so the class docstring has to show it.
    """
    assert "hdu[" in getattr(rustfits, name).__doc__

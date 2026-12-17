"""
Values assigned to part of a column: `hdu["x"][rows] = value`.

A value that the column can't hold must raise instead of being stored
as something else, and leave the file as it was.  Other input dtypes
are fine as long as the values fit.
"""

import os
import tempfile

import numpy as np
import pytest

import rustfits

NROWS = 6
DTYPE = [
    ("i2", "i2"),
    ("i4", "i4"),
    ("u2", "u2"),
    ("u4", "u4"),
    ("u8", "u8"),
    ("f4", "f4"),
    ("b", "?"),
    ("s", "S5"),
]


@pytest.fixture(params=[False, True], ids=["binary", "compressed"])
def table(request):
    """An open table of zeros, and the path of its file."""
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as fits:
            fits.write_table(
                np.zeros(NROWS, DTYPE), compress=request.param or None
            )
            yield fits[1], fname


def _read_bytes(fname):
    with open(fname, "rb") as fobj:
        return fobj.read()


@pytest.mark.parametrize(
    "name, value",
    [
        ("i4", np.int64(2**40)),
        ("i4", 1.7),
        ("i4", np.float64(1.7)),
        ("i4", np.float32(1e20)),
        ("i2", np.int32(40000)),
        ("u2", -1),
        ("u2", np.int64(-1)),
        ("u2", np.int64(65536)),
        ("u8", np.int64(-1)),
        ("f4", 1e300),
        ("b", 5),
        ("s", "too long"),
        ("s", b"too long"),
    ],
)
def test_cell_that_does_not_fit_raises(table, name, value):
    hdu, fname = table
    before = _read_bytes(fname)
    with pytest.raises((ValueError, OverflowError)):
        hdu[name][2] = value
    assert _read_bytes(fname) == before


@pytest.mark.parametrize(
    "name, value",
    [
        ("i4", np.int64(2**31 - 1)),
        ("i4", 2.0),
        ("i2", np.uint8(200)),
        ("u2", 65535),
        ("u4", np.int64(2**32 - 1)),
        ("u8", 2**64 - 1),
        ("f4", 0.1),
        ("f4", np.nan),
        ("f4", np.inf),
        ("f4", 7),
        ("b", True),
        ("b", 1),
        ("s", "abc"),
        ("s", b"abcde"),
        ("s", "abc     "),
    ],
)
def test_cell_that_fits(table, name, value):
    hdu, fname = table
    expected = np.zeros(NROWS, DTYPE)
    expected[name][2] = value
    if name == "s":
        expected = np.char.rstrip(expected["s"].astype("U"))
    else:
        expected = expected[name]

    hdu[name][2] = value
    np.testing.assert_array_equal(hdu[name][:], expected)
    with rustfits.FITS(fname) as fits:
        np.testing.assert_array_equal(fits[1][name][:], expected)


def test_bad_slice_writes_nothing(table):
    """The bad value is last; the good ones before it aren't written."""
    hdu, fname = table
    before = _read_bytes(fname)
    for name, values in [
        ("i4", np.array([1.0, 2.0, 2.5])),
        ("i4", np.array([1, 2, 2**40])),
        ("u2", np.array([1, 2, -1])),
    ]:
        with pytest.raises(ValueError):
            hdu[name][1:4] = values
        with pytest.raises(ValueError):
            hdu[name][[4, 0, 2]] = values
        assert _read_bytes(fname) == before


def test_bad_column_subset_writes_nothing(table):
    hdu, fname = table
    before = _read_bytes(fname)
    values = np.zeros(3, dtype=[("i2", "i8"), ("i4", "i8")])
    values["i2"] = [1, 2, 3]
    values["i4"] = [1, 2, 2**40]
    with pytest.raises(ValueError):
        hdu[["i2", "i4"]][1:4] = values
    assert _read_bytes(fname) == before


@pytest.mark.parametrize("name", ["u2", "u4", "u8"])
def test_unsigned_slices(table, name):
    """These raised for every value: "expected u16 input, got i"."""
    hdu, fname = table
    expected = np.zeros(NROWS, name)
    values = np.array([7, np.iinfo(name).max], dtype=name)
    for rows in (slice(1, 3), [5, 0]):
        hdu[name][rows] = values
        expected[rows] = values
        np.testing.assert_array_equal(hdu[name][:], expected)
    with rustfits.FITS(fname) as fits:
        np.testing.assert_array_equal(fits[1][name][:], expected)


def test_binary_slice_accepts_list_and_other_dtypes():
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as fits:
            fits.write_table(np.zeros(NROWS, DTYPE))
            fits[1]["i2"][1:3] = [3, 4]
            fits[1]["i4"][1:3] = np.array([5, 6], dtype="i8")
            fits[1]["f4"][1:3] = np.array([1, 2])
            fits[1]["s"][1:3] = ["ab", "cde"]
        with rustfits.FITS(fname) as fits:
            data = fits[1].read()
    assert list(data["i2"]) == [0, 3, 4, 0, 0, 0]
    assert list(data["i4"]) == [0, 5, 6, 0, 0, 0]
    assert list(data["f4"]) == [0, 1, 2, 0, 0, 0]
    assert list(data["s"]) == ["", "ab", "cde", "", "", ""]


def test_compressed_table_write_after_read():
    """
    Reading through the same handle after write() gives the new data.

    Tiles decoded by an earlier read used to stay in the cache.
    """
    data = np.zeros(300, dtype=[("x", "i4")])
    data["x"] = np.random.default_rng(0).integers(0, 10000, 300)
    new = np.zeros_like(data)
    new["x"] = data["x"][::-1] * 3
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as fits:
            fits.write_table(data, compress=True, ztilelen=100)
            np.testing.assert_array_equal(fits[1].read(), data)
            fits[1].write(new)
            np.testing.assert_array_equal(fits[1].read(), new)
        with rustfits.FITS(fname) as fits:
            np.testing.assert_array_equal(fits[1].read(), new)

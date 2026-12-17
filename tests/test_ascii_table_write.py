"""
ASCII-table bulk write — AsciiTableHDU.write.

Tests dtype-by-dtype round-trip (write -> read), input forms
(structured ndarray / dict / list+names), unsigned-int trick on u*
columns, and cross-tool verification (astropy + fitsio read what
rustfits writes).
"""

import os
import tempfile

import numpy as np
import pytest

import rustfits


def _open_write(path, dtype, rows, *, units=None, formats=None, extname=None):
    """Create + write helper: returns the path."""
    nrows = len(rows) if hasattr(rows, "__len__") else 0
    with rustfits.FITS(path, "w+") as f:
        f.create_ascii_table_hdu(
            dtype,
            nrows=nrows,
            units=units,
            formats=formats,
            extname=extname,
        )
        f[1].write(rows)
    return path


# ---------------------------------------------------------------------------
# round-trip every supported dtype
# ---------------------------------------------------------------------------


def test_write_i8_round_trip():
    dtype = np.dtype([("X", "i8")])
    data = np.array([(1,), (-2,), (3,)], dtype=dtype)
    with tempfile.TemporaryDirectory() as tmp:
        fname = _open_write(os.path.join(tmp, "t.fits"), dtype, data)
        with rustfits.FITS(fname) as f:
            arr = f[1].read()
            np.testing.assert_array_equal(arr["X"], [1, -2, 3])


def test_write_i4_promotes_to_i8_on_read():
    """Input i4 writes as I20; read returns i8."""
    dtype = np.dtype([("X", "i4")])
    data = np.array([(10,), (-20,), (30,)], dtype=dtype)
    with tempfile.TemporaryDirectory() as tmp:
        fname = _open_write(os.path.join(tmp, "t.fits"), dtype, data)
        with rustfits.FITS(fname) as f:
            arr = f[1].read()
            assert arr.dtype["X"] == np.dtype("i8")
            np.testing.assert_array_equal(arr["X"], [10, -20, 30])


def test_write_u4_unsigned_trick_round_trip():
    """u4 writes as I20 + TZERO=2^63; read returns u8 with the same values."""
    dtype = np.dtype([("X", "u4")])
    data = np.array([(0,), (42,), (4294967295,)], dtype=dtype)
    with tempfile.TemporaryDirectory() as tmp:
        fname = _open_write(os.path.join(tmp, "t.fits"), dtype, data)
        with rustfits.FITS(fname) as f:
            assert f[1].header["TZERO1"] == 1 << 63
            arr = f[1].read()
            assert arr.dtype["X"] == np.dtype("u8")
            np.testing.assert_array_equal(
                arr["X"],
                np.array([0, 42, 4294967295], dtype=np.uint64),
            )


def test_write_u8_unsigned_trick_full_range():
    dtype = np.dtype([("X", "u8")])
    data = np.array(
        [(0,), (1,), ((1 << 64) - 1,), ((1 << 63),)],
        dtype=dtype,
    )
    with tempfile.TemporaryDirectory() as tmp:
        fname = _open_write(os.path.join(tmp, "t.fits"), dtype, data)
        with rustfits.FITS(fname) as f:
            arr = f[1].read()
            expected = np.array(
                [0, 1, (1 << 64) - 1, 1 << 63],
                dtype=np.uint64,
            )
            np.testing.assert_array_equal(arr["X"], expected)


def test_write_f4_round_trip():
    dtype = np.dtype([("X", "f4")])
    data = np.array(
        [(1.5,), (-2.25,), (1.5e10,)],
        dtype=dtype,
    )
    with tempfile.TemporaryDirectory() as tmp:
        fname = _open_write(os.path.join(tmp, "t.fits"), dtype, data)
        with rustfits.FITS(fname) as f:
            arr = f[1].read()
            # E15.8, what we write for f4, reads back as f4.
            assert arr.dtype["X"] == np.dtype("f4")
            np.testing.assert_allclose(
                arr["X"],
                [1.5, -2.25, 1.5e10],
                rtol=1e-6,
            )


def test_write_f8_round_trip_full_precision():
    dtype = np.dtype([("X", "f8")])
    data = np.array(
        [(1.23456789012345e10,), (-7.654321098765432e-15,), (0.0,)],
        dtype=dtype,
    )
    with tempfile.TemporaryDirectory() as tmp:
        fname = _open_write(os.path.join(tmp, "t.fits"), dtype, data)
        with rustfits.FITS(fname) as f:
            arr = f[1].read()
            # D25.17 -> f8.
            assert arr.dtype["X"] == np.dtype("f8")
            np.testing.assert_allclose(
                arr["X"],
                [1.23456789012345e10, -7.654321098765432e-15, 0.0],
                rtol=1e-14,
            )


def test_write_S_string_round_trip():
    dtype = np.dtype([("NAME", "S8")])
    data = np.array(
        [("alice",), ("bob",), ("",), ("longname",)],
        dtype=dtype,
    )
    with tempfile.TemporaryDirectory() as tmp:
        fname = _open_write(os.path.join(tmp, "t.fits"), dtype, data)
        with rustfits.FITS(fname) as f:
            arr = f[1].read()
            assert arr.dtype["NAME"] == np.dtype("U8")
            assert list(arr["NAME"]) == ["alice", "bob", "", "longname"]


def test_write_U_unicode_round_trip():
    dtype = np.dtype([("NAME", "U6")])
    data = np.array([("alpha",), ("beta",), ("gamma",)], dtype=dtype)
    with tempfile.TemporaryDirectory() as tmp:
        fname = _open_write(os.path.join(tmp, "t.fits"), dtype, data)
        with rustfits.FITS(fname) as f:
            arr = f[1].read()
            assert list(arr["NAME"]) == ["alpha", "beta", "gamma"]


def test_write_U_non_ascii_raises():
    """numpy U field containing non-ASCII codepoints raises on write."""
    dtype = np.dtype([("NAME", "U6")])
    data = np.array([("café",)], dtype=dtype)
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as f:
            f.create_ascii_table_hdu(dtype, nrows=1)
            with pytest.raises(ValueError, match="non-ASCII"):
                f[1].write(data)


# ---------------------------------------------------------------------------
# input forms
# ---------------------------------------------------------------------------


def test_write_dict_input():
    dtype = np.dtype([("X", "i4"), ("Y", "f4")])
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as f:
            f.create_ascii_table_hdu(dtype, nrows=3)
            f[1].write(
                {"X": np.array([1, 2, 3]), "Y": np.array([1.5, 2.5, 3.5])}
            )
        with rustfits.FITS(fname) as f:
            arr = f[1].read()
            np.testing.assert_array_equal(arr["X"], [1, 2, 3])
            np.testing.assert_allclose(arr["Y"], [1.5, 2.5, 3.5], rtol=1e-5)


def test_write_list_names_input():
    dtype = np.dtype([("X", "i4"), ("Y", "f4")])
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as f:
            f.create_ascii_table_hdu(dtype, nrows=2)
            f[1].write(
                [np.array([7, 9]), np.array([0.5, -0.25])],
                names=["X", "Y"],
            )
        with rustfits.FITS(fname) as f:
            arr = f[1].read()
            np.testing.assert_array_equal(arr["X"], [7, 9])


def test_write_dict_missing_column_raises():
    dtype = np.dtype([("X", "i4"), ("Y", "f4")])
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as f:
            f.create_ascii_table_hdu(dtype, nrows=2)
            with pytest.raises(ValueError, match="missing column 'Y'"):
                f[1].write({"X": np.array([1, 2])})


def test_write_length_mismatch_raises():
    dtype = np.dtype([("X", "i4")])
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as f:
            f.create_ascii_table_hdu(dtype, nrows=3)
            with pytest.raises(ValueError, match="expected 3 rows"):
                f[1].write(np.array([(1,), (2,)], dtype=dtype))


def test_write_overflow_raises_on_integer_too_wide():
    """Custom formats= I3 + value 9999 raises (digits exceed width)."""
    dtype = np.dtype([("X", "i4")])
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as f:
            f.create_ascii_table_hdu(
                dtype,
                nrows=1,
                formats={"X": "I3"},
            )
            with pytest.raises(ValueError, match="does not fit"):
                f[1].write(np.array([(9999,)], dtype=dtype))


# ---------------------------------------------------------------------------
# F (fixed-point) format — only reachable via formats=, since the
# auto-pick for float input is E15.8 / D25.17
# ---------------------------------------------------------------------------


def test_write_f_format_round_trip():
    """
    Write through an F12.4 column; verify same-handle + post-reopen.
    """
    dtype = np.dtype([("x", "f8")])
    data = np.array(
        [(3.14159,), (-2.5,), (0.0,), (12345.6789,)],
        dtype=dtype,
    )
    # What survives 4 decimals of fixed-point text.
    expected = [3.1416, -2.5, 0.0, 12345.6789]

    def check(hdu):
        arr = hdu.read()
        # F with d <= 7 reads back as f4.
        assert arr.dtype["x"] == np.dtype("f4")
        np.testing.assert_allclose(arr["x"], expected, rtol=1e-6)

    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as f:
            f.create_ascii_table_hdu(
                dtype,
                nrows=len(data),
                formats={"x": "F12.4"},
            )
            f[1].write(data)
            assert f[1].header["TFORM1"] == "F12.4"
            check(f[1])
        with rustfits.FITS(fname) as f:
            check(f[1])


def test_write_f_format_on_disk_text():
    """
    The stored text is right-justified with exactly d decimals,
    rounded (not truncated) to that many places.
    """
    dtype = np.dtype([("x", "f8")])
    data = np.array([(3.14159,), (-2.5,), (0.0,)], dtype=dtype)
    with tempfile.TemporaryDirectory() as tmp:
        fname = _open_write(
            os.path.join(tmp, "t.fits"),
            dtype,
            data,
            formats={"x": "F12.4"},
        )
        with open(fname, "rb") as fobj:
            raw = fobj.read()
    # One 12-byte field per row, rows contiguous (NAXIS1 == 12).
    rows = b"      3.1416" + b"     -2.5000" + b"      0.0000"
    assert rows in raw


def test_write_f_format_many_decimals_reads_f8():
    """F with d > 7 reads back as f8 and keeps the extra digits."""
    dtype = np.dtype([("x", "f8")])
    data = np.array([(1.2345678901,), (-0.0000000123,)], dtype=dtype)
    with tempfile.TemporaryDirectory() as tmp:
        fname = _open_write(
            os.path.join(tmp, "t.fits"),
            dtype,
            data,
            formats={"x": "F20.10"},
        )
        with rustfits.FITS(fname) as f:
            arr = f[1].read()
            assert arr.dtype["x"] == np.dtype("f8")
            np.testing.assert_allclose(
                arr["x"],
                [1.2345678901, -0.0000000123],
                rtol=0,
                atol=1e-12,
            )


def test_write_f_format_f4_input():
    """f4 input is accepted for an F column."""
    dtype = np.dtype([("x", "f4")])
    data = np.array([(1.5,), (-0.25,)], dtype=dtype)
    with tempfile.TemporaryDirectory() as tmp:
        fname = _open_write(
            os.path.join(tmp, "t.fits"),
            dtype,
            data,
            formats={"x": "F8.2"},
        )
        with rustfits.FITS(fname) as f:
            np.testing.assert_array_equal(f[1].read()["x"], [1.5, -0.25])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_write_f_format_non_finite_raises(bad):
    """F has no text form for NaN/Inf; the write must raise."""
    dtype = np.dtype([("x", "f8")])
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as f:
            f.create_ascii_table_hdu(
                dtype,
                nrows=1,
                formats={"x": "F12.4"},
            )
            with pytest.raises(ValueError, match="F format cannot"):
                f[1].write(np.array([(bad,)], dtype=dtype))


def test_write_f_format_too_wide_raises():
    """A value whose fixed-point text exceeds the width raises."""
    dtype = np.dtype([("x", "f8")])
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as f:
            f.create_ascii_table_hdu(
                dtype,
                nrows=1,
                formats={"x": "F6.2"},
            )
            # "12345.68" is 8 chars; the field is 6.
            with pytest.raises(ValueError, match="F-formatted value"):
                f[1].write(np.array([(12345.678,)], dtype=dtype))


def test_astropy_reads_f_format_column():
    """astropy parses the F column rustfits wrote."""
    astropy_fits = pytest.importorskip("astropy.io.fits")
    dtype = np.dtype([("id", "i8"), ("flux", "f8")])
    data = np.zeros(3, dtype=dtype)
    data["id"] = [1, 2, 3]
    data["flux"] = [0.5, -1.25, 1234.5678]
    with tempfile.TemporaryDirectory() as tmp:
        fname = _open_write(
            os.path.join(tmp, "t.fits"),
            dtype,
            data,
            formats={"flux": "F12.4"},
        )
        with astropy_fits.open(fname) as hdul:
            assert hdul[1].header["TFORM2"] == "F12.4"
            t = hdul[1].data
            np.testing.assert_allclose(
                t["flux"],
                [0.5, -1.25, 1234.5678],
                rtol=0,
                atol=1e-9,
            )


# ---------------------------------------------------------------------------
# extend alias + zero-row write
# ---------------------------------------------------------------------------


def test_write_zero_rows():
    dtype = np.dtype([("X", "i4")])
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as f:
            f.create_ascii_table_hdu(dtype, nrows=0)
            # Writing 0 rows is a no-op.
            f[1].write(np.array([], dtype=dtype))
            assert f[1].nrows == 0


# ---------------------------------------------------------------------------
# cross-tool: astropy / fitsio can read what rustfits writes
# ---------------------------------------------------------------------------


def test_astropy_reads_rustfits_output():
    astropy_fits = pytest.importorskip("astropy.io.fits")
    dtype = np.dtype(
        [
            ("ID", "i8"),
            ("FLUX", "f4"),
            ("MJD", "f8"),
            ("NAME", "S6"),
        ]
    )
    data = np.zeros(3, dtype=dtype)
    data["ID"] = [1, 2, 3]
    data["FLUX"] = [1.5, -2.25, 0.0]
    data["MJD"] = [58000.123456789, 58001.987654321, 58002.5]
    data["NAME"] = ["alpha", "beta", "g"]
    with tempfile.TemporaryDirectory() as tmp:
        fname = _open_write(os.path.join(tmp, "t.fits"), dtype, data)
        with astropy_fits.open(fname) as hdul:
            assert isinstance(hdul[1], astropy_fits.TableHDU)
            t = hdul[1].data
            # astropy returns int32 for any Iw column (cfitsio's
            # FITS2NUMPY default).  Verify values not dtypes.
            np.testing.assert_array_equal(t["ID"], [1, 2, 3])
            np.testing.assert_allclose(
                t["FLUX"],
                [1.5, -2.25, 0.0],
                rtol=1e-5,
            )
            np.testing.assert_allclose(
                t["MJD"],
                [58000.123456789, 58001.987654321, 58002.5],
                rtol=1e-12,
            )
            # astropy returns S-strings (bytes); decode for compare.
            assert [s.strip() for s in t["NAME"]] == ["alpha", "beta", "g"]


def test_fitsio_reads_rustfits_output():
    fitsio = pytest.importorskip("fitsio")
    dtype = np.dtype(
        [
            ("ID", "i8"),
            ("FLUX", "f4"),
            ("NAME", "S8"),
        ]
    )
    data = np.zeros(3, dtype=dtype)
    data["ID"] = [10, 20, 30]
    data["FLUX"] = [1.5, -2.25, 0.0]
    data["NAME"] = ["a", "bb", "ccc"]
    with tempfile.TemporaryDirectory() as tmp:
        fname = _open_write(os.path.join(tmp, "t.fits"), dtype, data)
        with fitsio.FITS(fname) as f:
            assert f[1].get_exttype() == "ASCII_TBL"
            t = f[1].read()
            np.testing.assert_array_equal(t["ID"], [10, 20, 30])
            np.testing.assert_allclose(
                t["FLUX"],
                [1.5, -2.25, 0.0],
                rtol=1e-5,
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ------------------ E / D digits are exact --------------------------


def test_write_f8_default_format_is_exact():
    """
    The default f8 format has 17 decimals, enough to identify every
    double, so values must come back unchanged.  The written digits
    used to be off in the last places: 11.0 was stored as
    1.10000000000000009E+01.
    """
    rng = np.random.default_rng(0)
    x = np.concatenate(
        [
            np.arange(-200, 200) * 0.5,
            rng.normal(size=1000),
            10 ** rng.uniform(-99, 99, 1000),
        ]
    )
    data = np.zeros(x.size, dtype=[("x", "f8")])
    data["x"] = x
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "t.fits")
        with rustfits.FITS(path, "w+") as fits:
            fits.create_ascii_table_hdu(data.dtype, nrows=x.size)
            fits[1].write(data)
            np.testing.assert_array_equal(fits[1].read()["x"], x)
        with rustfits.FITS(path) as fits:
            np.testing.assert_array_equal(fits[1].read()["x"], x)
        with open(path, "rb") as fobj:
            assert b" 1.10000000000000000E+01" in fobj.read()


@pytest.mark.parametrize("fmt", ["E12.4", "D26.17", "E10.1", "E9.0"])
def test_write_e_format_matches_printf(fmt):
    """The text is what C's "%.*E" gives, as cfitsio writes it."""
    width, decimals = (int(v) for v in fmt[1:].split("."))
    rng = np.random.default_rng(1)
    x = rng.normal(size=500) * 10 ** rng.uniform(-30, 30, 500)
    data = np.zeros(x.size, dtype=[("x", "f8")])
    data["x"] = x
    expected = "".join(f"{v:.{decimals}E}".rjust(width) for v in x.tolist())
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "t.fits")
        with rustfits.FITS(path, "w+") as fits:
            fits.create_ascii_table_hdu(
                data.dtype, nrows=x.size, formats={"x": fmt}
            )
            fits[1].write(data)
        with open(path, "rb") as fobj:
            assert expected.encode() in fobj.read()


@pytest.mark.parametrize("last", [False, True], ids=["middle", "last"])
@pytest.mark.parametrize(
    "nrows, nappend",
    [(200, 300), (1, 1), (10, 1000), (0, 5), (64, 1), (50, 100), (200, 64)],
)
def test_append_pads_to_block_end_only(nrows, nappend, last):
    """
    Appending fills up to the end of the table's last block and no
    further, whatever the row counts.

    The fill used to be computed from the appended rows alone, so it
    could overwrite the header of the next HDU and make the file
    unreadable.
    """

    def make(n, start):
        out = np.zeros(n, dtype=[("id", "i8"), ("x", "f8")])
        out["id"] = np.arange(start, start + n)
        out["x"] = out["id"] * 0.5
        return out

    old, new = make(nrows, 0), make(nappend, 1000)
    expected = np.concatenate([old, new])
    img = np.arange(5000, dtype="i4")
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "t.fits")
        with rustfits.FITS(path, "w+") as fits:
            fits.create_ascii_table_hdu(old.dtype, nrows=nrows)
            if nrows:
                fits[1].write(old)
            if not last:
                fits.write_image(img)
        with rustfits.FITS(path, "r+") as fits:
            fits[1].append(new)
            np.testing.assert_array_equal(fits[1].read(), expected)
            if not last:
                np.testing.assert_array_equal(fits[2].read(), img)

        assert os.path.getsize(path) % 2880 == 0
        with rustfits.FITS(path) as fits:
            np.testing.assert_array_equal(fits[1].read(), expected)
            if not last:
                np.testing.assert_array_equal(fits[2].read(), img)


def test_write_f4_default_format_is_exact():
    """f4 is written as E15.8, enough digits for every f4 value."""
    rng = np.random.default_rng(2)
    info = np.finfo("f4")
    x = np.concatenate(
        [
            rng.normal(size=5000),
            10 ** rng.uniform(-37, 38, 5000) * rng.choice([-1, 1], 5000),
            [0, info.max, -info.max, info.tiny, -1e-45],
        ]
    ).astype("f4")
    data = np.zeros(x.size, dtype=[("x", "f4")])
    data["x"] = x

    def check(hdu):
        assert hdu.formats["x"] == "E15.8"
        got = hdu.read()["x"]
        assert got.dtype == np.dtype("f4")
        np.testing.assert_array_equal(got, x)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "t.fits")
        with rustfits.FITS(path, "w+") as fits:
            fits.create_ascii_table_hdu(data.dtype, nrows=x.size)
            fits[1].write(data)
            check(fits[1])
        with rustfits.FITS(path) as fits:
            check(fits[1])


@pytest.mark.parametrize(
    "fmt, dtype",
    [
        ("E15.7", "f4"),
        ("E15.8", "f4"),
        ("E16.8", "f8"),
        ("F15.8", "f8"),
        ("D15.8", "f8"),
    ],
)
def test_float_format_read_dtype(fmt, dtype):
    """Only E15.8 is an exception to "more than 7 decimals is f8"."""
    data = np.array([(1.5,)], dtype=[("x", "f8")])
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "t.fits")
        with rustfits.FITS(path, "w+") as fits:
            fits.create_ascii_table_hdu(
                data.dtype, nrows=1, formats={"x": fmt}
            )
            fits[1].write(data)
            assert fits[1].read().dtype["x"] == np.dtype(dtype)
        with rustfits.FITS(path) as fits:
            assert fits[1].read().dtype["x"] == np.dtype(dtype)

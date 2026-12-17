"""
Undefined pixels and lossy HCOMPRESS.

NaN, blank integers, and exact zeros with "dither2" are stored as a
special value.  Lossy compression changes that value, and the pixels
would be read back as ordinary numbers, so writing them is refused.
"""

import os
import tempfile

import numpy as np
import pytest

import rustfits

SHAPE = (32, 32)
TILE = (16, 16)
BLANK = -32768

KINDS = ["nan_f4", "nan_f8", "inf", "zero", "blank"]


def _make(kind):
    """Return good data, the special value, and arguments to create it."""
    rng = np.random.default_rng(0)
    data = 100 + 5 * rng.normal(size=SHAPE)
    if kind == "blank":
        return data.astype("i2"), BLANK, {"blank": BLANK}
    method = "dither2" if kind == "zero" else "dither1"
    value = {"zero": 0.0, "inf": np.inf}.get(kind, np.nan)
    dtype = "f8" if kind == "nan_f8" else "f4"
    return (
        data.astype(dtype),
        value,
        {"quantize": rustfits.Quantize(method=method)},
    )


def _create(fits, data, scale, kwargs):
    fits.create_image_hdu(
        data.dtype,
        data.shape,
        compress=rustfits.Hcompress1(tile_shape=TILE, scale=scale),
        **kwargs,
    )
    return fits[-1]


def _read_bytes(fname):
    with open(fname, "rb") as fobj:
        return fobj.read()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("operation", ["write", "extend", "assign", "scalar"])
def test_refused(kind, operation):
    data, value, kwargs = _make(kind)
    bad = data.copy()
    bad[20, 5] = value
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits.fz")
        with rustfits.FITS(fname, "w+") as fits:
            _create(fits, data, 4, kwargs).write(data)
            fits.write_image(np.arange(5), extname="next")
        before = _read_bytes(fname)

        with rustfits.FITS(fname, "r+") as fits:
            hdu = fits[1]
            expected = hdu.read()
            with pytest.raises(ValueError, match="lossy HCOMPRESS_1"):
                if operation == "write":
                    hdu.write(bad)
                elif operation == "extend":
                    hdu.extend(bad)
                elif operation == "assign":
                    hdu[16:24, :] = bad[16:24, :]
                else:
                    hdu[20, 5] = value
            # The handle still works, and nothing changed.
            np.testing.assert_array_equal(hdu.read(), expected)
        assert _read_bytes(fname) == before


@pytest.mark.parametrize("kind", KINDS)
def test_refused_when_buffered(kind):
    data, value, kwargs = _make(kind)
    bad = data.copy()
    bad[20, 5] = value
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits.fz")
        with rustfits.FITS(fname, "w+") as fits:
            hdu = _create(fits, data, 4, kwargs)
            hdu.write(data)
            expected = hdu.read()
            with pytest.raises(ValueError, match="lossy HCOMPRESS_1"):
                with hdu.extending():
                    hdu.extend(bad)
            np.testing.assert_array_equal(hdu.read(), expected)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("scale", [0, 1])
def test_lossless_keeps_them(kind, scale):
    data, value, kwargs = _make(kind)
    data[20, 5] = value
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits.fz")
        with rustfits.FITS(fname, "w+") as fits:
            _create(fits, data, scale, kwargs).write(data)
        with rustfits.FITS(fname) as fits:
            pixel = fits[1].read()[20, 5]
        if kind in ("zero", "blank"):
            assert pixel == value
        else:
            assert np.isnan(pixel)


def test_zeros_allowed_with_other_dithers():
    """Only "dither2" promises to keep zeros exact."""
    data, _, _ = _make("nan_f4")
    data[20, 5] = 0
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits.fz")
        with rustfits.FITS(fname, "w+") as fits:
            fits.write_image(
                data,
                compress=rustfits.Hcompress1(tile_shape=TILE, scale=4),
                quantize=rustfits.Quantize(method="dither1"),
            )
            assert np.abs(fits[1].read() - data).max() < 10


def test_integers_without_blank_keyword():
    """The value is only special if the header says so."""
    data, value, _ = _make("blank")
    data[20, 5] = value
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits.fz")
        compress = rustfits.Hcompress1(tile_shape=TILE, scale=4)
        with rustfits.FITS(fname, "w+") as fits:
            fits.write_image(data, compress=compress)
            error = fits[1].read().astype("i4") - data
            assert np.abs(error).max() < 20
            # The standard's name for it.  Ours is ZBLANK.
            fits[1].header["blank"] = value
            with pytest.raises(ValueError, match="blank pixels"):
                fits[1].write(data)

"""
RICE_1 and 64-bit integer images.

RICE_1 is defined for 1-, 2- and 4-byte pixels only.  A 64-bit image
can still carry a RICE stream: ZBITPIX=64 with BYTEPIX=4, each value
encoded as a 32-bit integer and widened on read.  astropy 7.x writes
that layout for int64 input (astropy 8 instead converts the image to
32-bit, ZBITPIX=32, with a warning).  Both must read correctly.

An 8-byte RICE stream (BYTEPIX=8) is a different thing: no FITS
writer produces one and there is no reference decoder, so rustfits
refuses it on read as well as on write.
"""

import os
import tempfile
import warnings

import numpy as np
import pytest

import rustfits


def _rice_params(hdu):
    """Return {ZNAMEn: ZVALn} for the HDU."""
    h = hdu.header
    out = {}
    n = 1
    while f"ZNAME{n}" in h:
        out[h[f"ZNAME{n}"]] = h[f"ZVAL{n}"]
        n += 1
    return out


def _patch_int_card(fname, key, old, new):
    """
    Rewrite one integer header card in place, on disk.

    Used to build layouts no writer will produce on request; the keys
    involved are protected, so the header API can't set them.
    """
    with open(fname, "rb") as fobj:
        raw = bytearray(fobj.read())
    was = key.ljust(8).encode() + b"= " + str(old).encode().rjust(20)
    now = key.ljust(8).encode() + b"= " + str(new).encode().rjust(20)
    assert raw.count(was) == 1
    i = raw.index(was)
    raw[i : i + len(was)] = now
    with open(fname, "wb") as fobj:
        fobj.write(raw)


def _write_i4_rice(fname, img):
    """Write an i4 RICE image; return which ZVALn holds BYTEPIX."""
    with rustfits.FITS(fname, "w+") as f:
        hdu = f.write_image(img, compress=rustfits.Rice1())
        assert _rice_params(hdu)["BYTEPIX"] == 4
        n = 1
        while hdu.header[f"ZNAME{n}"] != "BYTEPIX":
            n += 1
    return n


def test_read_zbitpix64_bytepix4_rice_image():
    """
    ZBITPIX=64 with a 4-byte RICE stream reads back as i8.

    The fixture is a rustfits-written i4 RICE image with its ZBITPIX
    card patched from 32 to 64, so the test doesn't depend on which
    astropy version is installed.
    """
    img = (np.arange(-600, 600, dtype="i4") * 97).reshape(40, 30)
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        _write_i4_rice(fname, img)
        _patch_int_card(fname, "ZBITPIX", 32, 64)
        with rustfits.FITS(fname) as f:
            hdu = f[1]
            assert hdu.header["ZBITPIX"] == 64
            assert _rice_params(hdu)["BYTEPIX"] == 4
            assert hdu.dtype == np.dtype("i8")

            got = hdu.read()
            assert got.dtype == np.dtype("i8")
            np.testing.assert_array_equal(got, img)

            # Slicing goes through the same per-tile decode.
            np.testing.assert_array_equal(hdu[5:17, 3:11], img[5:17, 3:11])


def test_read_astropy_i8_rice_image():
    """
    Whatever astropy writes for int64 input + RICE_1 reads back with
    the original values.

    astropy 7.x keeps ZBITPIX=64 (BYTEPIX=4); astropy 8 converts to
    32-bit and warns.  Either way the stream is 4-byte RICE.
    """
    astropy_fits = pytest.importorskip("astropy.io.fits")
    rng = np.random.default_rng(1)
    img = rng.integers(-100_000, 100_000, size=(40, 30)).astype("i8")
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            astropy_fits.HDUList(
                [
                    astropy_fits.PrimaryHDU(),
                    astropy_fits.CompImageHDU(img, compression_type="RICE_1"),
                ]
            ).writeto(fname)
        with rustfits.FITS(fname) as f:
            hdu = f[1]
            assert isinstance(hdu, rustfits.CompressedImageHDU)
            zbitpix = hdu.header["ZBITPIX"]
            assert zbitpix in (32, 64)
            assert _rice_params(hdu)["BYTEPIX"] == 4
            got = hdu.read()
            assert got.dtype == np.dtype(f"i{zbitpix // 8}")
            np.testing.assert_array_equal(got, img)


def test_read_bytepix_8_rice_rejected():
    """
    A RICE image whose header declares BYTEPIX=8 is refused with a
    clear error instead of being decoded.

    No writer produces such a file, so one is made by patching the
    BYTEPIX card of a normal rustfits-written RICE image.
    """
    img = np.arange(64, dtype="i4").reshape(8, 8)
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        n = _write_i4_rice(fname, img)
        _patch_int_card(fname, f"ZVAL{n}", 4, 8)
        with rustfits.FITS(fname) as f:
            assert _rice_params(f[1])["BYTEPIX"] == 8
            with pytest.raises(ValueError, match="RICE BYTEPIX 8"):
                f[1].read()
            with pytest.raises(ValueError, match="RICE BYTEPIX 8"):
                f[1][0:2, 0:2]


def test_write_i8_rice_still_rejected():
    """The write side keeps refusing 64-bit RICE (pre-existing rule)."""
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as f:
            with pytest.raises(NotImplementedError):
                f.write_image(
                    np.zeros((8, 8), dtype="i8"),
                    compress=rustfits.Rice1(),
                )

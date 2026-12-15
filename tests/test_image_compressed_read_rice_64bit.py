"""
RICE_1 and 64-bit integer images.

RICE_1 is defined for 1-, 2- and 4-byte pixels only.  A 64-bit image
can still be RICE-compressed: astropy writes it as ZBITPIX=64 with
BYTEPIX=4 (each value encoded as a 32-bit integer and widened on
read).  That layout must read correctly.

An 8-byte RICE stream (BYTEPIX=8) is a different thing: no FITS
writer produces one and there is no reference decoder, so rustfits
refuses it on read as well as on write.
"""

import os
import tempfile

import numpy as np
import pytest

import rustfits


def _astropy_write_i8_rice(fname, img):
    astropy_fits = pytest.importorskip("astropy.io.fits")
    astropy_fits.HDUList(
        [
            astropy_fits.PrimaryHDU(),
            astropy_fits.CompImageHDU(img, compression_type="RICE_1"),
        ]
    ).writeto(fname)


def _rice_params(hdu):
    """Return {ZNAMEn: ZVALn} for the HDU."""
    h = hdu.header
    out = {}
    n = 1
    while f"ZNAME{n}" in h:
        out[h[f"ZNAME{n}"]] = h[f"ZVAL{n}"]
        n += 1
    return out


def test_read_astropy_i8_rice_image():
    """
    astropy's 64-bit RICE image (ZBITPIX=64, BYTEPIX=4) reads back
    as i8 with the original values.
    """
    rng = np.random.default_rng(1)
    img = rng.integers(-100_000, 100_000, size=(40, 30)).astype("i8")
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        _astropy_write_i8_rice(fname, img)
        with rustfits.FITS(fname) as f:
            hdu = f[1]
            assert isinstance(hdu, rustfits.CompressedImageHDU)
            # Pin the layout this test is about; if astropy ever
            # changes what it writes, this says so directly.
            assert hdu.header["ZBITPIX"] == 64
            assert _rice_params(hdu)["BYTEPIX"] == 4

            got = hdu.read()
            assert got.dtype == np.dtype("i8")
            np.testing.assert_array_equal(got, img)

            # Slicing goes through the same per-tile decode.
            np.testing.assert_array_equal(hdu[5:17, 3:11], img[5:17, 3:11])


def test_read_bytepix_8_rice_rejected():
    """
    A RICE image whose header declares BYTEPIX=8 is refused with a
    clear error instead of being decoded.

    No writer produces such a file, so one is made by patching the
    BYTEPIX card of a normal rustfits-written RICE image (the key is
    protected, so it can't be set through the header API).
    """
    img = np.arange(64, dtype="i4").reshape(8, 8)
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as f:
            hdu = f.write_image(img, compress=rustfits.Rice1())
            params = _rice_params(hdu)
            assert params["BYTEPIX"] == 4
            # Which ZVALn carries BYTEPIX.
            n = 1
            while hdu.header[f"ZNAME{n}"] != "BYTEPIX":
                n += 1

        with open(fname, "rb") as fobj:
            raw = bytearray(fobj.read())
        old = f"ZVAL{n}".ljust(8).encode() + b"= " + b"4".rjust(20)
        new = f"ZVAL{n}".ljust(8).encode() + b"= " + b"8".rjust(20)
        assert raw.count(old) == 1
        raw[raw.index(old) : raw.index(old) + len(old)] = new
        with open(fname, "wb") as fobj:
            fobj.write(raw)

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

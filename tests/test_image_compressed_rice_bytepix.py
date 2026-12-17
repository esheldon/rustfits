"""
RICE_1 images whose stream width differs from the pixel width.

BYTEPIX is the width of the RICE stream and need not equal ZBITPIX/8.
astropy 7.x writes int64 input as ZBITPIX=64 with BYTEPIX=4 (astropy
8 instead converts the image to 32-bit, with a warning).  When the
BYTEPIX card is absent the FITS standard fixes the width at 4.  These
layouts must read correctly; writing into them is refused, because
the write paths encode at the pixel width.

BYTEPIX=8 is permitted by the standard but rustfits doesn't support
it, on read or write.

Float images are quantized to 32-bit integers before RICE sees them,
so their BYTEPIX is 4 for both f4 and f8.  rustfits through 0.1.8
wrote ZBITPIX/8 there (-4 or -8), which crashes astropy; those files
must still read and edit correctly in rustfits.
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


def _write_4byte_stream(fname, zbitpix, drop_card):
    """
    Write an image with ZBITPIX=`zbitpix` holding a 4-byte RICE
    stream, optionally without the BYTEPIX card.  Returns the data.
    """
    img = (np.arange(1200, dtype="i4") % 100).reshape(40, 30)
    n = _write_i4_rice(fname, img)
    if zbitpix != 32:
        _patch_int_card(fname, "ZBITPIX", 32, zbitpix)
    if drop_card:
        with open(fname, "rb") as fobj:
            raw = bytearray(fobj.read())
        for key in (f"ZNAME{n}", f"ZVAL{n}"):
            start = key.ljust(8).encode() + b"= "
            assert raw.count(start) == 1
            i = raw.index(start)
            raw[i : i + 80] = b"COMMENT removed".ljust(80)
        with open(fname, "wb") as fobj:
            fobj.write(raw)
    return img


@pytest.mark.parametrize("zbitpix", [8, 16, 32, 64])
def test_read_absent_bytepix_defaults_to_4(zbitpix):
    """With no BYTEPIX card the stream is 4 bytes wide."""
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        img = _write_4byte_stream(fname, zbitpix, drop_card=True)
        with rustfits.FITS(fname) as f:
            assert "BYTEPIX" not in _rice_params(f[1])
            got = f[1].read()
            assert got.dtype.itemsize == zbitpix // 8
            np.testing.assert_array_equal(got, img)
            np.testing.assert_array_equal(f[1][5:17, 3:11], img[5:17, 3:11])


@pytest.mark.parametrize("drop_card", [False, True])
@pytest.mark.parametrize("zbitpix", [8, 16, 64])
def test_write_into_mismatched_bytepix_refused(zbitpix, drop_card):
    """
    write / extend / __setitem__ refuse when the stream and pixel
    widths differ, and leave the file exactly as it was.
    """
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        img = _write_4byte_stream(fname, zbitpix, drop_card)
        with open(fname, "rb") as fobj:
            before = fobj.read()
        with rustfits.FITS(fname, "r+") as f:
            hdu = f[1]
            data = img.astype(hdu.dtype)
            with pytest.raises(NotImplementedError, match="BYTEPIX"):
                hdu[3:5, 2:9] = data[3:5, 2:9]
            with pytest.raises(NotImplementedError, match="BYTEPIX"):
                hdu.extend(data)
            with pytest.raises(NotImplementedError, match="BYTEPIX"):
                hdu.write(data)
            # Refused up front, so the handle is still usable.
            np.testing.assert_array_equal(hdu.read(), img)
        with open(fname, "rb") as fobj:
            assert fobj.read() == before


def test_setitem_absent_bytepix_32bit():
    """
    A 32-bit image without the card is the matching case (4 == 4), so
    in-place edits still work.
    """
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        img = _write_4byte_stream(fname, 32, drop_card=True)
        img[3:5, 2:9] = 7
        with rustfits.FITS(fname, "r+") as f:
            f[1][3:5, 2:9] = img[3:5, 2:9]
            np.testing.assert_array_equal(f[1].read(), img)
        with rustfits.FITS(fname) as f:
            np.testing.assert_array_equal(f[1].read(), img)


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


def _write_float_rice(fname, dtype):
    rng = np.random.default_rng(5)
    img = rng.normal(100, 5, size=(40, 30)).astype(dtype)
    with rustfits.FITS(fname, "w+") as f:
        f.write_image(
            img,
            compress=rustfits.Rice1(),
            quantize=rustfits.Quantize(level=16.0),
        )
    return img


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_float_rice_bytepix_is_4(dtype):
    """
    The card is 4 for float images, and astropy reads the file.

    The card is checked first: astropy 7.2 segfaults on a negative
    BYTEPIX, which would take pytest down instead of failing.
    """
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        img = _write_float_rice(fname, dtype)
        with rustfits.FITS(fname) as f:
            assert _rice_params(f[1])["BYTEPIX"] == 4
            got = f[1].read()
        assert got.dtype == np.dtype(dtype)
        np.testing.assert_allclose(got, img, atol=1.0)

        astropy_fits = pytest.importorskip("astropy.io.fits")
        ap = astropy_fits.getdata(fname, 1)
        # Not exact: the C dequantization may use FMA on arm64.
        np.testing.assert_allclose(ap, got, rtol=1e-5)


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_float_rice_negative_bytepix_from_old_files(dtype):
    """
    Files written by rustfits <= 0.1.8 (BYTEPIX = -4 / -8) still read,
    and in-place edits still work.
    """
    bad = -np.dtype(dtype).itemsize
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        _write_float_rice(fname, dtype)
        with rustfits.FITS(fname) as f:
            expected = f[1].read()
        _patch_int_card(fname, "ZVAL2", 4, bad)

        with rustfits.FITS(fname, "r+") as f:
            assert _rice_params(f[1])["BYTEPIX"] == bad
            np.testing.assert_array_equal(f[1].read(), expected)
            f[1][3:5, 2:9] = np.full((2, 7), 100, dtype=dtype)
            same = f[1].read()
        with rustfits.FITS(fname) as f:
            got = f[1].read()
        np.testing.assert_array_equal(got, same)
        np.testing.assert_allclose(got[3:5, 2:9], 100, atol=1.0)
        # Rows are separate tiles, so the rest is untouched.
        np.testing.assert_array_equal(got[5:], expected[5:])


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_documented_repair_of_old_float_rice_files(dtype):
    """
    The recipe in docs/tutorial/limitations.rst makes a file from
    rustfits <= 0.1.8 readable by astropy, changes nothing else, and
    leaves good files alone.  Keep the two in step.
    """
    astropy_fits = pytest.importorskip("astropy.io.fits")

    def repair(fname):
        with astropy_fits.open(
            fname, mode="update", disable_image_compression=True
        ) as hdus:
            for hdu in hdus:
                hdr = hdu.header
                if hdr.get("ZCMPTYPE") == "RICE_1" and hdr.get("ZVAL2", 4) < 0:
                    hdr["ZVAL2"] = 4

    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        _write_float_rice(fname, dtype)
        with rustfits.FITS(fname, "r+") as f:
            f[1].add_checksum()
            expected = f[1].read()
        with open(fname, "rb") as fobj:
            good = fobj.read()

        repair(fname)
        with open(fname, "rb") as fobj:
            assert fobj.read() == good

        _patch_int_card(fname, "ZVAL2", 4, -np.dtype(dtype).itemsize)
        repair(fname)
        with open(fname, "rb") as fobj:
            assert fobj.read() == good

        got = astropy_fits.getdata(fname, 1)
        np.testing.assert_allclose(got, expected, rtol=1e-5)

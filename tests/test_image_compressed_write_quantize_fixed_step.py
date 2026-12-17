"""
Quantized float writes with a fixed step: Quantize(level=-step).

A negative level skips the noise estimate and uses `-level` as the
quantization step (ZSCALE) for every tile, so the error is at most
half a step whatever the data looks like.

Kept apart from test_image_compressed_write_quantize.py because these
tests don't need fitsio, so they also run on Windows.
"""

import os
import tempfile

import numpy as np
import pytest

import rustfits

STEP = 0.25


def _image(dtype, with_nan):
    """Rows with very different noise levels, so that a noise-based
    step would vary from tile to tile."""
    rng = np.random.default_rng(3)
    sigma = np.linspace(1, 50, 24)[:, None]
    img = (100 + sigma * rng.standard_normal((24, 50))).astype(dtype)
    if with_nan:
        img[4:6, 7:20] = np.nan
    return img


@pytest.mark.parametrize("with_nan", [False, True])
@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("method", ["no_dither", "dither1", "dither2"])
@pytest.mark.parametrize(
    "algorithm", ["Rice1", "Gzip1", "Gzip2", "Hcompress1"]
)
def test_fixed_step_error_bound(algorithm, method, dtype, with_nan):
    """Error is bounded by half the step, and NaNs survive."""
    img = _image(dtype, with_nan)
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as f:
            hdu = f.write_image(
                img,
                compress=getattr(rustfits, algorithm)(),
                quantize=rustfits.Quantize(level=-STEP, method=method),
            )
            same = hdu.read()
        with rustfits.FITS(fname) as f:
            got = f[1].read()
    np.testing.assert_array_equal(got, same)
    assert got.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(img))
    # The small allowance is for float rounding.
    assert np.nanmax(np.abs(got - img)) <= STEP / 2 + 1e-4


@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("method", ["no_dither", "dither1", "dither2"])
def test_fixed_step_error_bound_after_mutation(method, dtype):
    """
    The same bound holds for pixels written by __setitem__ and extend,
    which re-encode tiles through a separate code path.
    """
    img = _image(dtype, with_nan=False)
    # Well inside each tile's range: dither2 pins the scale to the
    # tile minimum, so lower values would be refused.
    patch = np.linspace(99.5, 100.5, 75).reshape(3, 25).astype(dtype)
    expected = np.concatenate([img, img[:7]])
    expected[2:5, 5:30] = patch
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as f:
            hdu = f.write_image(
                img,
                compress=rustfits.Gzip2(tile_shape=(4, 50)),
                quantize=rustfits.Quantize(level=-STEP, method=method),
            )
            hdu.extend(img[:7])
            hdu[2:5, 5:30] = patch
            same = hdu.read()
        with rustfits.FITS(fname) as f:
            got = f[1].read()
    np.testing.assert_array_equal(got, same)
    assert np.abs(got - expected).max() <= STEP / 2 + 1e-4


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_fixed_step_is_written_to_every_tile(dtype):
    """ZSCALE equals the step in every tile, and astropy agrees on the
    decoded values."""
    astropy_fits = pytest.importorskip("astropy.io.fits")
    img = _image(dtype, with_nan=False)
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as f:
            f.write_image(
                img,
                compress=rustfits.Gzip2(),
                quantize=rustfits.Quantize(level=-STEP),
            )
        with rustfits.FITS(fname) as f:
            got = f[1].read()
        with astropy_fits.open(fname, disable_image_compression=True) as hdul:
            zscale = np.array(hdul[1].data["ZSCALE"])
        ap = astropy_fits.getdata(fname, 1)
    assert zscale.size == img.shape[0]
    np.testing.assert_array_equal(zscale, STEP)
    np.testing.assert_allclose(ap, got, rtol=1e-5, atol=1e-4)

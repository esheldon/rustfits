"""
ZHECKSUM of compressed HDUs is the CHECKSUM of the original HDU.

To verify it, the original header is recovered from the compressed one,
as funpack does.
"""

import os
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

import rustfits

DATA = os.path.join(os.path.dirname(__file__), "data")

needs_fpack = pytest.mark.skipif(
    shutil.which("fpack") is None, reason="needs fpack"
)

KINDS = ["primary", "extension", "unsigned", "table", "vla"]


def _write(fname, kind):
    """Write an uncompressed file, with the HDU to test last."""
    with rustfits.FITS(fname, "w+") as fits:
        if kind == "table":
            data = np.zeros(3000, dtype=[("a", "i4"), ("b", "u2", (2,))])
            data["a"] = np.arange(3000)
            fits.write_table(data, extname="sci")
        elif kind == "vla":
            data = np.zeros(300, dtype=[("a", "i4"), ("v", "O")])
            for i in range(300):
                data["v"][i] = np.arange(i % 7, dtype="i4")
            fits.create_table_hdu(
                data.dtype, nrows=300, var_dtypes={"v": "i4"}
            )
            fits[-1].write(data)
        else:
            if kind != "primary":
                fits.write_table(np.zeros(2, dtype=[("x", "i4")]))
            dtype = "u2" if kind == "unsigned" else "i2"
            fits.write_image(np.arange(6000, dtype=dtype).reshape(60, 100))


def _fpack(fname, kind):
    options = ["-table"] if kind in ("table", "vla") else []
    subprocess.run(["fpack", *options, fname], check=True, capture_output=True)
    return fname + ".fz"


@needs_fpack
@pytest.mark.parametrize("kind", KINDS)
# The number of keys decides how many header blocks there are.
@pytest.mark.parametrize("n_keys", [0, 22, 25, 60])
@pytest.mark.parametrize("spare_blocks", [False, True])
def test_fpack_file(kind, n_keys, spare_blocks):
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        _write(fname, kind)
        with rustfits.FITS(fname, "r+") as fits:
            header = fits[-1].header
            # Starts with Z, but has nothing to do with compression.
            header["zenith"] = 3.5
            header["long"] = "x" * 150
            header.add_comment("some text")
            for i in range(n_keys):
                header[f"key{i}"] = (i, "a comment")
            if spare_blocks:
                for i in range(90):
                    header[f"del{i}"] = i
                for i in range(90):
                    del header[f"del{i}"]
            fits[-1].add_checksum()
            checksum = header["checksum"]

        fname = _fpack(fname, kind)
        with rustfits.FITS(fname, "r+") as fits:
            hdu = fits[-1]
            assert type(hdu).__name__.startswith("Compressed")
            assert hdu.header["zhecksum"] == checksum
            assert hdu.verify_datasum()
            assert hdu.verify_checksum()

            hdu.header["zenith"] = 4.5
            assert not hdu.verify_checksum()
            hdu.add_checksum()
            assert hdu.verify_checksum()
        with rustfits.FITS(fname) as fits:
            assert fits[-1].verify_checksum()


@needs_fpack
def test_fpack_lossy_floats():
    """The original data can't be recovered, so neither sum is right."""
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        rng = np.random.default_rng(0)
        with rustfits.FITS(fname, "w+") as fits:
            fits.write_image(rng.normal(size=(50, 60)).astype("f4"))
            fits[0].add_checksum()
        with rustfits.FITS(_fpack(fname, "primary")) as fits:
            assert not fits[1].verify_datasum()
            assert not fits[1].verify_checksum()


@pytest.mark.parametrize(
    "fname",
    [
        "fpack_checksum_image.fits.fz",
        "fpack_checksum_table.fits.fz",
        # These were written with a ZHECKSUM that left out parts of the
        # header.  They should still verify.
        "v019_checksum_image.fits.fz",
        "v019_checksum_table.fits.fz",
    ],
)
def test_existing_files(fname):
    """See tests/data/README.md for how these were made."""
    with tempfile.TemporaryDirectory() as tmp:
        copy = os.path.join(tmp, fname)
        shutil.copyfile(os.path.join(DATA, fname), copy)
        with rustfits.FITS(copy) as fits:
            assert fits[-1].verify_datasum()
            assert fits[-1].verify_checksum()

        # A changed pixel or cell must be noticed.
        with rustfits.FITS(copy, "r+") as fits:
            hdu = fits[-1]
            if "image" in fname:
                hdu[0, 0] = 77
            else:
                hdu["a"][0] = 77
            assert not hdu.verify_datasum()
            assert not hdu.verify_checksum()


@pytest.mark.parametrize("table", [False, True])
def test_header_changes_are_noticed(table):
    """User keys are part of the original header."""
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits.fz")
        with rustfits.FITS(fname, "w+") as fits:
            if table:
                data = np.zeros(20, dtype=[("a", "i4")])
                fits.write_table(data, compress=True)
            else:
                data = np.zeros((20, 30), dtype="i2")
                fits.write_image(data, compress=rustfits.Rice1())
            hdu = fits[-1]
            hdu.header["object"] = "m31"
            hdu.add_checksum()
            assert hdu.verify_checksum()
        with rustfits.FITS(fname, "r+") as fits:
            assert fits[-1].verify_checksum()
            fits[-1].header["object"] = "m33"
            assert not fits[-1].verify_checksum()
        with rustfits.FITS(fname) as fits:
            assert not fits[-1].verify_checksum()
            assert fits[-1].verify_datasum()

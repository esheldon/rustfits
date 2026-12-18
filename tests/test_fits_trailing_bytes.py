"""
Files with bytes after the last HDU.

The FITS standard (4.0, section 3.5) allows blocks after the last HDU
that are not an extension, as long as they don't start with XTENSION.
Zero padding left by tape blocking is the usual case.  These bytes are
not FITS data: rustfits ignores them on open, and removes them when an
HDU is appended, so that the new HDU directly follows the last one.
Other edits may keep or overwrite them.
"""

import random
import shutil

import numpy as np
import pytest

import rustfits
from layout_checks import BLOCK, assert_same, hdu_extents
from test_fits_random_operations import KINDS

IMAGE = np.arange(12, dtype="i4").reshape(3, 4)
TABLE = np.zeros(5, dtype=[("a", "i4"), ("b", "f8")])
TABLE["a"] = np.arange(5)
TABLE["b"] = TABLE["a"] * 0.25

TAILS = {
    "100 zeros": bytes(100),
    "zero block": bytes(BLOCK),
    "10 zero blocks": bytes(10 * BLOCK),
    "blank block": b" " * BLOCK,
    "text": (b"This is not a FITS header. " * 200)[:BLOCK],
    "binary": bytes(range(256)) * 20,
    "end card": b"END".ljust(BLOCK),
}


def _read_bytes(fname):
    with open(fname, "rb") as fobj:
        return fobj.read()


def _write(fname, tail=b""):
    """An image and a table, followed by `tail`."""
    with rustfits.FITS(fname, "w+") as fits:
        fits.write_image(IMAGE)
        fits.write_table(TABLE, extname="t")
    with open(fname, "ab") as fobj:
        fobj.write(tail)


def _check(fits, n_hdus=2):
    assert len(fits) == n_hdus
    assert_same(fits[0].read(), IMAGE)
    assert_same(fits["t"].read(), TABLE)


@pytest.mark.parametrize("lenient", [False, True])
@pytest.mark.parametrize("mode", ["r", "r+"])
@pytest.mark.parametrize("tail", sorted(TAILS))
def test_open_ignores_bytes_after_last_hdu(tmp_path, tail, mode, lenient):
    fname = str(tmp_path / "t.fits")
    _write(fname, TAILS[tail])
    raw = _read_bytes(fname)
    with rustfits.FITS(fname, mode, lenient=lenient) as fits:
        _check(fits)
    # Opening for update doesn't change the file by itself.
    assert _read_bytes(fname) == raw


@pytest.mark.parametrize("tail", sorted(TAILS))
def test_from_bytes_ignores_bytes_after_last_hdu(tmp_path, tail):
    fname = str(tmp_path / "t.fits")
    _write(fname, TAILS[tail])
    with rustfits.FITS.from_bytes(_read_bytes(fname)) as fits:
        _check(fits)


@pytest.mark.parametrize(
    "tail",
    [
        # No END card.
        b"XTENSION= 'IMAGE   '".ljust(80) + b"garbage".ljust(80) * 35,
        # Not text after the keyword.
        b"XTENSION" + bytes(BLOCK - 8),
        # Cut short.
        (b"XTENSION= 'IMAGE   '".ljust(80) + b"BITPIX  = 8".ljust(80)) * 18,
    ],
)
def test_damaged_extension_is_still_an_error(tmp_path, tail):
    """
    A block that starts with XTENSION claims to be an extension, so it
    is not skipped as trailing bytes.
    """
    fname = str(tmp_path / "t.fits")
    _write(fname, tail)
    with pytest.raises((ValueError, OSError)):
        rustfits.FITS(fname)


def _new_image(fits):
    data = np.arange(7, dtype="i2")
    fits.write_image(data, extname="new")
    return data


def _new_table(fits):
    data = np.zeros(3, dtype=[("x", "f4"), ("s", "S4")])
    data["x"] = [1.5, 2.5, 3.5]
    data["s"] = ["a", "bc", "def"]
    fits.write_table(data, extname="new")
    return data


def _new_ascii_table(fits):
    data = np.zeros(3, dtype=[("x", "f8"), ("i", "i8")])
    data["x"] = [1.5, 2.5, 3.5]
    data["i"] = [7, 8, 9]
    fits.create_ascii_table_hdu(data.dtype, nrows=3, extname="new")
    fits["new"].write(data)
    return data


def _new_compressed_image(fits):
    data = np.arange(600, dtype="i4").reshape(20, 30)
    fits.write_image(data, compress=rustfits.Rice1(), extname="new")
    return data


def _new_compressed_table(fits):
    data = np.zeros(50, dtype=[("id", "i4"), ("x", "f8")])
    data["id"] = np.arange(50)
    fits.write_table(data, compress=True, ztilelen=10, extname="new")
    return data


NEW_HDUS = [
    _new_image,
    _new_table,
    _new_ascii_table,
    _new_compressed_image,
    _new_compressed_table,
]


@pytest.mark.parametrize("new_hdu", NEW_HDUS)
@pytest.mark.parametrize("tail", sorted(TAILS))
def test_new_hdu_replaces_bytes_after_last_hdu(tmp_path, tail, new_hdu):
    """
    A new HDU written after the trailing bytes would be hidden from
    every reader, and misaligned if they are not a whole block.  It
    must give the file it gives without them.
    """
    clean = str(tmp_path / "clean.fits")
    fname = str(tmp_path / "t.fits")
    _write(clean)
    _write(fname, TAILS[tail])
    with rustfits.FITS(clean, "r+") as fits:
        expected = new_hdu(fits)

    with rustfits.FITS(fname, "r+") as fits:
        new_hdu(fits)
        _check(fits, 3)
        assert_same(fits["new"].read(), expected)

    raw = _read_bytes(fname)
    assert len(hdu_extents(raw)) == 3
    assert raw == _read_bytes(clean)
    with rustfits.FITS(fname) as fits:
        _check(fits, 3)
        assert_same(fits["new"].read(), expected)


def test_new_hdu_in_mem_file_replaces_bytes_after_last_hdu(tmp_path):
    """The same for a file held in memory (here a .gz)."""
    import gzip

    plain = str(tmp_path / "t.fits")
    fname = str(tmp_path / "t.fits.gz")
    _write(plain, TAILS["binary"])
    with open(plain, "rb") as src, gzip.open(fname, "wb") as dst:
        shutil.copyfileobj(src, dst)

    with rustfits.FITS(fname, "r+") as fits:
        expected = _new_image(fits)
        _check(fits, 3)
    with gzip.open(fname, "rb") as fobj:
        assert len(hdu_extents(fobj.read())) == 3
    with rustfits.FITS(fname) as fits:
        _check(fits, 3)
        assert_same(fits["new"].read(), expected)


@pytest.mark.parametrize("compressed", ["table", "image"])
@pytest.mark.parametrize("tail", ["100 zeros", "binary"])
def test_new_hdu_while_appending_to_last_hdu(tmp_path, tail, compressed):
    """
    Where the last HDU ends is taken from its header.  That has to be
    right in the middle of a buffered append too.
    """
    fname = str(tmp_path / "t.fits")
    rng = np.random.default_rng(0)
    if compressed == "table":
        data = np.zeros(5000, dtype=[("id", "i4"), ("x", "f8")])
        data["id"] = np.arange(5000)
        data["x"] = rng.normal(size=5000)
    else:
        data = rng.integers(0, 2**30, size=(300, 50)).astype("i4")
    with rustfits.FITS(fname, "w+") as fits:
        if compressed == "table":
            fits.write_table(
                data[:1000], compress=True, ztilelen=300, extname="z"
            )
        else:
            compress = rustfits.Gzip1(tile_shape=(30, 50))
            fits.write_image(data[:100], compress=compress, extname="z")
    with open(fname, "ab") as fobj:
        fobj.write(TAILS[tail])

    with rustfits.FITS(fname, "r+") as fits:
        hdu = fits["z"]
        if compressed == "table":
            context, add = hdu.appending(), hdu.append
        else:
            context, add = hdu.extending(), hdu.extend
        with context:
            add(data[100:175] if compressed == "image" else data[1000:2000])
            new = _new_image(fits)
            add(data[175:] if compressed == "image" else data[2000:])
        assert_same(hdu.read(), data)
        assert_same(fits["new"].read(), new)

    # An empty primary, then the two.
    assert len(hdu_extents(_read_bytes(fname))) == 3
    with rustfits.FITS(fname) as fits:
        assert_same(fits["z"].read(), data)
        assert_same(fits["new"].read(), new)


@pytest.mark.parametrize("tail", ["100 zeros", "binary", "text"])
@pytest.mark.parametrize("seed", range(12))
def test_edits_before_bytes_after_last_hdu(tmp_path, seed, tail):
    """
    Random edits to a file with trailing bytes: appends, assignments,
    column edits, header edits and repacks, on the last HDU and on
    earlier ones.  What happens to the trailing bytes is not specified,
    but every HDU must stay right, and an HDU added at the end must
    leave a file with nothing but HDUs in it.
    """
    fname = str(tmp_path / "t.fits")
    rnd = random.Random(seed)
    models = []
    with rustfits.FITS(fname, "w+") as fits:
        for i in range(rnd.randrange(1, 4)):
            models.append(rnd.choice(KINDS)(rnd, f"h{i}"))
            models[-1].create(fits)
    with open(fname, "ab") as fobj:
        fobj.write(TAILS[tail])

    def check(fits):
        assert len(fits) in (len(models), len(models) + 1)
        for model in models:
            model.check(fits[model.name])

    log = []
    try:
        for _ in range(4):
            with rustfits.FITS(fname, "r+") as fits:
                for _ in range(3):
                    # Mostly the last HDU, which the bytes follow.
                    model = rnd.choice([models[-1], rnd.choice(models)])
                    op = rnd.choice(model.ops())
                    log.append(f"{model.name} {op}")
                    getattr(model, op)(fits[model.name])
                    check(fits)
            log.append("reopen")
            with rustfits.FITS(fname) as fits:
                check(fits)

        log.append("new HDU")
        with rustfits.FITS(fname, "r+") as fits:
            models.append(rnd.choice(KINDS)(rnd, "new"))
            models[-1].create(fits)
            check(fits)
            n_hdus = len(fits)
        assert len(hdu_extents(_read_bytes(fname))) == n_hdus
        with rustfits.FITS(fname) as fits:
            check(fits)
    except Exception as err:
        steps = "\n  ".join(log)
        raise AssertionError(
            f"failed at the last of these steps:\n  {steps}\n"
            f"{type(err).__name__}: {err}"
        ) from err

"""
Headers with more 2880-byte blocks than their cards need.

Deleting cards never moves the data.  The space stays in the header as
blank cards before END, where the FITS standard allows it to be reused,
and later additions fill it.  cfitsio does the same.

END used to be written right after the last card, so a header that
needed fewer blocks after a deletion had its data looked for in the
wrong place, and the file could not be read.
"""

import os
import tempfile

import numpy as np
import pytest

import rustfits
from layout_checks import BLOCK, hdu_extents

FIRST = np.arange(100, dtype="i4")
SECOND = np.arange(50, dtype="i2")


def _read_bytes(fname):
    with open(fname, "rb") as fobj:
        return fobj.read()


def _make_file(fname, n_cards):
    """Two images, the first with `n_cards` cards including END."""
    with rustfits.FITS(fname, "w+") as fits:
        fits.write_image(FIRST)
        header = fits[0].header
        while len(header.cards) < n_cards:
            header[f"key{len(header.cards)}"] = 1
        fits.write_image(SECOND, extname="second")


def _delete_keys(fname, count):
    with rustfits.FITS(fname, "r+") as fits:
        header = fits[0].header
        keys = [k for k in header.keys() if k.startswith("KEY")]
        for key in keys[len(keys) - count :]:
            del header[key]
        _check_data(fits)


def _check_data(fits):
    np.testing.assert_array_equal(fits[0].read(), FIRST)
    np.testing.assert_array_equal(fits["second"].read(), SECOND)


def _check_all_readers(fname):
    hdu_extents(_read_bytes(fname))
    with rustfits.FITS(fname) as fits:
        _check_data(fits)
    try:
        from astropy.io import fits as astropy_fits
    except ImportError:
        pass
    else:
        with astropy_fits.open(fname, memmap=False) as hdus:
            np.testing.assert_array_equal(hdus[0].data, FIRST)
            np.testing.assert_array_equal(hdus["second"].data, SECOND)
    try:
        import fitsio
    except ImportError:
        pass
    else:
        with fitsio.FITS(fname) as hdus:
            np.testing.assert_array_equal(hdus[0].read(), FIRST)
            np.testing.assert_array_equal(hdus["second"].read(), SECOND)


@pytest.mark.parametrize(
    "n_cards, count", [(36, 1), (37, 1), (38, 1), (73, 1), (73, 40), (110, 90)]
)
def test_delete_keys(n_cards, count):
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        _make_file(fname, n_cards)
        before = _read_bytes(fname)
        header_end = -(-n_cards // 36) * BLOCK

        _delete_keys(fname, count)
        after = _read_bytes(fname)
        # The header keeps its size and nothing behind it moves.
        assert len(after) == len(before)
        assert after[header_end:] == before[header_end:]
        _check_all_readers(fname)

        # The free space isn't listed as cards.
        with rustfits.FITS(fname) as fits:
            assert len(fits[0].header.cards) == n_cards - count


def test_free_space_is_reused():
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        _make_file(fname, 108)  # exactly 3 blocks
        size = os.path.getsize(fname)
        _delete_keys(fname, 80)
        with rustfits.FITS(fname, "r+") as fits:
            for i in range(80):
                fits[0].header[f"new{i}"] = i
            assert len(fits[0].header.cards) == 108
        assert os.path.getsize(fname) == size
        _check_all_readers(fname)
        with rustfits.FITS(fname, "r+") as fits:
            cards = fits[0].header.cards
            assert all(card.strip() for card in cards)
            assert [fits[0].header[f"new{i}"] for i in range(80)] == list(
                range(80)
            )
            # Full again: one more card needs a new block.
            fits[0].header["onemore"] = 1
            _check_data(fits)
        assert os.path.getsize(fname) == size + BLOCK
        _check_all_readers(fname)


def test_free_space_left_by_fitsio_is_reused():
    fitsio = pytest.importorskip("fitsio")
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        _make_file(fname, 108)
        size = os.path.getsize(fname)
        with fitsio.FITS(fname, "rw") as fits:
            for i in range(50, 107):
                fits[0].delete_key(f"key{i}")
        with rustfits.FITS(fname, "r+") as fits:
            assert len(fits[0].header.cards) == 108 - 57
            for i in range(57):
                fits[0].header[f"new{i}"] = i
            _check_data(fits)
        assert os.path.getsize(fname) == size
        _check_all_readers(fname)


def test_other_blank_cards_are_kept():
    """Only blank cards directly before END count as free space."""
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as fits:
            fits.write_image(FIRST)
            fits[0].header.add_blank("")
            fits[0].header.add_blank("some text")
            fits[0].header["after"] = 1
            cards = fits[0].header.cards
            assert "" in [card.strip() for card in cards]
        with rustfits.FITS(fname) as fits:
            assert fits[0].header.cards == cards


def test_shortened_string():
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        _make_file(fname, 20)
        with rustfits.FITS(fname, "r+") as fits:
            fits[0].header["long"] = "x" * 3000
            fits[0].header["long"] = "short"
            _check_data(fits)
        _check_all_readers(fname)
        with rustfits.FITS(fname) as fits:
            assert fits[0].header["long"] == "short"


@pytest.mark.parametrize("ascii_table", [False, True])
def test_delete_columns(ascii_table):
    """Deleting a column deletes its header cards."""
    names = [f"c{i}" for i in range(30)]
    data = np.zeros(5, dtype=[(name, "i8") for name in names])
    data["c29"] = np.arange(5)
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as fits:
            if ascii_table:
                fits.create_ascii_table_hdu(data.dtype, nrows=5)
                fits[1].write(data)
            else:
                fits.write_table(data)
            fits.write_image(SECOND, extname="second")
        with rustfits.FITS(fname, "r+") as fits:
            for name in names[:29]:
                fits[1].delete_column(name)
            assert list(fits[1]["c29"][:]) == [0, 1, 2, 3, 4]
        hdu_extents(_read_bytes(fname))
        with rustfits.FITS(fname) as fits:
            assert list(fits[1]["c29"][:]) == [0, 1, 2, 3, 4]
            np.testing.assert_array_equal(fits["second"].read(), SECOND)


def test_checksum_covers_free_space():
    """The checksum is of all header blocks, including unneeded ones."""
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        _make_file(fname, 110)
        _delete_keys(fname, 90)
        with rustfits.FITS(fname, "r+") as fits:
            fits[0].add_checksum()
            assert fits[0].verify_checksum()
            assert fits[0].verify_datasum()
        with rustfits.FITS(fname) as fits:
            assert fits[0].verify_checksum()
            assert fits[0].verify_datasum()
        # Summed as 32-bit words with end-around carry, it's all ones.
        start, end = hdu_extents(_read_bytes(fname))[0]
        words = np.frombuffer(_read_bytes(fname)[start:end], ">u4")
        assert int(words.astype("u8").sum()) % (2**32 - 1) == 0
        _check_all_readers(fname)

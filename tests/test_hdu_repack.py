"""
repack() behaviour shared by tables with variable-length columns,
compressed images and compressed tables.
"""

import struct

import numpy as np
import pytest

import rustfits
from layout_checks import BLOCK, assert_same, hdu_extents


def _vla_data():
    data = np.zeros(10, dtype=[("id", "i4"), ("v", "O")])
    data["id"] = np.arange(10)
    for i in range(10):
        data["v"][i] = np.arange(i + 1, dtype="i4")
    return data


def _write_vla(fits):
    data = _vla_data()
    fits.write_table(data, var_dtypes={"v": "i4"})
    return data


def _write_zimage(fits):
    data = np.arange(600, dtype="i4").reshape(20, 30)
    fits.write_image(data, compress=rustfits.Rice1())
    return data


def _write_ztable(fits):
    data = np.zeros(50, dtype=[("id", "i4"), ("x", "f8")])
    data["id"] = np.arange(50)
    data["x"] = data["id"] * 0.5
    fits.write_table(data, compress=True, ztilelen=10)
    return data


def _write_ztable_vla(fits):
    data = _vla_data()
    fits.write_table(data, var_dtypes={"v": "i4"}, compress=True, ztilelen=4)
    return data


def _card(key, value):
    return f"{key:8s}= {value:20d}".ljust(80).encode()


def _move_heap(fname, gap):
    """
    Rewrite the last HDU with `gap` unused bytes between the main table
    and the heap, which THEAP then has to point past.
    """
    with open(fname, "rb") as fobj:
        raw = fobj.read()
    start, _ = hdu_extents(raw)[-1]

    cards = []
    pos = start
    while not any(card[:8] == b"END     " for card in cards):
        cards += [raw[pos + i : pos + i + 80] for i in range(0, BLOCK, 80)]
        pos += BLOCK
    keys = [card[:8].strip().decode() for card in cards]
    end = keys.index("END")
    assert end + 1 < len(cards), "no room for a THEAP card"

    def value(key):
        return int(cards[keys.index(key)][10:30])

    main_bytes = value("NAXIS1") * value("NAXIS2")
    pcount = value("PCOUNT")
    cards[keys.index("PCOUNT")] = _card("PCOUNT", pcount + gap)
    cards[end] = _card("THEAP", main_bytes + gap)
    cards[end + 1] = b"END".ljust(80)

    data = raw[pos : pos + main_bytes] + bytes(gap)
    data += raw[pos + main_bytes : pos + main_bytes + pcount]
    data += bytes(-len(data) % BLOCK)
    with open(fname, "wb") as fobj:
        fobj.write(raw[:start] + b"".join(cards) + data)


@pytest.mark.parametrize(
    "write", [_write_vla, _write_zimage, _write_ztable, _write_ztable_vla]
)
def test_repack_refuses_heap_not_after_main_table(tmp_path, write):
    """
    repack() writes the heap right after the main table, so it must
    refuse a file whose THEAP puts it elsewhere, and leave it alone.
    """
    fname = str(tmp_path / "t.fits")
    with rustfits.FITS(fname, "w+") as fits:
        expected = write(fits)
    _move_heap(fname, 1000)
    with open(fname, "rb") as fobj:
        raw = fobj.read()
    hdu_extents(raw)

    with rustfits.FITS(fname, "r+") as fits:
        # The file is valid: the heap is found where THEAP says.
        assert fits[1].header["THEAP"] > 0
        assert_same(fits[1].read(), expected)
        with pytest.raises(ValueError, match="THEAP"):
            fits[1].repack()
        assert_same(fits[1].read(), expected)

    with open(fname, "rb") as fobj:
        assert fobj.read() == raw
    with rustfits.FITS(fname) as fits:
        assert_same(fits[1].read(), expected)


def _big_vla_data():
    rng = np.random.default_rng(3)
    data = np.zeros(400, dtype=[("id", "i4"), ("v", "O")])
    data["id"] = np.arange(400)
    for i in range(400):
        data["v"][i] = rng.integers(0, 2**31 - 1, size=40).astype("i4")
    return data


def _damage_last_tile(fname, what):
    """
    Damage the last tile of column `v` in the compressed table that is
    HDU 1: either the descriptor in the main table, which then points
    past the heap, or the compressed bytes it points at.
    """
    with rustfits.FITS(fname) as fits:
        header = fits[1].header
        row_bytes = header["NAXIS1"]
        n_tiles = header["NAXIS2"]
        pcount = header["PCOUNT"]
    with open(fname, "rb") as fobj:
        raw = bytearray(fobj.read())
    start, _ = hdu_extents(bytes(raw))[1]
    pos = start
    while b"END".ljust(80) not in (
        bytes(raw[pos + i : pos + i + 80]) for i in range(0, BLOCK, 80)
    ):
        pos += BLOCK
    data_start = pos + BLOCK

    # One 16-byte (length, offset) descriptor per column; `v` is second.
    desc = data_start + (n_tiles - 1) * row_bytes + 16
    length, offset = struct.unpack(">qq", raw[desc : desc + 16])
    if what == "descriptor":
        raw[desc : desc + 16] = struct.pack(">qq", length, pcount + 5)
    else:
        blob = data_start + n_tiles * row_bytes + offset
        raw[blob : blob + length] = b"\xff" * length
    with open(fname, "wb") as fobj:
        fobj.write(raw)


@pytest.mark.parametrize("what", ["descriptor", "compressed bytes"])
@pytest.mark.parametrize("last", [True, False])
def test_failed_repack_leaves_file_unchanged(tmp_path, what, last):
    """
    repack() of a compressed table with variable-length columns copies
    the cells to space after the HDU while it reads the descriptors.  If
    it meets a damaged tile on the way, it must give that space back:
    left there, it makes the file impossible to open.
    """
    fname = str(tmp_path / "t.fits")
    data = _big_vla_data()
    other = np.arange(100, dtype="f4")
    with rustfits.FITS(fname, "w+") as fits:
        fits.write_table(
            data, var_dtypes={"v": "i4"}, compress=True, ztilelen=50
        )
        if not last:
            fits.write_image(other, extname="other")
    _damage_last_tile(fname, what)
    with open(fname, "rb") as fobj:
        raw = fobj.read()

    def check(fits):
        # Every tile but the last is intact.
        assert_same(fits[1][:350], data[:350])
        if not last:
            assert_same(fits["other"].read(), other)

    with rustfits.FITS(fname, "r+") as fits:
        check(fits)
        with pytest.raises((ValueError, OSError)):
            fits[1].repack()
        with open(fname, "rb") as fobj:
            assert fobj.read() == raw
        check(fits)

    with open(fname, "rb") as fobj:
        assert fobj.read() == raw
    with rustfits.FITS(fname) as fits:
        assert len(fits) == (2 if last else 3)
        check(fits)

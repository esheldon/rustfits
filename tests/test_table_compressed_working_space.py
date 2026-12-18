"""
Operations that add to the heap of an HDU with other HDUs after it.

The size of the new data is only known once it is compressed.  To avoid
moving the later HDUs again for every piece, the pieces go to working
space at the end of the file, and the later HDUs move once, at the end,
by the exact amount (see `src/heap_writer.rs`).  These tests count the
moves, and check that an operation that fails while encoding leaves the
file as it was.

That the data comes out right in every case is tested in
`test_hdu_resize_mid_file.py` and `test_fits_random_operations.py`.
"""

import numpy as np
import pytest

import rustfits
from layout_checks import assert_same, hdu_extents

N = 20_000
OTHER = np.arange(50_000, dtype="f4")


def _read_bytes(fname):
    with open(fname, "rb") as fobj:
        return fobj.read()


def _fixed(n=N):
    rng = np.random.default_rng(1)
    data = np.zeros(n, dtype=[("id", "i8"), ("x", "f8"), ("s", "U6")])
    data["id"] = rng.integers(0, 2**60, n)
    data["x"] = rng.normal(size=n)
    data["s"] = "abc"
    return data


def _vla(n=2000):
    rng = np.random.default_rng(2)
    data = np.zeros(n, dtype=[("id", "i4"), ("v", "O")])
    data["id"] = np.arange(n)
    for i in range(n):
        data["v"][i] = rng.integers(0, 2**31 - 1, size=40).astype("i4")
    return data


def _write_fixed(fits, data):
    fits.write_table(data, compress=True, ztilelen=500, extname="z")


def _create_fixed(fits, data):
    fits.create_table_hdu(
        data.dtype, nrows=N, compress=True, ztilelen=500, extname="z"
    )


def _write_vla(fits, data):
    fits.write_table(
        data,
        var_dtypes={"v": "i4"},
        compress=True,
        ztilelen=100,
        extname="z",
    )


def _create_vla(fits, data):
    fits.create_table_hdu(
        data.dtype,
        nrows=2000,
        var_dtypes={"v": "i4"},
        compress=True,
        ztilelen=100,
        extname="z",
    )


# Each case: (table, how the HDU is made, rows it starts with,
# operation).  The operation returns what the table should hold
# afterwards.


def _append(hdu, data, n0):
    hdu.append(data[n0:])
    return data


def _appending(hdu, data, n0):
    with hdu.appending():
        for start in range(n0, len(data), 333):
            hdu.append(data[start : start + 333])
    return data


def _set_rows(hdu, data, n0):
    new = data[:n0][::-1].copy()
    hdu[:] = new
    return new


def _set_column(hdu, data, n0):
    new = data[:n0].copy()
    new["id"] = new["id"][::-1]
    hdu["id"] = new["id"]
    return new


def _first_write(hdu, data, n0):
    hdu.write(data)
    return data


def _repack(hdu, data, n0):
    # Leave unused bytes in front of the last tiles, then repack.
    new = data[:n0].copy()
    new[:50] = new[:50][::-1]
    hdu[:50] = new[:50]
    hdu.repack()
    return new


CASES = {
    "append": (_fixed, _write_fixed, 500, _append),
    "appending": (_fixed, _write_fixed, 500, _appending),
    "set-rows": (_fixed, _write_fixed, N, _set_rows),
    "set-column": (_fixed, _write_fixed, N, _set_column),
    "first-write": (_fixed, _create_fixed, 0, _first_write),
    "vla-append": (_vla, _write_vla, 100, _append),
    "vla-set-rows": (_vla, _write_vla, 2000, _set_rows),
    "vla-first-write": (_vla, _create_vla, 0, _first_write),
    "vla-repack": (_vla, _write_vla, 2000, _repack),
}

# The later HDUs move once to make room.  A repack moves them once more
# when it shrinks, and the buffered appends move them once per flush.
MOST_MOVES = {"vla-repack": 2, "appending": 60}


@pytest.mark.parametrize("last", [True, False])
@pytest.mark.parametrize("case", sorted(CASES))
def test_later_hdus_move_once(tmp_path, case, last):
    make, write, n0, operation = CASES[case]
    data = make()
    fname = str(tmp_path / "t.fits")
    with rustfits.FITS(fname, "w+") as fits:
        write(fits, data[:n0])
        if not last:
            fits.write_image(OTHER, extname="other")
    size = len(_read_bytes(fname))

    with rustfits.FITS(fname, "r+") as fits:
        expected = operation(fits["z"], data, n0)
        moves = fits._tail_moves
        assert_same(fits["z"].read(), expected)
        if not last:
            assert_same(fits["other"].read(), OTHER)

    raw = _read_bytes(fname)
    hdu_extents(raw)
    if case != "vla-repack":
        # Enough was added to cross many block boundaries.
        assert len(raw) > size + 20 * 2880
    assert moves <= (0 if last else MOST_MOVES.get(case, 1))
    with rustfits.FITS(fname) as fits:
        assert_same(fits["z"].read(), expected)
        if not last:
            assert_same(fits["other"].read(), OTHER)


def _bad_string(data):
    bad = data.copy()
    bad["s"][-1] = "café"
    return bad


def _bad_cell(data):
    bad = data.copy()
    bad["v"][-1] = "not an array"
    return bad


def _fail_append(hdu, bad):
    hdu.append(bad)


def _fail_set_rows(hdu, bad):
    hdu[:] = bad


def _fail_set_column(hdu, bad):
    name = "s" if "s" in bad.dtype.names else "v"
    hdu[name] = bad[name]


FAILURES = {
    "append-string": (_fixed, _write_fixed, _bad_string, _fail_append),
    "set-rows-string": (_fixed, _write_fixed, _bad_string, _fail_set_rows),
    "set-column-string": (
        _fixed,
        _write_fixed,
        _bad_string,
        _fail_set_column,
    ),
    "vla-append-cell": (_vla, _write_vla, _bad_cell, _fail_append),
    "vla-set-rows-cell": (_vla, _write_vla, _bad_cell, _fail_set_rows),
    "vla-set-column-cell": (_vla, _write_vla, _bad_cell, _fail_set_column),
}


@pytest.mark.parametrize("last", [True, False])
@pytest.mark.parametrize("case", sorted(FAILURES))
def test_failure_while_encoding_leaves_file_unchanged(tmp_path, case, last):
    """
    The bad value is in the last row, so it is met after the tiles
    before it have been compressed and written.  Nothing of that may
    stay in the file.
    """
    make, write, spoil, operation = FAILURES[case]
    data = make(3000) if make is _fixed else make()
    fname = str(tmp_path / "t.fits")
    with rustfits.FITS(fname, "w+") as fits:
        write(fits, data)
        if not last:
            fits.write_image(OTHER, extname="other")
    raw = _read_bytes(fname)

    with rustfits.FITS(fname, "r+") as fits:
        with pytest.raises(ValueError):
            operation(fits["z"], spoil(data))
        assert _read_bytes(fname) == raw
        assert_same(fits["z"].read(), data)
        # The handle is still usable.
        fits["z"].append(data[:10])
        assert_same(fits["z"].read(), np.concatenate([data, data[:10]]))

    hdu_extents(_read_bytes(fname))
    with rustfits.FITS(fname) as fits:
        assert_same(fits["z"].read(), np.concatenate([data, data[:10]]))
        if not last:
            assert_same(fits["other"].read(), OTHER)

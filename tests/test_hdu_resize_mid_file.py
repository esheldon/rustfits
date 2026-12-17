"""
Resizing an HDU that has other HDUs after it.

When an HDU grows or shrinks past a 2880-byte block boundary, every
byte behind it has to move, and the offsets held by already-issued HDU
handles have to follow.  Many operations do this and several carry
their own copy of the logic, so every one of them goes through the
same checks here:

- the file really was resized, by whole blocks (a test that stays
  within the padding would pass without testing anything)
- every byte before the HDU is unchanged, and every byte behind it is
  unchanged apart from having moved
- the data of the HDU and of its neighbours reads back correctly,
  through handles issued before the resize and after reopening
- astropy and fitsio (where installed) read the same file

Each case also runs with the HDU last in the file, where the file is
extended or truncated instead.
"""

import os
import tempfile

import numpy as np
import pytest

import rustfits

BLOCK = 2880
NROWS = 40


# ----------------------- comparing data -----------------------------


def _assert_same(got, expected, rtol=0):
    """
    Equality that also handles Object (variable-length) columns.

    `got` is indexed by column name and never converted as a whole:
    converting an astropy table exposes its raw on-disk records.
    """
    if expected.dtype.names is None:
        np.testing.assert_array_equal(got, expected)
        return
    assert len(got) == len(expected)
    names = [n.lower() for n in got.dtype.names]
    assert names == [n.lower() for n in expected.dtype.names]
    for gname, ename in zip(got.dtype.names, expected.dtype.names):
        if expected[ename].dtype == object:
            for a, b in zip(got[gname], expected[ename]):
                np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(
                got[gname], expected[ename], rtol=rtol, atol=0
            )


# ----------------------- test data ----------------------------------


def _fixed(nrows=NROWS, start=0):
    out = np.zeros(nrows, dtype=[("id", "i4"), ("x", "f8")])
    out["id"] = np.arange(start, start + nrows)
    out["x"] = out["id"] * 0.5
    return out


def _cells(nrows, size, start=0):
    out = np.empty(nrows, dtype=object)
    for i in range(nrows):
        out[i] = np.arange(size + i % 3, dtype="i4") + start + i
    return out


def _vla(nrows=NROWS, size=3, start=0):
    out = np.zeros(nrows, dtype=[("id", "i4"), ("v", "O")])
    out["id"] = np.arange(start, start + nrows)
    out["v"] = _cells(nrows, size, start)
    return out


def _noise(shape, seed=0):
    """Integers that don't compress to nothing."""
    rng = np.random.default_rng(seed)
    return rng.integers(-30000, 30000, size=shape).astype("i4")


def _with_column(data, name, values, position):
    """Copy of structured `data` with one more column."""
    descr = [(n, data.dtype[n]) for n in data.dtype.names]
    descr.insert(position, (name, values.dtype, values.shape[1:]))
    out = np.zeros(len(data), dtype=descr)
    for n in data.dtype.names:
        out[n] = data[n]
    out[name] = values
    return out


def _without_column(data, name):
    names = [n for n in data.dtype.names if n != name]
    out = np.zeros(len(data), dtype=[(n, data.dtype[n]) for n in names])
    for n in names:
        out[n] = data[n]
    return out


# ----------------------- the operations -----------------------------
#
# Each case is (create, resize).  `create(fits)` appends the HDU to the
# file; `resize(hdu)` changes its size and returns the data it should
# then hold.


def _create_vla(fits):
    fits.write_table(_vla(), var_dtypes={"v": "i4"}, extname="target")


def _create_vla_big(fits):
    fits.write_table(_vla(size=300), var_dtypes={"v": "i4"}, extname="target")


def _create_vla_unwritten(fits):
    data = _vla()
    fits.create_table_hdu(
        data.dtype, nrows=NROWS, var_dtypes={"v": "i4"}, extname="target"
    )


def _vla_write(hdu):
    data = _vla(size=200)
    hdu.write(data)
    return data


def _vla_append(hdu):
    more = _vla(size=200, start=1000)
    hdu.append(more)
    return np.concatenate([_vla(), more])


def _vla_set_cell(hdu):
    expected = _vla()
    expected["v"][7] = np.arange(5000, dtype="i4")
    hdu["v"][7] = expected["v"][7]
    return expected


def _vla_set_column(hdu):
    expected = _vla()
    expected["v"] = _cells(NROWS, 200, start=7)
    hdu["v"] = expected["v"]
    return expected


def _vla_set_column_rows(hdu):
    expected = _vla()
    expected["v"][5:25] = _cells(20, 200, start=7)
    hdu["v"][5:25] = expected["v"][5:25]
    return expected


def _vla_set_row(hdu):
    expected = _vla()
    expected["v"][7] = np.arange(5000, dtype="i4")
    hdu[7] = expected[7]
    return expected


def _vla_set_rows(hdu):
    expected = _vla()
    expected[5:25] = _vla(20, size=200, start=500)
    hdu[5:25] = expected[5:25]
    return expected


def _vla_insert_column(hdu):
    values = np.arange(NROWS * 50, dtype="f8").reshape(NROWS, 50)
    hdu.insert_column("new", values, position=1)
    return _with_column(_vla(), "new", values, 1)


def _vla_repack(hdu):
    hdu["v"] = _cells(NROWS, 1)
    hdu.repack()
    expected = _vla(size=300)
    expected["v"] = _cells(NROWS, 1)
    return expected


def _create_fixed(fits):
    fits.write_table(_fixed(), extname="target")


def _create_fixed_wide(fits):
    values = np.arange(NROWS * 50, dtype="f8").reshape(NROWS, 50)
    fits.write_table(
        _with_column(_fixed(), "wide", values, 1), extname="target"
    )


def _fixed_append(hdu):
    more = _fixed(1000, start=1000)
    hdu.append(more)
    return np.concatenate([_fixed(), more])


def _fixed_insert_column(hdu):
    values = np.arange(NROWS * 50, dtype="f8").reshape(NROWS, 50)
    hdu.insert_column("new", values, position=1)
    return _with_column(_fixed(), "new", values, 1)


def _fixed_delete_column(hdu):
    hdu.delete_column("wide")
    return _fixed()


def _ascii_data(nrows, start=0):
    out = np.zeros(nrows, dtype=[("id", "i8"), ("x", "f8")])
    out["id"] = np.arange(start, start + nrows)
    out["x"] = out["id"] * 0.5
    return out


def _create_ascii(fits):
    data = _ascii_data(200)
    fits.create_ascii_table_hdu(data.dtype, nrows=200, extname="target")
    fits[-1].write(data)


def _ascii_append(hdu):
    more = _ascii_data(300, start=1000)
    hdu.append(more)
    return np.concatenate([_ascii_data(200), more])


def _ascii_insert_column(hdu):
    values = np.arange(200, dtype="f8") * 0.25
    hdu.insert_column("new", values, position=1)
    return _with_column(_ascii_data(200), "new", values, 1)


def _ascii_delete_column(hdu):
    hdu.delete_column("x")
    return _without_column(_ascii_data(200), "x")


def _create_image(fits):
    fits.write_image(_noise((20, 30)), extname="target")


def _image_extend(hdu):
    more = _noise((50, 30), seed=1)
    hdu.extend(more)
    return np.concatenate([_noise((20, 30)), more])


def _create_zimage(fits):
    fits.write_image(
        _noise((20, 60)), compress=rustfits.Gzip2(), extname="target"
    )


def _create_zimage_unwritten(fits):
    fits.create_image_hdu(
        "i4", (60, 60), compress=rustfits.Gzip2(), extname="target"
    )


def _zimage_write(hdu):
    data = _noise((60, 60))
    hdu.write(data)
    return data


def _zimage_extend(hdu):
    more = _noise((50, 60), seed=1)
    hdu.extend(more)
    return np.concatenate([_noise((20, 60)), more])


def _zimage_setitem(hdu):
    data = _noise((20, 60), seed=2)
    hdu[:, :] = data
    return data


def _zimage_repack(hdu):
    hdu[:, :] = np.zeros((20, 60), dtype="i4")
    hdu.repack()
    return np.zeros((20, 60), dtype="i4")


def _ztable_data(nrows=600, seed=0):
    out = np.zeros(nrows, dtype=[("id", "i4"), ("y", "i4", (4,))])
    out["id"] = np.arange(nrows)
    out["y"] = _noise((nrows, 4), seed=seed)
    return out


def _create_ztable(fits):
    fits.write_table(
        _ztable_data(), compress=True, ztilelen=100, extname="target"
    )


def _create_ztable_unwritten(fits):
    data = _ztable_data()
    fits.create_table_hdu(
        data.dtype,
        nrows=len(data),
        compress=True,
        ztilelen=100,
        extname="target",
    )


def _ztable_write(hdu):
    data = _ztable_data()
    hdu.write(data)
    return data


def _ztable_append(hdu):
    more = _ztable_data(seed=1)
    hdu.append(more)
    return np.concatenate([_ztable_data(), more])


def _ztable_setitem(hdu):
    data = _ztable_data(seed=2)
    hdu[:] = data
    return data


def _ztable_repack(hdu):
    data = np.zeros_like(_ztable_data())
    hdu[:] = data
    hdu.repack()
    return data


def _create_ztable_vla(fits):
    fits.write_table(
        _vla(size=100),
        var_dtypes={"v": "i4"},
        compress=True,
        ztilelen=10,
        extname="target",
    )


def _ztable_vla_append(hdu):
    more = _vla(size=300, start=1000)
    hdu.append(more)
    return np.concatenate([_vla(size=100), more])


def _header_grow(hdu):
    for i in range(100):
        hdu.header[f"key{i}"] = i
    return _fixed()


CASES = {
    "vla-write": (_create_vla_unwritten, _vla_write),
    "vla-append": (_create_vla, _vla_append),
    "vla-set-cell": (_create_vla, _vla_set_cell),
    "vla-set-column": (_create_vla, _vla_set_column),
    "vla-set-column-rows": (_create_vla, _vla_set_column_rows),
    "vla-set-row": (_create_vla, _vla_set_row),
    "vla-set-rows": (_create_vla, _vla_set_rows),
    "vla-insert-column": (_create_vla, _vla_insert_column),
    "vla-repack": (_create_vla_big, _vla_repack),
    "table-append": (_create_fixed, _fixed_append),
    "table-insert-column": (_create_fixed, _fixed_insert_column),
    "table-delete-column": (_create_fixed_wide, _fixed_delete_column),
    "ascii-append": (_create_ascii, _ascii_append),
    "ascii-insert-column": (_create_ascii, _ascii_insert_column),
    "ascii-delete-column": (_create_ascii, _ascii_delete_column),
    "image-extend": (_create_image, _image_extend),
    "zimage-write": (_create_zimage_unwritten, _zimage_write),
    "zimage-extend": (_create_zimage, _zimage_extend),
    "zimage-setitem": (_create_zimage, _zimage_setitem),
    "zimage-repack": (_create_zimage, _zimage_repack),
    "ztable-write": (_create_ztable_unwritten, _ztable_write),
    "ztable-append": (_create_ztable, _ztable_append),
    "ztable-setitem": (_create_ztable, _ztable_setitem),
    "ztable-repack": (_create_ztable, _ztable_repack),
    "ztable-vla-append": (_create_ztable_vla, _ztable_vla_append),
    "header-grow": (_create_fixed, _header_grow),
}
SHRINKS = {
    "vla-repack",
    "table-delete-column",
    "ascii-delete-column",
    "zimage-repack",
    "ztable-repack",
}


# ----------------------- neighbours ---------------------------------

NEIGHBOURS = {
    "before": _fixed(100, start=5000),
    "after_vla": _vla(50, size=20, start=9000),
    "after_img": _noise((33, 44), seed=9),
    "after_zimg": _noise((30, 40), seed=10),
}


def _write_neighbours(fits, names):
    for name in names:
        data = NEIGHBOURS[name]
        if name == "after_vla":
            fits.write_table(data, var_dtypes={"v": "i4"}, extname=name)
        elif name == "after_zimg":
            fits.write_image(data, compress=rustfits.Rice1(), extname=name)
        elif data.dtype.names:
            fits.write_table(data, extname=name)
        else:
            fits.write_image(data, extname=name)


def _extents(raw):
    """
    (start, end) of every HDU, worked out from the header cards alone
    so that the check doesn't rely on any library's bookkeeping.  Also
    checks the fill after the data: spaces for ASCII tables, zeros for
    everything else.
    """
    out = []
    pos = 0
    while pos < len(raw):
        start = pos
        cards = {}
        done = False
        while not done:
            block = raw[pos : pos + BLOCK]
            assert len(block) == BLOCK, "truncated header"
            pos += BLOCK
            for i in range(0, BLOCK, 80):
                card = block[i : i + 80].decode("ascii")
                key = card[:8].strip()
                if key == "END":
                    done = True
                    break
                if card[8:10] == "= ":
                    cards.setdefault(key, card[10:].split("/")[0].strip())
        assert "SIMPLE" in cards or "XTENSION" in cards
        naxis = int(cards["NAXIS"])
        nbytes = 0
        if naxis:
            nbytes = abs(int(cards["BITPIX"])) // 8
            npix = 1
            for i in range(naxis):
                npix *= int(cards[f"NAXIS{i + 1}"])
            nbytes *= npix + int(cards.get("PCOUNT", 0))
        data_end = pos + nbytes
        pos += -(-nbytes // BLOCK) * BLOCK
        assert pos <= len(raw), "data section runs past the end of file"
        is_ascii = cards.get("XTENSION", "").strip("' ") == "TABLE"
        fill = b" " if is_ascii else b"\0"
        assert raw[data_end:pos] == fill * (pos - data_end)
        out.append((start, pos))
    return out


def _read_bytes(fname):
    with open(fname, "rb") as fobj:
        return fobj.read()


def _check_other_readers(fname, expected, after, compressed_table):
    others = {"before": NEIGHBOURS["before"]}
    others.update({name: NEIGHBOURS[name] for name in after})
    # Neither library decompresses compressed tables.
    if not compressed_table:
        others["target"] = expected

    try:
        from astropy.io import fits as astropy_fits
    except ImportError:
        pass
    else:
        with astropy_fits.open(fname, memmap=False) as hdus:
            for name, data in others.items():
                _assert_same(hdus[name].data, data)

    try:
        import fitsio
    except ImportError:
        pass
    else:
        with fitsio.FITS(fname, vstorage="object") as hdus:
            for name, data in others.items():
                # cfitsio's own parsing of ASCII floats can be off in
                # the last digit.
                rtol = (
                    1e-14 if hdus[name].get_exttype() == ("ASCII_TBL") else 0
                )
                _assert_same(hdus[name].read(), data, rtol=rtol)


@pytest.mark.parametrize("last", [False, True], ids=["middle", "last"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_resize(case, last):
    create, resize = CASES[case]
    after = [] if last else ["after_vla", "after_img", "after_zimg"]
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as fits:
            _write_neighbours(fits, ["before"])
            create(fits)
            _write_neighbours(fits, after)
        raw0 = _read_bytes(fname)
        ext0 = _extents(raw0)
        index = 2  # empty primary, "before", then the target

        with rustfits.FITS(fname, "r+") as fits:
            # Handles taken before the resize have to keep working.
            target = fits["target"]
            handles = {name: fits[name] for name in ["before"] + after}
            expected = resize(target)
            _assert_same(target.read(), expected)
            for name, hdu in handles.items():
                _assert_same(hdu.read(), NEIGHBOURS[name])

        raw1 = _read_bytes(fname)
        ext1 = _extents(raw1)
        assert len(ext1) == len(ext0)

        change = len(raw1) - len(raw0)
        assert change % BLOCK == 0
        if case in SHRINKS:
            assert change < 0
        else:
            assert change > 0

        start, end0 = ext0[index]
        assert ext1[index] == (start, end0 + change)
        assert raw1[:start] == raw0[:start]
        assert raw1[end0 + change :] == raw0[end0:]

        with rustfits.FITS(fname) as fits:
            _assert_same(fits["target"].read(), expected)
            for name in ["before"] + after:
                _assert_same(fits[name].read(), NEIGHBOURS[name])

        _check_other_readers(fname, expected, after, case.startswith("ztable"))


# ----------------------- writing a second time ----------------------


def _rewrite_zimage():
    data = np.zeros((60, 60), dtype="i4")
    return _noise((60, 60)), data, {"compress": rustfits.Gzip2()}


def _rewrite_ztable():
    data = np.zeros_like(_ztable_data())
    return _ztable_data(), data, {"compress": True, "ztilelen": 100}


def _rewrite_vla():
    return _vla(size=300), _vla(size=1), {"var_dtypes": {"v": "i4"}}


def _rewrite_ztable_vla():
    big, small = _vla(size=3000), _vla(size=1)
    for i in range(NROWS):
        big["v"][i] = _noise(3000, seed=i)
    kw = {"var_dtypes": {"v": "i4"}, "compress": True, "ztilelen": 10}
    return big, small, kw


@pytest.mark.parametrize("last", [False, True], ids=["middle", "last"])
@pytest.mark.parametrize(
    "make",
    [_rewrite_zimage, _rewrite_ztable, _rewrite_vla, _rewrite_ztable_vla],
)
def test_rewrite_with_smaller_data(make, last):
    """
    A second write() that needs less space keeps the HDU's size.

    PCOUNT used to be reduced while the file kept its length, so the
    next HDU was looked for in the wrong place and the file could not
    be opened.
    """
    big, small, kw = make()
    after = [] if last else ["after_vla", "after_img", "after_zimg"]

    def check(fits, pcount):
        assert fits["target"].header["PCOUNT"] == pcount
        _assert_same(fits["target"].read(), small)
        for name in ["before"] + after:
            _assert_same(fits[name].read(), NEIGHBOURS[name])

    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as fits:
            _write_neighbours(fits, ["before"])
            if big.dtype.names:
                fits.write_table(big, extname="target", **kw)
            else:
                fits.write_image(big, extname="target", **kw)
            _write_neighbours(fits, after)
        with rustfits.FITS(fname) as fits:
            pcount = fits["target"].header["PCOUNT"]
        raw0 = _read_bytes(fname)
        ext0 = _extents(raw0)

        with rustfits.FITS(fname, "r+") as fits:
            fits["target"].write(small)
            check(fits, pcount)
        raw1 = _read_bytes(fname)
        assert _extents(raw1) == ext0
        assert raw1[: ext0[2][0]] == raw0[: ext0[2][0]]
        assert raw1[ext0[2][1] :] == raw0[ext0[2][1] :]
        with rustfits.FITS(fname) as fits:
            check(fits, pcount)
        _check_other_readers(fname, small, after, kw.get("ztilelen"))

        # repack() gives the space back.
        with rustfits.FITS(fname, "r+") as fits:
            fits["target"].repack()
            smaller = fits["target"].header["PCOUNT"]
            assert smaller < pcount
            check(fits, smaller)
        raw2 = _read_bytes(fname)
        assert len(raw2) < len(raw1)
        assert len(_extents(raw2)) == len(ext0)
        with rustfits.FITS(fname) as fits:
            check(fits, smaller)


def test_unwritten_ascii_table_is_blank():
    """A new ASCII table holds spaces, not NULs, and can be read."""
    dtype = [("id", "i8"), ("u", "u4"), ("x", "f8"), ("name", "S3")]

    def check(hdu):
        data = hdu.read()
        assert len(data) == 200
        assert not data["id"].any()
        assert not data["x"].any()
        assert (data["name"] == "").all()

    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        with rustfits.FITS(fname, "w+") as fits:
            fits.create_ascii_table_hdu(dtype, nrows=200, extname="target")
            check(fits["target"])
            _write_neighbours(fits, ["after_img"])
        raw = _read_bytes(fname)
        start, end = _extents(raw)[1]
        # One header block, then nothing but spaces.
        assert raw[start + BLOCK : end] == b" " * (end - start - BLOCK)
        with rustfits.FITS(fname) as fits:
            check(fits["target"])
            _assert_same(fits["after_img"].read(), NEIGHBOURS["after_img"])

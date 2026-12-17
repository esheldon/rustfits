"""
Checks on whole FITS files that don't rely on any FITS library.
"""

import numpy as np

BLOCK = 2880


def assert_same(got, expected, rtol=0):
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
        elif expected[ename].dtype.kind in "SU":
            # Readers differ in the kind (S or U) and trailing spaces.
            np.testing.assert_array_equal(
                np.char.rstrip(np.asarray(got[gname]).astype("U")),
                expected[ename].astype("U"),
            )
        else:
            np.testing.assert_allclose(
                got[gname], expected[ename], rtol=rtol, atol=0
            )


def hdu_extents(raw):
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

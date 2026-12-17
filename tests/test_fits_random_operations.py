"""
Random sequences of operations, checked against plain numpy copies.

Most tests do one thing to one HDU.  Some bugs only show up when one
operation follows another, or in another HDU of the file.  Here a file
with several HDUs gets a random series of writes, appends, assignments,
column edits, header edits and repacks.  The same changes are made to
plain numpy arrays, and after every step:

- every HDU must match its array and header keys, both through the
  handles taken when the file was opened and in a fresh open
- the file must have a valid structure (see `layout_checks.py`)
- the bytes of every HDU but the one operated on must be unchanged

Refused operations are included: they must raise, and leave the file
exactly as it was.

The seeds are fixed, so a failure repeats; the error lists the steps
that led to it.  For a longer run, over seeds 1000 to 1999 say:

    python tests/test_fits_random_operations.py 1000 1000
"""

import os
import random
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

import rustfits
from layout_checks import assert_same, hdu_extents

N_SEEDS = 15
N_STEPS = 25


class Model:
    """
    What one HDU should contain, and the operations that change it.

    An operation is a method named `op_*`.  It applies a change to the
    HDU and to `self.data` or the header attributes, and returns a short
    description.
    """

    def __init__(self, rnd, name):
        self.rnd = rnd
        self.gen = np.random.default_rng(rnd.randrange(2**32))
        self.name = name
        self.keys = {}
        self.comments = []
        self.n_keys = 0

    def ops(self):
        """Names of the operations; a subclass sets one to None to drop it."""
        names = sorted(n for n in dir(self) if n.startswith("op_"))
        return [n for n in names if getattr(self, n)]

    def rows(self):
        """A random selection of rows, as a slice or index array."""
        n = len(self.data)
        kind = self.rnd.choice(["all", "slice", "step", "fancy"])
        a, b = sorted(self.rnd.randrange(n + 1) for _ in range(2))
        if kind == "all":
            return slice(None)
        if kind == "slice":
            return slice(a, b)
        if kind == "step":
            return slice(a, b, self.rnd.randrange(2, 5))
        size = self.rnd.randrange(1, n + 1)
        return np.array(self.rnd.sample(range(n), size))

    def check(self, hdu):
        assert_same(hdu.read(), self.data)
        header = hdu.header
        for key, value in self.keys.items():
            assert header[key] == value, key
        assert header.get("comment", []) == self.comments

    # ------------------- header -------------------

    def op_header_set(self, hdu):
        rnd = self.rnd
        count = rnd.choice([1, 1, 5, 40])
        for _ in range(count):
            if self.keys and rnd.random() < 0.3:
                key = rnd.choice(sorted(self.keys))
            else:
                self.n_keys += 1
                key = rnd.choice(["k{}", "hier long key {}"]).format(
                    self.n_keys
                )
            value = rnd.choice(
                [
                    rnd.randrange(-(10**6), 10**6),
                    rnd.random(),
                    rnd.random() < 0.5,
                    "it's " + "x" * rnd.randrange(1, 40),
                    "long " + "ab'c " * rnd.randrange(10, 60) + ".",
                ]
            )
            # HIERARCH cards can't hold values over several cards.
            if key.startswith("hier") and isinstance(value, str):
                value = value[:20].strip()
            hdu.header[key] = value
            self.keys[key] = value
        return f"set {count} keys"

    def op_header_delete(self, hdu):
        count = min(len(self.keys), self.rnd.choice([1, 30]))
        for key in self.rnd.sample(sorted(self.keys), count):
            del hdu.header[key]
            del self.keys[key]
        return f"delete {count} keys"

    def op_header_comment(self, hdu):
        text = f"comment {len(self.comments)}"
        hdu.header.add_comment(text)
        self.comments.append(text)
        return text

    def op_checksum(self, hdu):
        hdu.add_checksum()
        assert hdu.verify_checksum()
        assert hdu.verify_datasum()
        return "add"


class Image(Model):
    compress = None

    def __init__(self, rnd, name):
        super().__init__(rnd, name)
        self.setup()
        self.data = self.make(rnd.randrange(1, 40))

    def setup(self):
        rnd = self.rnd
        self.dtype = rnd.choice(["u1", "i2", "u2", "i4", "i8", "f4", "f8"])
        self.shape = rnd.choice([(), (30,), (70,), (5, 12)])

    def make(self, nrows):
        shape = (nrows,) + self.shape
        kind = self.rnd.choice(["noise", "constant"])
        if kind == "constant":
            return np.full(shape, self.rnd.randrange(100), self.dtype)
        if self.dtype[0] == "f":
            return self.gen.normal(size=shape).astype(self.dtype)
        lo, hi = (0, 250) if self.dtype[0] == "u" else (-30000, 30000)
        return self.gen.integers(lo, hi, size=shape).astype(self.dtype)

    def create(self, fits):
        kw = {"compress": self.compress} if self.compress else {}
        if self.rnd.random() < 0.7:
            fits.write_image(self.data, extname=self.name, **kw)
        else:
            fits.create_image_hdu(
                self.dtype, self.data.shape, extname=self.name, **kw
            )
            fits[self.name].write(self.data)

    def op_write(self, hdu):
        self.data = self.make(len(self.data))
        hdu.write(self.data)
        return f"{self.data.shape}"

    def op_extend(self, hdu):
        more = self.make(self.rnd.choice([1, 3, 20, 60]))
        hdu.extend(more)
        self.data = np.concatenate([self.data, more])
        return f"by {len(more)}"

    def op_setitem(self, hdu):
        a, b = sorted(self.rnd.randrange(len(self.data) + 1) for _ in "ab")
        if a == b:
            return "nothing"
        key = slice(a, b)
        if self.shape and self.rnd.random() < 0.5:
            c = self.rnd.randrange(self.shape[0])
            key = (key, slice(c, self.shape[0]))
        value = np.ascontiguousarray(self.make(len(self.data))[key])
        hdu[key] = value
        self.data[key] = value
        return f"{key}"

    def refused(self, hdu):
        return lambda: hdu.extend(np.zeros((2,) + self.shape + (3,), "f4"))


class CompressedImage(Image):
    def setup(self):
        rnd = self.rnd
        self.dtype = rnd.choice(["u1", "i2", "i4", "f4"])
        self.shape = rnd.choice([(30,), (70,)])
        tile = (rnd.choice([1, 4, 7, 16]), rnd.choice([10, self.shape[0]]))
        codecs = [rustfits.Gzip1, rustfits.Gzip2]
        if self.dtype != "f4":
            codecs.append(rustfits.Rice1)
        self.compress = rnd.choice(codecs)(tile_shape=tile)

    def op_extending(self, hdu):
        parts = [self.make(self.rnd.randrange(1, 12)) for _ in range(5)]
        with hdu.extending():
            for part in parts:
                hdu.extend(part)
        self.data = np.concatenate([self.data] + parts)
        return f"by {[len(p) for p in parts]}"

    def op_repack(self, hdu):
        hdu.repack()
        return ""


class Table(Model):
    """Binary table with fixed-size columns only."""

    types = ["i2", "i4", "i8", "u2", "f4", "f8", "?", "S5", ("f4", (3,))]
    vla_types = []
    kw = {}

    def __init__(self, rnd, name):
        super().__init__(rnd, name)
        self.inner = {}
        self.n_columns = 0
        fields = [self.new_column() for _ in range(rnd.randrange(1, 5))]
        fields += [
            self.new_column(vla=True) for _ in range(len(self.vla_types))
        ]
        rnd.shuffle(fields)
        self.descr = fields
        self.data = self.make(rnd.randrange(1, 60))

    def new_column(self, vla=False):
        name = f"c{self.n_columns}"
        self.n_columns += 1
        if vla:
            self.inner[name] = self.rnd.choice(self.vla_types)
            return (name, "O")
        typ = self.rnd.choice(self.types)
        return (name,) + (typ if isinstance(typ, tuple) else (typ,))

    def make_column(self, field, nrows):
        name, typ = field[:2]
        if typ == "O":
            biggest = self.rnd.choice([1, 10, 300])
            out = np.empty(nrows, dtype=object)
            for i in range(nrows):
                size = self.gen.integers(0, biggest + 1)
                out[i] = self.gen.integers(0, 100, size).astype(
                    self.inner[name]
                )
            return out
        shape = (nrows,) + (field[2] if len(field) > 2 else ())
        values = self.gen.integers(0, 10000, shape)
        if typ[0] == "S":
            return np.array([f"s{v % 999}" for v in values], dtype=typ)
        if typ[0] == "f":
            return (values / 7).astype(typ)
        if typ == "?":
            return values % 2 == 0
        return values.astype(typ)

    def make(self, nrows):
        out = np.zeros(nrows, dtype=self.descr)
        for field in self.descr:
            out[field[0]] = self.make_column(field, nrows)
        return out

    def create(self, fits):
        kw = dict(self.kw)
        if self.inner:
            kw["var_dtypes"] = self.inner
        fits.write_table(self.data, extname=self.name, **kw)

    def op_write(self, hdu):
        self.data = self.make(len(self.data))
        hdu.write(self.data)
        return f"{len(self.data)} rows"

    def op_append(self, hdu):
        more = self.make(self.rnd.choice([1, 5, 50, 200]))
        hdu.append(more)
        self.data = np.concatenate([self.data, more])
        return f"{len(more)} rows"

    def op_appending(self, hdu):
        parts = [self.make(self.rnd.randrange(1, 30)) for _ in range(4)]
        with hdu.appending():
            for part in parts:
                hdu.append(part)
        self.data = np.concatenate([self.data] + parts)
        return f"{[len(p) for p in parts]} rows"

    def op_set_rows(self, hdu):
        rows = self.rows()
        value = np.ascontiguousarray(self.make(len(self.data))[rows])
        hdu[rows] = value
        self.data[rows] = value
        return f"{rows}"

    def op_set_row(self, hdu):
        row = self.rnd.randrange(len(self.data))
        value = self.make(1)
        hdu[row] = value[0]
        self.data[row] = value[0]
        return f"{row}"

    def op_set_column(self, hdu):
        field = self.rnd.choice(self.descr)
        value = self.make_column(field, len(self.data))
        hdu[field[0]] = value
        self.data[field[0]] = value
        return f"{field}"

    def op_set_column_rows(self, hdu):
        field = self.rnd.choice(self.descr)
        rows = self.rows()
        value = self.make_column(field, len(self.data))[rows]
        hdu[field[0]][rows] = value
        self.data[field[0]][rows] = value
        return f"{field} {rows}"

    def op_set_cell(self, hdu):
        field = self.rnd.choice(self.descr)
        row = self.rnd.randrange(len(self.data))
        value = self.make_column(field, 1)[0]
        hdu[field[0]][row] = value
        self.data[field[0]][row] = value
        return f"{field} {row}"

    def rebuild(self, descr, new=None):
        out = np.zeros(len(self.data), dtype=descr)
        for field in descr:
            name = field[0]
            out[name] = (
                new if name not in self.data.dtype.names else (self.data[name])
            )
        self.descr = descr
        self.data = out

    def op_insert_column(self, hdu):
        vla = bool(self.vla_types) and self.rnd.random() < 0.5
        field = self.new_column(vla=vla)
        value = self.make_column(field, len(self.data))
        position = self.rnd.randrange(len(self.descr) + 1)
        kw = {"inner_dtype": self.inner[field[0]]} if vla else {}
        hdu.insert_column(field[0], value, position=position, **kw)
        descr = list(self.descr)
        descr.insert(position, field)
        self.rebuild(descr, value)
        return f"{field} at {position}"

    def op_delete_column(self, hdu):
        if len(self.descr) == 1:
            return "nothing"
        field = self.rnd.choice(self.descr)
        hdu.delete_column(field[0])
        self.rebuild([f for f in self.descr if f is not field])
        return f"{field}"

    def refused(self, hdu):
        bad = np.zeros(3, dtype=[("nosuchcolumn", "i4")])
        return lambda: hdu.append(bad)


class VlaTable(Table):
    vla_types = ["u1", "i4", "f8"]

    def op_repack(self, hdu):
        hdu.repack()
        return ""


class CompressedTable(Table):
    types = ["i2", "i4", "i8", "f4", "f8", "S5", ("f4", (3,))]
    op_insert_column = None
    op_delete_column = None

    def __init__(self, rnd, name):
        super().__init__(rnd, name)
        self.kw = {"compress": True, "ztilelen": rnd.choice([1, 8, 25, 99])}

    def op_repack(self, hdu):
        hdu.repack()
        return ""


class CompressedVlaTable(CompressedTable):
    vla_types = ["i4", "f8"]


class AsciiTable(Table):
    types = ["i8", "f4", "f8", "S5"]
    blank = False

    def create(self, fits):
        fits.create_ascii_table_hdu(
            self.data.dtype, nrows=len(self.data), extname=self.name
        )
        if self.rnd.random() < 0.2:
            # Never written: blank fields, which rustfits reads as 0
            # but astropy as NaN.
            self.data = np.zeros_like(self.data)
            self.blank = True
        else:
            fits[self.name].write(self.data)


KINDS = [
    Image,
    CompressedImage,
    Table,
    VlaTable,
    CompressedTable,
    CompressedVlaTable,
    AsciiTable,
]


def _read_bytes(fname):
    with open(fname, "rb") as fobj:
        return fobj.read()


def _check_file(fname, handles, models, before, changed):
    """
    Compare the file with `models`.  `before` is the file's content
    before the last step, `changed` the index of the model it changed.
    """
    for hdu, model in zip(handles, models):
        model.check(hdu)
    raw = _read_bytes(fname)
    extents = hdu_extents(raw)
    # An uncompressed image created first is the primary HDU; anything
    # else gets an empty primary in front of it.
    first = len(extents) - len(models)
    assert first == (0 if type(models[0]) is Image else 1)
    if before is not None:
        for i, (old, new) in enumerate(zip(hdu_extents(before), extents)):
            if i - first != changed:
                same = raw[slice(*new)] == before[slice(*old)]
                assert same, f"bytes of HDU {i} changed"
    with rustfits.FITS(fname) as fits:
        assert len(fits.hdus) == len(extents)
        for hdu, model in zip(fits.hdus[first:], models):
            assert hdu.extname == model.name
            model.check(hdu)
    return raw


def _check_other_tools(fname, models):
    """Read the final file with astropy and fitsio, if installed."""
    readable = [
        m
        for m in models
        if not isinstance(m, CompressedTable) and not getattr(m, "blank", 0)
    ]

    def check(hdu_data, model):
        rtol = 0
        if isinstance(model, AsciiTable):
            # Both return f8 for f4 columns, and cfitsio's parsing of
            # floats is inexact.
            has_f4 = "f4" in [field[1] for field in model.descr]
            rtol = 1e-7 if has_f4 else 1e-14
        assert_same(hdu_data, model.data, rtol=rtol)

    try:
        from astropy.io import fits as astropy_fits
    except ImportError:
        pass
    else:
        with astropy_fits.open(fname, memmap=False) as hdus:
            for model in readable:
                check(hdus[model.name].data, model)
    try:
        import fitsio
    except ImportError:
        pass
    else:
        with fitsio.FITS(fname, vstorage="object") as hdus:
            for model in readable:
                check(hdus[model.name].read(), model)
    if shutil.which("fitsverify"):
        res = subprocess.run(
            ["fitsverify", "-e", "-q", fname],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="latin1",
        )
        assert res.returncode == 0, res.stdout


def run_sequence(seed, n_steps=N_STEPS):
    rnd = random.Random(seed)
    log = []
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, "t.fits")
        fits = rustfits.FITS(fname, "w+")
        try:
            models = []

            def add_hdu():
                kind = rnd.choice(KINDS)
                model = kind(rnd, f"h{len(models)}")
                log.append(f"create {model.name}: {kind.__name__}")
                model.create(fits)
                models.append(model)

            for _ in range(rnd.randrange(2, 5)):
                add_hdu()
            handles = list(fits.hdus[-len(models) :])
            raw = _check_file(fname, handles, models, None, None)

            for _ in range(n_steps):
                what = rnd.random()
                changed = None
                if what < 0.05:
                    add_hdu()
                    changed = len(models) - 1
                    handles.append(fits.hdus[-1])
                elif what < 0.15:
                    log.append("reopen")
                    fits.close()
                    fits = rustfits.FITS(fname, "r+")
                    handles = list(fits.hdus[-len(models) :])
                else:
                    i = rnd.randrange(len(models))
                    model = models[i]
                    if what < 0.2:
                        log.append(f"{model.name} refused")
                        with pytest.raises((ValueError, TypeError)):
                            model.refused(handles[i])()
                        assert _read_bytes(fname) == raw
                    else:
                        op = rnd.choice(model.ops())
                        log.append(f"{model.name} {op}")
                        log[-1] += " " + getattr(model, op)(handles[i])
                        changed = i
                raw = _check_file(fname, handles, models, raw, changed)
            fits.close()
            log.append("other tools")
            _check_other_tools(fname, models)
        except Exception as err:
            steps = "\n  ".join(log)
            raise AssertionError(
                f"seed {seed} failed at the last of these steps:\n"
                f"  {steps}\n{type(err).__name__}: {err}"
            ) from err
        finally:
            fits.close()


@pytest.mark.parametrize("seed", range(N_SEEDS))
def test_random_operations(seed):
    run_sequence(seed)


if __name__ == "__main__":
    first, count = (int(arg) for arg in sys.argv[1:3])
    failed = []
    for seed in range(first, first + count):
        try:
            run_sequence(seed)
        except AssertionError as err:
            failed.append(seed)
            print(err, "\n", flush=True)
    print(f"{count} seeds, {len(failed)} failed: {failed}")

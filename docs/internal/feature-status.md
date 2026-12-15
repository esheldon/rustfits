# Feature status, convenience functions, and the table-write roadmap

*Extracted from `CLAUDE.md` to keep the always-loaded file lean.
Read this when working on image/table read/write surface, `__setitem__`, VLA, X columns, insert/delete column, or the top-level convenience wrappers.  `CLAUDE.md` carries the short summary + a pointer here.
Section cross-references ("above" / "below" / "see the X section")
may point at a sibling file in `docs/internal/` — the doc map in
`CLAUDE.md` says where each section lives.*

## Feature status: supported and missing

Snapshot of what's implemented across (image | table) × (read | write).
Items in **missing** are roughly ordered by likely value; cross them
off as they land, revisit ordering when new use cases show up.

### Inspection accessors (shared, no I/O)

Every HDU has `extname` (Optional[str]), `extver` (int; default 1 per
FITS standard), and `has_data` (True iff NAXIS > 0 AND every NAXISn > 0
— suitable for picking the first HDU worth reading).  `ImageHDU` adds
`shape` (tuple, numpy axis order), `dtype` (numpy.dtype), `ndim`,
`size` (total pixels; 0 for NAXIS=0), `bitpix` (raw FITS value),
`unit` (BUNIT, informational), and `__len__` (== shape[0]).
`TableHDU` adds `nrows`, `ncols`, `colnames` (tuple, case preserved),
`units` (dict, informational), and `__len__` (== nrows).
`AsciiTableHDU` matches `TableHDU`'s accessor surface (`nrows`,
`ncols`, `colnames`, `units`, `dtype`, `__len__`) so generic code
can iterate any HDU type uniformly via duck typing.  Plus one
ASCII-only accessor: `formats` returns a `{col_name: tform_string}`
dict in the same shape `create_ascii_table_hdu`'s `formats=` kwarg
accepts (`'I20'`, `'E15.7'`, `'F12.4'`, `'D25.17'`, `'A10'`, ...),
covering EVERY column.  Round-trips: feed `src_hdu.formats` straight
back into `create_ascii_table_hdu(..., formats=...)` to recreate
the same layout.

### Image read

**Supported.**  Whole-array read via `ImageHDU.read()`.  Slicing via
`__getitem__` over arbitrary mixes of slice / int / list, including
fancy row-list selection.  When every axis is indexed with an int the
result is a numpy scalar of the *scaled* BITPIX dtype, matching the
numpy rule for `arr[i, j, ...]`; mixed slice + int returns an ndarray.
Internal strip-layout walk keeps peak RSS at ~1 MiB above the output
array.  BSCALE/BZERO applied on by default (`ImageHDU.read(scale=
False)` opt-out): unsigned-int trick on BITPIX 16/32/64 with
BZERO=2^(n-1) returns the matching `u2`/`u4`/`u8` dtype; BITPIX=8 with
BZERO=-128 returns `i1`; anything else promotes to `f8` via
`physical = stored * BSCALE + BZERO`.  `__getitem__` always scales
(no opt-out, matches table convention).  BLANK masking via
`ImageHDU.read(mask_blank=True)` (opt-in, integer BITPIX only): returns
a `numpy.ma.MaskedArray` with True at pixels whose stored value matches
the header's `BLANK`; comparison happens in stored (pre-scaling) space
per the FITS spec, so it composes correctly with the unsigned-int
trick and general scaling.  When `BLANK` is absent the return is a
MaskedArray with `nomask` for consistent return type.  Float BITPIX +
`mask_blank=True` is rejected up-front because the spec forbids BLANK
on floating-point arrays.

**Tile-compressed image read** is supported end-to-end for all five
algorithms (RICE_1, GZIP_1, GZIP_2, HCOMPRESS_1 with SMOOTH, PLIO_1)
including quantized + unquantized floats, slicing via `__getitem__`,
a bytes-bound LRU tile cache, and GZIP and uncompressed fallback
columns.  Details in the "Tile-compressed images (ZIMAGE)" section
below.

**Missing.**
- (None tracked on the image-read side.)

### Image write

**Supported.**  `FITS.create_image_hdu(dtype, shape, *, extname,
extver)` writes header + zero-filled data.  Accepted dtypes:
`u1/i2/i4/i8/f4/f8` (BITPIX-direct) plus `u2/u4/u8/i1` (unsigned-int
trick — see below).  `ImageHDU.write(data, start=...)` does an
explicit-start bulk write.  `__setitem__` is symmetric with
`__getitem__`: anything readable is writable.  RHS can be a scalar
(Python int/float, numpy scalar, or 0-d ndarray — broadcast across
the selection) or a shape-matching ndarray.  Stepped slices fall
into per-pixel writes via the same strip-layout walk as the read
path.  `ImageHDU.extend(new_shape)` grows the data section in place,
shifting the file tail and bumping later-HDU offsets when the image
is not the last HDU on disk.  Mid-write I/O failures taint the file
(close + reopen to recover).

Unsigned-int trick on write (symmetric with the read side):
`create_image_hdu(dtype='u2'/'u4'/'u8'/'i1', ...)` emits
`BITPIX=signed-int + BSCALE=1 + BZERO=2^(n-1)` (or `BZERO=-128` for
`i1`).  `write` / `__setitem__` / `extend` accept either the
BITPIX-native (signed) dtype OR the scaled (unsigned/i1) dtype as
input; scaled-dtype input is reverse-transformed on the fly via XOR
+ view-cast (the inverse of `apply_image_scaling`).  Dispatch lives
in the shared `normalize_input_dtype` helper which is the single
source of truth for the write-side dtype rules — used by
`write_image_data`, `write_image_slice`, and `ImageHDU.extend`.
**No-copy fast path**: when input dtype already matches BITPIX,
`normalize_input_dtype` returns the input via a Python refcount
bump only; `RawBuffer::acquire` pins the numpy buffer; native-endian
writes flow straight from the user's array to disk.  Reverse-
transform allocates one new array (unavoidable).

General reverse-scaling on write (symmetric with the read side's
General branch): when an HDU has non-trivial `BSCALE`/`BZERO` that
isn't the unsigned-int trick (e.g. `BSCALE=0.5, BZERO=10`),
`write` / `__setitem__` / `extend` accept f8 (physical) input
alongside BITPIX-native input.  f8 input goes through
`reverse_general_scaling`: `stored = (physical - BZERO) / BSCALE`.
For integer BITPIX, non-finite values (NaN/Inf) raise, rounding is
half-to-even via `np.rint`, and post-rounding values outside the
BITPIX range raise (no silent saturation, no wrap).  For float
BITPIX (-32), no rounding/bounds checks — the cast is exact within
target precision.  BITPIX=64 with non-trivial scaling carries the
usual f64-precision caveat (i64 values beyond 2^53 lose precision
through the f8 intermediate); the upper bound check uses 2^63 -
1024 (largest f64 below 2^63).

**BLANK / MaskedArray support** (uncompressed; symmetric with
compressed — see
[docs/internal/zimage.md](zimage.md)).
`create_image_hdu(..., blank=<sentinel>)` emits the `BLANK`
card (in stored space after the unsigned-int trick transform);
rejected for float dtypes.  `hdu.read(mask_blank=True)` returns
a `numpy.ma.MaskedArray` masking pixels matching `BLANK`
(comparison in stored space, per spec).  `write` / `__setitem__`
/ `extend` accept `numpy.ma.MaskedArray` input; masked positions
auto-fill with the sentinel from the header (NaN for float HDUs).
The shared `unwrap_masked_input` helper is documented in the
extracted ZIMAGE doc.

**Tile-compressed image writes (`ZIMAGE`)** — feature-complete.
See [docs/internal/zimage.md](zimage.md) for the
full surface: all 5 algorithms, all integer + unsigned-trick +
unquantized-float + quantized-float dtypes, `extend(data)`,
`__setitem__`, `blank=` / `mask_blank=True` / MaskedArray input,
`Gzip1(level=)` / `Gzip2(level=)`.

**Scalar broadcast with scaling.**  `__setitem__` scalar RHS
(`img[k] = 42`) on a scaled HDU accepts the value in user-facing
space — same rule as the ndarray RHS path.  For unsigned-trick
HDUs (e.g. u2 stored as i2 + BZERO=32768) the user passes the
unsigned value (50000 works on a u2 HDU); for generally-scaled
HDUs the user passes the f8 physical value, and the same
`reverse_general_scaling` used by the ndarray path applies (with
its rint + bounds check on integer BITPIX, finite-check
rejection for NaN/Inf on integer BITPIX).  No-scaling HDUs take
the original BITPIX-direct fast path (extract scalar at native
dtype, no asarray round-trip).  Implementation: `scalar_to_be_bytes`
in `hdu_image.rs` dispatches on `image_scaling_kind`; the scaled
branch promotes the scalar to a 0-d ndarray of the scaled dtype
and routes through `normalize_input_dtype`.

**Empty-shape create + extend-later.**  Shipped.  Parallel to
`create_table_hdu(nrows=0)` + `append()`, `create_image_hdu`
accepts a zero in the slowest-varying axis
(e.g. `create_image_hdu("f4", (0, 1024))`) and a subsequent
`ImageHDU.extend(data)` fills it incrementally.  Inner axes
stay strictly positive (the FITS standard forbids zero pixels
on inner axes — `create_image_hdu`'s dim loop in `fits.rs`
allows `dims[0] >= 0` but keeps `d <= 0` rejection on every
other axis; same split in `create_compressed_image_hdu_impl`).
The zero-data-section case needed no special handling:
`data_section_padded(0) == 0`, `append_header_and_data_to_file`
skips its `set_len` when `data_padded == 0`, and the extend
path's "0-rows → N-rows" grow exercises the same
`shift_file_tail_and_update_offsets` / `set_len` code the
partial-last-tile case already does.  Works for both
uncompressed and compressed HDUs across all algorithms except
HCOMPRESS_1 (whose own dim >= 4 check rejects axis 0 == 0 —
workaround: use Gzip1/Gzip2/Rice1).  Useful for streaming
writers and the fitsio-style copy loop documented under
`FITS.write`: a destination with an empty image HDU + an
`extend(src.read())` per source HDU.  Tests in
`tests/test_image_write.py` (`test_empty_*`, 13 cases:
1-D/2-D/3-D uncompressed, Gzip1/Rice1 compressed, copy-loop
pattern, non-last HDU shift, inner-axis rejection, HCOMPRESS
rejection, negative-axis-0 rejection).

**Missing.**
- (None tracked on the image-write side.)

### Table read

**Supported.**  Fixed L/B/I/J/K/A/E/D/C/M/X (with TDIM reshape on
numeric and X).  Variable-length P/Q descriptors with inner
L/B/I/J/K/A/E/D/C/M (Object dtype, one ndarray per row; A as str or
`as_bytes` bytes).  THEAP respected.  TSCAL/TZERO scaling on by default
(unsigned-int trick → matching unsigned dtype, general → f8;
`scale=False` opt-out).  TNULLn integer-sentinel masking on fixed
B/I/J/K columns via `mask_null=True` (opt-in): returns
`numpy.ma.MaskedArray` with per-field bool mask; compare is in
stored-int space (pre-scaling) so it composes correctly with all
TSCAL/TZERO paths.  TUNITn surfaced via `TableHDU.units` (informational).
`rows=` / `columns=` subsets + `__getitem__` column-subset objects.
Bare-int indexing `hdu[i]` returns a 0-d numpy record (np.void),
matching `structured_arr[i]` semantics — distinct from `hdu[[i]]`
and `hdu[i:i+1]` which still return shape-(1,) structured arrays.

Quirk worth knowing for the MaskedArray return: numpy.ma materializes
an all-False structured bool mask on construction with structured
input regardless of `nomask` being passed.  So `MaskedArray.mask is
np.ma.nomask` holds for single-column reads (plain ndarray) but NOT
for full-table reads (structured) — even when no row was actually
masked.  Tests assert "no element is masked" rather than identity
against `nomask`.

**Row / chunk iteration.**  `for row in hdu:` (i.e.
`TableHDU.__iter__`) yields one `np.void` record per row — the same
0-d scalar `hdu[i]` returns.  `hdu.iter(*, chunksize=None,
columns=None, scale=True)` is the explicit form: `chunksize=None`
(default) yields rows, `chunksize=N` (>0; 0/negative rejected) yields
structured ndarrays of ≤N rows (last chunk short).  `columns=` and
`scale=` are forwarded to `read`, so `hdu.iter(columns=["x"])` is the
supported way to iterate a column subset (a single-column iter still
yields 1-field records — use `row["x"]`; there is no iterable
column-subset object by design).

Implementation in `src/hdu_table/iter.rs`: a `TableIter` pyclass
(no Rust generator — Python drives `__next__`, `Ok(None)` ⇒
StopIteration) holding the current buffer + cursor.  Row mode reads
`buffersize` rows into a buffer and yields `buf[k]` out of it,
refilling when spent; chunk mode reads exactly `chunksize` rows per
`__next__`.  **The refill calls the HDU's own polymorphic
`read(rows=slice, columns=, scale=)`** via `call_method`, so
`CompressedTableHDU` (which overrides `read` + `__len__` + `dtype`)
iterates correctly with zero compressed-specific code — `__iter__` /
`iter` are defined once on `TableHDU` and inherited.  `nrows` +
`itemsize` are snapshotted POLYMORPHICALLY (`slf.len()` /
`slf.getattr("dtype")`) at construction so the compressed subclass
reports its uncompressed-view schema, not the on-disk `1QB` layout.
Row-mode buffer is auto-sized to an ~8 MiB byte budget
(`rows = 8 MiB / itemsize`); not user-configurable yet (documented in
the `iter` docstring — for a huge-row table, drive a manual
`hdu[lo:hi]` loop).  Contract: `nrows` is frozen at iterator creation
(appends mid-iteration aren't seen); closing the file mid-iteration
makes the next batch read raise the usual closed-file error.  Tests
in `tests/test_table_iter.py` (33 cases, parametrized over plain +
compressed): row/chunk content + sizes, `iter()`==`__iter__`,
independent cursors, `chunksize=1` → shape-(1,) arrays, chunk >
table, `columns=`/`scale=` forwarding, single-column 1-field quirk,
empty table, `chunksize=0`/negative rejection, nrows snapshot,
multi-refill via wide rows, VLA columns.

**Missing (ordered by likely value).**
1. **Variable-length P/Q with TDIMn** — currently rejected.  TDIMn on
   a P/Q column would mean "reshape each heap cell to these dims",
   useful for VLA-of-images.  Each cell still uses the inner element
   type; the reshape is just on the ndarray after the heap read.
   FITS only allows ONE variable axis per cell (TDIM has exactly
   one zero) — see `docs/vla-shapes.md` for the limitation note
   and standard workarounds for fully-variable `(n, m)` shapes.
2. **VLA TNULL masking** — fixed-col TNULL is implemented; VLA
   columns with TNULL in the header are rejected when `mask_null=
   True`.  Adding support means a per-row bool ndarray for each
   masked VLA cell (parallel Object dtype mask field, or
   MaskedArrays for each cell — decide representation before coding).
3. **`max_size`-style read for variable columns** — fitsio offers a
   mode where each variable cell becomes a fixed-size N-D array
   padded to the largest cell.  Explicitly deferred (user request);
   noted here so we don't forget.
4. **`TDISPn`** — display format hint.  Informational, similar
   shape to TUNIT but rarely used.

**Explicit non-goal.**  Variable-length P/Q columns with
`repeat > 1` (e.g. `2PE` — multiple descriptors per row).  The
FITS Standard 4.0 §7.3.2 limits the repeat count for P/Q
columns to 0 or 1 verbatim: *"For fields of type P or Q, the
only permitted repeat counts are 0 and 1."*  cfitsio is
permissive enough to parse `rPt` for r > 1, but rustfits
deliberately rejects it on read rather than extending the
standard.  Workaround: store N sibling VLA columns instead of
one repeat-N VLA column.

### Table write

**Supported.**  `FITS.create_table_hdu(dtype, nrows=0, *, extname,
extver, units, var_dtypes, heap_format)` maps a numpy structured
dtype to TFORMn / TDIMn / TUNITn cards.  `var_dtypes={col:
inner_dtype}` sidecar declares VLA columns (numpy `'O'` field +
sidecar entry); `heap_format='P'` (default; 8-byte descriptors,
32-bit nelements/offset, 4 GB heap ceiling) or `'Q'` (16-byte,
no practical ceiling).  The parameter was originally called
`descriptor` — renamed to `heap_format` (Phase 7 prep, 2026-05) so
the kwarg conveys its purpose (the heap's addressing format)
rather than the FITS-spec term for `{nelements, offset}` pairs.  `TableHDU.write(data)` bulk-writes the table (fixed +
VLA columns supported); accepts structured ndarray, dict `{name:
ndarray}`, or list/tuple of arrays with `names=[...]`.
`TableHDU.__setitem__` covers single-row `hdu[i] = record`, slice
`hdu[a:b[:s]] = arr` (step=1 fast path, step>1 strided), and whole-
column `hdu["col"] = arr` (per-row direct cell writes; no read-
modify-write since the other columns' bytes are preserved by not
being touched).  `TableHDU.append(rows)` (alias `extend`) grows
NAXIS2 and the data section to append new rows, shifting the file
tail and bumping later-HDU offsets when the table is not the last
HDU on disk.  For VLA tables, append relocates the existing heap
forward to sit after the new main rows.  Validate-then-mutate so
dtype errors leave the file untouched.  Mid-write I/O failures
taint the file the same way as image writes.

**VLA `__setitem__`.**  Shipped.  Full row-selection surface
supported on tables with at least one variable-length column:
- `hdu[i] = record` — single row write.
- `hdu[a:b] = arr` — step=1 slice write (contiguous strip writer).
- `hdu[a:b:s] = arr` — stepped slice (positive step; negative or
  zero step rejected for parity with fixed).
- `hdu[[i, j, k]] = arr` — fancy-row write.  Duplicates in the
  list follow numpy fancy-assignment semantics (last write wins).
- `hdu["vla_col"] = arr` — whole-column write (Object dtype, one
  inner ndarray per row).

Heap model: new cells are appended at the end of the existing heap
(heap_start_offset = current PCOUNT) and the old cells become
orphans.  PCOUNT grows monotonically with every mutation.  Matches
the compressed-image `__setitem__` pattern; call `hdu.repack()` to
rebuild the heap with only live cells (see "Heap repack" below).

Implementation lives in `src/hdu_table/setitem.rs` (with the VLA
primitives it calls — `validate_vla_cell`, `plan_vla_heap_layout`,
`write_vla_data_range`, `write_vla_data_strided` — in `write_vla.rs`).
Four helpers:
- `setitem_single_row_vla_aware`, `setitem_row_slice_vla_aware`,
  and `setitem_fancy_rows_vla_aware` share a
  `setitem_rows_vla_aware_inner` core that takes a `VlaRowSpec`
  enum (`Contiguous { first_row, count }` or `Strided { disk_rows }`)
  and routes to either `write_vla_data_range` (strip-walk) or
  `write_vla_data_strided` (per-row seek+write) accordingly.
- `setitem_single_column_vla` writes ONLY the column's descriptor
  bytes at each row (other columns' bytes untouched) plus the new
  heap.

The two writers in `write_vla.rs` share the heap-buffer build
(`build_vla_heap_buf`) and the heap-write + flush tail
(`write_heap_and_flush`); they differ only in their main-row write
loop (1 MiB strip walk vs per-row seek+write).

Validate-then-mutate (input fully validated before any file/header
bytes are touched).  Same taint discipline as every other write —
mid-write failures taint the file (close + reopen to recover).
Fixed-column writes on a VLA-bearing table still take the existing
fixed-only path (PCOUNT and heap untouched).

**String VLAs (`PA`) on write.**  Shipped.  Declare with
`var_dtypes={col: 'S'}` (or `'U'` / `'A'` / `'S1'` / `'U1'` — bare
lowercase `'s'`/`'u'` rejected to avoid collision with `'u1'` =
uint8).  Per-cell input is a Python `str` (ASCII; non-ASCII raises
with the same shape as the read-side check) or `bytes`/`numpy.bytes_`
(verbatim, including embedded NULs / non-ASCII).  Empty cells
accepted (descriptor is `(0, current_heap_offset)`).  Works through
the full table-write surface: `write`, `append`, `__setitem__`
(single-row / slice / whole-column), `repack`.  All paths share the
existing `validate_vla_cell` / `serialize_vla_cell` machinery via a
small `extract_string_vla_cell_bytes` helper that handles the str/
bytes type-check and ASCII validation in one place.  Cross-tool:
astropy reads our PA columns as per-cell chararrays of single chars;
we read astropy's PA columns as Python str (the natural mapping).
Tests in `tests/test_table_vla_string_write.py` (24 cases).

**Multi-column / fancy-row `__setitem__`.**  Shipped.  Two
additional forms complete the table `__setitem__` surface:

- `hdu[[c1, c2]] = arr` — multi-column subset write.  Value is a
  structured ndarray with the named fields (extras tolerated for
  forward compatibility), length = NAXIS2.  Each column routes
  through the existing single-column writer; if any subset column
  is VLA, that column goes through `setitem_single_column_vla`
  (other subset columns can be fixed).  Case-insensitive name
  lookup; duplicate name in the list raises.
- `hdu[[1, 3, 5]] = arr` — fancy-row write.  Value is a structured
  ndarray of length = len(row list).  Reuses `write_table_strided`
  (the existing stepped-slice writer).  VLA tables are rejected
  with a clear error pointing at the per-row / whole-column
  workarounds (strided VLA writes would need per-row heap layouts).

Single-cell writes go through the symmetric subset form
`hdu["col"][row] = v` — see "Subset `__setitem__`" below.  The
tuple form `hdu[row, "col"] = v` is NOT supported: the read side's
`classify_table_key` has no `Cell` variant (a `(int, str)` tuple
falls through to the iterator branch and raises "sequence must be
all int or all str"), and `__setitem__` matches that exact
behavior.  Anything readable via `hdu[key]` is writable via
`hdu[key] = value`, nothing more.

`SetItemKey` has five variants (mirrors the read-side `TableKey`);
`classify_setitem_key` mirrors `classify_table_key`'s iterable
inspection.  Tests in `tests/test_table_setitem_multi.py`.

**Subset `__setitem__`.**  Shipped.  Both subset objects returned by
`hdu["name"]` and `hdu[["a","b"]]` are now writable, so anything the
subset can READ via `[rows]` can also be WRITTEN via `[rows] = v`:

- `hdu["name"][i] = v` / `[i:j] = arr` / `[[i,j,k]] = arr` —
  one-column rows-restricted writes (cell / slice / fancy).
- `hdu[["a","b"]][i] = record` / `[i:j] = arr` / `[[i,j,k]] = arr` —
  column-subset rows-restricted writes (record / slice / fancy).

Both forms route through a shared `resolve_rows_key` (int / slice /
iterable) and loop per-cell through `setitem_cell` — simple and
correct.  Cards are re-snapshotted between cells so VLA cell writes
(which mutate PCOUNT in the header) see fresh state from the
previous iteration.  Performance: O(rows × cols) seek+write
syscalls; fine for typical "patch a few cells" workloads.  If a
hot-path workload ever needs bulk per-column slice writes, the
existing `write_table_one_column` / `write_table_strided` can be
specialized for the rows-restricted case.

Tests in `tests/test_table_setitem_subset.py` (20 cases) — single-column
+ multi-column subset across cell / slice / fancy / full-slice /
negative-index / VLA-numeric / VLA-string / round-trip read+write.

**Subset `read()` / `write()` methods.**  Shipped.  Both subset
objects (`SingleColumnSubset` / `ColumnSubset` on uncompressed,
`CompressedSingleColumnSubset` / `CompressedColumnSubset` on
compressed) gained named `read()` and `write()` methods so the
surface is symmetric with `TableHDU.read()` / `TableHDU.write()`
and self-documenting (rather than requiring users to discover
`subset[:]` / `subset[:] = data` from the slicing surface).

Read: `subset.read(*, rows=None, scale=True, mask_null=False)`.
SingleColumn returns a plain ndarray (matches `__getitem__`'s
contract); ColumnSubset returns a structured ndarray with the
named fields.  Forwards `rows=` / `scale=` / `mask_null=` to the
underlying `read_one_column` / `read_table` call (uncompressed)
or `read_compressed_table` (compressed; `mask_null=True` raises
`NotImplementedError` matching `CompressedTableHDU.read`).

Write: `subset.write(data, *, rows=None)`.  With `rows=None`
(default) dispatches to the parent HDU's `set_item(key, data)` —
the efficient strip-based whole-column writer on uncompressed,
the per-tile writer on compressed.  With `rows=<spec>` dispatches
to the subset's own `__setitem__(rows, data)`, equivalent to
`subset[rows] = data`.  Same value-shape contract as the matching
`__setitem__` form.

Tests in `tests/test_table_subset_read_write.py` (29 cases) — read
returns expected shape, matches `subset[:]`, kwargs forward
correctly; write round-trips both wholesale (`rows=None`) and
row-restricted (`rows=` slice / int / fancy) across all four
subset classes, plus unsigned-int trick and the
`mask_null=True` rejection on compressed.

**Add / remove columns (`insert_column` + `delete_column`).**
Shipped.  Schema-edit methods on `TableHDU`:

- `hdu.insert_column(name, data, *, position=None, after=None,
  before=None, unit=None)` — at most one of position / after /
  before may be set; default (all None) appends at the end.
  `after` and `before` accept either a column name (str,
  case-insensitive) or a 0-based integer index (negative wraps).
  `data` is a regular numpy ndarray of shape `(NAXIS2,) + per-cell
  shape`; dtype maps to FITS letter via the same `dtype_to_write_columns`
  rules as `create_table_hdu` (i2/i4/i8/u1/u2/u4/u8/f4/f8/c8/c16/b1
  + S/U strings; unsigned-int trick emits TZERO; subarray shape
  emits TDIM).  VLA columns are also supported via the
  `inner_dtype=` kwarg (Object-dtype input + `inner_dtype='f4'` /
  `'i4'` / `'?'` / etc., paralleling `create_table_hdu`'s
  `var_dtypes={name: ...}`).  Optional `heap_format='P'` (default)
  or `'Q'`.  X-packed bits (fixed or VLA) opt in via
  `bit_packed=True` — single-column equivalent of
  `create_table_hdu`'s `bit_columns=` toggle.
- `hdu.delete_column(name_or_index)` — name (str, case-insensitive)
  or 0-based integer index (negative wraps).  Works on BOTH fixed
  and VLA columns: deleting a VLA column drops the descriptor bytes
  but leaves the heap as-is (those cells become orphans that
  `hdu.repack()` reclaims).  Other VLA columns are preserved (heap
  relocates after the new shorter main rows; descriptor offsets are
  relative to heap start and remain valid).

**Implementation.**  `src/hdu_table/edit.rs`.  Strip-based I/O —
peak memory bounded at ~1 MiB regardless of table size, NOT the
whole-table-into-RAM approach repack() uses.  Insert grows the
row width, so the row shuffler walks back-to-front (writing later
strips first so reads don't clobber unwritten rows); delete
shrinks, so the shuffler walks front-to-back.  The heap (if any)
is relocated forward (insert) or backward (delete) via chunked
in-file copies of the same ~1 MiB size.  Standard ordering:
header rewrite first (may grow header blocks via the shared
`rewrite_header_to_disk` primitive), then data-extent grow/shrink
(may shift later HDUs), then heap relocate, then row shuffle.

**Header card mutation.**  Renumbers every per-column keyword
(TTYPEn / TFORMn / TDIMn / TUNITn / TZEROn / TSCALn / TNULLn /
TDISPn / TBCOLn) for columns at indices shifted by the
insert/delete; inserts the new column's TTYPE / TFORM / +
TDIM/TUNIT/TZERO cards just before END; updates TFIELDS + NAXIS1.
Same disk-write-before-commit + taint discipline as every other
mutation path.

**Scope limitation.**  Rejects non-default THEAP (THEAP !=
NAXIS1*NAXIS2) up front — same constraint as `repack()`.  Files
rustfits creates never set THEAP; this only blocks the operation
on files written by other tools with a custom heap offset.
Workaround: rewrite through a fresh `create_table_hdu` + `write`.

**VLA insert.**  `insert_column` accepts Object-dtype input when
the caller passes `inner_dtype='f4'` / `'i4'` / `'?'` (etc., same
inner-letter dispatch as `create_table_hdu`'s `var_dtypes=`),
optionally with `heap_format='P'` (default) or `'Q'`, and
`bit_packed=True` to emit a `PX`/`QX` bit column instead of
`PL`/`QL`.  Mechanics: re-uses the planner / serializer from
`write_vla.rs` (`plan_vla_heap_layout` with
`heap_start_offset=current_pcount`, `serialize_vla_cell`,
`write_descriptor`).  Order of operations matches the fixed
insert: header rewrite (adds PCOUNT bump + optional
`(maxbits)` hint for X) → grow data extent → relocate existing
heap forward by `nrows * descriptor_size` → strip-walk main rows
back-to-front writing descriptor bytes at the new column slot →
write new cell bytes to the appended-heap region.  Reject
conditions: missing `inner_dtype=` on Object input;
`inner_dtype=` / `heap_format=` passed on non-Object input;
unknown inner-dtype string; per-cell dtype mismatch.

Tests in `tests/test_table_edit_columns.py` (54 cases): default
append + position / after / before with name and index forms,
case-insensitive lookup, unsigned-int trick, multi-D / TDIM,
S-string columns, units, into VLA-bearing tables (heap relocate),
delete by name / positive+negative index, delete VLA column +
repack reclaims orphans, non-last HDU shifts, insert-then-delete
restores layout, astropy cross-read, all rejection paths, a
50k-row strip-loop test to anchor the bounded-memory invariant,
and (Phase: VLA insert) 14 VLA-insert cases covering insert into
fixed-only + VLA-bearing tables, all position forms, P + Q
descriptors, `bit_packed=True` (PX), empty cells, non-last HDU
preservation, insert-then-delete round-trip, astropy cross-read,
and rejection paths (wrong row count, unknown inner dtype, cell
dtype mismatch, name collision, `inner_dtype=`/`heap_format=` on
non-Object input).

**Missing (low priority / niche):**
- **`TDISPn` on write** — informational, low priority.

(ASCII tables — creating, writing, appending — are now supported
via `FITS.create_ascii_table_hdu` + `AsciiTableHDU.write` +
`.append`.  See the "ASCII tables (XTENSION='TABLE')" roadmap
below for the surface status and Phase 4/5 pickup notes.)

### Bit-packed `X` columns

FITS `X` columns store booleans 8-per-byte (MSB-first within
each byte; trailing bits in the last byte are zero).  Default
for `numpy.bool_` stays `L` (one byte per bool) for ecosystem
parity with astropy / fitsio / cfitsio — those all default to
`L` as well, and rustfits files would look unusual in diff/repr
if we flipped the default.  Opt-in is via the `bit_columns=`
kwarg on `create_table_hdu`:

  - `bit_columns=["flags", "mask"]` — per-column opt-in (most
    explicit).  Listed name must resolve to a bool column on
    disk; non-bool / unknown names rejected with a clear
    message.  Name matching is case-insensitive against the
    table columns.
  - `bit_columns=True` — soft global toggle.  Promotes ALL b1
    columns to `X`; leaves non-bool columns at their natural
    letter.  Matches fitsio's `write_bitcols=True` semantics.
  - `bit_columns=False` / `None` / absent — default: b1 stays
    as `L`.

Works for both fixed and VLA columns:

  - **Fixed `X` / `NX`**: scalar `b1` → `1X`, subarray
    `("mask", "b1", (4, 8))` → `32X` + `TDIM='(8,4)'`.
    Non-multiple-of-8 repeats (`13X` → 2 bytes/row, top 13
    bits used, bottom 3 zero) round-trip correctly.
  - **VLA `PX`/`QX`**: combine `var_dtypes={col: "?"}` (or
    `"bool"` / `"b1"`) with `bit_columns=[col]`.  Without
    `bit_columns`, a bool VLA stays as `PL`/`QL` (one byte per
    bool on the heap).  With it, the heap holds
    `ceil(nelements/8)` MSB-packed bytes per cell.  Per the
    FITS spec, the descriptor's `nelements` is the BIT count
    (not byte count).

  The compressed-table path (`compress=...`) also handles `X`
  columns — they go through `GZIP_1` (the only algorithm
  cfitsio's table compressor accepts for X).

**Implementation.**  Read path is straightforward — `convert_x_cell`
(fixed) and `build_var_cell_value`'s X branch (VLA) MSB-unpack
into a numpy bool ndarray.  Write path adds a
`WriteTransform::BitsPackMsb { num_bits }` variant (slow-path
only — source per-cell width = `num_bits` bytes, destination
width = `ceil(num_bits/8)` bytes, so the bulk-memcpy fast path
can't apply; `prepare_structured_input` forces
`layout_matches = false` whenever any column is `X`).  The
classifier (`classify_scalar_numpy_field` / `dtype_to_write_columns`'s
VLA branch) consults `bit_columns` to override `L` → `X` per
the rules above.  `bytes_per_element('X')` returns `None`
(X is bit-counted, not byte-counted); every byte-size
computation in the write/append/setitem/repack paths
explicitly branches on `tform_letter == 'X'` to use
`ceil(nelements/8)`.

**Astropy `(maxlen)` hint on PX/QX.**  The FITS spec treats
the `(maxlen)` field on `1PX(N)` as informational (the real
per-cell length is the descriptor's `nelements`), but
astropy's `from_tform()` rejects `1PX` without it (regex
parses fine, but `FITS2NUMPY` doesn't include `X` — see the
documented limitation note below).  rustfits emits
`1{P,Q}X(maxbits)` after each VLA-X write via
`set_x_vla_tform_maxlen_in_cards`; the update is monotonic
(an `append` or `__setitem__` that lengthens a cell bumps the
hint, but a shorter write never decreases it).  Other VLA
letters (`PE`, `PJ`, etc.) still ship without the hint
because no library needs it for those.

**Astropy limitation (documented, not a bug here).**
`astropy.io.fits.column.FITS2NUMPY` doesn't include `'X'`, so
even with `(maxlen)` present, `_FormatP.from_tform('1PX(N)')`
raises `VerifyError: Invalid column format`.  rustfits' tests
pin this limitation (`test_astropy_pxqx_documented_limitation`)
so an astropy upgrade that adds X support surfaces here.
fitsio reads PX/QX correctly (with a one-time warning about
the maxlen) and cfitsio supports it natively, so cross-tool
interop is solid in practice — just not with astropy.

Tests: `tests/test_table_bit_columns.py` (18 cases, fixed X)
and `tests/test_table_vla_x_bit.py` (16 cases, VLA PX/QX).

### Cross-cutting (read + write)

- **Random groups (`GROUPS=T`, `PTYPEn`)** — legacy format,
  vanishingly rare in new files.
- **Remote file reads (`http`/`https`/`ftp`/`ftps`)** — open a FITS
  file from a URL.  **Shipped** (download-then-open, read-only; see the
  "Remote file reads" roadmap below).  Ranged partial reads also
  **shipped** (`remote="ranged"` / `rustfits.Remote(...)`: block-cached
  HTTP Range requests, no whole-file download);
  `root`/`gsiftp` deferred.
- **In-memory files (`mem://` / `memkeep://`) + gzip read/write** —
  create / read / extract a FITS file with no disk access, via
  `FITS("mem://", "w+")` + `to_bytes()` / `FITS.from_bytes(b)`; and
  read OR write a gzipped file via a `.gz` path (`r+`/`w+` recompress
  the in-memory buffer back to the `.gz` on close).  **Shipped** (the
  `Storage` seam + `Disk`/`Mem` backends + gunzip-on-open +
  recompress-on-close).  The rest of the cfitsio driver set (`.Z`/
  `.zip` codecs, stdin/stdout, shared memory, remote range reads) is
  still sketched — see the "In-memory files + the storage-driver
  abstraction" roadmap below, which plugs each remaining backend into
  the shipped `enum Storage`.

## Top-level convenience functions

Three minimal one-call wrappers in `rustfits/convenience.py`,
re-exported at the package top level so users write
`rustfits.read(...)` / `rustfits.read_header(...)` /
`rustfits.write(...)`:

- `rustfits.read(filename, ext=None, *, header=False)` — opens
  in `'r'`, picks the first HDU with data (`ext=None`) or the
  requested ext, dispatches on HDU type, returns the array
  (and optionally the `FITSHeader`).
- `rustfits.read_header(filename, ext=0)` — opens in `'r'`,
  returns the chosen HDU's `FITSHeader`.  Default `ext=0` reads
  the primary HDU (where file-level metadata typically lives).
- `rustfits.write(filename, data, *, mode='w+', extname=None,
  header=None)` — auto-detects image vs table:
    - plain (non-structured) `numpy.ndarray` → image
    - structured `numpy.ndarray` (`dtype.fields is not None`)
      or `{name: ndarray}` dict → table
    - list-of-arrays + names= → rejected (use the explicit
      `FITS.write_table` form for that)
    - anything else → `ValueError`
  Default `mode='w+'` truncates-or-creates (equivalent to
  fitsio's `'rw'` + `clobber=True`).  Pass `mode='r+'` to
  append HDUs without truncating.  Supported modes: `'r'`,
  `'r+'`, `'w+'`.

**Intentionally minimal.**  These accept only the universal
kwargs (`ext` / `mode` / `extname` / `header`).  No
type-specific knobs (`compress=`, `quantize=`, `blank=`,
`var_dtypes=`, `units=`, `bit_columns=`, `scale=`, `rows=`,
`columns=`, ...).  The boundary keeps `convenience.py`
genuinely convenient (no kwarg-sync burden against the
underlying create/write surface) and pushes callers who need
knobs into the explicit `with FITS(...) as f: f.write_image(
...)` shape, which is two lines and reads more clearly.

The `write` dispatch logic lives on the Rust side as
`FITS.write(data, *, extname=None, header=None)` — the
top-level wrapper is a 2-line `with FITS(filename, mode) as f:
f.write(data, ...)` around it.  This is the form fitsio users
reach for when copying HDUs between files without caring about
type:

```python
with rustfits.FITS(infile) as src:
    with rustfits.FITS(outfile, "w+") as dst:
        for hdu in src:
            if hdu.has_data:
                dst.write(hdu.read())
```

### Rich tier — `FITS.write_image` / `FITS.write_table`

`FITS.write_image(data, *, extname, extver, compress, quantize,
blank, header)` and `FITS.write_table(data, *, names, extname,
extver, units, var_dtypes, bit_columns, heap_format, compress,
ztilelen, header)` are pymethods on `FITS` in `src/fits.rs`
that combine `create_*_hdu` + `write` into one call.  Both
return the new HDU (`ImageHDU` / `CompressedImageHDU` /
`TableHDU` / `CompressedTableHDU`) so callers can continue
operating on it within the same `FITS` handle.

These are NOT exposed as top-level filename-taking wrappers —
that boundary was deliberately collapsed (2026-05) to keep
`convenience.py` minimal and avoid keyword-sync drift between
the wrappers and the underlying methods.  For one-call write
+ close from a filename, the explicit shape
`with rustfits.FITS(path, "w+") as f: f.write_image(...)` is
two lines and gets all knobs.

Schema derivation: `create_table_hdu` stays schema-only (first
arg = dtype).  A small free helper
`derive_table_schema_from_data` in `src/fits.rs` handles the
three data-shaped inputs the user-facing `write_table` accepts:

  - **structured ndarray** — `(data.dtype, len(data))`.
  - **dict `{name: array}`** — composes
    `np.dtype([(name, arr.dtype) for name, arr in data.items()])`,
    validates equal lengths.  Empty dict + length mismatch
    rejected; `names=` rejected (the dict keys ARE the names).
  - **list/tuple of arrays + names=`** — same as dict, names
    supplied separately.  Missing `names=` rejected; length
    mismatch between `names=` and the data sequence rejected.

`header=` accepts a `FITSHeader` or a `dict` and routes through
`new_hdu.header.update(header)`, inheriting that method's
protected-key and commentary policies (FITSHeader source silently
skips protected; dict source raises on protected).

`write_table` on an empty file auto-creates the primary HDU via
the existing `ensure_primary` path inside `create_table_hdu` —
no special-casing needed in `write_table` itself.

Tests: `tests/test_convenience_write.py` covers
`FITS.write_image` / `FITS.write_table` across the dtype matrix,
unsigned-int trick, `compress=`, `blank=`/`mask_blank=True`,
MaskedArray input, `header=` (dict + FITSHeader source), all
four reject paths, and auto-primary on table writes.  The
`FITS.write` dispatcher (and the top-level `rustfits.write`
that delegates to it) is covered for the image / structured /
dict matrix plus list-of-arrays rejection, the
copy-from-source-file loop pattern, multi-HDU writes in one
handle, `extname=` / `header=` forwarding, and bit-exact
equivalence between top-level and method form.
`tests/test_convenience_read.py` (15 cases) covers the minimal
`read` + `read_header` surface: default-picks-first-with-data,
ext by int / by extname, removed-kwargs (rows / columns /
scale / mask_null) rejected with TypeError, header=True returns
tuple, read_header default-is-primary / int / extname /
outlives-close / bad-ext rejection.

## Table write roadmap

Plan for getting table creation + writing on par with the image side.
Reading is mature; Phases 1 (create + bulk write), 2 (`__setitem__`),
3 (append/extend), 4 (VLA columns on write/append), and 5 (VLA
`__setitem__`) have all shipped.  Plus the post-roadmap additions
(string VLA `PA` on write, multi-column / fancy / cell forms of
`__setitem__`, subset-object `__setitem__`, `repack()`).  The image
side has the parallel surface and the patterns translated directly.

Add / remove columns (`insert_column` / `delete_column`) shipped
post-roadmap — see the "Add / remove columns" section under "Table
write Supported" above for the API + implementation.

**Coming next.**  Compressed-table (ZTABLE) is feature-complete
through Phase 6c-2e (full `__setitem__` surface, including VLA
columns).  All phases of the original ZTABLE roadmap have
shipped; the next compressed-table work item is open-ended
(performance, additional dtypes, or whatever a real user request
prompts).  See the dedicated "Tile-compressed tables (ZTABLE)"
roadmap below for the full status table.

**Phase 6 — out of scope of THIS roadmap.**  ASCII tables landed
as a separate roadmap (see "ASCII tables (XTENSION='TABLE')"
below — Phases 1-3 shipped, 4-5 remaining).  `X` (bit-packed)
BINTABLE columns — both fixed and VLA PX/QX — are fully
supported on both read and write (opt-in via `bit_columns=`; see
the "Bit-packed `X` columns" section).

**Phase 1 — `create_table_hdu` + bulk `TableHDU.write()`.**  Foundation
for everything else.
- `FITS.create_table_hdu(dtype, nrows=0, *, extname=None, extver=None,
  units=None)` — maps a numpy structured dtype to TFORMn / TDIMn /
  TUNITn cards, writes the header block, allocates `nrows * row_width`
  zero-filled bytes.
- `TableHDU.write(data)` — dtype-checked, byteswapped bulk overwrite.
- Scope: fixed-width columns only (B/I/J/K/A/E/D/L/C/M, plus subarray
  fields via numpy `(T, shape)`).  No VLA, no ASCII tables.  (`X`
  bit columns were added later; see the "Bit-packed `X` columns"
  section.)

**Phase 2 — `TableHDU.__setitem__`.**  Done.  Symmetric with
`__getitem__`, reusing the Phase 1 `prepare_structured_input` +
`acquire_per_column_array` validators and the same WriteTransform
dispatch.  Forms supported:
- `hdu[i] = record` — single-row write.  Value is a `numpy.void`
  scalar or a shape-`(1,)` structured ndarray; negative `i` allowed.
  Routes through `write_table_data` with `start_offset = data_offset
  + i*row_width` and `nrows=1`.
- `hdu[a:b[:s]] = arr` — slice write.  Value must be a structured
  ndarray of length equal to the slicelength.  `step==1` falls
  through to `write_table_data` (fast/slow path as in bulk write);
  `step>1` goes through `write_table_strided` (per-row seek + write
  with the same per-row strip machinery).  `step<=0` is rejected.
- `hdu["col"] = arr` — whole-column write.  Value is an ndarray of
  shape `(nrows,) + per-cell shape`.  Routes through
  `write_table_one_column`, which does per-row direct writes of just
  `byte_width` bytes per row (no read-modify-write — the other
  columns' bytes are preserved by not being touched).  Strip RMW
  was considered and rejected because it would read+write `~2 ×
  full-table` to modify a thin column slice (pathological when
  `byte_width << row_width`, which is the common case).

Multi-column subset writes (`hdu[[c1,c2]] = ...`), fancy row-list
writes (`hdu[[1,3,5]] = ...`), and the subset-then-rows forms
(`hdu["name"][rows] = ...`, `hdu[[c1,c2]][rows] = ...`) have since
shipped — see the "Multi-column / fancy-row `__setitem__`" and
"Subset `__setitem__`" sections under "Table write Supported"
above.  Single-cell writes go through the symmetric subset form
`hdu["col"][row] = v`; the tuple form `hdu[row, "col"]` was
removed for symmetry with the read side (which never accepted it).

**Phase 3 — `TableHDU.append()` (with `extend` alias).**  Done.
Primary method name is `append` because that's the natural verb
for adding rows to a table (matches list/pandas usage); `extend`
is a thin alias that calls through to `append`, kept for symmetry
with `ImageHDU.extend` so generic code iterating HDUs and calling
`.extend(...)` keeps working.  Accepts the same three input forms
as `write`: structured ndarray, dict `{name: ndarray}`, or
list/tuple of ndarrays with `names=[...]`.

Order is **validate-then-mutate** to keep dtype/shape errors from
leaving the file half-grown: `determine_input_nrows` + the shared
`dispatch_write_input` validator run first (acquiring buffers),
then the file/header are mutated.  Mechanics after validation
mirror `ImageHDU.extend`:

1. Compute `current_padded` / `new_padded` (block-rounded data
   bytes) and `delta = new_padded - current_padded`.
2. If `delta > 0`: last-HDU branch uses `set_len`; non-last branch
   uses `shift_file_tail_and_update_offsets` (which bumps every
   later HDU's offsets) followed by `zero_fill_range` on the gap.
3. Rewrite the NAXIS2 card to disk (disk-write-before-commit
   ordering with taint on failure), then commit the in-memory
   cards.
4. Call `write_table_data` with `start_offset = data_offset +
   current_nrows * row_width` and `nrows = append_nrows`, reusing
   the Phase 1/2 fast and slow paths.

Shared `Arc<HduOffsets>` means previously-issued handles to later
HDUs see the post-shift offsets without re-fetching — same
transparency as the header-grow path.

The dispatch helpers (`dispatch_write_input`, `build_sources`,
`determine_input_nrows`) are shared between `write` and `append`
so the input-form handling stays in one place.

**Phase 4 — VLA columns on write.**  Done for the bulk-write +
append surfaces.  `__setitem__` for VLA columns is the subject of
Phase 5 below.

**API.**  `create_table_hdu(dtype, ..., var_dtypes=None,
heap_format=None)`.  The user puts `'O'` for VLA fields in the
numpy structured dtype and passes a sidecar `var_dtypes={col_name:
inner_dtype_str}` so we can pick a FITS inner letter (we considered
extending the dtype-list 3-tuple to carry inner type, but the
sidecar mirrors the existing `units=` pattern and keeps numpy
dtypes free of FITS-specific DSL).  `heap_format=` is `'P'`
(default; 8-byte descriptors, 32-bit nelements/offset, 4 GB heap
ceiling) or `'Q'` (16-byte, 64-bit, no practical ceiling).  No
maxlen hint is emitted in TFORM for numeric inner letters (read
side already accepts both `1PE` and `1PE(100)` shapes); for `PX`/
`QX` we DO emit `(maxbits)` because astropy's TFORM parser
strictly requires it — see the "Bit-packed `X` columns" section.

**Inner types supported.**  Numeric: `B / I / J / K / E / D / C /
M`; plus `L` (bool), `A` (ASCII string — see "String VLAs (`PA`)
on write"), and `X` (bit-packed; opt-in via `bit_columns=`; see
"Bit-packed `X` columns").

**Write path.**  Dispatches on `any_var_column(&columns)`.  No-VLA
tables take the existing fast/slow strip writer untouched.  With
any VLA column, the path is:

1. `extract_per_column_inputs` pulls a per-column ndarray out of
   the input (structured / dict / list+names).  For structured-
   array input this calls `np.ascontiguousarray` on each per-
   column field view, because `arr[col_name]` returns a strided
   view (stride == record itemsize, not field itemsize) that
   would fail `RawBuffer.acquire`'s C-contiguous check.  Cost is
   one memcpy per fixed column per write; `ascontiguousarray` is
   a no-op when the view is already contiguous (dict / list+names
   inputs pay nothing).  FUTURE: a stride-aware `FixedColInfo`
   carrying `src_stride` and indexing rows by stride would avoid
   this copy — worth doing if it ever shows up in a profile.
2. `build_fixed_col_info` validates each fixed column (same
   contract as `acquire_per_column_array`).
3. `plan_vla_heap_layout` walks every VLA cell in row-major
   per-row order and assigns each a `(nelements, heap_offset)`.
   The cursor starts at `heap_start_offset` (0 for full write,
   `current_PCOUNT` for append), and the returned total is the
   absolute heap end (not just added bytes).
4. Compute new padded data section size and grow the file if it
   exceeds the current padded extent.  Same set_len / shift /
   zero_fill primitives as image grow and fixed-table append.
5. `write_vla_data_range` does the actual I/O: builds the heap
   buffer in RAM (size = added bytes; MVP accumulates rather
   than streaming), then writes main rows + embedded descriptors
   strip by strip via `fill_main_row`, then seeks to the heap
   start and writes the heap buffer.
6. PCOUNT card update via `set_pcount_in_cards` + the standard
   disk-write-before-commit header rewrite.

**Append path.**  Like fixed append, but the existing heap must
relocate forward to sit after the appended main rows.  Order:

1. Plan + validate exactly as in write, but with `heap_start_offset
   = current_PCOUNT`.
2. Read the old heap into memory BEFORE any write — the upcoming
   new-main write may overwrite the first `M * row_width` bytes
   of the old heap region in place.
3. Grow the file by `delta_padded` (block-aligned) if needed.
4. `write_vla_data_range` writes new main rows + new heap bytes
   (at their final position, AFTER the relocated old heap).
5. Seek + write the captured old heap to its new position
   `data_offset + new_main_bytes`.
6. Update NAXIS2 + PCOUNT together via the same header rewrite.

The MVP holds the entire old heap in RAM during step 2-5; a
chunked back-to-front copy would bound peak memory at strip size,
trade for code complexity.  Add when a real workload pushes
heap-in-RAM into pain.

**Refactor.**  Done in `b0e37df`.  The inline VLA branches in
`write()` and `append()` were extracted into the free functions
`write_fixed_only` / `write_vla_aware` / `append_fixed_only` /
`append_vla_aware`; both pymethods are now ~25-line dispatchers
that branch on `any_var_column(&columns)`.  Same pattern as the
post-Phase-1 `dbc7bfc` refactor.

**Phase 5 — VLA `__setitem__`.**  Shipped.  See "VLA `__setitem__`"
under the Table write Supported section above for the API + heap
model (always-append-and-orphan).  19 tests in
`tests/test_table_vla_setitem.py`.

**Phase 6 — out of scope.**  ASCII tables landed as a separate
roadmap (see "ASCII tables (XTENSION='TABLE')" below — Phases 1-3
shipped, 4-5 remaining); adding / removing columns from existing
BINTABLEs (header rewriting + byte shuffling).

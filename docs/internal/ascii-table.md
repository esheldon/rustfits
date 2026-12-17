# ASCII tables (XTENSION='TABLE') — roadmap + design

*Extracted from `CLAUDE.md` to keep the always-loaded file lean.
Read this when working on `src/hdu_ascii_table/`.  `CLAUDE.md` carries the short summary + a pointer here.
Section cross-references ("above" / "below" / "see the X section")
may point at a sibling file in `docs/internal/` — the doc map in
`CLAUDE.md` says where each section lives.*

## ASCII tables (XTENSION='TABLE')

ASCII tables store row data as fixed-width text (distinct from
BINTABLE's binary layout): per-column TBCOLn / TFORMn + FORTRAN-
style format strings (A / I / F / E / D), one row of NAXIS1 bytes
per record, no row delimiter, no heap.  Rare in modern files —
most pipelines use BINTABLE — but supported for compatibility
with tools that emit it (legacy pipelines, hand-edited files,
astropy/fitsio cross-tool).

**Status as of 2026-06 (branch `ascii`, before merge):**

| Phase | Scope | Status |
|---|---|---|
| 1 | Read MVP — whole-table read + accessors + per-letter parsing + TSCAL/TZERO + cross-tool | ✅ Shipped |
| 2 | Slicing / columns= / rows= / iter / subset objects / mask_null | ✅ Shipped |
| 3 | `create_ascii_table_hdu` + `write` + `append` + `extend` alias | ✅ Shipped |
| 4 | `__setitem__` (all forms) + subset writes | ✅ Shipped |
| 5 | `insert_column` + `delete_column` | ✅ Shipped |

Plus BINTABLE-parity additions outside the original phase plan: the
4 checksum methods (`add_datasum` / `add_checksum` / `verify_datasum`
/ `verify_checksum`) and the `appending()` / `extending()` no-op
context managers.  ASCII now has the full BINTABLE-symmetric public
surface minus VLA (which the format doesn't allow).

**Code lives in `src/hdu_ascii_table/`** (see "Project structure"
above for the per-file breakdown).  Sibling class to TableHDU, NOT
a subclass — `isinstance(hdu, TableHDU)` is False for an ASCII
table.  Generic "any tabular HDU" code works via duck typing on
`nrows` / `colnames` / `dtype` / `__iter__` (matching signatures).

**Tests:** `tests/test_ascii_table_read.py` (25),
`tests/test_ascii_table_read_slice.py` (32),
`tests/test_ascii_table_iter.py` (7),
`tests/test_ascii_table_create.py` (13),
`tests/test_ascii_table_write.py` (17),
`tests/test_ascii_table_append.py` (8),
`tests/test_ascii_table_setitem.py` (30),
`tests/test_ascii_table_setitem_subset.py` (18),
`tests/test_ascii_table_checksum.py` (8),
`tests/test_ascii_table_edit_columns.py` (33) — total 191 cases.
Plus 4 ASCII-specific cases in
`tests/test_hdu_extending_noop.py` for `appending` / `extending`.

**Dtype rules (per user decision):**

| TFORM | Read dtype | Write dtype acceptance |
|---|---|---|
| `Aw` | `U<w>` (Python str; `as_bytes=True` -> `S<w>`) | `S<w>` or `U<w>` (ASCII-validated) |
| `Iw` | always `i8` | any `i?` |
| `Iw` + `TZERO=2^63` (unsigned-int trick) | `u8` | any `u?` |
| `Fw.d` / `Ew.d` with `d <= 7` | `f4` | — |
| `E15.8` exactly | `f4` | (write picks `E15.8` for `f4` input) |
| any other `Fw.d` / `Ew.d` with `d > 7` | `f8` | — |
| `Dw.d` (any `d`) | `f8` | (write picks `D25.17` for `f8` input) |

The `d <= 7` / `d > 7` split on `F/E` accommodates cfitsio's
default of writing both `f4` and `f8` as `E26.17` (NOT `E15.7` +
`D25.17` as one might expect from the spec).  Astropy's narrower
`E10.4` reads as `f4`; fitsio's wider `E26.17` reads as `f8`.
See `F_E_F4_MAX_DECIMALS` in `src/hdu_ascii_table/read.rs`.

`f4` is written as `E15.8` because 9 significant digits are needed to
identify every `f4`; `E15.7`, the default through 0.1.9, changed the
last bit of about 0.5-1% of values.  `E15.8` is a read exception rather
than raising the limit to 8, so that other tools' 8-decimal columns,
which may hold doubles, still read as `f8`.

**TNULL short-circuit (Phase 2 design call worth remembering).**
The ASCII-table TNULL sentinel is a STRING (unlike BINTABLE's
integer pattern) and may be non-numeric (`"NA"`, `"NULL"`).
Without short-circuiting, `parse_int_field` / `parse_float_field`
would raise `ValueError` on matching cells BEFORE `mask_null`
masking gets a chance to run.  Fix: when `col.tnull` is set and
the trimmed field text matches, skip the per-cell parse and leave
the dtype's zero default.  With `mask_null=True` the mask bit is
set; without it the user silently gets zero — matches BINTABLE
TNULL semantics where stored sentinels pass through.

**Layout decisions (write side):**

- **TBCOL packs flush** (no inter-column gap byte).  Matches
  cfitsio's `fits_create_ascii_tbl` convention so files rustfits
  writes and cfitsio writes share the same TBCOL scheme.
- **Final-block pad is ASCII space (0x20), NOT NUL** — per the
  FITS standard for TABLE extensions specifically (BINTABLE pads
  with NUL).  Mistake-prone area for new reviewers; see
  `write_ascii_table_data`'s `pad_to_block` branch.
- **Unsigned-int trick uses `TZERO=2^63` regardless of input
  width** (u1/u2/u4/u8 all map to I20 + TZERO=2^63).  Read side
  always returns u8 for that combination — matches the rustfits
  convention that Iw → i8 always (width-independent).

**Design decision — drive write off the on-disk `AsciiColumn`
list, not the user's input dtype.**  `AsciiWriteColumn` is a
create-time-only struct.  After create, `write` and `append`
pull the schema from `AsciiTableMeta.columns` and dispatch
per-cell on `tform_letter` + `is_unsigned_trick(col)` (which
checks `tform_letter == 'I' && tscal == 1.0 && tzero == 2^63`).
Keeps the call site uniform whether the user passes S or U
arrays for A columns — the per-cell loop in `format_row` checks
the Python type via `cast::<PyBytes>()` then `cast::<PyString>()`.

### Phase 4 — `__setitem__` + subset writes (shipped)

Full BINTABLE-symmetric surface on `AsciiTableHDU` and both
subset classes:

- `hdu[i] = record` — single-row (np.void scalar or shape-(1,)
  structured ndarray)
- `hdu[a:b] = arr` — step=1 slice (routes to
  `write_ascii_table_data` with `pad_to_block=false`)
- `hdu[a:b:s] = arr` — stepped slice (positive step; step≤0
  rejected; routes to `write_ascii_table_strided`)
- `hdu[[i, j, k]] = arr` — fancy-row (last-write-wins on
  duplicates per numpy convention)
- `hdu["col"] = arr` — whole-column write via
  `write_ascii_table_one_column` (per-row direct writes touching
  only this column's bytes; other columns' bytes preserved by
  never being touched)
- `hdu[["a", "b"]] = arr` — multi-column subset, per named
  column routed through the whole-column writer; field-name
  match case-insensitive; extras tolerated, missing fields raise
- `hdu["col"][rows] = ...` — single-column subset rows-
  restricted (cell / slice / fancy via per-cell loop through
  `setitem_cell`)
- `hdu[["a","b"]][rows] = ...` — multi-column subset rows-
  restricted (same per-cell loop, walking row × col)

NO `(row, col)` cell tuple form — symmetric with the read side
(`classify_ascii_table_key` has no `Cell` variant).  Single-cell
writes go through `hdu["col"][row] = v`.

**Implementation.**  `src/hdu_ascii_table/setitem.rs` (see the
file entry in "Project structure" above for the exported
surface).  Mirrors `hdu_table/setitem.rs` minus all VLA +
`WriteTransform` machinery — ASCII has no heap, and every cell
is text-formatted so no fast-path memcpy is possible.  Each
partial-write path passes `pad_to_block=false` to
`write_ascii_table_data` so the data section's existing
trailing block-pad is left untouched.

**Shared cell formatter.**  `format_one_cell` (in `write_fixed.rs`)
was extracted from the existing `format_row` so the per-cell
dispatch on `tform_letter` (A / I / F / E / D + the unsigned-int
trick on I) is shared between the bulk write loop, the
whole-column writer, and the cell writer.

Subset classes (`AsciiSingleColumnSubset` / `AsciiColumnSubset`)
each got `__setitem__` + `write(data, *, rows=None)` — same
shape as BINTABLE's `SingleColumnSubset` / `ColumnSubset`.  With
`rows=None` they delegate to the parent's `__setitem__` with
the column key (so the efficient whole-column writer is used);
with `rows=<spec>` they route through the per-cell loop.

### Phase 5 — `insert_column` + `delete_column` (shipped)

API on `AsciiTableHDU`:

- `insert_column(name, data, *, position=None, after=None,
  before=None, unit=None, format=None)`
- `delete_column(name_or_index)`

`data` must be a 1-D ndarray of length `NAXIS2` with a supported
ASCII dtype kind (i? / u? / f4 / f8 / S? / U?).  Object dtype is
rejected — ASCII has no heap.  The auto-pick format follows the
same rules as `create_ascii_table_hdu` (I20 / E15.8 / D25.17 /
A<w> + unsigned-int trick), or `format=` overrides per-letter.

**Implementation.**  `src/hdu_ascii_table/edit.rs`.  Order of
operations matches BINTABLE:
1. Build new card list (renumber per-column keyword suffixes
   + shift TBCOL values in one pass; insert / drop the target
   column's cards; update TFIELDS + NAXIS1).  Header rewrite to
   disk via the shared `rewrite_header_to_disk`.
2. Grow / shrink data extent (may shift later HDUs via the
   forward / backward tail-shift primitives in
   `crate::common`).
3. Strip-walk main rows back-to-front (insert) or front-to-back
   (delete), ~1 MiB per buffer.  The insert path formats the
   new column's cell via `format_one_cell` inline; no separate
   pass to materialize new column bytes.

**TBCOL value shift** (the ASCII-specific bit).  Distinct from
BINTABLE's per-column keyword renumber, ASCII edit also has to
update each surviving column's TBCOLn VALUE (the byte position
within each row) by `±new_col_width`.  Both the renumber and
the value shift are folded into one pass
(`renumber_and_shift_per_column_cards`); TBCOL gets the value
update via `shift_tbcol_value` + `build_tbcol_card`, other
prefixes go through the same `rebuild_per_column_card` BINTABLE
uses.

**Tests.**  `tests/test_ascii_table_edit_columns.py` (33 cases):
all 7 insert positioning forms (default-append / position / after /
before, by name + by index + negative), unsigned-int trick,
`format=` override, `unit=`, TBCOL value-shift verification for
both insert and delete, all 4 delete forms, case-insensitive
lookup, round-trip insert→delete restoring layout exactly, non-
last-HDU shifts both directions, astropy cross-tool, and 10
rejection paths.

### Open questions / out-of-scope for ASCII roadmap

- **Compressed ASCII tables.**  Not a standard.  Will never exist.
- **`X` (bit-packed) on ASCII.**  Not in the ASCII-table spec.
- **VLA on ASCII.**  Not in the ASCII-table spec.
- **Subarray fields.**  Not in the ASCII-table spec.  Caller can
  flatten manually and use BINTABLE instead.
- **CONTINUE-card TTYPE/TUNIT on ASCII.**  Inherited from the
  standard `FITSHeader` machinery — no special handling needed,
  but worth a one-line test to confirm.

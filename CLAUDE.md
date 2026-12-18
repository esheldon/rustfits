# rustfits — design notes for contributors

A Rust+PyO3 implementation of a FITS reader/writer for Python.  This file
captures the architectural rules and conventions that aren't obvious from
reading the code.  Claude Code loads it automatically into every session
in this directory, so it is deliberately SHORT: rules and invariants live
here; design rationale, phase history, and bench findings live in
`docs/internal/*.md` and are read on demand.

For the project-level distribution plan (how rustfits relates to fitsio,
the freeze-and-shim handoff strategy, the migration doc location), see
[STRATEGY.md](STRATEGY.md) at the repo root.  This file (`CLAUDE.md`) is
for code architecture; `STRATEGY.md` is for project management.

## Doc map — read the relevant file BEFORE working in an area

| Working on | Read |
|---|---|
| Which file owns what; moving code between modules | [docs/internal/module-map.md](docs/internal/module-map.md) |
| `src/header.rs`, anything mutating cards (protected keys, `update()`, lenient, CONTINUE, HIERARCH, taint) | [docs/internal/header.md](docs/internal/header.md) |
| Growing / shrinking / shifting file bytes (header grow, image extend, table append, `repack`), durability | [docs/internal/file-layout.md](docs/internal/file-layout.md) |
| Image / BINTABLE read + write surface, `__setitem__`, VLA, `X` columns, insert/delete column, convenience functions, table-write roadmap | [docs/internal/feature-status.md](docs/internal/feature-status.md) |
| `src/hdu_ascii_table/` | [docs/internal/ascii-table.md](docs/internal/ascii-table.md) |
| `src/hdu_image_compressed/`, `src/zimage/` | [docs/internal/zimage.md](docs/internal/zimage.md) |
| `src/hdu_table_compressed/` | [docs/internal/ztable.md](docs/internal/ztable.md) |
| URL opens, `rustfits.Remote`, `src/remote_range.rs` | [docs/internal/remote.md](docs/internal/remote.md) |
| `enum Storage`, `mem://`, `.gz`, `from_bytes`/`to_bytes`, `file://`, cfitsio extended filename syntax | [docs/internal/storage.md](docs/internal/storage.md) |
| `.github/workflows/`, platform-specific CI failures | [docs/internal/ci.md](docs/internal/ci.md) |
| cfitsio reference sources for byte-exact ports; big perf fixtures | [docs/internal/dev-reference.md](docs/internal/dev-reference.md) |
| `perf/`, perf regressions, optimization history | [docs/internal/perf-history.md](docs/internal/perf-history.md) |
| Open perf items (lazy open), per-HDU `meta()` caches, `CardsWriteGuard` | [docs/internal/perf-todo.md](docs/internal/perf-todo.md) |
| Bugs found in other tools | [docs/internal/upstream-bugs.md](docs/internal/upstream-bugs.md) |
| Shipped backlogs (tutorial gap audit, cleanup pass) — history only | [docs/internal/completed-backlogs.md](docs/internal/completed-backlogs.md) |

**Keeping this file lean.**  When a feature ships, the design narrative
goes in the matching `docs/internal/` file; add here only a rule someone
could violate by accident, or a one-line status.  Source / test comments
that say "see CLAUDE.md '<section>'" predate the 2026-12 split — the
section now lives in the file the table above names for that area.

## Project structure

Single-responsibility modules; the full per-file breakdown (what each
submodule exports and why) is in `docs/internal/module-map.md`.

- `src/lib.rs` — `#[pymodule]` init + `mod` declarations.  Nothing else.
- `src/common.rs` — file primitives: `enum Storage` (`Disk` / `Mem` /
  `HttpRange`), `FileHandle`, `TaintFlag`, `HduOffsets`, `FileLayout`,
  `lock_file`, `check_not_tainted`, `resize_data_section` /
  `grow_data_section` and the tail-shift primitives under them,
  `write_data_fill`, `stream_copy_in_file`,
  `RawBuffer` (buffer-protocol wrapper), `NoopExtendContext`.
- `src/cache.rs` — `BytesBoundLruCache<K>` (tile caches, remote block
  cache).
- `src/checksum.rs` — FITS checksum convention (DATASUM / CHECKSUM and
  the Z-prefixed compressed variants); a cfitsio-mirroring port.
- `src/header.rs` — `FITSHeader` / `FITSHeaderEdit` + every card-level
  helper + `rewrite_header_to_disk`.
- `src/heap_writer.rs` — `HeapWriter`: where new heap bytes go while an
  operation encodes them (in place for the last HDU, else working space
  at the end of the file).
- `src/hdu.rs` — base `HDU` pyclass (`Arc<HduOffsets>`, `Arc<FileLayout>`,
  `cards_version`).
- `src/hdu_image.rs` — `ImageHDU`; also hosts the shared
  `checksum_hdu_*` helpers.
- `src/hdu_image_compressed/` — `CompressedImageHDU` (ZIMAGE; subclasses
  `ImageHDU`): `hdu`, `meta`, `read`, `write`, `extending`, `repack`,
  `checksum`.
- `src/zimage/` — codecs (`gzip`, `rice`, `hcompress`, `plio`,
  `quantize`), `tile_io`, `compression_config` (the `compress=` /
  `quantize=` config pyclasses).
- `src/hdu_table/` — `TableHDU` (BINTABLE): `columns`, `read`, `iter`,
  `write_setup`, `write_fixed`, `write_vla`, `setitem`, `edit`,
  `repack` (also the heap-compaction code the compressed HDUs share),
  `hdu`.
- `src/hdu_table_compressed/` — `CompressedTableHDU` (ZTABLE; subclasses
  `TableHDU`): `hdu`, `meta`, `read`, `subset`, `write_setup`, `write`,
  `append`, `extending`, `repack`, `setitem`, `checksum`.
- `src/hdu_ascii_table/` — `AsciiTableHDU` (TABLE).  A SIBLING of
  `TableHDU`, not a subclass (`isinstance(hdu, TableHDU)` is False);
  generic code uses duck typing on the matching accessor surface.
- `src/remote_range.rs` — `HttpRangeStore` (ranged remote reads).
- `src/fits.rs` — `FITS` pyclass, `parse_hdus_from_file`, open-time
  dispatch (URL / `mem://` / `.gz` / `file://` / disk).  Owns the
  per-file `Arc<FileLayout>`.  HDU routing checks ZTABLE before ZIMAGE.
- `rustfits/` — the Python package (`_rust.so` is built into it by
  maturin; `convenience.py` holds `read` / `read_header` / `write`).
- `tests/` — pytest suite.  `perf/` — benchmark scripts (not tests).

**Visibility discipline.**  Keep every helper `fn foo()` private to its
file.  Promote to `pub(crate)` only when the compiler complains — the
small module surface is the point of the split.  Inside a directory
module siblings reach each other via `use super::x::*` (those need
`pub(crate)`); external modules see only what `mod.rs` re-exports.

**Don't generalize hot loops via traits.**  ASCII `read.rs` duplicates
the BINTABLE run planner on purpose (virtual dispatch in per-cell
loops); the image and table per-tile encode/decode dispatch is likewise
deliberately not unified.

## Axis order: numpy throughout, FITS only at the boundary

FITS stores arrays with the fastest-varying axis (NAXIS1) first; numpy uses
row-major order with the fastest-varying axis last.  `parse_image_hdu_shape`
(in `hdu_image.rs`) reverses once at the boundary; everything downstream
(`row_major_strides`, `compute_strip_layout`, `read_image_slice`,
`write_image_data`, `__getitem__` slicing) operates in numpy order.  Don't
reverse again anywhere else.

## Header rules

Full detail in `docs/internal/header.md`.

**Cards are the single source of truth.**  `FITSHeader` owns one piece
of state: the `cards` Vec.  All accessors re-parse on every call.  **Do
not add a per-key cache** — no parsed dict, no keyword index, no value
table; headers are tiny and sync drift is where the bugs come from.
(The per-HDU `meta()` caches are a different thing: memoized DERIVED
structures keyed by `cards_version` — see "Header-derived metadata
caches" below.)

**Mutation order: disk write before in-memory commit.**  Every header
mutation: lock cards → build a candidate `new_cards` clone → call
`rewrite_header_to_disk(..., &new_cards)` → only on success commit.  A
pre-I/O failure then leaves memory and disk both untouched.  Commit goes
through `CardsWriteGuard::commit`, which bumps `cards_version`; the guard
has no `DerefMut`, so you cannot mutate cards without bumping.  Always
obtain it via `cards_write_lock()`.

**Protected keywords.**  `is_protected_key()` covers structural
(SIMPLE/XTENSION/BITPIX/NAXISn/PCOUNT/GCOUNT/END, TFIELDS/TFORMn/TDIMn/
TTYPEn/TSCALn/TZEROn/TNULLn/THEAP/TBCOLn, random-groups keys),
compression (Z*), and integrity (CHECKSUM/DATASUM) keys.  `__setitem__` /
`__delitem__` raise `ValueError` on them.  Internal paths that
legitimately update structural keys operate on the cards Vec directly.

**update() and commentary cards.**  Policy is split by source type
(enforced in `collect_update_actions`):
- FITSHeader source: silently SKIPS protected keys; skips commentary
  unless `copy_commentary=True` (then appends verbatim, no dedup).
- Dict source: RAISES on protected keys and on COMMENT/HISTORY/blank;
  whole update rejected, no partial commit.
- `BUNIT`/`BSCALE`/`BZERO` are not protected; a future cross-HDU-type
  copy must strip them (image → table) and TUNIT/TDISP (table → image).

**Lookup and spelling.**  `header[key]` returns the value directly
(comments via `comment_of`).  Lookup is case-insensitive everywhere via
`normalize_keyword()`; on-disk spelling comes from `storage_keyword()`
(standard keys uppercased; HIERARCH keys keep the caller's case, internal
whitespace collapsed).  Updating an existing key preserves its position
AND its first-written spelling.

**CONTINUE / HIERARCH.**  String values > 68 escaped chars auto-emit a
CONTINUE chain (never splitting a `''` pair; comment on the last card
only, raise if it doesn't fit).  Mutating a chained key removes the
ENTIRE chain first.  Keys > 8 chars or containing spaces auto-route to
HIERARCH; HIERARCH keys ≥ 65 chars can't chain and are rejected.

**Strict parsing + `lenient=True`.**  Non-printable-ASCII header bytes
are rejected at open by default; `FITS(fname, "r", lenient=True)`
substitutes `_` (read-only relaxation; writes stay strict).  Unquoted
`NAN`/`INF` values parse as floats (diverges from fitsio, which keeps
strings).

**Tainted-header state.**  A per-file `Arc<AtomicBool>` shared by every
HDU and header view.  Any failure AFTER on-disk bytes have started
changing (header `write_all`/`flush`, tail-shift loop, zero-fill, data
write) sets it; every later read or write on the handle then refuses
with an `IOError` telling the user to close + reopen.  Pre-I/O failures
(validation, lock, closed file, initial seek, `set_len`) MUST NOT taint.
Test hook: `HDU._force_taint()`.

## File-layout rules

Full detail in `docs/internal/file-layout.md`.

- **Shared offsets.**  Every HDU's `Arc<HduOffsets>` is registered in
  the per-file `Arc<FileLayout>`.  A grow or shrink calls
  `shift_file_tail_and_update_offsets` (forward, back-to-front copy) or
  `shift_file_tail_backward_and_update_offsets` (shrink, front-to-back),
  which atomically bump every HDU with `header_offset >= after_offset`.
  Previously-issued handles see the new layout; never cache
  `data_offset` in a meta struct.
- **Header overflow / grow.**  A header mutation that needs more blocks
  shifts the tail at `after_offset = data_offset`, then bumps self's
  `header_block_count` + `data_offset`.
- **Header shrink: never.**  A header keeps its blocks when cards are
  deleted (as in cfitsio).  The free space is blank cards just before
  END, dropped from `cards` on open and reused by later additions.  So
  `header_block_count` can exceed what `cards` needs: never work out a
  header's size or offset from its cards, and write headers only through
  `rewrite_header_to_disk`.
- **Data resize.**  Every change to the size of a data section goes
  through `resize_data_section` (common.rs), which moves the later HDUs
  or extends / truncates the file; don't call the shift primitives or
  `set_len` for this.  Writes, appends and assignments use
  `grow_data_section`, which never shrinks.  Self's offsets don't
  change.  VLA append also relocates the existing heap.
- **Bytes after the last HDU** (legal: zero padding, "special
  records") are ignored on open and not preserved on edits.  A new HDU
  goes at the end of the last HDU, not the end of the file
  (`FITS::append_hdu_bytes`); never `seek(End)` to place one.
- **Never bare-`set_len` past a non-last HDU** — it overwrites the next
  HDU.
- **Adding to a heap piece by piece** (compressed-table write, append,
  assignment; repack's working space) goes through `HeapWriter`
  (`src/heap_writer.rs`).  Don't grow a data section once per piece:
  each growth moves every later HDU.  Until `finish`, the HDU is only
  read, and a data section is never longer than its header says.
- **Validate-then-mutate.**  Fully validate input (dtype, shape, VLA
  cells) before touching file or header bytes.
- **Streaming I/O in 1 MiB chunks.**  Image / table reads and writes,
  column insert/delete row shuffles, and all three `repack()` flavors
  keep peak RSS bounded (~1 MiB above the output array; repack ~50 MB
  flat).  New code should not read a whole heap or table into RAM.
  (Known exception: VLA write / append still build the heap buffer in
  RAM.)
- **Repack** (BINTABLE-VLA / ZIMAGE / ZTABLE): each HDU type walks its
  own descriptors and hands a list of `HeapMove`s to `compact_heap`
  (`hdu_table/repack.rs`), which moves the cells in place or through a
  `HeapWriter`, rewrites the descriptors and shrinks.  ZTABLE with VLA
  columns shares only the last steps (`finish_heap_repack`).  `repack`,
  `insert_column`, `delete_column` reject non-default `THEAP`.
- **Heap model.**  `__setitem__` on VLA / compressed data appends new
  cells and orphans the old ones; PCOUNT grows until `repack()`.  A
  second full `write()` reuses the heap from the start but never reduces
  PCOUNT (`pcount_after_write`): nothing moves the HDUs behind it.
- **Fill.**  Anything that moves the end of the data ends with
  `write_data_fill` (zeros; spaces for ASCII tables).  Add new resizing
  operations to `CASES` in `tests/test_hdu_resize_mid_file.py`.
- **ASCII tables** pad the final block with spaces (0x20), not NUL, and
  pack TBCOL flush; partial writes pass `pad_to_block=false`.
- **Durability.**  `close()` does NOT fsync (matches fitsio / astropy);
  `FITS.sync()` is the explicit opt-in.

## Header-derived metadata caches

Each HDU type caches a parsed `*Meta` struct (`ImageMeta`, `TableMeta`,
`CompressedImageMeta`, `CompressedTableMeta`, `AsciiTableMeta`) as
`(cards_version, Arc<Meta>)`, refilled when the version changes.  Read
paths and accessors take `&Meta`; several write paths still re-parse
cards (deferred until measured hot).  `CompressedTableMeta` is parsed
from `synthesize_uncompressed_cards` (the ORIGINAL schema view), which is
also what the `nrows` / `dtype` / `colnames` / `units` overrides report.
Design + phase history: `docs/internal/perf-todo.md`.

## API conventions worth knowing

- **Symmetry.**  Anything readable via `hdu[key]` is writable via
  `hdu[key] = value`, and nothing more.  No `(row, "col")` tuple form on
  either side; single cells go through `hdu["col"][row]`.
- **Scaling.**  BSCALE/BZERO and TSCAL/TZERO are applied by default
  (`scale=False` opt-out on `read`; `__getitem__` always scales).  The
  unsigned-int trick maps to `u2`/`u4`/`u8`/`i1`; general scaling
  promotes to `f8`.  On write, `normalize_input_dtype` is the single
  source of truth for the dtype rules; integer reverse-scaling raises on
  non-finite or out-of-range values (no saturation, no wrap).
- **Masks.**  `mask_blank=True` / `mask_null=True` return
  `numpy.ma.MaskedArray`; comparison is in STORED space.  Structured
  MaskedArrays never satisfy `mask is nomask` — test "no element masked".
- **Config objects, not string DSLs.**  `compress=Gzip1(level=)`,
  `quantize=...`, `remote=Remote(...)`.  cfitsio's extended filename
  syntax is deferred to a future compat shim, not the core constructor.
- **Convenience tier stays minimal.**  `rustfits.read` / `read_header` /
  `write` take only universal kwargs (`ext`, `mode`, `extname`,
  `header`).  Type-specific knobs live on `FITS.write_image` /
  `FITS.write_table` and the `create_*` + `write` methods.
- **Context managers.**  `hdu.extending()` / `hdu.appending()` buffer
  sub-tile chunks on compressed HDUs (strict: only `extend`/`append`
  allowed inside; `FITS.close()` raises if one is still open) and are
  no-ops on uncompressed HDUs.
- **Zero HDUs is legal only in `w+`**; `r`/`r+` on empty content raises
  at open.
- **Remote is read-only.**  Default = download into `Storage::Mem`;
  `remote="ranged"` uses block-cached HTTP Range requests and hard-errors
  if the server ignores Range.  Ranged fetches hold the GIL on purpose —
  detaching while holding the file mutex is a lock-order inversion.
- **`.gz`** files live in RAM (`Storage::Mem`); writable ones recompress
  atomically (temp + rename) on close, only if dirty and not tainted.

## Feature status

Images, BINTABLEs, ASCII tables, tile-compressed images (ZIMAGE, all
five algorithms) and tile-compressed tables (ZTABLE) are feature-complete
for read, create, write, append/extend, full `__getitem__` /
`__setitem__`, schema edits, repack, and checksums.  Drivers: disk,
`file://`, `mem://`/`memkeep://`, `.gz` read + write-back,
`http(s)`/`ftp(s)` download, `http(s)` ranged.  Details per area in the
doc-map files.

**Missing (not yet).**
- VLA P/Q columns with TDIMn (rejected on read).
- VLA TNULL masking (`mask_null=True` rejects VLA columns with TNULL).
- `max_size`-style padded read of variable columns (deferred by request).
- `TDISPn` read/write (informational).
- `mask_null=True` on compressed tables (`NotImplementedError`).
- RICE_1 with 8-byte pixels (`BYTEPIX=8`), read or write; see Open
  TODOs.  `ZBITPIX=64` + `BYTEPIX=4` images do read.
- `.Z` / `.zip` codecs, `stdin://` / `stdout://`, `shmem://`,
  `root://` / `gsiftp://`.
- cfitsio extended filename syntax beyond driver prefixes.

**Non-goals (by design).**
- P/Q columns with repeat > 1 (the FITS standard allows only 0 or 1).
- Random groups.
- PLIO_1 + unsigned-int trick; HCOMPRESS_1 with a zero-length axis.
- Compressed / VLA / `X` / subarray / complex columns on ASCII tables.
- fsspec-backed storage (GIL / file-mutex lock inversion).

## Build / dev workflow

Three sets of dependencies, three install commands, one build tool:

- **Runtime + build deps (Python side)**:
  `conda install --file conda-requirements.txt` — python, maturin,
  numpy.  No Rust here.
- **Dev + test deps**:
  `conda install --file conda-test-requirements.txt` — pytest, fitsio,
  astropy, ruff, aioftp, cfitsio (for the `fpack` / `funpack` tools).
  Add `pytest-cov` for local coverage.
- **Rust toolchain**: rustup (NOT conda), locally and in CI.  Don't add
  `rust` to `conda-requirements.txt` — conda's rust packaging interacts
  badly with PyO3 linking.
- **Build**: `maturin develop` builds the cdylib AND installs the
  editable wheel in one step.  Never use bare `cargo build`.  Use
  `maturin develop --release` before any profiling (debug reads are
  ~7× slower).

### Local iteration loop

    tools/cargo-test.sh && maturin develop && pytest tests/<focused>.py

- `tools/cargo-test.sh` wraps `cargo test` so the test binary can find
  libpython (bare `cargo test` fails with "libpython3.X.so.1.0: cannot
  open shared object file").
- Focused suite during iteration; full `pytest` before commit.
- `cargo clippy --lib` is at zero warnings; keep it there (CI doesn't
  gate on it yet).
- User-visible changes get a brief entry in `CHANGES.md`, under the
  unreleased version at the top.
- After a version bump, commit `Cargo.toml` + `Cargo.lock` together (CI
  checks `cargo metadata --locked`; release wheels build `--locked`).

### CI

`.github/workflows/ci.yml`: `lint` (ruff), `rust-test`, `test` matrix
(ubuntu + macOS × py3.12/3.14, plus Intel macOS and aarch64 Linux),
`test-windows`, `docs` (Sphinx `-W`), `coverage`.  Things that bite:

- macOS legs source-build fitsio via pip (the conda-forge binary
  crashes); the step's `startsWith(matrix.os, 'macos')` is load-bearing.
- Windows has no fitsio: tests that need it must `importorskip` (module
  level if every test needs it, per-test otherwise) — never a hard
  `import fitsio`.  If fitsio is only the fixture writer, commit the
  fixture under `tests/data/` instead of skipping.
- Windows can't delete open files; `tests/conftest.py` turns off astropy
  memmap there.  POSIX-only failure-injection tests carry
  `@_skip_on_windows`.
- An in-process thread HTTP server deadlocks against ranged fetches
  (GIL); the ranged test server runs in a subprocess.

Full job layout, rationale, and flake history: `docs/internal/ci.md`.

## Testing conventions

For any mutation test, verify the outcome through **both**:

1. **Same-handle read** — through the same `FITS` object the mutation went
   through, without closing.  Exercises the in-memory cards Vec / data view.
2. **Post-reopen read** — close, reopen, read.  Exercises on-disk
   persistence.

```python
with rustfits.FITS(fname, "r+") as fits:
    fits[0].header.add_comment("hello")
    assert fits[0].header["COMMENT"] == ["hello"]    # same-handle
with rustfits.FITS(fname, "r") as fits:
    assert fits[0].header["COMMENT"] == ["hello"]    # post-reopen
```

Or a `_check_both(fname, fits, predicate)` helper for tests with multiple
assertions.  Either is fine.

`tests/test_fits_random_operations.py` runs random sequences of
operations against numpy models; give a new operation an `op_*` method
there.  It takes a seed range on the command line for longer runs.

### Test file naming (topic-prefix scheme)

`tests/` is flat; files are named `test_<area>_<feature>.py` so `ls`
groups them by area.  `<area>` is one of:

- `image` / `table` — sub-clusters follow as further words
  (`compressed`, `vla`, `create`, `read`, `write`, `setitem`, `append`,
  `repack`, ...), e.g. `test_image_compressed_read_rice.py`,
  `test_table_vla_write.py`.  Compressed-HDU tests live under their HDU
  type; VLA is a table concept.
- `ascii_table` — `AsciiTableHDU`.
- `header` — `FITSHeader` / `FITSHeaderEdit`.
- `hdu` — cross-HDU / base-HDU concerns.
- `fits` — `FITS` container / file level (open, mem, gz, remote, ftp,
  file URL).
- `convenience` — the top-level `rustfits.read` / `rustfits.write`.

`test_repr.py`, `test_docstrings.py` and
`test_healsparse_bitpack_roundtrip.py` are intentionally unprefixed, and
`layout_checks.py` holds shared checks on raw file structure.  Name a test for the area + feature it
exercises, not the work item that introduced it (no "phaseN" names).

## Performance

rustfits is as fast or faster than fitsio on every benchmark in `perf/`
(release mode).  Numbers land in `docs/tutorial/performance.rst` via
`perf/perf-all.py`; the optimization narrative is in
`docs/internal/perf-history.md`.

Bench methodology (shared in `perf/_harness.py`): release build; fresh
open per timed iteration; warmup primes the FS cache; fresh FILE per
write iteration; median of 5; `OPENBLAS_NUM_THREADS=1` (+ MKL / OMP /
NUMEXPR); subprocess RSS via `h.vm_hwm_kb()` (`VmHWM`), not `ru_maxrss`.
Bench scripts use the `perf-` filename prefix to stay out of pytest
collection.

## Open TODOs

- **Lazy file open** — shelved; eager open measured fast on SSD / HDD /
  GPFS.  Options A/B/C are written up in `docs/internal/perf-todo.md`
  (item 2) for when a cold-archive complaint arrives.
- **Remote read perf bench** — not done; network I/O dominates.
- **Write-side meta-cache extension** — deferred until measured hot.
- **Mid-write atomicity** — header rewrite and tail shift are in-place;
  a mid-write failure taints rather than rolling back.  A
  temp-file-and-rename rewrite is not implemented.
- **RICE_1 with 8-byte pixels** — low priority.  The FITS standard
  permits `BYTEPIX=8`.  Worth doing only if read AND write land
  together without much added complexity.  Constraints:
  `docs/internal/zimage.md`, "TODO (low priority): RICE_1 BYTEPIX=8".
- **Ranged-remote follow-ups** (adaptive readahead, retries, on-disk
  block cache) — don't build without a real ask.

### Coverage TODO — sweep once feature-complete

First codecov run (May 2026): `/src` (Rust) at 89.61%; the Python number
is just re-exports.  **Don't chase coverage incrementally** during
feature work.  The feature-complete trigger has been met, so a focused
sweep is unblocked whenever someone has time.  Two buckets:

- **Cheap wins** — branches one extra test would exercise (a specific
  TFORM case, an edge tile, a `__setitem__` permutation).
- **Honest gaps** — mid-write `flush()` failures, OS-level I/O errors,
  taint re-rejections, malformed-file branches.  These need fault
  injection or hand-crafted broken fixtures; some should stay uncovered.

Don't aim for 100% on `/src`.  90–95% with the remaining gaps
catalogued is the target.

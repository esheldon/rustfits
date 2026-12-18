# Module map — per-file breakdown of src/

*Extracted from `CLAUDE.md` to keep the always-loaded file lean.
Read this when you need to know which file owns a helper, or before moving code between modules.  `CLAUDE.md` carries the short summary + a pointer here.
Section cross-references ("above" / "below" / "see the X section")
may point at a sibling file in `docs/internal/` — the doc map in
`CLAUDE.md` says where each section lives.*

## Project structure

The Rust extension is split into single-responsibility modules.  Each only
exposes (`pub(crate)`) what neighboring modules actually import; everything
else stays private to its file.

- `src/lib.rs` — `#[pymodule]` init + `mod` declarations.  Nothing else.
- `src/cache.rs` — `BytesBoundLruCache<K>`, a generic bytes-budgeted
  LRU used by `CompressedImageHDU` (key = `u64` flat tile index) and
  `CompressedTableHDU` (key = `(u32, u32)` tile + column).  Same
  Mutex<Inner> + AtomicU64 capacity, same `get` / `put` /
  `set_capacity` / `clear` / `used_bytes` / `capacity` surface; values
  are `Arc<Vec<u8>>` so callers clone the Arc out under the lock and
  decode work runs lock-free.
- `src/heap_writer.rs` — `HeapWriter`, used by the compressed-table
  write / append / setitem paths and by every repack that can't move its
  cells in place.  It takes the new heap bytes one piece at a time and
  hands out their heap offsets.  For the last HDU they go straight to
  their place; otherwise to working space at the end of the file, and
  `finish` moves the later HDUs once and copies them in.  See "Working
  space" in `file-layout.md`.
- `src/common.rs` — `FileHandle`, `TaintFlag`, `HduOffsets`, `FileLayout`,
  `lock_file`, `check_not_tainted`, `resize_data_section` /
  `grow_data_section` (every data-section resize; built on
  `shift_file_tail_and_update_offsets` and its backward mirror),
  `write_data_fill`, `stream_copy_in_file`,
  `BLOCK_SIZE`/`CARD_SIZE`/`CARDS_PER_BLOCK`,
  `parse_keyword`, `parse_string_keyword`, `byteswap_in_place`,
  `RawBuffer`.  File primitives plus the shared byte-shift helper that
  the header-grow path (and the future image/table data-grow paths) all
  call into, plus the Python-buffer-protocol wrapper used by both image
  and table read/write to move bytes between disk and numpy storage.
- `src/header.rs` — `FITSHeader` and `FITSHeaderEdit` pyclasses plus every
  card-level helper (parsing, building, CONTINUE chains, HIERARCH,
  commentary, protected keys, batched update, `rewrite_header_to_disk`
  including the in-place file-grow branch).  Exports just the pyclasses,
  `FITSHeader::from_state`, `py_is_protected_key`, and the card-builder
  formatters (`pad_to_card`, `card_int`, `card_logical`, `card_string`)
  used by image-HDU creation.
- `src/hdu.rs` — base `HDU` pyclass.  Holds `Arc<HduOffsets>` (its own
  shared-mutable offsets) and `Arc<FileLayout>` (for cross-HDU offset
  updates during a grow); fields are `pub(crate)` because subclass
  `#[pymethods]` access them via `into_super()`.
- `src/hdu_image.rs` — `ImageHDU` pyclass + image read/write/slicing,
  bitpix conversions, shape parsing.  Only exports `ImageHDU` (+ `new`)
  and `dtype_to_bitpix` (used by `FITS::create_image_hdu`).
- `src/hdu_image_compressed/` — `CompressedImageHDU` (`ZIMAGE`
  convention) pyclass, split (2026-05) into single-responsibility files
  behind a `mod.rs` that re-exports only the external surface
  (`CompressedImageHDU`, `header_has_zimage`, `compute_n_tiles`).
  Subclasses `ImageHDU` (so `isinstance(hdu, ImageHDU)` holds on a
  tile-compressed HDU).  Submodules:
  - `hdu.rs` — the pyclass + `#[pymethods]` dispatch, ZIMAGE detection
    (`header_has_zimage`), the `TileCache` alias, and the per-HDU
    meta-cache accessor.
  - `meta.rs` — `CompressedImageMeta` cache struct + parser, shape /
    tile parsing, data-column discovery, quant-context build, TFORM
    helpers, compression-config rebuild.
  - `read.rs` — whole-image read, per-tile decode + cache, slice
    walking, descriptor/heap byte readers.
  - `write.rs` — per-tile encode (int / float / quantized), bulk
    write, `extend`, `__setitem__`, descriptor-buffer helpers.
  - `repack.rs` — heap repack: the descriptor walk; the rest is
    `compact_heap` in `hdu_table/repack.rs`.
  - `checksum.rs` — ZHECKSUM/ZDATASUM over the equivalent
    uncompressed-image bytes.
  Imports the shared `crate::zimage::tile_io::DEFAULT_TILE_CACHE_BYTES`.
  Full feature status + phase history is in the "Tile-compressed images
  (ZIMAGE)" roadmap below.
- `src/hdu_table/` — `TableHDU` (BINTABLE) pyclass split across eight
  single-responsibility files (was a 6400-line `hdu_table.rs` until
  the 2026-05 refactor).  `mod.rs` just wires the submodules and
  re-exports the external surface (`TableHDU`, `SingleColumnSubset`,
  `ColumnSubset`, plus the two helpers `normalize_and_build_table_header`
  and `set_pcount_in_cards` that other modules import directly).
  Submodules:
  - `columns.rs` — `Column` struct, TFORM/TDIM/THEAP/PCOUNT parsing,
    scaling-kind classifier, element-width helpers (`bytes_per_element`,
    `byteswap_unit`).  The on-disk-schema reader; everything downstream
    operates on a typed `Vec<Column>`.
  - `read.rs` — `read_table` + `read_one_column` + the run planner
    (`resolve_columns`, `resolve_rows`, `plan_runs`, `process_runs`) +
    heap-pass for VLA reads + all read-side conversion helpers
    (unsigned-trick, general scaling, X bit unpack, A string decode,
    TNULL mask construction).
  - `write_setup.rs` — `WriteColumn`, dtype-to-FITS classifiers
    (`classify_scalar_numpy_field`, `classify_var_numpy_field`),
    `dtype_to_write_columns`, header-card emission
    (`build_bintable_header_cards`, `normalize_and_build_table_header`),
    `WriteTransform` + `column_transform`, `column_expected_shape`,
    `determine_input_nrows`, `dispatch_write_input`.  Everything
    write-side that's shared between fixed and VLA paths.
  - `write_fixed.rs` — `ColumnSource`, `prepare_structured_input` /
    `prepare_dict_input` / `prepare_list_names_input`,
    `acquire_per_column_array`, transform appliers
    (`apply_transform_cell`, `apply_in_place_transform`), the three
    bulk writers (`write_table_data` / `_strided` / `_one_column`),
    the three fixed setitem helpers (`setitem_single_row` / `_slice`
    / `_column`), `write_fixed_only` + `append_fixed_only`
    dispatchers, plus utilities (`normalize_row_index`,
    `find_column_by_name`, `coerce_to_len1_record`, `build_sources`,
    `set_pcount_in_cards`).
  - `write_vla.rs` — `any_var_column`, `extract_per_column_inputs`,
    cell validators (`validate_vla_cell`, `extract_string_vla_cell_bytes`,
    `vla_cell_expected_dtype`), heap planning (`plan_vla_heap_layout`,
    `VlaCellPlan`), descriptor I/O (`write_descriptor`,
    `serialize_vla_cell`), `FixedColInfo` / `VlaColInfo` strip
    builders (`build_fixed_col_info`, `fill_main_row`,
    `write_vla_data_range`), `write_vla_aware` + `append_vla_aware`
    dispatchers.
  - `repack.rs` — `repack_table_heap`, and the heap compaction all
    three repacks share: `HeapMove`, `compact_heap` (move the cells in
    place or through space after the heap), `finish_heap_repack`
    (write the main table, shrink, fill, PCOUNT), `read_main_table`,
    `require_default_theap`.
  - `setitem.rs` — top-level `__setitem__` machinery: `SetItemKey`
    enum + `classify_setitem_key`, the cross-cutting cases
    (`setitem_fancy_rows`, `setitem_multi_columns`, `setitem_cell` +
    `setitem_cell_vla`), the subset-object helpers
    (`resolve_rows_key`, `write_one_column_at_rows`,
    `write_column_subset_at_rows`), and the VLA-aware row/slice/
    column dispatchers (`setitem_rows_vla_aware_inner`,
    `setitem_single_row_vla_aware`, `setitem_row_slice_vla_aware`,
    `setitem_single_column_vla`).
  - `edit.rs` — `insert_column` + `delete_column` schema-edit machinery:
    header card mutation (renumbering per-column TTYPEn/TFORMn/TDIMn/
    TUNITn/TZEROn/TSCALn/TNULLn/TDISPn/TBCOLn for shifted columns,
    inserting/dropping the target column's cards, updating TFIELDS +
    NAXIS1), strip-based row shuffler (`shuffle_main_for_insert`
    back-to-front for growing rows, `shuffle_main_for_delete`
    front-to-back for shrinking rows; both bounded at ~1 MiB per
    buffer), in-file heap relocation (`relocate_region_forward` /
    `_backward` for grow / shrink), data-extent grow/shrink dispatcher.
  - `hdu.rs` — `TableHDU` pyclass + `#[pymethods]` impl blocks (read,
    write, append, repack, insert_column, delete_column, checksum,
    `__getitem__`, `__setitem__`, accessors, repr), `TableKey` +
    `classify_table_key` + `try_extract_column_name` for `__getitem__`
    dispatch, and the `SingleColumnSubset` / `ColumnSubset` pyclasses
    returned by the one-column / multi-column read shortcuts.
- `src/hdu_table_compressed/` — `CompressedTableHDU` (`ZTABLE`
  convention) pyclass, split (2026-05) into single-responsibility
  files behind a `mod.rs` that re-exports only the external surface
  (`CompressedTableHDU`, `CompressedSingleColumnSubset`,
  `CompressedColumnSubset`, `header_has_ztable`,
  `build_compressed_table_header`, `default_ztilelen`,
  `resolve_compress_arg`).  Subclasses `TableHDU` (so
  `isinstance(hdu, TableHDU)` holds on a compressed-table HDU).
  Submodules:
  - `hdu.rs` — the pyclass + `#[pymethods]` dispatch (read /
    `__getitem__` / write / append / repack / `__setitem__` /
    checksum / accessors / repr), ZTABLE detection
    (`header_has_ztable`), the `CacheKey` + `ColumnTileCache`
    types, original-schema synthesis (`synthesize_uncompressed_cards`),
    and the repr helpers.
  - `meta.rs` — `CompressedTableMeta` cache struct + parser.
  - `read.rs` — whole-table + `rows=` read, the per-tile `RowPlan`
    planner, column-slab + VLA-cell decompression, the gzip-blob
    helper.
  - `subset.rs` — the `CompressedSingleColumnSubset` /
    `CompressedColumnSubset` pyclasses.
  - `write_setup.rs` — algorithm/config resolution + per-dtype
    defaults, per-column prep (`ColPrep`), tile-slab encode helpers,
    `build_compressed_table_header`.
  - `write.rs` — `write_compressed_table_data` + the file-grow /
    ZPCOUNT / VLA-tile encode helpers.
  - `append.rs` — merge-into-partial-last-tile (fixed + VLA), heap
    relocation, existing-tile decode.
  - `repack.rs` — fixed + VLA dual-descriptor heap repack.  The fixed
    path walks descriptors and calls `compact_heap`; the VLA path
    builds the new heap itself and calls `finish_heap_repack`.
  - `setitem.rs` — the shared per-tile column writer + VLA tile
    writer + `SetItemCtx` + the row/value coercion + resolution
    helpers.
  - `checksum.rs` — ZHECKSUM/ZDATASUM over the equivalent
    uncompressed-table bytes (streaming per-tile, incl. the VLA
    synthetic heap).
  Accessors `nrows`, `dtype`, `colnames`, `units`, `__len__`
  override TableHDU's so they parse the ORIGINAL-schema view via
  `synthesize_uncompressed_cards` (NAXIS1←ZNAXIS1, NAXIS2←ZNAXIS2,
  PCOUNT←ZPCOUNT, TFORMn←ZFORMn, dropping the Z-prefixed cards).
  Compression-specific accessors: `compression` returns
  `{col_name: ZCTYPn_value}`, `n_tiles` is the on-disk NAXIS2,
  `ztile_rows` is ZTILELEN.  Routing in `fits.rs::parse_hdus_from_file`
  checks ZTABLE before ZIMAGE (defensive ordering).  Imports shared
  helpers from `crate::hdu_table` (`parse_columns`,
  `build_numpy_dtype`, `field_dtype_and_shape`, the descriptor
  codecs, ...) and `crate::zimage::tile_io::DEFAULT_TILE_CACHE_BYTES`.
  Full feature status + phase history is in the "Tile-compressed
  tables (ZTABLE)" roadmap below.
- `src/hdu_ascii_table/` — `AsciiTableHDU` (TABLE) pyclass +
  read + create + write + append + iteration + column subsets,
  split (2026-06) across a directory module mirroring
  `hdu_table/`:
  - `mod.rs` — wires + re-exports the external surface
    (`AsciiTableHDU`, `AsciiSingleColumnSubset`, `AsciiColumnSubset`,
    `normalize_and_build_ascii_table_header` for `fits.rs`).
  - `columns.rs` — `AsciiColumn` struct + `parse_ascii_columns`
    (TBCOLn / TFORMn / TTYPEn / TUNITn / TSCALn / TZEROn / TNULLn),
    `AsciiScalingKind` classifier, overlap rejection.  ASCII
    tables have no VLA, no X, no TDIM, no complex.
  - `format.rs` — `&[u8]`-based parsers (`trim_ascii`,
    `parse_int_field`, `parse_float_field` with FORTRAN 'D'
    exponent handling, `matches_tnull`) AND value->text formatters
    (`format_int_field` / `format_f_field` / `format_e_field` /
    `format_d_field` / `format_a_field` — emits cfitsio-shape
    `"1.5000E+03"` with explicit `+` sign + 2-digit exponent +
    round-up renormalization on mantissa overflow).
  - `meta.rs` — `AsciiTableMeta` cache struct + parser, keyed
    off `cards_version` via the standard `meta()` accessor.
  - `read.rs` — `read_ascii_table(rows=, columns=, scale=,
    mask_null=)`, `read_one_column`, `RunPlan` + `plan_runs` +
    `process_runs` (duplicated from BINTABLE — generalizing via
    traits would have lifted virtual dispatch into hot per-cell
    loops).  Reuses `crate::hdu_table::resolve_rows` directly.
    MaskedArray support for `mask_null=True` (TNULL string
    sentinel compared on trimmed field text).  TNULL
    short-circuit: cells matching the sentinel skip the
    `parse_int_field`/`parse_float_field` call (which would
    raise on non-numeric sentinels like `"NA"`) and default to
    the dtype's zero.
  - `write_setup.rs` — `AsciiWriteColumn` create-time struct +
    `dtype_to_ascii_write_columns` + `parse_format_override` +
    `build_ascii_table_header_cards` +
    `normalize_and_build_ascii_table_header`.  TBCOL packs
    flush (no inter-column gap — matches cfitsio).
  - `write_fixed.rs` — `extract_per_column_arrays` (structured /
    dict / list+names input forms) + `format_one_cell` +
    `format_row` + `write_ascii_table_data` (1 MiB row-chunk
    budget, ASCII-space final-block pad) + `write_ascii_table_full`
    + `append_ascii_table` (uses the shared
    `shift_file_tail_and_update_offsets` for non-last HDU grow) +
    `write_ascii_table_strided` (per-row seek+write for stepped/
    fancy `__setitem__`) + `write_ascii_table_one_column`
    (per-row write of one column's bytes for whole-column /
    multi-column `__setitem__`; other columns untouched).
  - `setitem.rs` — `AsciiSetItemKey` enum + `classify_ascii_setitem_key`
    + the five setitem dispatchers (`setitem_single_row` /
    `_row_slice` / `_single_column` / `_fancy_rows` /
    `_multi_columns`) + `setitem_cell` + `resolve_rows_key` +
    `write_one_column_at_rows` / `write_column_subset_at_rows`
    (the subset-object writers).  Mirrors `hdu_table/setitem.rs`
    minus all VLA + WriteTransform machinery — every partial-write
    path passes `pad_to_block=false` so the existing trailing
    block-pad is left untouched.
  - `edit.rs` — `insert_column_impl` + `delete_column_impl` schema-
    edit machinery.  Strip-based row shuffle (back-to-front for
    insert / front-to-back for delete, ~1 MiB per buffer), header
    card mutation including the ASCII-specific TBCOL VALUE shift
    (every column at/after the slot has its `TBCOLn` byte position
    shifted by ±new_col_width — separate from the keyword-index
    renumber that BINTABLE also does), grow/shrink data extent.
    Mirrors `hdu_table/edit.rs` minus the heap / VLA / WriteTransform
    machinery — ASCII has no heap so there's no `relocate_region_*`
    step; the new column's cell bytes are formatted directly via
    `format_one_cell`.  Same `validate-then-mutate` + taint
    discipline.
  - `hdu.rs` — `AsciiTableHDU` pyclass + `#[pymethods]`
    (`add_datasum` / `add_checksum` / `verify_datasum` /
    `verify_checksum` — delegate to the shared `checksum_hdu_*`
    helpers in `hdu_image.rs`; the helpers stream the padded
    data section and are HDU-type-agnostic, so ASCII works with
    the same wiring as Image + BINTABLE); read, write, append,
    extend, `__getitem__`, `__setitem__`, `insert_column`,
    `delete_column`, `__iter__`, iter, `appending` / `extending`
    (no-op contexts via `NoopExtendContext`, for API symmetry
    with the compressed types — generic code that iterates HDUs
    of any type can use `with hdu.extending():` uniformly),
    accessors, repr.  `AsciiTableKey` + `classify_ascii_table_key`
    classifier; `AsciiSingleColumnSubset` + `AsciiColumnSubset`
    pyclasses with `read` / `write` / `__setitem__`.  Sibling of
    TableHDU (NOT a subclass): on-disk layout differs enough that
    inheriting would put per-method `if ascii` branches
    throughout BINTABLE methods.

  See the "ASCII tables" roadmap below for the full surface
  status and Phase 4/5 pickup notes.
- `src/fits.rs` — `FITS` pyclass + `parse_hdus_from_file` +
  `validate_header` + `calculate_data_size`.  Owns the per-file
  `Arc<FileLayout>` and pushes a new `Arc<HduOffsets>` into it for every
  HDU that gets parsed or created.  All free functions are private to
  this file (only `FITS` is exported).
- `rustfits/` — the Python package; `_rust.so` is built into it by maturin.
- `tests/` — pytest suite; tests pair same-handle and post-reopen
  assertions for mutations.
- Build: `maturin develop` (compiles the cdylib AND installs the editable
  wheel in one step — don't use bare `cargo build`).

Visibility discipline: keep every helper `fn foo()` (private to its file).
Promote to `pub(crate)` only when the compiler complains — the smaller
module surface area is the whole point of the split.  Inside the
`hdu_table/` directory module, sibling files reach each other via
`use super::write_fixed::*` (etc.) — those cross-file calls do need
`pub(crate)`, but external modules (`fits.rs`, `lib.rs`,
`hdu_image_compressed/`) only see what `hdu_table/mod.rs` explicitly
re-exports.  The two compressed-HDU directory modules
(`hdu_image_compressed/`, `hdu_table_compressed/`) follow the same
rule internally.

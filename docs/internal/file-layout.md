# File layout mutations — durability, in-place grow, heap repack

*Extracted from `CLAUDE.md` to keep the always-loaded file lean.
Read this when working on anything that grows, shrinks, or shifts bytes in the file (header grow, image extend, table append, repack).  `CLAUDE.md` carries the short summary + a pointer here.
Section cross-references ("above" / "below" / "see the X section")
may point at a sibling file in `docs/internal/` — the doc map in
`CLAUDE.md` says where each section lives.*

## Durability contract: close does NOT fsync

`FITS.close()` drops the file handle without calling `fsync(2)`.  Data
is left in the OS page cache, which persists across normal program
exit (process death by `SIGSEGV`/`SIGKILL`/uncaught exception/etc.
all keep the cache intact — only power loss or kernel panic loses
unflushed data).  This matches fitsio and astropy.

For callers who need power-loss durability, `FITS.sync()` is the
explicit opt-in: it calls `fsync` on the underlying file.  Cheap to
call repeatedly when there are no new dirty pages; expensive when
there are (it blocks until the storage device confirms).

Prior to 2026-05-29 `close()` unconditionally fsynced.  Removed
because: (1) ecosystem parity (no other Python FITS library does it);
(2) on a single-write-then-exit pattern the user paid ~200 ms for a
512 MB fsync they didn't ask for; (3) doesn't actually improve
steady-state throughput in a write loop — the kernel ends up
flushing either way, fsync just changes when.

## Header overflow: in-place file grow

When a header mutation would push past the currently reserved header
blocks, `rewrite_header_to_disk` falls into the grow branch instead of
raising.  The mechanics:

1. Compute `delta_blocks = ceil(cards.len() / CARDS_PER_BLOCK) − current`
   and `delta_bytes = delta_blocks * BLOCK_SIZE`.
2. Call `shift_file_tail_and_update_offsets(file, layout, after_offset =
   self.data_offset, delta_bytes, taint)` — this extends the file with
   `set_len(original_len + delta)`, copies every byte from `after_offset
   .. original_len` forward by `delta` (back-to-front, in 1 MiB chunks),
   flushes, and then atomically bumps every `HduOffsets` whose
   `header_offset >= after_offset` by `delta`.  Self's `header_offset` is
   strictly less than `after_offset`, so self is not touched here.
3. Bump self's `header_block_count += delta_blocks` and
   `data_offset += delta_bytes` via `fetch_add`.
4. Serialize the now-larger card list into the (now-larger) reserved
   region with the normal write path.

Because the shared `Arc<HduOffsets>` is co-owned by every HDU view and
every FITSHeader view of that HDU, previously-issued handles transparently
see the post-grow offsets — there is no stale-view problem and no need
for the user to re-fetch via `fits[i]`.

The back-to-front copy order is what makes the in-place shift safe with
overlapping source and destination.  The argument is documented in detail
in the doc-comment on `shift_file_tail_and_update_offsets` in `common.rs`.

## Header deletions: the space stays in the header

Deleting cards never moves the data, even when the remaining cards need
fewer blocks.  `serialize_header_to_disk_bytes` puts the free space
before END as blank cards, so that END stays in the last block;
`parse_hdus_from_file` drops blank cards directly before END, so that
they count as free space again after reopening.  The FITS standard
(4.4.2.4) allows both, and cfitsio works the same way.  astropy shrinks
the header instead, by rewriting the whole file.

We chose this over shrinking because deletions stay cheap on large files
and the blanks cfitsio leaves get reused.  The cost is that
`header_block_count` can be more than the cards need.  Through 0.1.9, 15
write paths computed the header's offset from its cards; they now all go
through `rewrite_header_to_disk`.  The checksum code takes the block
count too, since CHECKSUM covers every header block.

## Image overflow: in-place data-section grow

`ImageHDU.extend` uses the same `shift_file_tail_and_update_offsets`
primitive when growing an HDU that is not the last on disk.  The
mechanics differ from header grow only in *where* bytes are inserted
and *what* the caller updates on self:

1. Compute `delta = new_padded - current_padded` (block-rounded new
   data size minus block-rounded old data size).
2. If `file_len > current_hdu_end` (non-last HDU): call
   `shift_file_tail_and_update_offsets(file, layout,
   after_offset = self.data_offset + current_padded, delta, taint)`.
   Then `zero_fill_range(file, after_offset, delta, taint)` to overwrite
   the gap left behind (the first `delta` bytes of the shifted tail,
   which contain stray bytes from the old next-HDU's header).
3. Else (last HDU): just `set_len(new_hdu_end)` — the OS zero-extends,
   no shift needed.
4. Update self's `NAXISn` card in memory (clone-then-replace, disk-write-
   before-commit ordering).  Self's `HduOffsets` are **unchanged**: only
   the data section grew, header_offset/data_offset/header_block_count
   are all the same.
5. Write the updated header to self.header_offset.
6. `write_image_data` writes the new rows.

Because data-section grow doesn't touch self's offsets, the helper's
"update everyone with header_offset >= after_offset" rule still skips
self (self.header_offset < self.data_offset <= after_offset) — only
later HDUs shift.  The shared `Arc<HduOffsets>` model gives the same
transparent post-grow handles as the header-grow path.

**Taint semantics in image grow:** same as header grow — failures inside
the shift loop, zero-fill, header write, or image-data write all taint
because the file layout has been mutated by then.  Pre-shift failures
(file lock, metadata) do not taint.

**Table data grow uses the same primitive.**  `TableHDU.append`
(Phase 3 of the table-write roadmap) calls
`shift_file_tail_and_update_offsets` with `after_offset =
self.data_offset + current_padded` to make room for the appended
rows.  For VLA tables (Phase 4) the padded extent also includes the
heap (PCOUNT) and the existing heap is relocated forward to sit
after the new main rows.  Self's offsets stay unchanged just like
image grow.

**Taint semantics in the grow path:** pre-shift failures (file lock,
metadata, `set_len`) do NOT taint — nothing on disk has moved yet.  Any
failure inside the shift loop, the post-shift `flush`, or the subsequent
header `write_all`/`flush` DOES taint, because the file may now be
inconsistent.  See the `check_not_tainted` block above.

## The fill after the data

FITS requires the bytes between the end of the data and the end of its
last block to be zeros, or spaces for ASCII tables.  Anything that moves
the end of the data must leave the fill right: shrinking leaves old data
there, and `grow_file_to_at_least` leaves a copy of the next HDU's
header.  `write_data_fill` (common.rs) writes it; repack, column
insert / delete and the compressed-table write / append / setitem paths
all end with it.  `tests/test_hdu_resize_mid_file.py` checks the fill
for every resizing operation; add new ones to its `CASES`.

## Heap repack: drop orphans + shrink the file

Both `TableHDU.repack()` (VLA tables) and
`CompressedImageHDU.repack()` rebuild the heap with only the bytes
that live descriptors point at, dropping orphans accumulated by
`__setitem__` (and `extend` on the compressed side).  When the new
padded extent is smaller than the old, the on-disk file shrinks too:
the last HDU uses `set_len`; non-last HDUs go through a backward
file-tail shift via the shared primitive
`shift_file_tail_backward_and_update_offsets` (common.rs), the
mirror image of the forward grow primitive — destination offsets
land BEFORE source so the copy walks front-to-back without overlap
worries.  Later HDUs' offsets bump DOWN by `delta` via the shared
`Arc<HduOffsets>` model, so previously-issued handles transparently
see the post-shrink layout.

Algorithm (same shape on all three sides — BINTABLE VLA, ZIMAGE,
ZTABLE):
1. Read the descriptor table into RAM (small: bounded by
   `n_rows * row_width` for BINTABLE / `n_tiles * row_width`
   for the compressed flavors — typically a few KB to a few MB).
2. Walk every row × every descriptor column.  For each live
   cell (`nelements > 0`) record a `MovePlan { old_off,
   length, new_off }` and rewrite the in-memory descriptor in
   the descriptor-table buffer to point at the new offset.
   Skip empty cells (descriptor stays / is canonicalized to
   `(0, 0)`).
3. If `new_pcount == current_pcount` (already compact), bail.
4. Sort plans by `old_off` so the in-place fast path reads
   sequentially without backtracking.
5. Decide fast vs slow path.  Fast path needs: no cell moves
   forward (`new_off <= old_off`; a forward move would overwrite
   the rest of a cell bigger than the 1 MiB copy buffer), and for
   every adjacent `[i, i+1]` pair in sorted-by-old_off order, plan
   i's write region ends at or before plan i+1's read region
   (`new_off + length <= next_read_start`).  Holds for the
   typical post-setitem orphan pattern (orphans before live
   tail).
6. Fast path: `stream_copy_in_file` each live cell from
   `heap_start + old_off` → `heap_start + new_off` in 1 MiB
   chunks.  Skipping plans where `new_off == old_off`.
7. Slow path: `grow_file_to_at_least(main_bytes +
   current_pcount + new_pcount)` to allocate staging room
   past the current heap end (this shifts later HDUs forward
   when non-last); copy live cells from `heap_start + old_off`
   → `staging_start + new_off`; back-copy from staging to
   `heap_start + new_off`.
8. Write the updated descriptor table back at `data_offset`.
9. Shrink the file extent using `effective_current_hdu_end`
   (post-grow extent in the slow path, original in the fast
   path): `shift_file_tail_backward_and_update_offsets` for
   non-last HDUs (also bumps later HDUs' offsets down via the
   shared `Arc<HduOffsets>` model so previously-issued handles
   transparently see the post-shrink layout), `set_len` for
   last HDU.
10. PCOUNT update via the standard disk-write-before-commit
    header rewrite + taint discipline.
11. Compressed-image side also `cache.clear()`s the tile
    cache (entries pointed at the old heap layout).

**Scope limitations.**  All three sides reject the call up
front when the file has a non-default `THEAP` (where
`THEAP != NAXIS1*NAXIS2`) because repack writes the new heap
at the default position and would corrupt a file with a
custom layout.  rustfits never emits THEAP itself, so this
only blocks repack on files written by other tools with a
non-standard heap offset — workaround is to clone the file
through a fresh `create_*` + write.

**Implementation.**  `repack_table_heap` in
`src/hdu_table/write_vla.rs` (BINTABLE VLA);
`repack_compressed_heap` in
`src/hdu_image_compressed/repack.rs` (ZIMAGE);
`repack_compressed_table_heap` in
`src/hdu_table_compressed/repack.rs` (ZTABLE).  Same
algorithm shape, different descriptor-column enumeration:
BINTABLE VLA iterates every VLA column per row; ZIMAGE
iterates the primary `COMPRESSED_DATA` column plus the
optional `GZIP_COMPRESSED_DATA` and `UNCOMPRESSED_DATA`
fallbacks (each with its own `inner_byte_width`); ZTABLE
iterates per-(tile, col) descriptor positions.
Validate-then-mutate (descriptor sanity checked before any
write); mid-write failures taint the file.  Pre-write
failures (THEAP rejection, locks) don't taint.

**Tests.**  `tests/test_table_vla_repack.py` (9 cases: drop
orphans, shrink last HDU, no-op compact, no-op non-VLA,
multiple VLA columns, mixed fixed+VLA, non-last shift
exercising slow path, all-empty cells, repack→setitem→repack).
`tests/test_image_compressed_repack.py` (12 cases: 11 from
the original test set + 1 new slow-path test exercising the
non-last-HDU slow-path branch end-to-end, with a setitem
pattern engineered to force fast-path safety to fail and
staging to overflow the current padded extent — the test
that would have caught the slow-path bugs in the original
ZIMAGE rewrite if it had existed earlier).

**Peak RSS scaling: constant ~50 MB across all three
flavors** (as of 2026-05-31).  All three repack paths share
the same streaming + staging implementation:

- Walk the descriptor table (small).
- Build a `MovePlan { old_off, length, new_off }` vector.
- Sort by `old_off`.
- Fast path: stream-copy live bytes in 1 MiB chunks in place
  when writes can't clobber unread regions.
- Slow path: stage past the heap end (shifting trailing HDUs
  forward if non-last via `grow_file_to_at_least`), copy
  live cells to staging, back-copy to final positions.
- Write the updated descriptor table.
- Shrink the file extent.

Implementations:
- `repack_table_heap` in `src/hdu_table/write_vla.rs` —
  BINTABLE VLA columns.
- `repack_compressed_heap` in
  `src/hdu_image_compressed/repack.rs` — ZIMAGE.
- `repack_compressed_table_heap` in
  `src/hdu_table_compressed/repack.rs` — ZTABLE.

Shared primitives in `src/common.rs`:
- `stream_copy_in_file` — chunked in-file read-then-write copy.
- `grow_file_to_at_least` — allocates staging room, shifting
  later HDUs forward via `shift_file_tail_and_update_offsets`
  when needed (bare `set_len` would silently overwrite a
  trailing HDU's bytes).

Pre-rewrite (before 2026-05-31) BINTABLE-VLA and ZIMAGE both
read the whole heap into a `Vec<u8>` (~1.05× and ~1.5× PCOUNT
peak RSS respectively).  The rewrite was driven by an
in-place modify-large-compressed-image workflow that needed
repack on a memory-constrained worker.  Per
`perf/perf-table-repack.py` and
`perf/perf-compressed-image-repack.py`: 1 GB heap before vs
after was ~1 GB / 451 ms → 50 MB / 94 ms (BINTABLE VLA) and
~1.79 GB / 819 ms → 50 MB / 190 ms (ZIMAGE).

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

## Resizing a data section

Every change to the size of an HDU's data section goes through
`resize_data_section(file, layout, data_offset, old_data_bytes,
new_data_bytes, tainted)` in `common.rs`.  Until 2026-12 the same logic
was repeated in 19 places.

1. Round both sizes up to whole blocks.  Nothing happens if the number
   of blocks is unchanged.
2. If bytes follow the HDU in the file (`file_len > old_end`), move them
   with `shift_file_tail_and_update_offsets` (grow) or
   `shift_file_tail_backward_and_update_offsets` (shrink), at
   `after_offset = old_end`.  Both update the offsets of every later
   HDU through the shared `Arc<HduOffsets>`, so handles issued earlier
   keep working.  After a grow, the gap is zero-filled, because it still
   holds the start of what was moved.
3. Otherwise `set_len(new_end)`.

The HDU's own offsets don't change (`header_offset < data_offset <=
after_offset`), and the caller updates its header (NAXISn, NAXIS2,
PCOUNT) afterwards with the usual disk-write-before-commit order.

`old_data_bytes` has to be the size the data has in the file at that
moment.  That is the size the header gives (`NAXIS1 * NAXIS2 + PCOUNT`
for tables and compressed HDUs), plus any working space taken with
`grow_file_to_at_least`.

`grow_data_section` is the same call, but does nothing when the new size
is smaller.  Writes, appends and assignments use it: a second `write()`
with less data keeps the space the HDU has (see `pcount_after_write`),
since only `repack()` gives space back.  Column insert / delete and
`repack()` call `resize_data_section` directly.

`grow_file_to_at_least` is a different tool: it makes sure there is room
for at least so many bytes, measured from what is in the file (the next
HDU's start, or the file length).  The compressed-table writers call it
once per blob while the heap grows, and repack uses it for its working
space.  It doesn't zero the gap, so those paths end with
`write_data_fill`.

**Bytes after the last HDU.**  A file can have bytes after its last
HDU that are not FITS data: a partial block, or whole blocks that don't
start with `XTENSION` (the standard's "special records", section 3.5 of
FITS 4.0; zero padding from tape blocking is the usual case).
`parse_hdus_from_file` stops at them and sets
`FileLayout::trailing_bytes`.  A block that starts with `XTENSION` or
`SIMPLE  ` is still parsed as a header, and an error if it isn't one.

What happens to these bytes on edits is not specified, and the docs say
so:

- `resize_data_section` moves them with the end of the data, like later
  HDUs.
- `grow_file_to_at_least` treats them as free space, so a compressed
  table's heap or repack's working space can grow over them.  What is
  left is always the end of the original bytes, from a block boundary.
- A new HDU removes them: `FITS::append_hdu_bytes` truncates the file
  at the end of the last HDU first (as cfitsio does).  Written after
  them, the HDU would be hidden from every reader, and misaligned if
  they are not a whole block.  The end of the last HDU comes from its
  header (`calculate_data_size`), and only when `trailing_bytes` is
  set, so a file without such bytes takes the old path: the end of the
  file.

Tests: `tests/test_fits_trailing_bytes.py`.

**Taint semantics:** failing to extend the file (`set_len` when
growing) does NOT taint, because nothing has moved yet.  Any failure in
the shift loop, the zero-fill, a truncating `set_len`, or the header and
data writes that follow DOES taint.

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

`TableHDU.repack()` (VLA tables), `CompressedImageHDU.repack()` and
`CompressedTableHDU.repack()` rebuild the heap with only the bytes that
live descriptors point at, dropping the orphans left by `__setitem__`,
`extend` and `append`.  The file shrinks with the heap.

Each HDU type has its own descriptor walk; everything else is shared, in
`src/hdu_table/repack.rs`:

1. **Walk** (per type).  Read the main table, which holds the
   descriptors and is small next to the heap (`read_main_table`).  For
   each live cell, in storage order, record a `HeapMove { old_off,
   length, new_off }` and point the descriptor in the buffer at the new
   offset.  All validation happens here, before anything is written.
   - BINTABLE VLA (`repack_table_heap`): rows × VLA columns.
   - ZIMAGE (`repack_compressed_heap`): tiles × `COMPRESSED_DATA` plus
     the optional `GZIP_COMPRESSED_DATA` / `UNCOMPRESSED_DATA`.
   - ZTABLE, fixed columns (`repack_compressed_table_heap`):
     tiles × columns.
2. **`compact_heap`** (shared).  Returns at once if `new_pcount ==
   current_pcount`.  Otherwise:
   - Sort the moves by `old_off` and decide whether they can be done in
     place.  That needs, for every cell, `new_off <= old_off` and
     `new_off + length <=` the next cell's `old_off`.  The first
     condition matters because `stream_copy_in_file` copies front to
     back in 1 MiB chunks: a larger cell moving forward would overwrite
     its own tail.  (It was missing through 0.1.9, which corrupted such
     cells.)
   - In place: `stream_copy_in_file` each cell.  This is the usual case
     after assignments, which leave the orphans in front of the cells
     written last.
   - Otherwise: `grow_file_to_at_least(main + current_pcount +
     new_pcount)` for working space after the heap, copy each cell to
     its new offset there, then copy the whole new heap back in one
     front-to-back pass (the destination is lower, so that is safe).
3. **`finish_heap_repack`** (shared).  Write the main table,
   `resize_data_section` from the size the data has now (including the
   working space) to `main + new_pcount`, `write_data_fill`, then update
   PCOUNT with the usual disk-write-before-commit header rewrite.
4. The compressed HDUs clear their tile cache.

**ZTABLE with VLA columns** (`repack_compressed_table_heap_vla`) has a
second level of descriptors inside gzip-compressed blobs, so the new
heap can't be planned from the main table alone.  It always builds the
new heap in the working space, re-compressing each blob, copies it back
and then calls `finish_heap_repack`.  The staging loop
(`stage_live_bytes`) only reads the table and the heap, so if it stops
on a bad descriptor or a blob that doesn't decompress, the caller gives
the working space back (`release_working_space`: `resize_data_section`
to the old size, then `write_data_fill`, because the working space
starts inside the fill) and the file is byte-for-byte what it was.
Left in place, the working space makes the data section longer than
the header says, and the file can't be opened again.  A tainting
failure skips this.

**THEAP.**  All of them refuse a file whose `THEAP` is not
`NAXIS1 * NAXIS2` (`require_default_theap`), because the new heap is
written right after the main table.  rustfits never writes THEAP, so
this only affects files from other tools.  `insert_column` /
`delete_column` have the same guard.

**Memory.**  The main table, 24 bytes per live cell, and one 1 MiB
buffer: about 50 MB peak RSS regardless of heap size.  Before
2026-05-31 the VLA and ZIMAGE repacks read the whole heap into RAM
(1 GB heap: ~1 GB / 451 ms → 50 MB / 94 ms for VLA, ~1.79 GB / 819 ms →
50 MB / 190 ms for ZIMAGE; `perf/perf-table-repack.py`,
`perf/perf-compressed-image-repack.py`).

**Tests.**  `tests/test_table_vla_repack.py`,
`tests/test_image_compressed_repack.py`,
`tests/test_table_compressed_repack.py`,
`tests/test_table_compressed_vla_repack.py`, the THEAP refusal in
`tests/test_hdu_repack.py`, and the `*-repack*` cases in
`tests/test_hdu_resize_mid_file.py`, which cover both routes of
`compact_heap` with and without HDUs after the target.

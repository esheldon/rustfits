// Compressed-table heap repack, for fixed and variable-length columns.

use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::atomic::Ordering;

use crate::common::{
    grow_file_to_at_least, lock_file, parse_keyword, resize_data_section,
    stream_copy_in_file, write_data_fill,
};
use crate::hdu::HDU;
use crate::hdu_table::{
    compact_heap, finish_heap_repack, parse_columns, read_descriptor,
    read_main_table, require_default_theap, write_descriptor, Column,
    HeapMove,
};
use crate::zimage::gzip::encode_gzip1;

use super::hdu::{ColumnTileCache, synthesize_uncompressed_cards};
use super::read::{gzip_decompress_bytes};

// Repack the heap of a compressed table: keep only the blobs that
// descriptors point at, in (tile, column) order, and drop what append
// and `__setitem__` left behind.
//
// With only fixed-width columns, each (tile, column) descriptor points
// at one blob.  This function walks the descriptors; moving the blobs
// and shrinking the file is shared with the other repacks
// (`compact_heap` in `src/hdu_table/repack.rs`).  Variable-length
// columns have a second level of descriptors inside the blobs and take
// `repack_compressed_table_heap_vla` below.
//
// Memory: the descriptor table (16 bytes per tile and column), about
// 24 bytes per live blob, and one 1 MiB copy buffer.  The heap is
// never read into RAM as a whole.
pub(crate) fn repack_compressed_table_heap(
    super_: &HDU,
    cache: &ColumnTileCache,
) -> PyResult<()> {
    crate::common::check_not_tainted(&super_.tainted)?;

    let cards = super_.header_snapshot()?;
    let virtual_cards = synthesize_uncompressed_cards(&cards);
    let columns = parse_columns(&virtual_cards)?;

    let n_tiles = parse_keyword(&cards, "NAXIS2")
        .unwrap_or(0).max(0) as usize;
    let descriptor_row_width = parse_keyword(&cards, "NAXIS1")
        .unwrap_or(0).max(0) as usize;
    let current_pcount = parse_keyword(&cards, "PCOUNT")
        .unwrap_or(0).max(0) as u64;
    if n_tiles == 0 || columns.is_empty() || current_pcount == 0 {
        return Ok(());
    }
    let data_offset = super_.offsets.data_offset();
    let main_bytes = (n_tiles as u64) * (descriptor_row_width as u64);
    require_default_theap(&cards, main_bytes)?;

    // VLA columns add an indirection layer: dual-descriptor
    // blobs (themselves heap-stored) hold compressed-Q
    // descriptors pointing at per-cell compressed bytes (also
    // heap-stored).  Repack must rewrite both layers, then
    // re-GZIP the blobs.  Mixed tables (fixed + VLA cols) take
    // the VLA-aware path; pure-fixed tables use the streamlined
    // fixed-only path below.
    if columns.iter().any(|c| c.var_kind.is_some()) {
        return repack_compressed_table_heap_vla(
            super_, cache, &cards, &columns, n_tiles,
            descriptor_row_width, current_pcount, data_offset,
        );
    }

    let ncols = columns.len();
    let mut desc_table = read_main_table(super_, data_offset, main_bytes)?;

    // Walk tiles × columns: give each live blob its new offset and
    // point its descriptor there.  Empty descriptors stay as they are.
    let mut moves: Vec<HeapMove> = Vec::new();
    let mut cursor: u64 = 0;
    for tile_idx in 0..n_tiles {
        for col_idx in 0..ncols {
            let desc_off = tile_idx * descriptor_row_width + col_idx * 16;
            let nelems_s = i64::from_be_bytes(
                desc_table[desc_off..desc_off + 8].try_into().unwrap(),
            );
            let old_off_s = i64::from_be_bytes(
                desc_table[desc_off + 8..desc_off + 16].try_into().unwrap(),
            );
            if nelems_s < 0 || old_off_s < 0 {
                return Err(PyValueError::new_err(format!(
                    "repack: tile {} col {} descriptor negative: \
                     nelems={} offset={}",
                    tile_idx, col_idx, nelems_s, old_off_s)));
            }
            let length = nelems_s as u64;
            let old_offset = old_off_s as u64;
            if length == 0 {
                continue;
            }
            if old_offset.checked_add(length)
                .map(|e| e > current_pcount)
                .unwrap_or(true)
            {
                return Err(PyValueError::new_err(format!(
                    "repack: tile {} col {} descriptor points past \
                     heap end (offset+bytes={} > PCOUNT={})",
                    tile_idx, col_idx,
                    old_offset.wrapping_add(length), current_pcount)));
            }
            desc_table[desc_off + 8..desc_off + 16]
                .copy_from_slice(&(cursor as i64).to_be_bytes());
            moves.push(HeapMove {
                old_off: old_offset, length, new_off: cursor,
            });
            cursor += length;
        }
    }
    compact_heap(
        super_, data_offset, &desc_table, current_pcount, cursor, moves,
    )?;
    cache.clear();
    Ok(())
}

// VLA-aware repack.  Walks every (tile, col) in scan order:
//
//   - Fixed col: stream-copy the existing column blob to the
//     staging area; record new (offset, length) for the main
//     descriptor.
//   - VLA col: read + decompress the dual-descriptor blob; walk
//     each row, stream-copy live per-cell compressed bytes from
//     their old heap position to staging, rewrite cvlastart in
//     the in-RAM blob; re-GZIP the blob; write the freshly
//     gzipped blob to staging; record new (offset, length) for
//     the main descriptor.
//
// Staging area sits past the current heap (writes never clobber
// reads from the old heap).  After all (tile, col) processed,
// one big front-to-back stream copy moves staging[0..new_pcount]
// to heap_start[0..new_pcount] — safe because dst < src by at
// least `current_pcount` so chunks read past the cursor stay
// untouched.  Then file shrink + descriptor rewrite + PCOUNT
// update + cache clear, mirroring the fixed-only path's tail.
//
// Memory bound: ~1 MiB chunk + one decompressed dual-desc blob
// at a time (`rowspertile * (width_orig + 16)` bytes) + one
// gzipped blob held briefly while staging it + the descriptor
// table + the per-(tile, col) move-plan vector (~32 bytes per
// entry).  No heap-in-RAM allocation.  Staging temporarily
// roughly doubles the file's heap region; reclaimed on shrink.
//
// ZPCOUNT is the ORIGINAL (uncompressed) heap size, invariant
// under repack (we don't change which cells exist or their
// nelements, just where their compressed bytes live).  Don't
// touch it.
#[allow(clippy::too_many_arguments)]
fn repack_compressed_table_heap_vla(
    super_: &HDU,
    cache: &ColumnTileCache,
    cards: &[String],
    columns: &[Column],
    n_tiles: usize,
    descriptor_row_width: usize,
    current_pcount: u64,
    data_offset: u64,
) -> PyResult<()> {
    let desc_bytes_u64 = (n_tiles * descriptor_row_width) as u64;
    let heap_start = data_offset + desc_bytes_u64;
    let ztilelen = parse_keyword(cards, "ZTILELEN")
        .unwrap_or(0).max(0) as usize;
    let total_nrows = parse_keyword(cards, "ZNAXIS2")
        .unwrap_or(0).max(0) as usize;

    let mut desc_table =
        read_main_table(super_, data_offset, desc_bytes_u64)?;

    // Stage the live bytes after the heap.  Until the copy back below,
    // the table and its heap are untouched, so if staging stops on a
    // bad descriptor or a blob that doesn't decompress, taking the
    // working space away puts the file back as it was.  Leaving it
    // would make the data section longer than the header says, and the
    // file could not be opened again.
    let heap_bytes = desc_bytes_u64 + current_pcount;
    let mut reserved = heap_bytes;
    let staged = stage_live_bytes(
        super_, columns, &desc_table, n_tiles, descriptor_row_width,
        current_pcount, data_offset, ztilelen, total_nrows, &mut reserved,
    );
    let (new_main_descs, new_pcount) = match staged {
        Ok(staged) => staged,
        Err(e) => {
            if super_.tainted.load(Ordering::Acquire) {
                return Err(e);
            }
            return match release_working_space(
                super_, data_offset, reserved, heap_bytes,
            ) {
                Ok(()) => Err(e),
                Err(e2) => Err(PyIOError::new_err(format!(
                    "{}; then removing the working space after the heap \
                     failed: {}", e, e2))),
            };
        }
    };
    let staging_start = heap_start + current_pcount;
    const CHUNK: u64 = 1 << 20;
    let mut copy_buf: Vec<u8> = Vec::new();

    // Back-copy staging[0..new_pcount] → heap[0..new_pcount] in
    // ONE chunked copy.  Front-to-back is safe: dst = heap_start
    // + k, src = heap_start + current_pcount + k, so dst < src
    // by current_pcount > 0 for every k.
    if new_pcount > 0 {
        stream_copy_in_file(
            &super_.file, staging_start, heap_start, new_pcount,
            &mut copy_buf, CHUNK, &super_.tainted,
            "repack-vla: copy staging to heap",
        )?;
    }

    // Rewrite descriptor table with new (offset, length).
    for (tile_idx, col_idx, new_off, length) in &new_main_descs {
        let desc_off = tile_idx * descriptor_row_width + col_idx * 16;
        desc_table[desc_off..desc_off + 8]
            .copy_from_slice(&(*length as i64).to_be_bytes());
        desc_table[desc_off + 8..desc_off + 16]
            .copy_from_slice(&(*new_off as i64).to_be_bytes());
    }

    // The staging area grew the data section to `reserved` bytes; this
    // also takes it back.  ZPCOUNT is the size of the original heap,
    // which repack doesn't change.
    finish_heap_repack(
        super_, data_offset, &desc_table, reserved, new_pcount,
    )?;
    cache.clear();
    Ok(())
}

// Where a (tile, column) blob goes in the compacted heap:
// (tile, column, offset, length).
type NewDescriptor = (usize, usize, u64, u64);

// Copy every live blob of a compressed table with variable-length
// columns to working space after its heap, in (tile, column) order,
// and return the new (tile, column, offset, length) descriptors and the
// size of the compacted heap.  The table and the heap are only read.
//
// `reserved` is kept at the number of data bytes the file has room for,
// so the caller can give the working space back if this fails.
#[allow(clippy::too_many_arguments)]
fn stage_live_bytes(
    super_: &HDU,
    columns: &[Column],
    desc_table: &[u8],
    n_tiles: usize,
    descriptor_row_width: usize,
    current_pcount: u64,
    data_offset: u64,
    ztilelen: usize,
    total_nrows: usize,
    reserved: &mut u64,
) -> PyResult<(Vec<NewDescriptor>, u64)> {
    let ncols = columns.len();
    let desc_bytes_u64 = desc_table.len() as u64;
    let heap_start = data_offset + desc_bytes_u64;

    // Move plan: for each (tile, col), the new (offset, length)
    // of its main-table descriptor pointing into the compacted
    // heap.  (0, 0) for any (tile, col) whose source descriptor
    // was already empty — preserves the encode_vla_column_tile
    // convention.
    let mut new_main_descs: Vec<NewDescriptor> =
        Vec::with_capacity(n_tiles * ncols);

    let staging_start = heap_start + current_pcount;
    let mut staging_cursor: u64 = 0;
    const CHUNK: u64 = 1 << 20;
    let mut copy_buf: Vec<u8> = Vec::new();
    // grow_file_to_at_least wants bytes-after-data_offset.  The
    // staging area starts at staging_start = data_offset +
    // desc_bytes + current_pcount, so each write of `n` bytes
    // through cursor `c` reaches up to (desc_bytes + current_pcount
    // + c + n) bytes past data_offset.  Forgetting desc_bytes here
    // under-shifts the trailing HDU by `desc_bytes` (= 64 bytes for
    // a typical multi-col 1QB descriptor row), enough for staging
    // writes to clobber the start of HDU N+1's header.

    for tile_idx in 0..n_tiles {
        for (col_idx, col) in columns.iter().enumerate() {
            let desc_off = tile_idx * descriptor_row_width + col_idx * 16;
            let nelems_s = i64::from_be_bytes(
                desc_table[desc_off..desc_off + 8].try_into().unwrap(),
            );
            let old_off_s = i64::from_be_bytes(
                desc_table[desc_off + 8..desc_off + 16].try_into().unwrap(),
            );
            if nelems_s <= 0 {
                new_main_descs.push((tile_idx, col_idx, 0, 0));
                continue;
            }
            let old_length = nelems_s as u64;
            let old_offset = old_off_s.max(0) as u64;
            if old_offset.checked_add(old_length)
                .map(|e| e > current_pcount)
                .unwrap_or(true)
            {
                return Err(PyValueError::new_err(format!(
                    "repack-vla: tile {} col '{}' main descriptor \
                     points past heap end (offset+bytes={} > PCOUNT={})",
                    tile_idx, col.name,
                    old_offset.wrapping_add(old_length), current_pcount)));
            }

            if col.var_kind.is_none() {
                // Fixed col blob: stream-copy old → staging at
                // current cursor.
                let want_total = desc_bytes_u64
                    + current_pcount + staging_cursor + old_length;
                grow_file_to_at_least(
                    &super_.file, &super_.layout, data_offset,
                    want_total, &super_.tainted,
                )?;
                *reserved = want_total;
                stream_copy_in_file(
                    &super_.file, heap_start + old_offset,
                    staging_start + staging_cursor, old_length,
                    &mut copy_buf, CHUNK, &super_.tainted,
                    "repack-vla: stage fixed col blob",
                )?;
                new_main_descs.push((tile_idx, col_idx,
                    staging_cursor, old_length));
                staging_cursor += old_length;
                continue;
            }

            // VLA column path.  Read + decompress the existing
            // dual-descriptor blob from the heap (NOT staging —
            // staging is past current_pcount, sources live in
            // [0, current_pcount)).
            let width_orig = match col.var_kind {
                Some('P') => 8usize,
                Some('Q') => 16usize,
                _ => return Err(PyValueError::new_err(format!(
                    "column '{}': expected P or Q var_kind",
                    col.name))),
            };
            let rowspertile = if tile_idx + 1 == n_tiles {
                total_nrows.saturating_sub(tile_idx * ztilelen)
            } else {
                ztilelen
            };
            let expected_blob_size =
                rowspertile * width_orig + rowspertile * 16;
            let mut compressed_old = vec![0u8; old_length as usize];
            {
                let mut g = lock_file(&super_.file)?;
                let f = g.as_mut()
                    .ok_or_else(|| PyIOError::new_err("file is closed"))?;
                f.seek(SeekFrom::Start(heap_start + old_offset))
                    .map_err(|e| PyIOError::new_err(e.to_string()))?;
                f.read_exact(&mut compressed_old).map_err(|e| {
                    PyIOError::new_err(format!(
                        "repack-vla: read old dual-descriptor blob for \
                         tile {} col '{}': {}",
                        tile_idx, col.name, e))
                })?;
            }
            let mut blob =
                gzip_decompress_bytes(&compressed_old, expected_blob_size)?;
            let comp_desc_start = rowspertile * width_orig;

            // Per-row: stream-copy live cell bytes to staging,
            // rewrite cvlastart in the in-RAM blob.  Empty cells
            // (cvlalen == 0) keep descriptor (0, 0).
            for r in 0..rowspertile {
                let comp_off = comp_desc_start + r * 16;
                let (cvlalen_s, cvlastart_old_s) = read_descriptor(
                    'Q', &blob[comp_off..comp_off + 16]);
                let cvlalen = cvlalen_s.max(0) as u64;
                let cvlastart_old = cvlastart_old_s.max(0) as u64;
                if cvlalen == 0 {
                    write_descriptor(
                        'Q', 0, 0,
                        &mut blob[comp_off..comp_off + 16],
                    );
                    continue;
                }
                if cvlastart_old.checked_add(cvlalen)
                    .map(|e| e > current_pcount)
                    .unwrap_or(true)
                {
                    return Err(PyValueError::new_err(format!(
                        "repack-vla: tile {} col '{}' row {} cell \
                         descriptor points past heap end \
                         (cvlastart+cvlalen={} > PCOUNT={})",
                        tile_idx, col.name, r,
                        cvlastart_old.wrapping_add(cvlalen),
                        current_pcount)));
                }
                let cvlastart_new = staging_cursor;
                let want_total = desc_bytes_u64
                    + current_pcount + staging_cursor + cvlalen;
                grow_file_to_at_least(
                    &super_.file, &super_.layout, data_offset,
                    want_total, &super_.tainted,
                )?;
                *reserved = want_total;
                stream_copy_in_file(
                    &super_.file, heap_start + cvlastart_old,
                    staging_start + cvlastart_new, cvlalen,
                    &mut copy_buf, CHUNK, &super_.tainted,
                    "repack-vla: stage VLA cell bytes",
                )?;
                staging_cursor += cvlalen;
                write_descriptor(
                    'Q', cvlalen as usize, cvlastart_new as usize,
                    &mut blob[comp_off..comp_off + 16],
                );
            }

            // Re-GZIP the blob (compressed descriptors now point
            // at the staging-area cvlastart values).  Write to
            // staging at the current cursor.
            let gzipped = encode_gzip1(&blob, None)?;
            let blob_new_offset = staging_cursor;
            let blob_new_length = gzipped.len() as u64;
            let want_total = desc_bytes_u64
                + current_pcount + staging_cursor + blob_new_length;
            grow_file_to_at_least(
                &super_.file, &super_.layout, data_offset,
                want_total, &super_.tainted,
            )?;
            *reserved = want_total;
            {
                let mut g = lock_file(&super_.file)?;
                let f = g.as_mut()
                    .ok_or_else(|| PyIOError::new_err("file is closed"))?;
                f.seek(SeekFrom::Start(staging_start + staging_cursor))
                    .map_err(|e| PyIOError::new_err(e.to_string()))?;
                f.write_all(&gzipped).map_err(|e| {
                    super_.tainted.store(true, Ordering::Release);
                    PyIOError::new_err(format!(
                        "repack-vla: stage dual-descriptor blob \
                         write for tile {} col '{}': {}; close + reopen",
                        tile_idx, col.name, e))
                })?;
            }
            staging_cursor += blob_new_length;
            new_main_descs.push((tile_idx, col_idx,
                blob_new_offset, blob_new_length));
        }
    }

    Ok((new_main_descs, staging_cursor))
}

// Take back the working space a failed repack reserved after the heap,
// and restore the fill it wrote over.
fn release_working_space(
    super_: &HDU,
    data_offset: u64,
    reserved: u64,
    heap_bytes: u64,
) -> PyResult<()> {
    resize_data_section(
        &super_.file, &super_.layout, data_offset,
        reserved, heap_bytes, &super_.tainted,
    )?;
    write_data_fill(
        &super_.file, data_offset, heap_bytes, 0, &super_.tainted,
    )
}

// `stream_copy_in_file` moved to `src/common.rs` so the ZIMAGE-side
// repack can share the same primitive.


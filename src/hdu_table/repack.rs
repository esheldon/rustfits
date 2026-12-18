// Heap repack: drop the heap bytes that no descriptor points at and
// shrink the file.  `repack_table_heap` handles BINTABLEs with
// variable-length columns; the rest is shared with the compressed
// image and compressed table repacks, which differ only in how they
// walk their descriptors.

use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::atomic::Ordering;

use crate::common::{
    check_not_tainted, grow_file_to_at_least, lock_file, parse_keyword,
    resize_data_section, stream_copy_in_file, write_data_fill,
};
use crate::hdu::HDU;
use crate::header::rewrite_header_to_disk;

use super::columns::{bytes_per_element, parse_columns};
use super::read::read_descriptor;
use super::write_fixed::set_pcount_in_cards;
use super::write_vla::{any_var_column, write_descriptor};

// One live heap cell: `length` bytes that move from `old_off` to
// `new_off`, both relative to the start of the heap.
pub(crate) struct HeapMove {
    pub(crate) old_off: u64,
    pub(crate) length: u64,
    pub(crate) new_off: u64,
}

// Refuse a heap that doesn't start right after the main table.  Repack
// writes the new heap there, which would corrupt a file whose THEAP
// says otherwise.  rustfits never writes THEAP, so this only affects
// files from other tools.
pub(crate) fn require_default_theap(
    cards: &[String],
    main_bytes: u64,
) -> PyResult<()> {
    let theap = parse_keyword(cards, "THEAP").unwrap_or(0);
    if theap > 0 && (theap as u64) != main_bytes {
        return Err(PyValueError::new_err(format!(
            "repack: file has non-default THEAP={} (main rows end at \
             {}); repack would write the new heap at the default \
             position and corrupt the file.  Workaround: write the \
             data to a new HDU",
            theap, main_bytes)));
    }
    Ok(())
}

// Read the main table, which holds the descriptors.  It is small next
// to the heap: the fixed-width part of each row, or 16 bytes per tile
// and column for the compressed HDUs.
pub(crate) fn read_main_table(
    super_: &HDU,
    data_offset: u64,
    main_bytes: u64,
) -> PyResult<Vec<u8>> {
    let mut buf = vec![0u8; main_bytes as usize];
    let mut g = lock_file(&super_.file)?;
    let f = g.as_mut()
        .ok_or_else(|| PyIOError::new_err("file is closed"))?;
    f.seek(SeekFrom::Start(data_offset))
        .map_err(|e| PyIOError::new_err(e.to_string()))?;
    f.read_exact(&mut buf).map_err(|e| {
        PyIOError::new_err(format!("repack: read main table failed: {}", e))
    })?;
    Ok(buf)
}

// Repack a heap, given where every live cell goes.
//
// `main_table` is the main table with its descriptors already pointing
// at the new offsets, and `moves` lists the live cells, which must fill
// `[0, new_pcount)` without gaps.  Nothing is written if the heap is
// already compact.  Otherwise the cells are moved, the main table is
// written, the data section shrinks and PCOUNT is updated.
//
// The caller validates the descriptors first: nothing here fails on
// bad input, and a failure after the first write taints the file.
// Peak memory is one 1 MiB buffer.
pub(crate) fn compact_heap(
    super_: &HDU,
    data_offset: u64,
    main_table: &[u8],
    current_pcount: u64,
    new_pcount: u64,
    mut moves: Vec<HeapMove>,
) -> PyResult<()> {
    if new_pcount == current_pcount {
        return Ok(());
    }
    let data_bytes = move_heap_cells(
        super_, data_offset, main_table.len() as u64,
        current_pcount, new_pcount, &mut moves,
    )?;
    finish_heap_repack(super_, data_offset, main_table, data_bytes, new_pcount)
}

// Move the live cells to their new offsets.  Returns the size the data
// section has in the file afterwards, which is larger than before if
// the cells had to go through space after the heap.
fn move_heap_cells(
    super_: &HDU,
    data_offset: u64,
    main_bytes: u64,
    current_pcount: u64,
    new_pcount: u64,
    moves: &mut [HeapMove],
) -> PyResult<u64> {
    const CHUNK: u64 = 1 << 20;
    let mut buf = vec![0u8; CHUNK as usize];
    let heap_start = data_offset + main_bytes;

    // Cells can move in place, in the order they are stored, if none
    // of them writes over bytes that are still to be read.  That means
    // a cell must end before the next one starts.  It must also not
    // move forward: `stream_copy_in_file` copies front to back in
    // chunks, so a cell bigger than one chunk would overwrite its own
    // tail.  This is the usual case after assignments, which leave the
    // unused bytes in front of the cells written last.
    moves.sort_by_key(|m| m.old_off);
    let in_place = moves.iter().enumerate().all(|(i, m)| {
        let next_read_start = moves.get(i + 1)
            .map_or(current_pcount, |next| next.old_off);
        m.new_off <= m.old_off && m.new_off + m.length <= next_read_start
    });

    if in_place {
        for m in moves.iter() {
            if m.new_off == m.old_off {
                continue;
            }
            stream_copy_in_file(
                &super_.file,
                heap_start + m.old_off, heap_start + m.new_off, m.length,
                &mut buf, CHUNK, &super_.tainted,
                "repack: in-place move",
            )?;
        }
        return Ok(main_bytes + current_pcount);
    }

    // Otherwise build the new heap in space after the old one, then
    // copy it back as a whole.  The copy back goes to lower offsets, so
    // front to back is safe.  `grow_file_to_at_least` moves any later
    // HDUs out of the way.
    let staged_data_bytes = main_bytes + current_pcount + new_pcount;
    grow_file_to_at_least(
        &super_.file, &super_.layout, data_offset,
        staged_data_bytes, &super_.tainted,
    )?;
    let staging_start = heap_start + current_pcount;
    for m in moves.iter() {
        stream_copy_in_file(
            &super_.file,
            heap_start + m.old_off, staging_start + m.new_off, m.length,
            &mut buf, CHUNK, &super_.tainted,
            "repack: copy to staging",
        )?;
    }
    stream_copy_in_file(
        &super_.file, staging_start, heap_start, new_pcount,
        &mut buf, CHUNK, &super_.tainted,
        "repack: copy back from staging",
    )?;
    Ok(staged_data_bytes)
}

// The steps after the cells are in place: write the main table, give
// the data section its new size, write the fill after it, and update
// PCOUNT.  `data_bytes_in_file` is the size the data section has in
// the file now, which includes any space used while moving the cells.
pub(crate) fn finish_heap_repack(
    super_: &HDU,
    data_offset: u64,
    main_table: &[u8],
    data_bytes_in_file: u64,
    new_pcount: u64,
) -> PyResult<()> {
    {
        let mut g = lock_file(&super_.file)?;
        let f = g.as_mut()
            .ok_or_else(|| PyIOError::new_err("file is closed"))?;
        let res = f.seek(SeekFrom::Start(data_offset))
            .and_then(|_| f.write_all(main_table))
            .and_then(|_| f.flush());
        if let Err(e) = res {
            super_.tainted.store(true, Ordering::Release);
            return Err(PyIOError::new_err(format!(
                "repack: write main table failed: {}; close + reopen", e)));
        }
    }

    let new_data_bytes = main_table.len() as u64 + new_pcount;
    resize_data_section(
        &super_.file, &super_.layout, data_offset,
        data_bytes_in_file, new_data_bytes, &super_.tainted,
    )?;
    write_data_fill(
        &super_.file, data_offset, new_data_bytes, 0, &super_.tainted,
    )?;

    // PCOUNT update: disk write before the in-memory commit.
    let cards_guard = super_.cards_write_lock()?;
    let mut new_cards = cards_guard.clone_cards();
    set_pcount_in_cards(&mut new_cards, new_pcount);
    rewrite_header_to_disk(
        &super_.file, &super_.offsets, &super_.layout,
        &new_cards, &super_.tainted,
    )?;
    cards_guard.commit(new_cards);
    Ok(())
}

// Repack the heap of a table with variable-length columns: keep only
// the cells that descriptors point at, in row order, and drop what
// `__setitem__` left behind.  A no-op for tables without such columns
// and for heaps that are already compact.
//
// Validate-then-mutate: nothing is written until every descriptor has
// been checked.
pub(crate) fn repack_table_heap(super_: &HDU) -> PyResult<()> {
    check_not_tainted(&super_.tainted)?;
    let cards = super_.header_snapshot()?;
    let columns = parse_columns(&cards)?;
    if !any_var_column(&columns) {
        return Ok(());
    }
    let nrows = parse_keyword(&cards, "NAXIS2")
        .unwrap_or(0).max(0) as usize;
    let row_width = parse_keyword(&cards, "NAXIS1")
        .unwrap_or(0).max(0) as usize;
    let current_pcount = parse_keyword(&cards, "PCOUNT")
        .unwrap_or(0).max(0) as u64;
    let data_offset = super_.offsets.data_offset();
    if current_pcount == 0 || nrows == 0 {
        return Ok(());
    }
    let main_bytes = (nrows as u64).saturating_mul(row_width as u64);
    require_default_theap(&cards, main_bytes)?;

    let mut main_buf = read_main_table(super_, data_offset, main_bytes)?;

    // Walk rows × variable-length columns: give each live cell its new
    // offset and point its descriptor there.  Empty cells take no
    // space.
    let mut moves: Vec<HeapMove> = Vec::new();
    let mut new_cursor: u64 = 0;
    for r in 0..nrows {
        let row_off = r * row_width;
        for col in &columns {
            let Some(descriptor_kind) = col.var_kind else { continue; };
            let desc_off = row_off + col.byte_offset;
            let desc = &main_buf[desc_off..desc_off + col.byte_width];
            let (nelements_s, old_off_s) =
                read_descriptor(descriptor_kind, desc);
            // Negative descriptor values indicate a bad file; reject
            // up front rather than passing them through.
            if nelements_s < 0 || old_off_s < 0 {
                return Err(PyValueError::new_err(format!(
                    "repack: column '{}' row {}: descriptor has \
                     negative field (nelements={}, offset={})",
                    col.name, r, nelements_s, old_off_s)));
            }
            let nelements = nelements_s as u64;
            let old_off = old_off_s as u64;
            // X (bit-packed): nelements is the bit count, so the cell
            // takes ceil(nelements/8) bytes.  Other letters use a
            // fixed element width.
            let n_bytes = if col.tform_letter == 'X' {
                nelements.div_ceil(8)
            } else {
                let elem_size = bytes_per_element(col.tform_letter)
                    .unwrap_or(0) as u64;
                nelements * elem_size
            };
            if old_off + n_bytes > current_pcount {
                return Err(PyValueError::new_err(format!(
                    "repack: column '{}' row {}: descriptor points \
                     past heap end (offset+bytes={} > PCOUNT={})",
                    col.name, r, old_off + n_bytes, current_pcount)));
            }
            let new_off = new_cursor;
            let dst = &mut main_buf[desc_off..desc_off + col.byte_width];
            write_descriptor(
                descriptor_kind, nelements as usize, new_off as usize, dst);
            if n_bytes > 0 {
                moves.push(HeapMove { old_off, length: n_bytes, new_off });
                new_cursor += n_bytes;
            }
        }
    }

    compact_heap(
        super_, data_offset, &main_buf, current_pcount, new_cursor, moves,
    )
}

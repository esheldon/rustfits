// Compressed-image heap repack: drop orphans + shrink the file.

use pyo3::prelude::*;
use pyo3::exceptions::PyValueError;

use crate::common::{check_not_tainted, parse_keyword};
use crate::hdu::HDU;
use crate::hdu_table::{
    compact_heap, read_main_table, require_default_theap, HeapMove,
};

use super::hdu::TileCache;
use super::meta::{find_data_columns, ZimageColumnInfo};
use super::write::{read_descriptor_from_buf, write_descriptor};

// Repack the heap of a compressed image: keep only the tile blobs
// that descriptors point at, in tile order, and drop what `extend` and
// `__setitem__` left behind.  This function walks the descriptors;
// moving the blobs and shrinking the file is shared with the table
// repacks (`compact_heap` in `src/hdu_table/repack.rs`).
//
// Memory: the descriptor table (at most a few MB), about 24 bytes per
// live blob, and one 1 MiB copy buffer.  The heap is never read into
// RAM as a whole.
pub(crate) fn repack_compressed_heap(
    super_: &HDU,
    cache: &TileCache,
) -> PyResult<()> {
    check_not_tainted(&super_.tainted)?;
    let cards = super_.header_snapshot()?;
    let naxis1 = parse_keyword(&cards, "NAXIS1")
        .unwrap_or(0).max(0) as u64;
    let naxis2 = parse_keyword(&cards, "NAXIS2")
        .unwrap_or(0).max(0) as u64;
    let current_pcount = parse_keyword(&cards, "PCOUNT")
        .unwrap_or(0).max(0) as u64;
    let data_offset = super_.offsets.data_offset();
    if current_pcount == 0 || naxis2 == 0 {
        return Ok(());
    }

    let main_bytes = naxis1.saturating_mul(naxis2);
    require_default_theap(&cards, main_bytes)?;

    let cols = find_data_columns(&cards)?;
    let mut main_buf = read_main_table(super_, data_offset, main_bytes)?;

    // Walk tiles × descriptor columns: give each live blob its new
    // offset and point its descriptor there.  Empty descriptors
    // become (0, 0).
    let primary_slot = Some(cols.primary);
    let cols_list: [&Option<ZimageColumnInfo>; 3] = [
        &primary_slot,
        &cols.gzip_fallback,
        &cols.uncompressed_fallback,
    ];
    let mut moves: Vec<HeapMove> = Vec::new();
    let mut new_cursor: u64 = 0;
    for r in 0..naxis2 {
        let row_off = (r * naxis1) as usize;
        for slot in cols_list.iter() {
            let Some(col) = slot.as_ref() else { continue; };
            let desc_at = row_off + col.byte_offset_in_row as usize;
            let (nel, old_off) =
                read_descriptor_from_buf(&main_buf, desc_at, col.is_q);
            if nel == 0 {
                // Empty descriptor; canonicalize as (0, 0).
                write_descriptor(
                    &mut main_buf, desc_at, col.is_q, 0, 0)?;
                continue;
            }
            let n_bytes = nel.saturating_mul(col.inner_byte_width);
            if old_off + n_bytes > current_pcount {
                return Err(PyValueError::new_err(format!(
                    "repack: tile row {}: descriptor points past \
                     heap end (offset+bytes={} > PCOUNT={})",
                    r, old_off + n_bytes, current_pcount)));
            }
            let new_off = new_cursor;
            moves.push(HeapMove { old_off, length: n_bytes, new_off });
            write_descriptor(
                &mut main_buf, desc_at, col.is_q, nel, new_off)?;
            new_cursor += n_bytes;
        }
    }
    compact_heap(
        super_, data_offset, &main_buf, current_pcount, new_cursor, moves,
    )?;
    cache.clear();
    Ok(())
}

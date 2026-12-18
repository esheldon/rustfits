// `HeapWriter`: where the bytes go that one operation adds to the heap
// of a table HDU.
//
// A write, append, assignment or repack on a compressed table encodes
// one piece at a time and doesn't know the total size until the last
// one.  If the HDU is the last in the file, each piece is written
// straight to its place and the file grows as it goes.  If something
// follows the HDU, that would mean moving everything behind it each
// time the heap crosses a block boundary, which costs (number of
// blocks) x (bytes behind).  So the pieces go to working space at the
// end of the file instead, and `finish` makes room for them once, with
// the exact size, and copies them in.
//
// During the encoding the HDU itself is only read, in both cases: the
// existing heap stays where it is until `finish`, even when the main
// table grows in front of it (append adds descriptor rows).  With
// working space, an operation that fails or is killed while encoding
// therefore leaves every HDU as it was.  Dropping the writer without
// `finish` cuts the file back to the length it had.
//
// See "Working space" in docs/internal/file-layout.md.

use pyo3::exceptions::PyIOError;
use pyo3::prelude::*;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::atomic::Ordering;

use crate::common::{
    grow_data_section, lock_file, stream_copy_in_file, write_data_fill,
    FileHandle, FileLayout, TaintFlag,
};
use crate::hdu_image::round_up_to_block;

const CHUNK: u64 = 1 << 20;

pub(crate) struct HeapWriter<'a> {
    file: &'a FileHandle,
    layout: &'a FileLayout,
    tainted: &'a TaintFlag,
    data_offset: u64,
    // Size of the main table and of the heap, as the header gives them.
    old_main_bytes: u64,
    old_pcount: u64,
    // Size of the main table once the operation is done.
    new_main_bytes: u64,
    // Heap offset of the first new byte: the bytes of the existing heap
    // before it are kept.
    start: u64,
    // Heap offset of the next new byte.
    cursor: u64,
    // File offset of the working space, if the new bytes go there.
    scratch: Option<u64>,
    // Length of the file before the operation.
    file_len: u64,
    buf: Vec<u8>,
    done: bool,
}

impl<'a> HeapWriter<'a> {
    // `replace` is for an operation that builds a whole new heap while
    // it reads the old one (repack): the new bytes then go to working
    // space even if the HDU is the last one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin(
        file: &'a FileHandle,
        layout: &'a FileLayout,
        tainted: &'a TaintFlag,
        data_offset: u64,
        old_main_bytes: u64,
        old_pcount: u64,
        new_main_bytes: u64,
        start: u64,
        replace: bool,
    ) -> PyResult<Self> {
        let file_len = {
            let g = lock_file(file)?;
            let f = g.as_ref()
                .ok_or_else(|| PyIOError::new_err("file is closed"))?;
            f.len().map_err(|e| PyIOError::new_err(e.to_string()))?
        };
        let old_end = data_offset
            + round_up_to_block(old_main_bytes + old_pcount);
        let scratch = (replace || file_len > old_end).then_some(file_len);
        Ok(HeapWriter {
            file, layout, tainted, data_offset,
            old_main_bytes, old_pcount, new_main_bytes,
            start, cursor: start, scratch, file_len,
            buf: Vec::new(), done: false,
        })
    }

    // Heap offset the next piece will get.
    pub(crate) fn cursor(&self) -> u64 {
        self.cursor
    }

    // File offset of the existing heap, which doesn't move before
    // `finish`.
    pub(crate) fn old_heap_start(&self) -> u64 {
        self.data_offset + self.old_main_bytes
    }

    fn position(&self, heap_offset: u64) -> u64 {
        match self.scratch {
            Some(scratch) => scratch + (heap_offset - self.start),
            None => self.data_offset + self.new_main_bytes + heap_offset,
        }
    }

    // Add `bytes` to the heap and return their heap offset.
    pub(crate) fn write(&mut self, bytes: &[u8], what: &str) -> PyResult<u64> {
        let offset = self.cursor;
        let mut g = lock_file(self.file)?;
        let f = g.as_mut()
            .ok_or_else(|| PyIOError::new_err("file is closed"))?;
        f.seek(SeekFrom::Start(self.position(offset)))
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        f.write_all(bytes).map_err(|e| {
            self.tainted.store(true, Ordering::Release);
            PyIOError::new_err(format!(
                "{}: heap write failed: {}; close + reopen", what, e))
        })?;
        self.cursor += bytes.len() as u64;
        Ok(offset)
    }

    // Add `length` bytes of the existing heap, found at heap offset
    // `old_offset`, and return their new heap offset.
    pub(crate) fn copy_from_old_heap(
        &mut self,
        old_offset: u64,
        length: u64,
        what: &str,
    ) -> PyResult<u64> {
        let offset = self.cursor;
        // The destination is past the existing heap in both modes, so
        // a front-to-back copy never reads what it has written.
        stream_copy_in_file(
            self.file, self.old_heap_start() + old_offset,
            self.position(offset), length,
            &mut self.buf, CHUNK, self.tainted, what,
        )?;
        self.cursor += length;
        Ok(offset)
    }

    // Put everything in place for a heap of `new_pcount` bytes, which
    // must cover what was written.  The data section never shrinks
    // here: it gets the larger of its old size and the new one, which
    // is returned.  The caller then writes the main table and updates
    // the header.
    pub(crate) fn finish(mut self, new_pcount: u64) -> PyResult<u64> {
        assert!(new_pcount >= self.cursor, "heap is shorter than its content");
        let old_bytes = self.old_main_bytes + self.old_pcount;
        let new_bytes = (self.new_main_bytes + new_pcount).max(old_bytes);
        let new_heap_start = self.data_offset + self.new_main_bytes;

        if let Some(mut scratch) = self.scratch {
            // One move of whatever follows the HDU, with the working
            // space behind it.  Failing to extend the file changes
            // nothing, and the drop then removes the working space.
            grow_data_section(
                self.file, self.layout, self.data_offset,
                old_bytes, new_bytes, self.tainted,
            )?;
            self.done = true;
            scratch += round_up_to_block(new_bytes)
                - round_up_to_block(old_bytes);
            self.move_kept_heap(new_heap_start)?;
            stream_copy_in_file(
                self.file, scratch, new_heap_start + self.start,
                self.cursor - self.start,
                &mut self.buf, CHUNK, self.tainted,
                "copy new heap bytes into place",
            )?;
            self.set_len(scratch)?;
        } else {
            // Nothing follows, and the new bytes are in place already.
            self.done = true;
            self.move_kept_heap(new_heap_start)?;
            self.set_len(self.data_offset + round_up_to_block(new_bytes))?;
        }
        write_data_fill(
            self.file, self.data_offset, new_bytes, 0, self.tainted,
        )?;
        Ok(new_bytes)
    }

    // Move the kept part of the existing heap behind a main table that
    // has grown.  Back to front, because the two ranges overlap.
    fn move_kept_heap(&mut self, new_heap_start: u64) -> PyResult<()> {
        let old_heap_start = self.old_heap_start();
        if new_heap_start == old_heap_start {
            return Ok(());
        }
        assert!(new_heap_start > old_heap_start, "main table can only grow");
        let mut remaining = self.start;
        while remaining > 0 {
            let n = remaining.min(CHUNK);
            remaining -= n;
            self.buf.resize(n as usize, 0);
            let mut g = lock_file(self.file)?;
            let f = g.as_mut()
                .ok_or_else(|| PyIOError::new_err("file is closed"))?;
            let res = f.seek(SeekFrom::Start(old_heap_start + remaining))
                .and_then(|_| f.read_exact(&mut self.buf))
                .and_then(|_| {
                    f.seek(SeekFrom::Start(new_heap_start + remaining))
                })
                .and_then(|_| f.write_all(&self.buf));
            if let Err(e) = res {
                self.tainted.store(true, Ordering::Release);
                return Err(PyIOError::new_err(format!(
                    "moving the heap failed: {}; close + reopen", e)));
            }
        }
        Ok(())
    }

    // Give the file its final length.  Only called once the heap is in
    // place, so a failure leaves a file that needs a look.
    fn set_len(&self, len: u64) -> PyResult<()> {
        let mut g = lock_file(self.file)?;
        let f = g.as_mut()
            .ok_or_else(|| PyIOError::new_err("file is closed"))?;
        let res = f.len().and_then(|now| {
            if now == len { Ok(()) } else { f.set_len(len) }
        });
        res.map_err(|e| {
            self.tainted.store(true, Ordering::Release);
            PyIOError::new_err(format!(
                "setting the file length failed: {}; close + reopen", e))
        })
    }
}

impl Drop for HeapWriter<'_> {
    // An operation that stops before `finish` has only added bytes
    // after the data of the last HDU: the working space, or pieces
    // written straight to their place.  Cut the file back to the length
    // it had, so that it doesn't end up longer than its headers say.
    //
    // Pieces written straight to their place can start in the fill
    // between the end of the heap and the end of its block, which is
    // then zeroed again.  With that the file is what it was, unless
    // the operation was writing over the existing heap (`start` before
    // its end, a second full write).
    //
    // Nothing to do after a failure that tainted the file.
    fn drop(&mut self) {
        if self.done || self.tainted.load(Ordering::Acquire) {
            return;
        }
        if let Ok(mut g) = lock_file(self.file) {
            if let Some(f) = g.as_mut() {
                if f.len().is_ok_and(|len| len > self.file_len) {
                    let _ = f.set_len(self.file_len);
                }
            }
        }
        let old_bytes = self.old_main_bytes + self.old_pcount;
        let old_end = self.data_offset + round_up_to_block(old_bytes);
        if self.scratch.is_none()
            && self.cursor > self.start
            && self.start >= self.old_pcount
            && self.file_len >= old_end
        {
            let _ = write_data_fill(
                self.file, self.data_offset, old_bytes, 0, self.tainted,
            );
        }
    }
}

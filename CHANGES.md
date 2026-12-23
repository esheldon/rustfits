# Changes

## Unreleased

### Bug fixes

- Writing a table with a numeric or boolean field of shape `(1,)`
  raised `ValueError` ("per-cell shape [1] does not match table column
  expected shape []").  Such a column is now written with
  `TDIM = '(1)'`, as astropy does, and reads back with shape `(1,)`.
  String fields of shape `(1,)` already worked.  (#70)

## 0.2.0

### Performance

- Appending to, writing or assigning to a compressed table that has
  other HDUs after it no longer moves those HDUs once for every block
  the table grows by.  They move once, when the operation is done.
  Appending 400,000 rows in front of a 200 MB image took more than ten
  minutes and now takes about a second.  `repack()` on a compressed
  table with variable-length columns had the same problem.  Tables that
  are the last HDU were not affected.

### Bug fixes

- An append or assignment to a compressed table that failed partway
  could ruin the file.  It happened when a value in a later row was
  refused (a non-ASCII string, or a variable-length cell of the wrong
  type) after earlier rows had been written.  A failed append left the
  table unreadable; either left the file longer than its headers say,
  so that HDUs after the table could not be found.  The new data now
  goes to the end of the file first and the table is changed last, so
  a failure leaves the file as it was.

- `repack()` could silently corrupt variable-length cells or compressed
  tiles that take more than 1 MiB in the file.  It could happen after two
  or more assignments to cells or tiles, if they made the data stored
  before the large one longer.  All earlier versions are affected, and
  the overwritten values can't be recovered from the file.
- A failed `repack()` could leave a file that can't be opened.  It
  happened for a compressed table with variable-length columns when a
  tile was damaged: the working space `repack()` uses stayed in the
  file after the error.  The table's data was not changed, but the
  header no longer matched the file.  The space is now given back, and
  the file is left as it was.
- Files with whole 2880-byte blocks after the last HDU could not be
  opened.  The FITS standard allows such blocks if they don't start
  with `XTENSION`; zero padding from tape blocking is the usual case.
  They are now ignored, as fitsio does.  A block that starts with
  `XTENSION` or `SIMPLE` is still read as a header, and an error if it
  is not one.
- Adding an HDU to a file that had bytes after its last HDU wrote the
  new HDU after those bytes.  If they were not a whole block, the file
  could not be opened again and other tools did not see the new HDU.
  The new HDU now replaces them, as in cfitsio.
- `repack()` on a compressed table now refuses a file whose `THEAP`
  puts the heap somewhere other than right after the main table, as it
  already did for other HDU types.  Before, it corrupted such a file.
  rustfits never writes `THEAP`, so this only affects files from other
  tools.
- Deleting header keys, deleting table columns or shortening a long
  string value could leave a file that can't be read, because the header
  then needed fewer 2880-byte blocks.  Deleting one key was enough if
  the header had 37 cards, counting `END`.  All earlier versions are
  affected.  The data in such files is intact: they can be repaired by
  moving `END` to the last card of the space the header had before.
  Deleting cards now leaves free space in the header, as cfitsio does,
  and new keys reuse it.
- Float images were compressed with a coarser step than `quantize`
  asked for, because the noise in each tile was overestimated.  The
  effect is large only for small tiles: the rounding error was 3 times
  larger than fitsio's for 10x10 tiles, 2.5% for 100x100 and 0.1% for
  the default tiles on a 2048-pixel-wide image.  The steps now match
  fitsio's.
- With lossy HCOMPRESS, integer pixels near the limits of their type
  could wrap around when read, for example from 0 to 255.  They are now
  clipped.
- Calling `write()` a second time on a compressed image, a compressed
  table or a table with variable-length columns could leave a file that
  can't be opened, if the new data took less space than the old.  All
  earlier versions are affected.  No data is lost in such files: they
  can be read again after setting `PCOUNT` back to its value from before
  the second write.  The unused space now stays in the file until
  `repack()` is called.
- Appending to an ASCII table could overwrite the start of the next
  HDU's header, after which the file could not be opened.  Whether it
  happened depended on the row counts.  When the table was the last HDU,
  the file could instead get extra spaces at the end.  All earlier
  versions are affected.
- `f8` values in ASCII tables are now written exactly.  Before, the last
  digits were often wrong (11.0 was stored as 1.10000000000000009E+01),
  with relative errors up to about 1e-15.
- Assigning to cells of a table column (`hdu["x"][3] = value`), or to a
  slice of one in a binary table, now raises if a value would change:
  out of range, a fraction in an integer column, or a string that is too
  long.  Before, 1.7 was stored as 1 and `np.int64(2**40)` as 0.  Values
  of another dtype are still accepted when they fit.
- Assigning to cells or slices of unsigned columns (`u2`, `u4`, `u8`) now
  works.  It always raised an error in binary tables, as did single
  cells in compressed tables.
- Reading a compressed table after a second `write()` through the same
  handle could return the old data.  The file itself was correct.
- Writing NaN or blank pixels with lossy HCOMPRESS (`scale` above 1) now
  raises an error, as do zeros with `dither2`.  Before, many of them were
  read back as ordinary numbers.  fitsio has the same problem.
- `blank=` on compressed integer images now writes `BLANK`, as the FITS
  standard says, instead of `ZBLANK`, which `funpack` drops.  Reading
  accepts both, so `read(mask_blank=True)` now also works for files from
  `fpack`.  Earlier versions don't mask blank pixels in the new files.
- `verify_checksum()` returned False for intact images compressed with
  `fpack`, and for some tables.  It now recovers the original header, as
  `funpack` does.  `add_checksum()` on compressed HDUs now covers the
  whole header.  For images, changes to most keys went unnoticed before.
  Checksums from earlier versions still verify with this version, but
  earlier versions will report new ones as invalid.
- An ASCII table that was created but not yet written could not be read.
  It now reads as blank fields: 0, or an empty string.  In unsigned
  columns, blank is 2**63, because of their `TZERO` offset.
- The unused space after the data is now always filled as the FITS
  standard requires.  `repack()`, deleting a column, inserting a column
  in an ASCII table, and appending or assigning to a compressed table
  could leave old bytes there.  Readers ignore them, but `fitsverify`
  reports an error.

### Other changes

- `f4` columns in ASCII tables are now written as `E15.8` instead of
  `E15.7`, which was one digit short of storing every `f4` exactly.
  Columns with the format `E15.8` are now read as `f4`, not `f8`.
- `help()` and the API docs now show the descriptions of `ImageHDU`,
  `CompressedImageHDU`, `TableHDU` and `CompressedTableHDU`, including
  how to slice them.  They were missing in all earlier versions.
- Clearer docs, with examples, for `write_image`, `write_table`,
  `create_image_hdu` and `create_table_hdu`.
- The "Limitations" page of the tutorial now shows how to repair float
  `Rice1` images written by versions 0.1.0 to 0.1.8, which astropy
  can't read.

## 0.1.9

### Bug fixes

- Float images compressed with `Rice1` now have the correct `BYTEPIX`
  header value, 4.  Versions 0.1.0 to 0.1.8 wrote -4 or -8, which
  crashes astropy 7.2, but were read correctly by fitsio.
  The pixel data in those files is fine; changing the card to 4 repairs them.
- `Quantize(method="no_dither")` no longer adds dither noise when
  writing.  In versions 0.1.0 to 0.1.8 the rms quantization error was
  about 1.4 times what it should have been.  This can't be undone in
  existing files; rewrite them from the original data if it matters.
  The default method, `dither1`, was not affected.
- RICE images with no `BYTEPIX` card are now read as 4-byte, as the
  FITS standard requires.  8- and 16-bit images like this could be read
  with wrong pixel values.
- Writing into a RICE image whose `BYTEPIX` differs from its pixel size
  now raises `NotImplementedError`.  Before, editing an 8- or 16-bit
  image like this corrupted it.  rustfits doesn't create such images.

### Other changes

- Reading RICE images with `BYTEPIX=8` is no longer supported.  We know
  of no software that writes them.
- The docs now note that astropy and fitsio can't decompress compressed
  tables.

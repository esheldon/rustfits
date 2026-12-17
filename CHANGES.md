# Changes

## Unreleased

### Other changes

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

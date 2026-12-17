# Test files

`one_image.fits`, `two_images.fits` and `two_images_table.fits` are made
by `regenerate.py`.

The others can't be made again with the current code, or need `fpack`:

- `v019_checksum_image.fits.fz`, `v019_checksum_table.fits.fz`: written
  by rustfits 0.1.9 with `add_checksum()`, whose `ZHECKSUM` was computed
  from a different header than in later versions.
- `fpack_checksum_image.fits.fz`, `fpack_checksum_table.fits.fz`: written
  by rustfits with `add_checksum()`, then compressed with `fpack` /
  `fpack -table` from cfitsio 4.6.
